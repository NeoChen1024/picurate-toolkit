//! Transport layer: HTTP/1.1 connection serving, FD-headroom limits, UDS flock binding,
//! systemd readiness notifications, and OS shutdown signal handling.

use super::budget::ActiveConnectionGuard;
use super::config::HEADER_READ_TIMEOUT;
use super::metrics::ServerMetrics;
use crate::error::{Error, Result};
use axum::Router;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tokio::net::TcpListener;
#[cfg(unix)]
use tokio::net::UnixListener;
use tokio::sync::{Semaphore, watch};
use tracing::warn;

#[cfg(unix)]
pub(super) struct BoundUnixSocket {
    path: PathBuf,
    dev: u64,
    ino: u64,
    _lock_file: std::fs::File,
}

#[cfg(unix)]
impl BoundUnixSocket {
    /// Safely bind `--unix-socket`:
    /// - Acquires an exclusive non-blocking `flock` on `<uds_path>.lock` held for the lifetime
    ///   of the server process so concurrent startups cannot race on stale socket removal.
    /// - Never deletes a non-socket file or directory.
    /// - Probes an existing socket with `connect()` and refuses to start if another server is
    ///   listening on it; removes it only on `ECONNREFUSED` (stale socket).
    /// - Records `(st_dev, st_ino)` so Drop only unlinks the exact socket inode this process created.
    pub(super) fn bind(uds_path: &Path) -> Result<(UnixListener, Self)> {
        use std::os::unix::fs::{FileTypeExt, MetadataExt, OpenOptionsExt};
        use std::os::unix::io::AsRawFd;

        if let Ok(meta) = std::fs::symlink_metadata(uds_path)
            && !meta.file_type().is_socket()
        {
            return Err(Error::new(format!(
                "refusing to bind --unix-socket {}: path already exists and is not a socket",
                uds_path.display()
            )));
        }
        if let Some(parent) = uds_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| {
                Error::new(format!(
                    "create parent directory for unix socket {}: {e}",
                    uds_path.display()
                ))
            })?;
        }

        let mut lock_os = uds_path.as_os_str().to_os_string();
        lock_os.push(".lock");
        let lock_path = PathBuf::from(lock_os);
        let lock_file = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .mode(0o660)
            .open(&lock_path)
            .map_err(|e| {
                Error::new(format!(
                    "open unix socket lockfile {}: {e}",
                    lock_path.display()
                ))
            })?;
        let flock_rc = unsafe { libc::flock(lock_file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if flock_rc != 0 {
            let io_err = std::io::Error::last_os_error();
            if io_err.kind() == std::io::ErrorKind::WouldBlock {
                return Err(Error::new(format!(
                    "unix socket {} is already active (lockfile {} held by another server)",
                    uds_path.display(),
                    lock_path.display()
                )));
            }
            return Err(Error::new(format!(
                "lock unix socket lockfile {}: {io_err}",
                lock_path.display()
            )));
        }

        match std::fs::symlink_metadata(uds_path) {
            Ok(meta) => {
                if !meta.file_type().is_socket() {
                    return Err(Error::new(format!(
                        "refusing to bind --unix-socket {}: path already exists and is not a socket",
                        uds_path.display()
                    )));
                }
                match std::os::unix::net::UnixStream::connect(uds_path) {
                    Ok(_) => {
                        return Err(Error::new(format!(
                            "unix socket {} is already active (another server is listening)",
                            uds_path.display()
                        )));
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::ConnectionRefused => {
                        std::fs::remove_file(uds_path).map_err(|e| {
                            Error::new(format!(
                                "remove stale unix socket {}: {e}",
                                uds_path.display()
                            ))
                        })?;
                    }
                    Err(err) => {
                        return Err(Error::new(format!(
                            "cannot verify existing unix socket {}: {err}",
                            uds_path.display()
                        )));
                    }
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => {
                return Err(Error::new(format!(
                    "inspect unix socket {}: {err}",
                    uds_path.display()
                )));
            }
        }
        let listener = UnixListener::bind(uds_path)
            .map_err(|e| Error::new(format!("bind unix socket {}: {e}", uds_path.display())))?;
        let bound_meta = std::fs::symlink_metadata(uds_path).map_err(|e| {
            Error::new(format!(
                "stat bound unix socket {}: {e}",
                uds_path.display()
            ))
        })?;
        Ok((
            listener,
            Self {
                path: uds_path.to_path_buf(),
                dev: bound_meta.dev(),
                ino: bound_meta.ino(),
                _lock_file: lock_file,
            },
        ))
    }

    pub(super) fn unlink_if_owned(&self) {
        use std::os::unix::fs::{FileTypeExt, MetadataExt};
        if let Ok(meta) = std::fs::symlink_metadata(&self.path)
            && meta.file_type().is_socket()
            && meta.dev() == self.dev
            && meta.ino() == self.ino
        {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

#[cfg(unix)]
impl Drop for BoundUnixSocket {
    fn drop(&mut self) {
        self.unlink_if_owned();
    }
}

#[cfg(unix)]
pub(super) fn sd_notify(payload: &str) {
    use std::os::unix::net::UnixDatagram;
    let Some(raw_sock) = std::env::var_os("NOTIFY_SOCKET") else {
        return;
    };
    let sock_str = raw_sock.to_string_lossy();
    if sock_str.is_empty() {
        return;
    }
    let Ok(datagram) = UnixDatagram::unbound() else {
        return;
    };
    #[cfg(target_os = "linux")]
    if let Some(abstract_name) = sock_str.strip_prefix('@') {
        use std::os::linux::net::SocketAddrExt;
        use std::os::unix::net::SocketAddr;
        if let Ok(addr) = SocketAddr::from_abstract_name(abstract_name.as_bytes()) {
            let _ = datagram.send_to_addr(payload.as_bytes(), &addr);
        }
        return;
    }
    let _ = datagram.send_to(payload.as_bytes(), sock_str.as_ref());
}

#[cfg(not(unix))]
pub(super) fn sd_notify(_payload: &str) {}

pub(super) async fn wait_for_shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut sigterm = signal(SignalKind::terminate()).ok();
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = async {
                match &mut sigterm {
                    Some(s) => { let _ = s.recv().await; }
                    None => std::future::pending::<()>().await,
                }
            } => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

#[cfg(unix)]
pub(super) fn compute_max_connections(configured: usize) -> usize {
    let mut rlim = libc::rlimit {
        rlim_cur: 1024,
        rlim_max: 1024,
    };
    let soft_limit = if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut rlim) } == 0 {
        usize::try_from(rlim.rlim_cur).unwrap_or(65_536)
    } else {
        1024
    };
    let open_fds = std::fs::read_dir("/proc/self/fd")
        .map(|it| it.count())
        .unwrap_or(32);
    let safe_ceiling = soft_limit.saturating_sub(open_fds + 24).max(8);
    if configured == 0 {
        safe_ceiling.min(4096)
    } else {
        configured.min(safe_ceiling).max(1)
    }
}

#[cfg(not(unix))]
pub(super) fn compute_max_connections(configured: usize) -> usize {
    if configured == 0 {
        1024
    } else {
        configured.max(1)
    }
}

fn spawn_http1_connection<I>(
    stream: I,
    app: Router,
    conn_guard: ActiveConnectionGuard,
    mut shutdown_rx: watch::Receiver<bool>,
    mut hard_close_rx: watch::Receiver<bool>,
    conn_tasks: &mut tokio::task::JoinSet<()>,
) where
    I: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static,
{
    conn_tasks.spawn(async move {
        let _conn_guard = conn_guard;
        let io = hyper_util::rt::TokioIo::new(stream);
        let svc = hyper_util::service::TowerToHyperService::new(app);
        let mut http1 = hyper::server::conn::http1::Builder::new();
        http1
            .timer(hyper_util::rt::TokioTimer::new())
            .header_read_timeout(HEADER_READ_TIMEOUT);
        let conn = http1.serve_connection(io, svc);
        tokio::pin!(conn);

        let mut graceful_started = *shutdown_rx.borrow();
        if graceful_started {
            conn.as_mut().graceful_shutdown();
        }

        loop {
            tokio::select! {
                _ = conn.as_mut() => break,
                _ = shutdown_rx.wait_for(|&v| v), if !graceful_started => {
                    graceful_started = true;
                    conn.as_mut().graceful_shutdown();
                }
                _ = hard_close_rx.wait_for(|&v| v) => break,
            }
        }
    });
}

pub(super) fn spawn_tcp_accept_loop(
    listener: TcpListener,
    app: Router,
    conn_sem: Arc<Semaphore>,
    metrics: Arc<ServerMetrics>,
    mut shutdown_rx: watch::Receiver<bool>,
    hard_close_rx: watch::Receiver<bool>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut conn_tasks = tokio::task::JoinSet::new();
        loop {
            while conn_tasks.try_join_next().is_some() {}
            let permit = tokio::select! {
                _ = shutdown_rx.wait_for(|&v| v) => break,
                Ok(p) = conn_sem.clone().acquire_owned() => p,
            };
            let accepted = tokio::select! {
                _ = shutdown_rx.wait_for(|&v| v) => break,
                res = listener.accept() => res,
            };
            match accepted {
                Ok((stream, _peer)) => {
                    let _ = stream.set_nodelay(true);
                    let guard = ActiveConnectionGuard::new(permit, metrics.clone());
                    spawn_http1_connection(
                        stream,
                        app.clone(),
                        guard,
                        shutdown_rx.clone(),
                        hard_close_rx.clone(),
                        &mut conn_tasks,
                    );
                }
                Err(err) => {
                    drop(permit);
                    warn!(event = "accept_error", transport = "tcp", err = %err);
                    tokio::time::sleep(Duration::from_millis(25)).await;
                }
            }
        }
        drop(listener);
        while conn_tasks.join_next().await.is_some() {}
    })
}

#[cfg(unix)]
pub(super) fn spawn_uds_accept_loop(
    listener: UnixListener,
    app: Router,
    conn_sem: Arc<Semaphore>,
    metrics: Arc<ServerMetrics>,
    mut shutdown_rx: watch::Receiver<bool>,
    hard_close_rx: watch::Receiver<bool>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut conn_tasks = tokio::task::JoinSet::new();
        loop {
            while conn_tasks.try_join_next().is_some() {}
            let permit = tokio::select! {
                _ = shutdown_rx.wait_for(|&v| v) => break,
                Ok(p) = conn_sem.clone().acquire_owned() => p,
            };
            let accepted = tokio::select! {
                _ = shutdown_rx.wait_for(|&v| v) => break,
                res = listener.accept() => res,
            };
            match accepted {
                Ok((stream, _peer)) => {
                    let guard = ActiveConnectionGuard::new(permit, metrics.clone());
                    spawn_http1_connection(
                        stream,
                        app.clone(),
                        guard,
                        shutdown_rx.clone(),
                        hard_close_rx.clone(),
                        &mut conn_tasks,
                    );
                }
                Err(err) => {
                    drop(permit);
                    warn!(event = "accept_error", transport = "unix", err = %err);
                    tokio::time::sleep(Duration::from_millis(25)).await;
                }
            }
        }
        drop(listener);
        while conn_tasks.join_next().await.is_some() {}
    })
}
