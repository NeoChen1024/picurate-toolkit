//! Transport layer: HTTP/1.1 connection serving, FD-headroom limits, UDS flock binding,
//! systemd readiness notifications, and OS shutdown signal handling.

use super::budget::ActiveConnectionGuard;
use super::config::HEADER_READ_TIMEOUT;
use super::metrics::ServerMetrics;
use crate::error::{Error, Result};
use axum::Router;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::task::{Context, Poll};
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::TcpListener;
#[cfg(unix)]
use tokio::net::UnixListener;
use tokio::sync::{OwnedSemaphorePermit, Semaphore, watch};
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

        // Validate socket pathname length (`SUN_LEN`) and NUL bytes before creating directories
        // or the companion lockfile.
        std::os::unix::net::SocketAddr::from_pathname(uds_path)
            .map_err(|e| Error::new(format!("bind unix socket {}: {e}", uds_path.display())))?;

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
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK)
            .open(&lock_path)
            .map_err(|e| {
                Error::new(format!(
                    "open unix socket lockfile {}: {e}",
                    lock_path.display()
                ))
            })?;
        let lock_meta = lock_file.metadata().map_err(|e| {
            Error::new(format!(
                "stat unix socket lockfile {}: {e}",
                lock_path.display()
            ))
        })?;
        if !lock_meta.file_type().is_file() {
            return Err(Error::new(format!(
                "refusing to use unix socket lockfile {}: path is not a regular file",
                lock_path.display()
            )));
        }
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

/// What one connection still has to deliver. The shutdown closes a connection at once if it has
/// no request in work and no response bytes that wait for the client.
#[derive(Default)]
struct ConnectionActivity {
    /// Requests from the end of their head to the end of their response body.
    open_requests: AtomicUsize,
    /// True if the last write to the socket did not take all bytes.
    write_blocked: AtomicBool,
}

impl ConnectionActivity {
    fn has_work(&self) -> bool {
        self.open_requests.load(Ordering::Acquire) > 0 || self.write_blocked.load(Ordering::Acquire)
    }
}

struct OpenRequestGuard(Arc<ConnectionActivity>);

impl OpenRequestGuard {
    fn new(activity: Arc<ConnectionActivity>) -> Self {
        activity.open_requests.fetch_add(1, Ordering::AcqRel);
        Self(activity)
    }
}

impl Drop for OpenRequestGuard {
    fn drop(&mut self) {
        self.0.open_requests.fetch_sub(1, Ordering::AcqRel);
    }
}

/// A response body that keeps its request open until hyper has taken the last frame.
struct TrackedBody {
    inner: axum::body::Body,
    _open: OpenRequestGuard,
}

impl hyper::body::Body for TrackedBody {
    type Data = axum::body::Bytes;
    type Error = axum::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<std::result::Result<hyper::body::Frame<Self::Data>, Self::Error>>> {
        Pin::new(&mut self.inner).poll_frame(cx)
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> hyper::body::SizeHint {
        self.inner.size_hint()
    }
}

/// The router as a hyper service that counts the open requests of one connection.
struct TrackedService {
    router: hyper_util::service::TowerToHyperService<Router>,
    activity: Arc<ConnectionActivity>,
}

impl hyper::service::Service<axum::http::Request<hyper::body::Incoming>> for TrackedService {
    type Response = axum::http::Response<TrackedBody>;
    type Error = std::convert::Infallible;
    type Future =
        Pin<Box<dyn Future<Output = std::result::Result<Self::Response, Self::Error>> + Send>>;

    fn call(&self, request: axum::http::Request<hyper::body::Incoming>) -> Self::Future {
        let open = OpenRequestGuard::new(self.activity.clone());
        let response = self.router.call(request);
        Box::pin(async move {
            let response = response.await?;
            Ok(response.map(|inner| TrackedBody { inner, _open: open }))
        })
    }
}

/// A socket that records whether hyper still has bytes that the socket did not take. hyper
/// writes to the socket in the same poll in which it takes a response, so the flag is current
/// each time the connection future returns.
struct TrackedIo<I> {
    inner: I,
    activity: Arc<ConnectionActivity>,
}

impl<I> TrackedIo<I> {
    fn note<T>(&self, result: Poll<T>) -> Poll<T> {
        self.activity
            .write_blocked
            .store(result.is_pending(), Ordering::Release);
        result
    }
}

impl<I: tokio::io::AsyncRead + Unpin> tokio::io::AsyncRead for TrackedIo<I> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut tokio::io::ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.inner).poll_read(cx, buf)
    }
}

impl<I: tokio::io::AsyncWrite + Unpin> tokio::io::AsyncWrite for TrackedIo<I> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        let result = Pin::new(&mut self.inner).poll_write(cx, buf);
        self.note(result)
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[std::io::IoSlice<'_>],
    ) -> Poll<std::io::Result<usize>> {
        let result = Pin::new(&mut self.inner).poll_write_vectored(cx, bufs);
        self.note(result)
    }

    fn is_write_vectored(&self) -> bool {
        self.inner.is_write_vectored()
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        let result = Pin::new(&mut self.inner).poll_flush(cx);
        self.note(result)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(cx)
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
        let activity = Arc::new(ConnectionActivity::default());
        let io = hyper_util::rt::TokioIo::new(TrackedIo {
            inner: stream,
            activity: activity.clone(),
        });
        let svc = TrackedService {
            router: hyper_util::service::TowerToHyperService::new(app),
            activity: activity.clone(),
        };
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
            // After the shutdown began, the connection stays open only while it has a request in
            // work or response bytes to deliver. A connection that only sent a part of a request
            // head has neither, so it closes at once.
            let draining = graceful_started;
            let served = std::future::poll_fn(|cx| match conn.as_mut().poll(cx) {
                Poll::Ready(_) => Poll::Ready(()),
                Poll::Pending if draining && !activity.has_work() => Poll::Ready(()),
                Poll::Pending => Poll::Pending,
            });
            tokio::select! {
                _ = served => break,
                _ = shutdown_rx.wait_for(|&v| v), if !graceful_started => {
                    graceful_started = true;
                    conn.as_mut().graceful_shutdown();
                }
                _ = hard_close_rx.wait_for(|&v| v) => break,
            }
        }
    });
}

const REJECT_WRITE_TIMEOUT: Duration = Duration::from_millis(200);
pub(super) const MAX_CONCURRENT_REJECT_WRITERS: usize = 8;

fn connection_limit_response() -> &'static [u8] {
    static RESPONSE: OnceLock<Vec<u8>> = OnceLock::new();
    RESPONSE
        .get_or_init(|| {
            let body = r#"{"error":{"message":"server connection limit reached","type":"server_error","param":null,"code":"connection_limit"}}"#;
            format!(
                "HTTP/1.1 503 Service Unavailable\r\n\
                 Content-Type: application/json\r\n\
                 Retry-After: 1\r\n\
                 Connection: close\r\n\
                 Content-Length: {}\r\n\
                 \r\n\
                 {body}",
                body.len()
            )
            .into_bytes()
        })
        .as_slice()
}

async fn write_all_and_shutdown<I: AsyncWrite + Unpin>(stream: &mut I, mut bytes: &[u8]) {
    while !bytes.is_empty() {
        let res = std::future::poll_fn(|cx| Pin::new(&mut *stream).poll_write(cx, bytes)).await;
        match res {
            Ok(0) | Err(_) => return,
            Ok(n) => bytes = &bytes[n..],
        }
    }
    let _ = std::future::poll_fn(|cx| Pin::new(&mut *stream).poll_flush(cx)).await;
    let _ = std::future::poll_fn(|cx| Pin::new(&mut *stream).poll_shutdown(cx)).await;
}

async fn drain_until_eof<I: AsyncRead + Unpin>(stream: &mut I, limit: usize) {
    let mut buf = [0u8; 512];
    let mut drained = 0usize;
    while drained < limit {
        let mut read_buf = ReadBuf::new(&mut buf);
        let res =
            std::future::poll_fn(|cx| Pin::new(&mut *stream).poll_read(cx, &mut read_buf)).await;
        let n = read_buf.filled().len();
        if res.is_err() || n == 0 {
            break;
        }
        drained += n;
    }
}

fn spawn_connection_limit_reject<I>(
    mut stream: I,
    reject_sem: &Arc<Semaphore>,
    mut hard_close_rx: watch::Receiver<bool>,
    conn_tasks: &mut tokio::task::JoinSet<()>,
) where
    I: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let Ok(permit): std::result::Result<OwnedSemaphorePermit, _> =
        reject_sem.clone().try_acquire_owned()
    else {
        // Under an active connection flood, drop immediately rather than letting rejection tasks
        // accumulate file descriptors beyond the small headroom reserved in `compute_max_connections`.
        drop(stream);
        return;
    };
    conn_tasks.spawn(async move {
        let _permit = permit;
        let write_and_close = async {
            write_all_and_shutdown(&mut stream, connection_limit_response()).await;
            // Drain unread request bytes briefly so closing the socket delivers the 503 cleanly
            // instead of sending TCP RST while the client is still reading the response.
            drain_until_eof(&mut stream, 4096).await;
        };
        tokio::select! {
            _ = tokio::time::timeout(REJECT_WRITE_TIMEOUT, write_and_close) => {}
            _ = hard_close_rx.wait_for(|&v| v) => {}
        }
    });
}

#[derive(Clone)]
pub(super) struct AcceptContext {
    pub(super) app: Router,
    pub(super) conn_sem: Arc<Semaphore>,
    pub(super) reject_sem: Arc<Semaphore>,
    pub(super) max_connections: usize,
    pub(super) metrics: Arc<ServerMetrics>,
    pub(super) shutdown_rx: watch::Receiver<bool>,
    pub(super) hard_close_rx: watch::Receiver<bool>,
}

pub(super) fn spawn_tcp_accept_loop(
    listener: TcpListener,
    mut ctx: AcceptContext,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut conn_tasks = tokio::task::JoinSet::new();
        loop {
            while conn_tasks.try_join_next().is_some() {}
            let accepted = tokio::select! {
                _ = ctx.shutdown_rx.wait_for(|&v| v) => break,
                res = listener.accept() => res,
            };
            match accepted {
                Ok((stream, _peer)) => {
                    let _ = stream.set_nodelay(true);
                    match ctx.conn_sem.clone().try_acquire_owned() {
                        Ok(permit) => {
                            let guard = ActiveConnectionGuard::new(permit, ctx.metrics.clone());
                            spawn_http1_connection(
                                stream,
                                ctx.app.clone(),
                                guard,
                                ctx.shutdown_rx.clone(),
                                ctx.hard_close_rx.clone(),
                                &mut conn_tasks,
                            );
                        }
                        Err(_) => {
                            ctx.metrics
                                .record_connection_rejected("tcp", ctx.max_connections);
                            spawn_connection_limit_reject(
                                stream,
                                &ctx.reject_sem,
                                ctx.hard_close_rx.clone(),
                                &mut conn_tasks,
                            );
                        }
                    }
                }
                Err(err) => {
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
    mut ctx: AcceptContext,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut conn_tasks = tokio::task::JoinSet::new();
        loop {
            while conn_tasks.try_join_next().is_some() {}
            let accepted = tokio::select! {
                _ = ctx.shutdown_rx.wait_for(|&v| v) => break,
                res = listener.accept() => res,
            };
            match accepted {
                Ok((stream, _peer)) => match ctx.conn_sem.clone().try_acquire_owned() {
                    Ok(permit) => {
                        let guard = ActiveConnectionGuard::new(permit, ctx.metrics.clone());
                        spawn_http1_connection(
                            stream,
                            ctx.app.clone(),
                            guard,
                            ctx.shutdown_rx.clone(),
                            ctx.hard_close_rx.clone(),
                            &mut conn_tasks,
                        );
                    }
                    Err(_) => {
                        ctx.metrics
                            .record_connection_rejected("unix", ctx.max_connections);
                        spawn_connection_limit_reject(
                            stream,
                            &ctx.reject_sem,
                            ctx.hard_close_rx.clone(),
                            &mut conn_tasks,
                        );
                    }
                },
                Err(err) => {
                    warn!(event = "accept_error", transport = "unix", err = %err);
                    tokio::time::sleep(Duration::from_millis(25)).await;
                }
            }
        }
        drop(listener);
        while conn_tasks.join_next().await.is_some() {}
    })
}
