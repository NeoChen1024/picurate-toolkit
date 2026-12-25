//! Modular HTTP and Unix-domain-socket inference daemon (`picurate-cpu serve`).
//!
//! Architecture:
//! - Transport ([`transport`]): hyper HTTP/1.1 with header read timeouts, FD-headroom connection cap,
//!   UDS `flock` guard, systemd notifications, and graceful drain.
//! - Stage 0 ([`pipeline`], [`budget::IngressBudget`]): non-blocking per-frame ingress memory accounting,
//!   body size and upload-rate bounds, and request audit/timing setup.
//! - Stage 1 ([`routes`], [`budget::DecodeBudget`]): bounded per-request media decode, downscaling,
//!   Log-Mel extraction, and context token validation.
//! - Stage 2 ([`scheduler`], [`budget::QueueBudget`]): fair text micro-batch coalescing plus unified
//!   round-robin [`scheduler::SteppableJob`] queues for heavy multimodal/image/tagger workloads.
//! - Stage 3 ([`worker`]): supervised per-`WorkerGroup` execution with cooperative per-layer cancellation.

mod body;
mod budget;
mod config;
mod error;
mod metrics;
mod models;
mod pipeline;
mod preprocess;
mod routes;
mod scheduler;
mod transport;
mod worker;

#[cfg(test)]
mod tests;

pub use config::{
    DEFAULT_DRAIN_TIMEOUT_MS, DEFAULT_MAX_BODY_BYTES, DEFAULT_MAX_DECODE_BUFFER_BYTES,
    DEFAULT_MAX_QUEUE_DEPTH, DEFAULT_MAX_QUEUED_BYTES, DEFAULT_MAX_SAMPLES_PER_REQUEST,
    DEFAULT_QUEUE_WAIT_MS, DEFAULT_REQUEST_TIMEOUT_MS, DEFAULT_SERVER_MAX_IMAGE_PIXELS, LogFormat,
    LogLevel, LogTimestamps, ServerConfig,
};

use crate::ENGINE_NAME;
use crate::error::{Error, Result};
use crate::simd::{active_isa, init_isa};
use budget::{DecodeBudget, DrainControl, IngressBudget, QueueBudget};
use config::{RESPONSE_FLUSH_GRACE, init_server_logging};
use metrics::{ServerMetrics, periodic_stats_loop, round2};
use models::{ModelSet, load_numa_replicas};
use scheduler::SharedWorkQueue;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use tokio::net::TcpListener;
use tokio::sync::{Semaphore, watch};
use tracing::{error, info, warn};

pub(self) struct AppState {
    models: Arc<ModelSet>,
    decode_pool: Arc<rayon::ThreadPool>,
    work_queue: Arc<SharedWorkQueue>,
    ingress_budget: IngressBudget,
    decode_budget: DecodeBudget,
    /// Limits the Stage-1 tokenizer jobs that run at the same time.
    tokenizer_permits: Arc<Semaphore>,
    queue_budget: QueueBudget,
    metrics: Arc<ServerMetrics>,
    drain: Arc<DrainControl>,
    live_worker_groups: AtomicUsize,
    total_threads: usize,
    worker_group_count: usize,
    decode_threads: usize,
    numa_replicas: usize,
    siglip_seq_len: usize,
    max_batch_size: usize,
    batch_window_ms: u64,
    max_body_bytes: usize,
    max_connections: usize,
    max_image_pixels: usize,
    max_audio_seconds: f32,
    max_samples_per_request: usize,
    request_timeout_ms: u64,
    slow_request_ms: u64,
}

pub fn serve(config: ServerConfig) -> Result<()> {
    config.validate()?;
    init_server_logging(config.log_format, config.log_level, config.log_timestamps);
    init_isa(config.isa)?;
    let _ = crate::runtime::init_groups(config.threads, config.worker_groups)?;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|error| Error::new(format!("build tokio runtime: {error}")))?;
    let res = runtime.block_on(serve_async(config));
    runtime.shutdown_timeout(Duration::from_millis(250));
    res
}

async fn wait_in_flight_zero(state: &AppState) {
    loop {
        let notified = state.drain.notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if state.metrics.in_flight_requests.load(Ordering::Acquire) == 0 {
            break;
        }
        notified.await;
    }
}

/// Wait until every accept loop has ended. An accept loop ends after shutdown began and its last
/// connection closed. A finished task leaves the list, so the caller can join the rest later.
async fn join_server_tasks(tasks: &mut Vec<tokio::task::JoinHandle<()>>) {
    while let Some(handle) = tasks.last_mut() {
        let _ = handle.await;
        tasks.pop();
    }
}

async fn serve_async(config: ServerConfig) -> Result<()> {
    let server_started = Instant::now();
    let groups = crate::runtime::groups();
    if groups.is_empty() {
        return Err(Error::new("no worker groups initialized"));
    }

    // Bind TCP and Unix domain socket listeners BEFORE loading multi-GiB model weights.
    let mut endpoints = Vec::new();
    let bound_tcp = if !config.host.is_empty() && config.port > 0 {
        let address = format!("{}:{}", config.host, config.port);
        let listener = TcpListener::bind(&address)
            .await
            .map_err(|e| Error::new(format!("bind TCP {address}: {e}")))?;
        endpoints.push(format!("http://{address}"));
        Some(listener)
    } else {
        None
    };

    #[cfg(unix)]
    let (bound_uds, uds_guard) = if let Some(uds_path) = &config.unix_socket {
        let (listener, guard) = transport::BoundUnixSocket::bind(uds_path)?;
        endpoints.push(format!("unix://{}", uds_path.display()));
        (Some(listener), Some(guard))
    } else {
        (None, None)
    };

    let numa_models = load_numa_replicas(groups, &config)?;
    let primary_models = numa_models
        .values()
        .next()
        .expect("at least one NUMA replica")
        .clone();
    let total_threads: usize = groups.iter().map(|g| g.num_threads()).sum();
    let numa_replicas = numa_models.len();

    let decode_threads = if config.decode_threads == 0 {
        total_threads.div_ceil(2).clamp(2, 4)
    } else {
        config.decode_threads.max(1)
    };
    let decode_pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(decode_threads)
            .thread_name(|idx| format!("picurate-decode-{idx}"))
            .panic_handler(|_| {
                error!(
                    event = "decode_worker_panic",
                    "caught unexpected panic on Stage-1 decode thread"
                );
            })
            .build()
            .map_err(|error| Error::new(format!("build decode worker pool: {error}")))?,
    );

    let work_queue = Arc::new(SharedWorkQueue::new());
    let metrics = Arc::new(ServerMetrics::default());
    let ingress_max_bytes = config.effective_ingress_budget();
    let max_connections = transport::compute_max_connections(config.max_connections);
    let conn_sem = Arc::new(Semaphore::new(max_connections));
    let (drain_ctrl, drain_cut_tx) = DrainControl::new();

    let state = Arc::new(AppState {
        models: primary_models,
        decode_pool,
        work_queue: work_queue.clone(),
        ingress_budget: IngressBudget::new(ingress_max_bytes),
        decode_budget: DecodeBudget::new(config.max_decode_buffer_bytes),
        tokenizer_permits: Arc::new(Semaphore::new(decode_threads)),
        queue_budget: QueueBudget::new(
            config.max_queue_depth,
            config.max_queued_bytes,
            config.queue_wait_ms,
        ),
        metrics,
        drain: Arc::new(drain_ctrl),
        live_worker_groups: AtomicUsize::new(groups.len()),
        total_threads,
        worker_group_count: groups.len(),
        decode_threads,
        numa_replicas,
        siglip_seq_len: config.siglip_seq_len,
        max_batch_size: config.max_batch_size,
        batch_window_ms: config.batch_window_ms,
        max_body_bytes: config.max_body_bytes,
        max_connections,
        max_image_pixels: config.max_image_pixels,
        max_audio_seconds: config.max_audio_seconds,
        max_samples_per_request: config.max_samples_per_request,
        request_timeout_ms: config.request_timeout_ms,
        slow_request_ms: config.slow_request_ms,
    });

    worker::spawn_supervised_workers(
        &state,
        groups,
        &numa_models,
        config.max_batch_size,
        config.batch_window_ms,
    );

    let app = routes::build_router(state.clone());
    let reject_sem = Arc::new(Semaphore::new(transport::MAX_CONCURRENT_REJECT_WRITERS));
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let (hard_close_tx, hard_close_rx) = watch::channel(false);
    let accept_ctx = transport::AcceptContext {
        app,
        conn_sem,
        reject_sem,
        max_connections,
        metrics: state.metrics.clone(),
        shutdown_rx: shutdown_rx.clone(),
        hard_close_rx,
    };
    let mut server_tasks = Vec::new();

    if let Some(listener) = bound_tcp {
        server_tasks.push(transport::spawn_tcp_accept_loop(
            listener,
            accept_ctx.clone(),
        ));
    }

    #[cfg(unix)]
    if let Some(listener) = bound_uds {
        server_tasks.push(transport::spawn_uds_accept_loop(listener, accept_ctx));
    }

    let loaded_openai_models = state.models.loaded_model_ids();
    let (gemma_summary, siglip_summary, tagger_summary) =
        state.models.startup_summaries(config.siglip_seq_len);
    info!(
        event = "startup",
        engine = ENGINE_NAME,
        version = crate::VERSION,
        endpoints = %endpoints.join(","),
        openai_models = %loaded_openai_models.join(","),
        isa = active_isa().as_str(),
        groups = groups.len(),
        threads = total_threads,
        decode_threads,
        numa_replicas,
        eg2 = %gemma_summary,
        siglip2 = %siglip_summary,
        tagger = %tagger_summary,
        max_batch_size = config.max_batch_size,
        batch_window_ms = config.batch_window_ms,
        max_body_mib = config.max_body_bytes / (1024 * 1024),
        max_ingress_mib = ingress_max_bytes / (1024 * 1024),
        max_queue_depth = config.max_queue_depth,
        max_queued_mib = config.max_queued_bytes / (1024 * 1024),
        max_decode_mib = config.max_decode_buffer_bytes / (1024 * 1024),
        max_connections,
        request_timeout_ms = config.request_timeout_ms,
        slow_request_ms = config.slow_request_ms,
        stats_interval_secs = config.stats_interval_secs,
    );
    state.models.log_ready_events(config.siglip_seq_len);

    let stats_handle = (config.stats_interval_secs > 0).then(|| {
        tokio::spawn(periodic_stats_loop(
            state.clone(),
            config.stats_interval_secs,
            shutdown_rx.clone(),
        ))
    });

    transport::sd_notify("READY=1\n");

    transport::wait_for_shutdown_signal().await;
    transport::sd_notify("STOPPING=1\n");
    let _ = shutdown_tx.send(true);

    let drain_timeout_ms = config.drain_timeout_ms;
    let drain_deadline = tokio::time::Instant::now() + Duration::from_millis(drain_timeout_ms);
    info!(
        event = "draining",
        in_flight = state.metrics.in_flight_requests.load(Ordering::Relaxed),
        active_compute = state.metrics.active_compute_jobs.load(Ordering::Relaxed),
        drain_timeout_ms,
    );

    let mut drain_forced = false;
    let mut second_signal = false;
    if drain_timeout_ms > 0 {
        tokio::select! {
            res = tokio::time::timeout_at(drain_deadline, wait_in_flight_zero(&state)) => {
                if res.is_err() {
                    drain_forced = true;
                }
            }
            _ = transport::wait_for_shutdown_signal() => {
                warn!(event = "drain_aborted", "received second shutdown signal; ending drain immediately");
                drain_forced = true;
                second_signal = true;
            }
        }
    } else if state.metrics.in_flight_requests.load(Ordering::Acquire) > 0 {
        drain_forced = true;
    }

    if drain_forced {
        state.drain.cut.store(true, Ordering::Release);
        let _ = drain_cut_tx.send(true);
    }
    work_queue.close();

    // A request leaves the in-flight count when its handler returns, which is before its response
    // is on the socket. Every connection closes by itself after its last response. Wait for that:
    // a response that a handler returned inside the drain time has the rest of the drain time,
    // and at least `RESPONSE_FLUSH_GRACE`, to reach the client. After a forced drain the woken
    // handlers have the same grace to answer HTTP 504 `server_drain_timeout`.
    let flush_grace_end = tokio::time::Instant::now() + RESPONSE_FLUSH_GRACE;
    let flush_deadline = if drain_forced {
        flush_grace_end
    } else {
        drain_deadline.max(flush_grace_end)
    };
    let connections_closed = tokio::select! {
        res = tokio::time::timeout_at(flush_deadline, join_server_tasks(&mut server_tasks)) => res.is_ok(),
        _ = transport::wait_for_shutdown_signal(), if !second_signal => {
            warn!(event = "drain_aborted", "received second shutdown signal; closing connections immediately");
            false
        }
    };
    if !connections_closed {
        warn!(
            event = "drain_hard_close",
            open_connections = state.metrics.active_connections.load(Ordering::Relaxed),
            in_flight = state.metrics.in_flight_requests.load(Ordering::Relaxed),
        );
        state.drain.cut.store(true, Ordering::Release);
        let _ = drain_cut_tx.send(true);
    }

    let _ = hard_close_tx.send(true);
    for mut handle in server_tasks {
        if tokio::time::timeout(Duration::from_millis(500), &mut handle)
            .await
            .is_err()
        {
            handle.abort();
            let _ = handle.await;
        }
    }

    if let Some(handle) = stats_handle {
        let _ = tokio::time::timeout(Duration::from_millis(250), handle).await;
    }

    #[cfg(unix)]
    if let Some(guard) = uds_guard {
        guard.unlink_if_owned();
    }

    let m = &state.metrics;
    info!(
        event = "shutdown",
        uptime_secs = round2(server_started.elapsed().as_secs_f64()),
        requests_ok = m.requests_ok.load(Ordering::Relaxed),
        requests_bad_request = m.requests_bad_request.load(Ordering::Relaxed),
        requests_overloaded = m.requests_overloaded.load(Ordering::Relaxed),
        requests_timed_out = m.requests_timed_out.load(Ordering::Relaxed),
        requests_cancelled = m.requests_cancelled.load(Ordering::Relaxed),
        requests_error = m.requests_internal_error.load(Ordering::Relaxed),
        total_samples = m.total_samples.load(Ordering::Relaxed),
        total_tokens = m.total_tokens.load(Ordering::Relaxed),
    );

    Ok(())
}
