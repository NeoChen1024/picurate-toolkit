//! Prometheus metrics, latency histograms, per-request audit logging, and periodic stats.

use super::AppState;
use super::config::{MAX_API_ERROR_MESSAGE_CHARS, ModelKind, RequestKind, model_kind_slot};
use super::error::{ApiError, attach_request_id, attach_server_timing, sanitize_for_message};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use tokio::sync::watch;
use tracing::{error, info, warn};

const HIST_BOUNDS_MICROS: [u64; 12] = [
    5_000, 10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, 2_500_000, 5_000_000,
    10_000_000, 30_000_000,
];
const HIST_BOUNDS_LABELS: [&str; 12] = [
    "0.005", "0.01", "0.025", "0.05", "0.1", "0.25", "0.5", "1", "2.5", "5", "10", "30",
];

#[inline]
pub(super) fn round2(val: f64) -> f64 {
    (val * 100.0).round() / 100.0
}

#[inline]
pub(super) fn round1(val: f64) -> f64 {
    (val * 10.0).round() / 10.0
}

/// Shared execution timing metadata returned by every Stage-3 worker outcome.
#[derive(Debug, Clone, Copy)]
pub(super) struct ComputedTiming {
    pub(super) prompt_tokens: usize,
    pub(super) worker_group: usize,
    pub(super) batch_samples: usize,
    pub(super) queue_micros: u64,
    pub(super) compute_micros: u64,
}

pub(super) struct LatencyHistogram {
    buckets: [AtomicU64; 13],
    pub(super) sum_micros: AtomicU64,
    count: AtomicU64,
}

impl Default for LatencyHistogram {
    fn default() -> Self {
        Self {
            buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            sum_micros: AtomicU64::new(0),
            count: AtomicU64::new(0),
        }
    }
}

impl LatencyHistogram {
    pub(super) fn observe_micros(&self, micros: u64) {
        let mut idx = HIST_BOUNDS_MICROS.len();
        for (i, &bound) in HIST_BOUNDS_MICROS.iter().enumerate() {
            if micros <= bound {
                idx = i;
                break;
            }
        }
        self.buckets[idx].fetch_add(1, Ordering::Relaxed);
        self.sum_micros.fetch_add(micros, Ordering::Relaxed);
        self.count.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn render_prometheus(&self, out: &mut String, metric_name: &str) {
        use std::fmt::Write as _;
        let _ = writeln!(out, "# TYPE {metric_name} histogram");
        let mut cumulative = 0u64;
        for (i, label) in HIST_BOUNDS_LABELS.iter().enumerate() {
            cumulative += self.buckets[i].load(Ordering::Relaxed);
            let _ = writeln!(out, "{metric_name}_bucket{{le=\"{label}\"}} {cumulative}");
        }
        cumulative += self.buckets[HIST_BOUNDS_MICROS.len()].load(Ordering::Relaxed);
        let _ = writeln!(out, "{metric_name}_bucket{{le=\"+Inf\"}} {cumulative}");
        let sum_secs = self.sum_micros.load(Ordering::Relaxed) as f64 / 1_000_000.0;
        let _ = writeln!(out, "{metric_name}_sum {sum_secs:.6}");
        let _ = writeln!(
            out,
            "{metric_name}_count {}",
            self.count.load(Ordering::Relaxed)
        );
    }
}

pub(super) struct ServerMetrics {
    next_req_id: AtomicU64,
    pub(super) queued_requests: AtomicUsize,
    pub(super) queue_depth_peak: AtomicUsize,
    pub(super) queued_bytes: AtomicUsize,
    pub(super) ingress_bytes: AtomicUsize,
    pub(super) ingress_bytes_peak: AtomicUsize,
    pub(super) decode_bytes: AtomicUsize,
    pub(super) decode_bytes_peak: AtomicUsize,
    pub(super) active_connections: AtomicUsize,
    pub(super) connections_rejected: AtomicU64,
    last_conn_limit_warn: std::sync::Mutex<Option<Instant>>,
    pub(super) in_flight_requests: AtomicUsize,
    pub(super) active_compute_jobs: AtomicUsize,
    pub(super) requests_ok: AtomicU64,
    pub(super) requests_bad_request: AtomicU64,
    pub(super) requests_not_found: AtomicU64,
    pub(super) requests_overloaded: AtomicU64,
    pub(super) requests_timed_out: AtomicU64,
    pub(super) requests_cancelled: AtomicU64,
    pub(super) requests_internal_error: AtomicU64,
    pub(super) images_downscaled: AtomicU64,
    pub(super) audios_preprocessed: AtomicU64,
    pub(super) total_samples: AtomicU64,
    pub(super) total_tokens: AtomicU64,
    pub(super) requests_by_model_kind: [AtomicU64; 12],
    pub(super) samples_by_model_kind: [AtomicU64; 12],
    pub(super) tokens_by_model_kind: [AtomicU64; 12],
    pub(super) request_duration_hist: LatencyHistogram,
    pub(super) compute_duration_hist: LatencyHistogram,
}

impl Default for ServerMetrics {
    fn default() -> Self {
        Self {
            next_req_id: AtomicU64::new(0),
            queued_requests: AtomicUsize::new(0),
            queue_depth_peak: AtomicUsize::new(0),
            queued_bytes: AtomicUsize::new(0),
            ingress_bytes: AtomicUsize::new(0),
            ingress_bytes_peak: AtomicUsize::new(0),
            decode_bytes: AtomicUsize::new(0),
            decode_bytes_peak: AtomicUsize::new(0),
            active_connections: AtomicUsize::new(0),
            connections_rejected: AtomicU64::new(0),
            last_conn_limit_warn: std::sync::Mutex::new(None),
            in_flight_requests: AtomicUsize::new(0),
            active_compute_jobs: AtomicUsize::new(0),
            requests_ok: AtomicU64::new(0),
            requests_bad_request: AtomicU64::new(0),
            requests_not_found: AtomicU64::new(0),
            requests_overloaded: AtomicU64::new(0),
            requests_timed_out: AtomicU64::new(0),
            requests_cancelled: AtomicU64::new(0),
            requests_internal_error: AtomicU64::new(0),
            images_downscaled: AtomicU64::new(0),
            audios_preprocessed: AtomicU64::new(0),
            total_samples: AtomicU64::new(0),
            total_tokens: AtomicU64::new(0),
            requests_by_model_kind: std::array::from_fn(|_| AtomicU64::new(0)),
            samples_by_model_kind: std::array::from_fn(|_| AtomicU64::new(0)),
            tokens_by_model_kind: std::array::from_fn(|_| AtomicU64::new(0)),
            request_duration_hist: LatencyHistogram::default(),
            compute_duration_hist: LatencyHistogram::default(),
        }
    }
}

impl ServerMetrics {
    pub(super) fn next_request_id(&self) -> String {
        let seq = self.next_req_id.fetch_add(1, Ordering::Relaxed) + 1;
        format!("r{seq:06}")
    }

    pub(super) fn record_connection_rejected(
        &self,
        transport: &'static str,
        max_connections: usize,
    ) {
        let rejected_total = self.connections_rejected.fetch_add(1, Ordering::Relaxed) + 1;
        let should_warn = {
            let mut last = self
                .last_conn_limit_warn
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let now = Instant::now();
            if last.is_none_or(|prev| now.duration_since(prev) >= Duration::from_secs(5)) {
                *last = Some(now);
                true
            } else {
                false
            }
        };
        if should_warn {
            warn!(
                event = "connection_limit",
                transport,
                max_connections,
                rejected_total,
                "connection limit reached; rejecting connection with HTTP 503"
            );
        }
    }

    /// Single unified status-to-counter mapping across all endpoints and stages.
    pub(super) fn record_error_status(&self, status: StatusCode) {
        match status {
            StatusCode::TOO_MANY_REQUESTS => {
                self.requests_overloaded.fetch_add(1, Ordering::Relaxed);
            }
            StatusCode::GATEWAY_TIMEOUT | StatusCode::REQUEST_TIMEOUT => {
                self.requests_timed_out.fetch_add(1, Ordering::Relaxed);
            }
            s if s.is_client_error() => {
                self.requests_bad_request.fetch_add(1, Ordering::Relaxed);
            }
            _ => {
                self.requests_internal_error.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

pub(super) struct RequestAuditGuard {
    pub(super) state: Arc<AppState>,
    pub(super) req_id: String,
    started_at: Instant,
    model: Option<ModelKind>,
    kind: Option<RequestKind>,
    samples: usize,
    images: usize,
    audios: usize,
    pub(super) decode_ms: f64,
    pub(super) abandoned_flag: Arc<AtomicBool>,
    finished: bool,
}

impl RequestAuditGuard {
    pub(super) fn new(state: Arc<AppState>, req_id: String, started_at: Instant) -> Self {
        Self {
            state,
            req_id,
            started_at,
            model: None,
            kind: None,
            samples: 0,
            images: 0,
            audios: 0,
            decode_ms: 0.0,
            abandoned_flag: Arc::new(AtomicBool::new(false)),
            finished: false,
        }
    }

    pub(super) fn set_meta(
        &mut self,
        model: ModelKind,
        kind: RequestKind,
        samples: usize,
        images: usize,
        audios: usize,
    ) {
        self.model = Some(model);
        self.kind = Some(kind);
        self.samples = samples;
        self.images = images;
        self.audios = audios;
    }

    pub(super) fn finish_counted_error(self, err: ApiError) -> Response {
        self.state.metrics.record_error_status(err.status);
        self.finish_error(err)
    }

    fn finish_error(mut self, err: ApiError) -> Response {
        self.finished = true;
        self.abandoned_flag.store(true, Ordering::Release);
        self.state.work_queue.prune_dead();
        let status = err.status.as_u16();
        let code = err.code.as_deref().unwrap_or(err.error_type);
        let msg = sanitize_for_message(&err.message, MAX_API_ERROR_MESSAGE_CHARS);
        let total_ms = round2(self.started_at.elapsed().as_secs_f64() * 1000.0);
        let decode_ms = round2(self.decode_ms);
        let model = self.model.map_or("unknown", ModelKind::short_name);
        let kind = self.kind.map_or("unknown", RequestKind::as_str);
        if status >= 500 && status != 503 && status != 504 {
            error!(
                event = "request",
                req = %self.req_id,
                status,
                model,
                kind,
                samples = self.samples,
                images = self.images,
                audios = self.audios,
                total_ms,
                decode_ms,
                code,
                msg = ?msg,
            );
        } else {
            warn!(
                event = "request",
                req = %self.req_id,
                status,
                model,
                kind,
                samples = self.samples,
                images = self.images,
                audios = self.audios,
                total_ms,
                decode_ms,
                code,
                msg = ?msg,
            );
        }
        let mut resp = err.into_response();
        attach_request_id(&mut resp, &self.req_id);
        resp
    }

    pub(super) fn finish_ok_response(
        mut self,
        mut resp: Response,
        timing: ComputedTiming,
    ) -> Response {
        self.finished = true;
        let total_micros = u64::try_from(self.started_at.elapsed().as_micros()).unwrap_or(u64::MAX);
        let total_ms = total_micros as f64 / 1000.0;
        let decode_ms = self.decode_ms;
        let queue_ms = timing.queue_micros as f64 / 1000.0;
        let compute_ms = timing.compute_micros as f64 / 1000.0;
        let model_kind = self.model.unwrap_or(ModelKind::EmbeddingGemma2);
        let req_kind = self.kind.unwrap_or(RequestKind::Text);
        let tokens = timing.prompt_tokens;
        let wg = timing.worker_group;
        let batch_samples = timing.batch_samples;

        let m = &self.state.metrics;
        m.requests_ok.fetch_add(1, Ordering::Relaxed);
        m.total_samples
            .fetch_add(self.samples as u64, Ordering::Relaxed);
        m.total_tokens.fetch_add(tokens as u64, Ordering::Relaxed);
        let slot = model_kind_slot(model_kind, req_kind);
        m.requests_by_model_kind[slot].fetch_add(1, Ordering::Relaxed);
        m.samples_by_model_kind[slot].fetch_add(self.samples as u64, Ordering::Relaxed);
        m.tokens_by_model_kind[slot].fetch_add(tokens as u64, Ordering::Relaxed);
        m.request_duration_hist.observe_micros(total_micros);
        m.compute_duration_hist
            .observe_micros(timing.compute_micros);

        let compute_secs = timing.compute_micros as f64 / 1_000_000.0;
        let tok_per_s = if compute_secs > 0.0 {
            round1(tokens as f64 / compute_secs)
        } else {
            0.0
        };
        let img_per_s = if self.images > 0 && compute_secs > 0.0 {
            Some(round2(self.images as f64 / compute_secs))
        } else {
            None
        };
        let is_slow = self.state.slow_request_ms > 0
            && total_micros >= self.state.slow_request_ms.saturating_mul(1000);

        match (is_slow, img_per_s) {
            (true, Some(ips)) => warn!(
                event = "request",
                slow = true,
                req = %self.req_id,
                status = 200u16,
                model = model_kind.short_name(),
                kind = req_kind.as_str(),
                samples = self.samples,
                images = self.images,
                audios = self.audios,
                tokens,
                total_ms = round2(total_ms),
                decode_ms = round2(decode_ms),
                queue_ms = round2(queue_ms),
                compute_ms = round2(compute_ms),
                wg,
                batch = batch_samples,
                tok_per_s,
                img_per_s = ips,
            ),
            (true, None) => warn!(
                event = "request",
                slow = true,
                req = %self.req_id,
                status = 200u16,
                model = model_kind.short_name(),
                kind = req_kind.as_str(),
                samples = self.samples,
                images = self.images,
                audios = self.audios,
                tokens,
                total_ms = round2(total_ms),
                decode_ms = round2(decode_ms),
                queue_ms = round2(queue_ms),
                compute_ms = round2(compute_ms),
                wg,
                batch = batch_samples,
                tok_per_s,
            ),
            (false, Some(ips)) => info!(
                event = "request",
                req = %self.req_id,
                status = 200u16,
                model = model_kind.short_name(),
                kind = req_kind.as_str(),
                samples = self.samples,
                images = self.images,
                audios = self.audios,
                tokens,
                total_ms = round2(total_ms),
                decode_ms = round2(decode_ms),
                queue_ms = round2(queue_ms),
                compute_ms = round2(compute_ms),
                wg,
                batch = batch_samples,
                tok_per_s,
                img_per_s = ips,
            ),
            (false, None) => info!(
                event = "request",
                req = %self.req_id,
                status = 200u16,
                model = model_kind.short_name(),
                kind = req_kind.as_str(),
                samples = self.samples,
                images = self.images,
                audios = self.audios,
                tokens,
                total_ms = round2(total_ms),
                decode_ms = round2(decode_ms),
                queue_ms = round2(queue_ms),
                compute_ms = round2(compute_ms),
                wg,
                batch = batch_samples,
                tok_per_s,
            ),
        }

        attach_request_id(&mut resp, &self.req_id);
        attach_server_timing(&mut resp, decode_ms, queue_ms, compute_ms, total_ms);
        resp
    }
}

impl Drop for RequestAuditGuard {
    fn drop(&mut self) {
        if !self.finished {
            self.abandoned_flag.store(true, Ordering::Release);
            self.state.work_queue.prune_dead();
            let total_ms = round2(self.started_at.elapsed().as_secs_f64() * 1000.0);
            let decode_ms = round2(self.decode_ms);
            // Only client disconnects reach `Drop` without sending an HTTP response;
            // drain cuts wake handlers via `drain` and send a real HTTP 504.
            self.state
                .metrics
                .requests_cancelled
                .fetch_add(1, Ordering::Relaxed);
            warn!(
                event = "request",
                req = %self.req_id,
                status = 499u16,
                model = self.model.map_or("unknown", ModelKind::short_name),
                kind = self.kind.map_or("unknown", RequestKind::as_str),
                samples = self.samples,
                images = self.images,
                audios = self.audios,
                total_ms,
                decode_ms,
                code = "client_cancelled",
            );
        }
    }
}

pub(super) fn render_prometheus_text(state: &AppState) -> String {
    use std::fmt::Write as _;
    let m = &state.metrics;
    let live_wg = state.live_worker_groups.load(Ordering::Relaxed);
    let ready = live_wg > 0
        && state.queue_budget.has_depth_capacity()
        && state.ingress_budget.has_capacity();
    let mut body = format!(
        "# TYPE picurate_cpu_up gauge\n\
         picurate_cpu_up 1\n\
         # TYPE picurate_cpu_ready gauge\n\
         picurate_cpu_ready {}\n\
         # TYPE picurate_cpu_worker_groups gauge\n\
         picurate_cpu_worker_groups {}\n\
         # TYPE picurate_cpu_live_worker_groups gauge\n\
         picurate_cpu_live_worker_groups {}\n\
         # TYPE picurate_cpu_worker_threads gauge\n\
         picurate_cpu_worker_threads {}\n\
         # TYPE picurate_cpu_decode_threads gauge\n\
         picurate_cpu_decode_threads {}\n\
         # TYPE picurate_cpu_numa_replicas gauge\n\
         picurate_cpu_numa_replicas {}\n\
         # TYPE picurate_cpu_queue_depth gauge\n\
         picurate_cpu_queue_depth {}\n\
         # TYPE picurate_cpu_queue_capacity gauge\n\
         picurate_cpu_queue_capacity {}\n\
         # TYPE picurate_cpu_queued_bytes gauge\n\
         picurate_cpu_queued_bytes {}\n\
         # TYPE picurate_cpu_ingress_bytes gauge\n\
         picurate_cpu_ingress_bytes {}\n\
         # TYPE picurate_cpu_ingress_capacity_bytes gauge\n\
         picurate_cpu_ingress_capacity_bytes {}\n\
         # TYPE picurate_cpu_decode_buffer_bytes gauge\n\
         picurate_cpu_decode_buffer_bytes {}\n\
         # TYPE picurate_cpu_active_connections gauge\n\
         picurate_cpu_active_connections {}\n\
         # TYPE picurate_cpu_max_connections gauge\n\
         picurate_cpu_max_connections {}\n\
         # TYPE picurate_cpu_connections_rejected_total counter\n\
         picurate_cpu_connections_rejected_total {}\n\
         # TYPE picurate_cpu_in_flight_requests gauge\n\
         picurate_cpu_in_flight_requests {}\n\
         # TYPE picurate_cpu_active_compute_jobs gauge\n\
         picurate_cpu_active_compute_jobs {}\n\
         # TYPE picurate_cpu_images_downscaled_total counter\n\
         picurate_cpu_images_downscaled_total {}\n\
         # TYPE picurate_cpu_audios_preprocessed_total counter\n\
         picurate_cpu_audios_preprocessed_total {}\n\
         # TYPE picurate_cpu_requests_total counter\n\
         picurate_cpu_requests_total{{status=\"ok\"}} {}\n\
         picurate_cpu_requests_total{{status=\"bad_request\"}} {}\n\
         picurate_cpu_requests_total{{status=\"not_found\"}} {}\n\
         picurate_cpu_requests_total{{status=\"overloaded\"}} {}\n\
         picurate_cpu_requests_total{{status=\"timeout\"}} {}\n\
         picurate_cpu_requests_total{{status=\"cancelled\"}} {}\n\
         picurate_cpu_requests_total{{status=\"error\"}} {}\n",
        usize::from(ready),
        state.worker_group_count,
        live_wg,
        state.total_threads,
        state.decode_threads,
        state.numa_replicas,
        state.queue_budget.current_depth(m),
        state.queue_budget.max_depth,
        m.queued_bytes.load(Ordering::Relaxed),
        m.ingress_bytes.load(Ordering::Relaxed),
        state.ingress_budget.max_bytes,
        m.decode_bytes.load(Ordering::Relaxed),
        m.active_connections.load(Ordering::Relaxed),
        state.max_connections,
        m.connections_rejected.load(Ordering::Relaxed),
        m.in_flight_requests.load(Ordering::Relaxed),
        m.active_compute_jobs.load(Ordering::Relaxed),
        m.images_downscaled.load(Ordering::Relaxed),
        m.audios_preprocessed.load(Ordering::Relaxed),
        m.requests_ok.load(Ordering::Relaxed),
        m.requests_bad_request.load(Ordering::Relaxed),
        m.requests_not_found.load(Ordering::Relaxed),
        m.requests_overloaded.load(Ordering::Relaxed),
        m.requests_timed_out.load(Ordering::Relaxed),
        m.requests_cancelled.load(Ordering::Relaxed),
        m.requests_internal_error.load(Ordering::Relaxed),
    );
    let loaded_kinds = state.models.loaded_model_kinds();
    let _ = writeln!(body, "# TYPE picurate_cpu_requests_by_model_total counter");
    for &model in &loaded_kinds {
        for kind in RequestKind::ALL {
            let v = m.requests_by_model_kind[model_kind_slot(model, kind)].load(Ordering::Relaxed);
            let _ = writeln!(
                body,
                "picurate_cpu_requests_by_model_total{{model=\"{}\",kind=\"{}\"}} {v}",
                model.id(),
                kind.metric_label()
            );
        }
    }
    let _ = writeln!(body, "# TYPE picurate_cpu_samples_total counter");
    for &model in &loaded_kinds {
        for kind in RequestKind::ALL {
            let v = m.samples_by_model_kind[model_kind_slot(model, kind)].load(Ordering::Relaxed);
            let _ = writeln!(
                body,
                "picurate_cpu_samples_total{{model=\"{}\",kind=\"{}\"}} {v}",
                model.id(),
                kind.metric_label()
            );
        }
    }
    let _ = writeln!(body, "# TYPE picurate_cpu_tokens_total counter");
    for &model in &loaded_kinds {
        for kind in RequestKind::ALL {
            let v = m.tokens_by_model_kind[model_kind_slot(model, kind)].load(Ordering::Relaxed);
            let _ = writeln!(
                body,
                "picurate_cpu_tokens_total{{model=\"{}\",kind=\"{}\"}} {v}",
                model.id(),
                kind.metric_label()
            );
        }
    }
    m.request_duration_hist
        .render_prometheus(&mut body, "picurate_cpu_request_duration_seconds");
    m.compute_duration_hist
        .render_prometheus(&mut body, "picurate_cpu_compute_duration_seconds");
    body
}

pub(super) async fn periodic_stats_loop(
    state: Arc<AppState>,
    interval_secs: u64,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let mut ticker = tokio::time::interval(Duration::from_secs(interval_secs));
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    ticker.tick().await;

    let m = &state.metrics;
    let mut prev_ok = 0u64;
    let mut prev_err = 0u64;
    let mut prev_samples = 0u64;
    let mut prev_tokens = 0u64;
    let mut prev_req_us = 0u64;
    let mut prev_comp_us = 0u64;

    loop {
        tokio::select! {
            _ = ticker.tick() => {
                let ok = m.requests_ok.load(Ordering::Relaxed);
                let err = m.requests_bad_request.load(Ordering::Relaxed)
                    + m.requests_overloaded.load(Ordering::Relaxed)
                    + m.requests_timed_out.load(Ordering::Relaxed)
                    + m.requests_cancelled.load(Ordering::Relaxed)
                    + m.requests_internal_error.load(Ordering::Relaxed);
                let samples = m.total_samples.load(Ordering::Relaxed);
                let tokens = m.total_tokens.load(Ordering::Relaxed);
                let req_us = m.request_duration_hist.sum_micros.load(Ordering::Relaxed);
                let comp_us = m.compute_duration_hist.sum_micros.load(Ordering::Relaxed);

                let d_ok = ok.saturating_sub(prev_ok);
                let d_err = err.saturating_sub(prev_err);
                let d_total = d_ok + d_err;
                let d_samples = samples.saturating_sub(prev_samples);
                let d_tokens = tokens.saturating_sub(prev_tokens);
                let d_req_us = req_us.saturating_sub(prev_req_us);
                let d_comp_us = comp_us.saturating_sub(prev_comp_us);

                let q_now = state.queue_budget.current_depth(m);
                let q_peak = m.queue_depth_peak.swap(q_now, Ordering::Relaxed).max(q_now);
                let dec_now = m.decode_bytes.load(Ordering::Relaxed);
                let dec_peak = m.decode_bytes_peak.swap(dec_now, Ordering::Relaxed).max(dec_now);

                prev_ok = ok;
                prev_err = err;
                prev_samples = samples;
                prev_tokens = tokens;
                prev_req_us = req_us;
                prev_comp_us = comp_us;

                if d_total == 0 {
                    continue;
                }
                let qps = round2(d_total as f64 / interval_secs as f64);
                let tok_per_s = if d_comp_us > 0 {
                    round1(d_tokens as f64 / (d_comp_us as f64 / 1_000_000.0))
                } else {
                    0.0
                };
                let avg_total_ms = if d_ok > 0 {
                    round2(d_req_us as f64 / d_ok as f64 / 1000.0)
                } else {
                    0.0
                };
                let avg_compute_ms = if d_ok > 0 {
                    round2(d_comp_us as f64 / d_ok as f64 / 1000.0)
                } else {
                    0.0
                };
                info!(
                    event = "stats",
                    window_secs = interval_secs,
                    requests = d_total,
                    ok = d_ok,
                    errors = d_err,
                    qps,
                    samples = d_samples,
                    tokens = d_tokens,
                    tok_per_s,
                    avg_total_ms,
                    avg_compute_ms,
                    queue_depth = q_now,
                    queue_peak = q_peak,
                    decode_peak_mib = round1(dec_peak as f64 / (1024.0 * 1024.0)),
                );
            }
            _ = shutdown_rx.changed() => {
                break;
            }
        }
    }
}
