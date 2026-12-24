//! Shared Stage 0..3 HTTP request pipeline helpers used by both `/v1/embeddings` and `/v1/tag`.

use super::AppState;
use super::budget::{InFlightGuard, IngressGuard, sleep_until_deadline};
use super::config::{
    BODY_READ_IDLE_TIMEOUT, BODY_UPLOAD_BASE_GRACE, BODY_UPLOAD_MIN_BYTES_PER_SEC, BYTE_PERMIT_UNIT,
};
use super::error::{ApiError, is_body_framing_error, sanitize_client_request_id};
use super::metrics::RequestAuditGuard;
use crate::image::{AlphaPolicy, peek_image_decode_info};
use axum::body::HttpBody as _;
use axum::extract::Request;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde::de::DeserializeOwned;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::oneshot;

const MAX_REJECT_DRAIN_BYTES: usize = 16 * 1024 * 1024;
const REJECT_DRAIN_TIMEOUT: Duration = Duration::from_millis(500);

/// Stage-0 admitted request holding the raw JSON body bytes, audit guard, in-flight guard,
/// deadline, and per-frame ingress memory permit.
pub(super) struct AdmittedRequestBody {
    pub(super) audit: RequestAuditGuard,
    pub(super) _in_flight: InFlightGuard,
    pub(super) deadline: Option<Instant>,
    pub(super) ingress_guard: IngressGuard,
    pub(super) raw_body: Vec<u8>,
}

impl AdmittedRequestBody {
    pub(super) fn deserialize_json<T: DeserializeOwned>(&self) -> std::result::Result<T, ApiError> {
        serde_json::from_slice(&self.raw_body)
            .map_err(|err| ApiError::bad_request(format!("invalid JSON body: {err}"), None))
    }
}

/// Discard up to 16 MiB (within 500 ms) of unread HTTP/1.1 request body frames without heap accumulation
/// before returning an early 429/503/413 response, preventing client-side `EPIPE` during `sendall()` while
/// still cutting huge (>16 MiB) or stalled uploads immediately.
async fn drain_body_for_clean_reject(
    body: &mut axum::body::Body,
    content_length_hint: Option<usize>,
) {
    if content_length_hint.is_some_and(|cl| cl > MAX_REJECT_DRAIN_BYTES) {
        return;
    }
    let mut discarded = 0usize;
    let _ = tokio::time::timeout(REJECT_DRAIN_TIMEOUT, async {
        while let Some(Ok(frame)) =
            std::future::poll_fn(|cx| Pin::new(&mut *body).poll_frame(cx)).await
        {
            if let Ok(chunk) = frame.into_data() {
                discarded = discarded.saturating_add(chunk.len());
                if discarded > MAX_REJECT_DRAIN_BYTES {
                    break;
                }
            }
        }
    })
    .await;
}

/// Stage 0:
/// - Starts request timer, `X-Request-Id`, `InFlightGuard`, and `deadline` BEFORE reading the body.
/// - Rejects `Content-Length > max_body_bytes` immediately with JSON HTTP 413.
/// - Charges ingress bytes per received frame via non-blocking `IngressBudget` (returning HTTP 429
///   immediately on exhaustion without holding queue-depth slots).
/// - Enforces both per-frame idle timeout (`BODY_READ_IDLE_TIMEOUT`) and an independent total upload
///   rate/duration limit that applies even when `--request-timeout-ms 0`.
pub(super) async fn admit_and_read_body(
    state: &Arc<AppState>,
    request: Request,
) -> std::result::Result<AdmittedRequestBody, Response> {
    let started_at = Instant::now();
    let (parts, mut body) = request.into_parts();
    let req_id = sanitize_client_request_id(&parts.headers)
        .unwrap_or_else(|| state.metrics.next_request_id());
    let audit = RequestAuditGuard::new(state.clone(), req_id, started_at);
    let in_flight = InFlightGuard::enter(state.metrics.clone(), state.drain.clone());
    if state.drain.is_cut() {
        return Err(audit.finish_counted_error(ApiError::drain_timeout()));
    }
    let deadline = (state.request_timeout_ms > 0)
        .then(|| started_at + Duration::from_millis(state.request_timeout_ms));

    let content_length_hint = if let Some(raw_cl) = parts.headers.get(header::CONTENT_LENGTH) {
        let Ok(s) = raw_cl.to_str() else {
            return Err(audit.finish_counted_error(ApiError::bad_request(
                "invalid Content-Length header",
                None,
            )));
        };
        let Ok(cl) = s.trim().parse::<usize>() else {
            return Err(audit.finish_counted_error(ApiError::bad_request(
                "invalid Content-Length header",
                None,
            )));
        };
        if cl > state.max_body_bytes {
            drain_body_for_clean_reject(&mut body, Some(cl)).await;
            return Err(audit.finish_counted_error(ApiError::payload_too_large(
                format!(
                    "request body ({cl} bytes) exceeds server limit ({})",
                    state.max_body_bytes
                ),
                None,
            )));
        }
        Some(cl)
    } else {
        None
    };

    let mut ingress_guard = match state.ingress_budget.try_acquire(&state.metrics, 1) {
        Ok(g) => g,
        Err(err) => {
            drain_body_for_clean_reject(&mut body, content_length_hint).await;
            return Err(audit.finish_counted_error(err));
        }
    };

    let upload_cap_bytes = content_length_hint.unwrap_or(state.max_body_bytes);
    let upload_budget_secs = ((upload_cap_bytes as f64) / (BODY_UPLOAD_MIN_BYTES_PER_SEC as f64)
        + BODY_UPLOAD_BASE_GRACE.as_secs_f64())
    .min(600.0);
    let upload_deadline = started_at + Duration::from_secs_f64(upload_budget_secs);

    let init_cap = content_length_hint.unwrap_or(4096).min(64 * 1024);
    let mut buf = Vec::with_capacity(init_cap);

    loop {
        let now = Instant::now();
        if let Some(dl) = deadline
            && now >= dl
        {
            return Err(audit.finish_counted_error(ApiError::gateway_timeout(
                "request timed out while reading request body",
            )));
        }
        let elapsed = now.saturating_duration_since(started_at);
        if now >= upload_deadline {
            return Err(audit
                .finish_counted_error(ApiError::request_timeout("request body upload timed out")));
        }
        if elapsed > BODY_UPLOAD_BASE_GRACE {
            let active_secs = (elapsed - BODY_UPLOAD_BASE_GRACE).as_secs_f64();
            let min_bytes = (active_secs * (BODY_UPLOAD_MIN_BYTES_PER_SEC as f64)) as usize;
            if buf.len() < min_bytes {
                return Err(audit.finish_counted_error(ApiError::request_timeout(
                    "request body upload transfer rate too slow",
                )));
            }
        }

        let mut step_wait =
            BODY_READ_IDLE_TIMEOUT.min(upload_deadline.saturating_duration_since(now));
        if let Some(dl) = deadline {
            step_wait = step_wait.min(dl.saturating_duration_since(now));
        }

        let frame_opt = tokio::select! {
            _ = state.drain.wait_for_cut() => {
                return Err(audit.finish_counted_error(ApiError::drain_timeout()));
            }
            res = tokio::time::timeout(
                step_wait,
                std::future::poll_fn(|cx| Pin::new(&mut body).poll_frame(cx)),
            ) => {
                match res {
                    Ok(opt) => opt,
                    Err(_) => {
                        if deadline.is_some_and(|dl| Instant::now() >= dl) {
                            return Err(audit.finish_counted_error(ApiError::gateway_timeout(
                                "request timed out while reading request body",
                            )));
                        }
                        return Err(audit.finish_counted_error(ApiError::request_timeout(
                            "request body upload timed out",
                        )));
                    }
                }
            }
        };

        let Some(frame_res) = frame_opt else {
            break;
        };
        let frame = match frame_res {
            Ok(f) => f,
            Err(err) => {
                if is_body_framing_error(&err) {
                    return Err(audit.finish_counted_error(ApiError::bad_request(
                        format!("failed to read request body: {err}"),
                        None,
                    )));
                }
                // Client closed or reset connection mid-upload: drop `audit` without
                // `finish_error` so `RequestAuditGuard::drop` records `499 client_cancelled`.
                drop(audit);
                return Err(StatusCode::BAD_REQUEST.into_response());
            }
        };
        if let Ok(chunk) = frame.into_data() {
            let new_len = buf.len().saturating_add(chunk.len());
            if new_len > state.max_body_bytes {
                drop(buf);
                drain_body_for_clean_reject(&mut body, Some(new_len)).await;
                return Err(audit.finish_counted_error(ApiError::payload_too_large(
                    format!(
                        "request body exceeds server limit ({} bytes)",
                        state.max_body_bytes
                    ),
                    None,
                )));
            }
            if let Err(err) = state.ingress_budget.try_grow(&mut ingress_guard, new_len) {
                drop(buf);
                drain_body_for_clean_reject(&mut body, Some(new_len)).await;
                return Err(audit.finish_counted_error(err));
            }
            buf.extend_from_slice(&chunk);
        }
    }

    Ok(AdmittedRequestBody {
        audit,
        _in_flight: in_flight,
        deadline,
        ingress_guard,
        raw_body: buf,
    })
}

/// Unified Stage-1 image decode footprint estimation across `/v1/embeddings` and `/v1/tag`.
pub(super) fn inspect_and_estimate_image_decode(
    encoded: &[u8],
    policy: AlphaPolicy,
    target_out_bytes: usize,
    max_pixels: usize,
    item_label: &str,
) -> std::result::Result<usize, ApiError> {
    let (width, height, bpp) = peek_image_decode_info(encoded, policy).map_err(|err| {
        ApiError::bad_request(format!("{item_label} header failed: {err}"), Some("input"))
    })?;
    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| ApiError::payload_too_large("image dimensions overflow", Some("input")))?;
    if pixels > max_pixels {
        return Err(ApiError::payload_too_large(
            format!("{item_label} has {pixels} pixels, exceeding server limit {max_pixels}"),
            Some("input"),
        ));
    }
    Ok(pixels
        .saturating_mul(bpp)
        .saturating_add(target_out_bytes)
        .max(encoded.len().saturating_mul(2))
        .max(BYTE_PERMIT_UNIT))
}

/// Shared Stage-1 bounded `JoinSet` runner: executes at most `state.decode_threads` concurrent
/// decode tasks per request while honoring `drain` and `deadline`.
pub(super) async fn run_bounded_decode_jobs<J, R, Fut, F>(
    state: &Arc<AppState>,
    jobs: Vec<J>,
    deadline: Option<Instant>,
    task_label: &str,
    mut make_future: F,
) -> std::result::Result<Vec<R>, ApiError>
where
    R: Send + 'static,
    Fut: Future<Output = std::result::Result<R, ApiError>> + Send + 'static,
    F: FnMut(J) -> Fut,
{
    let total_jobs = jobs.len();
    let per_req_limit = state.decode_threads.max(1);
    let mut jobs_iter = jobs.into_iter();
    let mut join_set = tokio::task::JoinSet::new();

    for _ in 0..per_req_limit {
        let Some(job) = jobs_iter.next() else {
            break;
        };
        join_set.spawn(make_future(job));
    }

    let mut out = Vec::with_capacity(total_jobs);
    while !join_set.is_empty() {
        let joined = tokio::select! {
            _ = state.drain.wait_for_cut() => {
                return Err(ApiError::drain_timeout());
            }
            _ = sleep_until_deadline(deadline) => {
                return Err(ApiError::gateway_timeout("request timed out"));
            }
            next = join_set.join_next() => next,
        };
        let Some(res) = joined else {
            break;
        };
        match res {
            Ok(Ok(item)) => {
                out.push(item);
                if let Some(next_job) = jobs_iter.next() {
                    join_set.spawn(make_future(next_job));
                }
            }
            Ok(Err(err)) => return Err(err),
            Err(join_err) => {
                return Err(ApiError::internal(format!(
                    "{task_label} failed: {join_err}"
                )));
            }
        }
    }
    Ok(out)
}

pub(super) async fn await_worker_response<T>(
    audit: RequestAuditGuard,
    deadline: Option<Instant>,
    response_rx: oneshot::Receiver<std::result::Result<T, ApiError>>,
    worker_label: &str,
) -> std::result::Result<(RequestAuditGuard, T), Response> {
    let st = audit.state.clone();
    let wait_res = tokio::select! {
        _ = st.drain.wait_for_cut() => {
            return Err(audit.finish_counted_error(ApiError::drain_timeout()));
        }
        _ = sleep_until_deadline(deadline) => {
            return Err(audit.finish_counted_error(ApiError::gateway_timeout("request timed out")));
        }
        res = response_rx => res,
    };

    match wait_res {
        Ok(Ok(computed)) => Ok((audit, computed)),
        Ok(Err(error)) => Err(audit.finish_counted_error(error)),
        Err(_) => Err(audit.finish_counted_error(ApiError::internal(format!(
            "{worker_label} dropped the response"
        )))),
    }
}
