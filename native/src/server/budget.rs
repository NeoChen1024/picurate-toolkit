//! Stage-isolated resource budgets, RAII permits, and graceful-drain coordination.

use super::config::BYTE_PERMIT_UNIT;
use super::error::ApiError;
use super::metrics::ServerMetrics;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore, watch};

#[inline]
pub(super) fn bytes_to_permits(bytes: usize) -> u32 {
    let units = bytes.div_ceil(BYTE_PERMIT_UNIT).max(1);
    u32::try_from(units).unwrap_or(u32::MAX)
}

/// Shared graceful-drain signal owned by the server lifecycle and observed by every stage.
pub(super) struct DrainControl {
    pub(super) cut: Arc<AtomicBool>,
    cut_rx: watch::Receiver<bool>,
    pub(super) notify: Notify,
}

impl DrainControl {
    pub(super) fn new() -> (Self, watch::Sender<bool>) {
        let (cut_tx, cut_rx) = watch::channel(false);
        (
            Self {
                cut: Arc::new(AtomicBool::new(false)),
                cut_rx,
                notify: Notify::new(),
            },
            cut_tx,
        )
    }

    #[inline]
    pub(super) fn is_cut(&self) -> bool {
        self.cut.load(Ordering::Acquire)
    }

    pub(super) async fn wait_for_cut(&self) {
        if self.is_cut() {
            return;
        }
        let mut rx = self.cut_rx.clone();
        let _ = rx.wait_for(|&cut| cut).await;
    }
}

pub(super) async fn sleep_until_deadline(deadline: Option<Instant>) {
    match deadline {
        Some(dl) => {
            let rem = dl.saturating_duration_since(Instant::now());
            tokio::time::sleep(rem).await;
        }
        None => std::future::pending::<()>().await,
    }
}

/// Stage-0 non-blocking ingress memory budget.
pub(super) struct IngressBudget {
    sem: Arc<Semaphore>,
    pub(super) max_bytes: usize,
}

impl IngressBudget {
    pub(super) fn new(max_bytes: usize) -> Self {
        Self {
            sem: Arc::new(Semaphore::new(bytes_to_permits(max_bytes) as usize)),
            max_bytes,
        }
    }

    #[inline]
    pub(super) fn has_capacity(&self) -> bool {
        self.sem.available_permits() > 0
    }

    pub(super) fn try_acquire(
        &self,
        metrics: &Arc<ServerMetrics>,
        units: u32,
    ) -> std::result::Result<IngressGuard, ApiError> {
        let units = units.max(1);
        let permit = self
            .sem
            .clone()
            .try_acquire_many_owned(units)
            .map_err(|_| {
                ApiError::overloaded("server ingress memory budget reached; retry shortly")
            })?;
        let added_bytes = (units as usize).saturating_mul(BYTE_PERMIT_UNIT);
        let new_ing = metrics
            .ingress_bytes
            .fetch_add(added_bytes, Ordering::Relaxed)
            + added_bytes;
        metrics
            .ingress_bytes_peak
            .fetch_max(new_ing, Ordering::Relaxed);
        Ok(IngressGuard {
            permit,
            metrics: metrics.clone(),
            tracked_units: units,
        })
    }

    pub(super) fn try_grow(
        &self,
        guard: &mut IngressGuard,
        bytes: usize,
    ) -> std::result::Result<(), ApiError> {
        let needed_units = bytes_to_permits(bytes.max(BYTE_PERMIT_UNIT));
        if needed_units <= guard.tracked_units {
            return Ok(());
        }
        let delta = needed_units - guard.tracked_units;
        let extra = self
            .sem
            .clone()
            .try_acquire_many_owned(delta)
            .map_err(|_| {
                ApiError::overloaded("server ingress memory budget reached; retry shortly")
            })?;
        guard.permit.merge(extra);
        guard.tracked_units = needed_units;
        let added_bytes = (delta as usize).saturating_mul(BYTE_PERMIT_UNIT);
        let new_ing = guard
            .metrics
            .ingress_bytes
            .fetch_add(added_bytes, Ordering::Relaxed)
            + added_bytes;
        guard
            .metrics
            .ingress_bytes_peak
            .fetch_max(new_ing, Ordering::Relaxed);
        Ok(())
    }
}

/// Per-frame ingress memory guard; splits per-item shares into Stage-1 media decode tasks.
pub(super) struct IngressGuard {
    permit: OwnedSemaphorePermit,
    metrics: Arc<ServerMetrics>,
    tracked_units: u32,
}

impl IngressGuard {
    pub(super) fn split_for_bytes(&mut self, bytes: usize) -> Option<Self> {
        let take = bytes_to_permits(bytes.max(BYTE_PERMIT_UNIT)).min(self.tracked_units);
        if take == 0 {
            return None;
        }
        let sub_permit = self.permit.split(take as usize)?;
        self.tracked_units -= take;
        Some(Self {
            permit: sub_permit,
            metrics: self.metrics.clone(),
            tracked_units: take,
        })
    }
}

impl Drop for IngressGuard {
    fn drop(&mut self) {
        if self.tracked_units > 0 {
            let sub_bytes = (self.tracked_units as usize).saturating_mul(BYTE_PERMIT_UNIT);
            self.metrics
                .ingress_bytes
                .fetch_sub(sub_bytes, Ordering::Relaxed);
        }
    }
}

/// Stage-1 transient media decode buffer budget.
pub(super) struct DecodeBudget {
    sem: Arc<Semaphore>,
    pub(super) max_bytes: usize,
}

impl DecodeBudget {
    pub(super) fn new(max_bytes: usize) -> Self {
        Self {
            sem: Arc::new(Semaphore::new(bytes_to_permits(max_bytes) as usize)),
            max_bytes,
        }
    }

    pub(super) async fn acquire(
        &self,
        metrics: &Arc<ServerMetrics>,
        drain: &DrainControl,
        est_decode_bytes: usize,
        item_label: &str,
        deadline: Option<Instant>,
    ) -> std::result::Result<DecodeBufferGuard, ApiError> {
        if drain.is_cut() {
            return Err(ApiError::drain_timeout());
        }
        let est_decode_bytes = est_decode_bytes.max(BYTE_PERMIT_UNIT);
        if est_decode_bytes > self.max_bytes {
            return Err(ApiError::payload_too_large(
                format!(
                    "{item_label} transient decode footprint ({est_decode_bytes} bytes) exceeds decode buffer limit ({})",
                    self.max_bytes
                ),
                Some("input"),
            ));
        }
        let permit_units = bytes_to_permits(est_decode_bytes);
        let permit_fut = self.sem.clone().acquire_many_owned(permit_units);
        let decode_permit = tokio::select! {
            _ = drain.wait_for_cut() => return Err(ApiError::drain_timeout()),
            _ = sleep_until_deadline(deadline) => {
                return Err(ApiError::gateway_timeout("request timed out waiting for decode buffer"));
            }
            res = permit_fut => res.map_err(|_| ApiError::drain_timeout())?,
        };
        Ok(DecodeBufferGuard::new(
            decode_permit,
            metrics.clone(),
            est_decode_bytes,
        ))
    }
}

pub(super) struct DecodeBufferGuard {
    _permit: OwnedSemaphorePermit,
    metrics: Arc<ServerMetrics>,
    tracked_bytes: usize,
}

impl DecodeBufferGuard {
    fn new(
        permit: OwnedSemaphorePermit,
        metrics: Arc<ServerMetrics>,
        tracked_bytes: usize,
    ) -> Self {
        let new_dec = metrics
            .decode_bytes
            .fetch_add(tracked_bytes, Ordering::Relaxed)
            + tracked_bytes;
        metrics
            .decode_bytes_peak
            .fetch_max(new_dec, Ordering::Relaxed);
        Self {
            _permit: permit,
            metrics,
            tracked_bytes,
        }
    }
}

impl Drop for DecodeBufferGuard {
    fn drop(&mut self) {
        self.metrics
            .decode_bytes
            .fetch_sub(self.tracked_bytes, Ordering::Relaxed);
    }
}

/// Stage-2 inference queue depth + post-downscale byte budget.
pub(super) struct QueueBudget {
    depth_sem: Arc<Semaphore>,
    bytes_sem: Arc<Semaphore>,
    pub(super) max_depth: usize,
    pub(super) max_bytes: usize,
    queue_wait_ms: u64,
}

impl QueueBudget {
    pub(super) fn new(max_depth: usize, max_bytes: usize, queue_wait_ms: u64) -> Self {
        Self {
            depth_sem: Arc::new(Semaphore::new(max_depth)),
            bytes_sem: Arc::new(Semaphore::new(bytes_to_permits(max_bytes) as usize)),
            max_depth,
            max_bytes,
            queue_wait_ms,
        }
    }

    #[inline]
    pub(super) fn has_depth_capacity(&self) -> bool {
        self.depth_sem.available_permits() > 0
    }

    #[inline]
    pub(super) fn current_depth(&self, metrics: &ServerMetrics) -> usize {
        let sem_used = self
            .max_depth
            .saturating_sub(self.depth_sem.available_permits());
        sem_used.max(metrics.queued_requests.load(Ordering::Relaxed))
    }

    /// Acquire both queue-depth and queue-byte permits together at Stage-2 admission.
    pub(super) async fn acquire(
        &self,
        metrics: &Arc<ServerMetrics>,
        drain: &DrainControl,
        est_bytes: usize,
        deadline: Option<Instant>,
    ) -> std::result::Result<QueueTicket, ApiError> {
        if drain.is_cut() {
            return Err(ApiError::drain_timeout());
        }
        if est_bytes > self.max_bytes {
            return Err(ApiError::payload_too_large(
                format!(
                    "post-downscale request footprint ({est_bytes} bytes) exceeds queue byte budget ({})",
                    self.max_bytes
                ),
                Some("input"),
            ));
        }
        let byte_units = bytes_to_permits(est_bytes);
        if self.queue_wait_ms == 0 {
            let depth_permit = self.depth_sem.clone().try_acquire_owned().map_err(|_| {
                ApiError::overloaded("inference queue depth limit reached; retry shortly")
            })?;
            let byte_permit = self
                .bytes_sem
                .clone()
                .try_acquire_many_owned(byte_units)
                .map_err(|_| {
                    ApiError::overloaded("inference queue memory budget reached; retry shortly")
                })?;
            return Ok(QueueTicket::new(
                depth_permit,
                byte_permit,
                metrics.clone(),
                est_bytes,
            ));
        }

        let wait_started = Instant::now();
        let max_wait = Duration::from_millis(self.queue_wait_ms);
        let wait_deadline = match deadline {
            Some(dl) => (wait_started + max_wait).min(dl),
            None => wait_started + max_wait,
        };

        let rem_depth = wait_deadline.saturating_duration_since(Instant::now());
        if rem_depth.is_zero() && deadline.is_some_and(|dl| Instant::now() >= dl) {
            return Err(ApiError::gateway_timeout(
                "request timed out waiting for queue slot",
            ));
        }
        let depth_permit = tokio::select! {
            _ = drain.wait_for_cut() => return Err(ApiError::drain_timeout()),
            res = tokio::time::timeout(rem_depth, self.depth_sem.clone().acquire_owned()) => {
                match res {
                    Ok(Ok(p)) => p,
                    Ok(Err(_)) => return Err(ApiError::drain_timeout()),
                    Err(_) if deadline.is_some_and(|dl| Instant::now() >= dl) => {
                        return Err(ApiError::gateway_timeout("request timed out waiting for queue slot"));
                    }
                    Err(_) => {
                        return Err(ApiError::overloaded("inference queue depth limit reached; retry shortly"));
                    }
                }
            }
        };

        let rem_bytes = wait_deadline.saturating_duration_since(Instant::now());
        if rem_bytes.is_zero() && deadline.is_some_and(|dl| Instant::now() >= dl) {
            return Err(ApiError::gateway_timeout(
                "request timed out waiting for queue memory budget",
            ));
        }
        let byte_permit = tokio::select! {
            _ = drain.wait_for_cut() => return Err(ApiError::drain_timeout()),
            res = tokio::time::timeout(rem_bytes, self.bytes_sem.clone().acquire_many_owned(byte_units)) => {
                match res {
                    Ok(Ok(p)) => p,
                    Ok(Err(_)) => return Err(ApiError::drain_timeout()),
                    Err(_) if deadline.is_some_and(|dl| Instant::now() >= dl) => {
                        return Err(ApiError::gateway_timeout("request timed out waiting for queue memory budget"));
                    }
                    Err(_) => {
                        return Err(ApiError::overloaded("inference queue memory budget reached; retry shortly"));
                    }
                }
            }
        };

        Ok(QueueTicket::new(
            depth_permit,
            byte_permit,
            metrics.clone(),
            est_bytes,
        ))
    }

    #[cfg(test)]
    pub(super) fn try_acquire_for_test(
        &self,
        metrics: &Arc<ServerMetrics>,
        est_bytes: usize,
    ) -> QueueTicket {
        let dp = self.depth_sem.clone().try_acquire_owned().unwrap();
        let bp = self
            .bytes_sem
            .clone()
            .try_acquire_many_owned(bytes_to_permits(est_bytes))
            .unwrap();
        QueueTicket::new(dp, bp, metrics.clone(), est_bytes)
    }

    #[cfg(test)]
    pub(super) fn available_depth_permits(&self) -> usize {
        self.depth_sem.available_permits()
    }
}

pub(super) struct QueueTicket {
    _depth_permit: OwnedSemaphorePermit,
    _byte_permit: OwnedSemaphorePermit,
    metrics: Arc<ServerMetrics>,
    tracked_bytes: usize,
}

impl QueueTicket {
    fn new(
        depth_permit: OwnedSemaphorePermit,
        byte_permit: OwnedSemaphorePermit,
        metrics: Arc<ServerMetrics>,
        tracked_bytes: usize,
    ) -> Self {
        let new_q = metrics.queued_requests.fetch_add(1, Ordering::Relaxed) + 1;
        metrics.queue_depth_peak.fetch_max(new_q, Ordering::Relaxed);
        metrics
            .queued_bytes
            .fetch_add(tracked_bytes, Ordering::Relaxed);
        Self {
            _depth_permit: depth_permit,
            _byte_permit: byte_permit,
            metrics,
            tracked_bytes,
        }
    }
}

impl Drop for QueueTicket {
    fn drop(&mut self) {
        self.metrics.queued_requests.fetch_sub(1, Ordering::Relaxed);
        self.metrics
            .queued_bytes
            .fetch_sub(self.tracked_bytes, Ordering::Relaxed);
    }
}

pub(super) struct InFlightGuard {
    metrics: Arc<ServerMetrics>,
    drain: Arc<DrainControl>,
}

impl InFlightGuard {
    pub(super) fn enter(metrics: Arc<ServerMetrics>, drain: Arc<DrainControl>) -> Self {
        metrics.in_flight_requests.fetch_add(1, Ordering::AcqRel);
        Self { metrics, drain }
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if self
            .metrics
            .in_flight_requests
            .fetch_sub(1, Ordering::AcqRel)
            == 1
        {
            self.drain.notify.notify_waiters();
        }
    }
}

pub(super) struct ActiveComputeGuard {
    metrics: Arc<ServerMetrics>,
    drain: Arc<DrainControl>,
}

impl ActiveComputeGuard {
    pub(super) fn enter(metrics: Arc<ServerMetrics>, drain: Arc<DrainControl>) -> Self {
        metrics.active_compute_jobs.fetch_add(1, Ordering::AcqRel);
        Self { metrics, drain }
    }
}

impl Drop for ActiveComputeGuard {
    fn drop(&mut self) {
        if self
            .metrics
            .active_compute_jobs
            .fetch_sub(1, Ordering::AcqRel)
            == 1
        {
            self.drain.notify.notify_waiters();
        }
    }
}

pub(super) struct ActiveConnectionGuard {
    _permit: OwnedSemaphorePermit,
    metrics: Arc<ServerMetrics>,
}

impl ActiveConnectionGuard {
    pub(super) fn new(permit: OwnedSemaphorePermit, metrics: Arc<ServerMetrics>) -> Self {
        metrics.active_connections.fetch_add(1, Ordering::Relaxed);
        Self {
            _permit: permit,
            metrics,
        }
    }
}

impl Drop for ActiveConnectionGuard {
    fn drop(&mut self) {
        self.metrics
            .active_connections
            .fetch_sub(1, Ordering::Relaxed);
    }
}
