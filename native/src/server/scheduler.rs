//! Stage-2 fair work queue: text micro-batch coalescing + unified `SteppableJob` round-robin scheduling.

use super::budget::QueueTicket;
use super::config::{EncodingFormat, MAX_TEXT_SUBBATCH_TOKENS, ModelKind};
use super::error::ApiError;
use super::routes::embeddings::{ComputedEmbeddings, ParsedRequest};
use super::routes::tag::{ComputedTags, ParsedTagRequest};
use crate::audio::GemmaPreprocessedAudio;
use crate::image::RgbImage;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Instant;
use tokio::sync::{Notify, oneshot};

/// Shared scheduling, cancellation, timing, and queue-ticket state for every queued job.
pub(super) struct JobMeta {
    pub(super) req_id: String,
    pub(super) enqueued_at: Instant,
    pub(super) deadline: Option<Instant>,
    pub(super) abandoned_flag: Arc<AtomicBool>,
    pub(super) first_queue_micros: Option<u64>,
    pub(super) compute_micros: u64,
    _ticket: QueueTicket,
}

impl JobMeta {
    pub(super) fn new(
        req_id: String,
        deadline: Option<Instant>,
        abandoned_flag: Arc<AtomicBool>,
        ticket: QueueTicket,
    ) -> Self {
        Self {
            req_id,
            enqueued_at: Instant::now(),
            deadline,
            abandoned_flag,
            first_queue_micros: None,
            compute_micros: 0,
            _ticket: ticket,
        }
    }

    #[inline]
    pub(super) fn record_first_queue(&mut self, now: Instant) -> u64 {
        *self.first_queue_micros.get_or_insert_with(|| {
            u64::try_from(now.saturating_duration_since(self.enqueued_at).as_micros())
                .unwrap_or(u64::MAX)
        })
    }

    #[inline]
    pub(super) fn add_compute(&mut self, elapsed_us: u64) {
        self.compute_micros = self.compute_micros.saturating_add(elapsed_us);
    }
}

/// Unified liveness / expiration / error-delivery contract shared by text and steppable jobs.
pub(super) trait LiveJob: Sized {
    fn meta(&self) -> &JobMeta;
    fn is_response_closed(&self) -> bool;
    fn send_error(self, err: ApiError);
}

pub(super) fn check_live<J: LiveJob>(job: J) -> Option<J> {
    if job.meta().abandoned_flag.load(Ordering::Acquire) || job.is_response_closed() {
        return None;
    }
    if job.meta().deadline.is_some_and(|dl| Instant::now() >= dl) {
        job.send_error(ApiError::gateway_timeout("request timed out in queue"));
        return None;
    }
    Some(job)
}

fn pop_live<J: LiveJob>(q: &mut VecDeque<J>) -> Option<J> {
    while let Some(job) = q.pop_front() {
        if let Some(live) = check_live(job) {
            return Some(live);
        }
    }
    None
}

fn prune_queue<J: LiveJob>(q: &mut VecDeque<J>) {
    let old = std::mem::take(q);
    for job in old {
        if let Some(live) = check_live(job) {
            q.push_back(live);
        }
    }
}

fn close_queue<J: LiveJob>(q: &mut VecDeque<J>) {
    for job in q.drain(..) {
        job.send_error(ApiError::drain_timeout());
    }
}

/// Pre-tokenized, validated text-only request ready for bounded sub-batching and micro-batch coalescing.
pub(super) enum TokenizedTextPayload {
    Gemma {
        sample_ids: Vec<Vec<u32>>,
    },
    Siglip {
        token_ids: Vec<u32>,
        context: usize,
        non_pad_counts: Vec<usize>,
    },
}

impl TokenizedTextPayload {
    pub(super) fn sample_count(&self) -> usize {
        match self {
            Self::Gemma { sample_ids } => sample_ids.len(),
            Self::Siglip { non_pad_counts, .. } => non_pad_counts.len(),
        }
    }

    pub(super) fn sample_tokens(&self, idx: usize) -> usize {
        match self {
            Self::Gemma { sample_ids } => sample_ids[idx].len(),
            Self::Siglip { context, .. } => *context,
        }
    }

    pub(super) fn total_tokens(&self) -> usize {
        match self {
            Self::Gemma { sample_ids } => sample_ids.iter().map(Vec::len).sum(),
            Self::Siglip { non_pad_counts, .. } => non_pad_counts.iter().sum(),
        }
    }

    pub(super) fn byte_footprint(&self) -> usize {
        match self {
            Self::Gemma { sample_ids } => sample_ids
                .iter()
                .map(|v| v.len().saturating_mul(size_of::<u32>()) + 64)
                .sum(),
            Self::Siglip { token_ids, .. } => {
                token_ids.len().saturating_mul(size_of::<u32>()) + 128
            }
        }
    }
}

pub(super) struct PendingTextRequest {
    pub(super) meta: JobMeta,
    pub(super) model: ModelKind,
    pub(super) payload: TokenizedTextPayload,
    pub(super) dimensions: usize,
    pub(super) encoding_format: EncodingFormat,
    pub(super) normalize: bool,
    pub(super) next_idx: usize,
    pub(super) vectors: Vec<f32>,
    pub(super) prompt_tokens: usize,
    pub(super) last_batch_samples: usize,
    pub(super) response: oneshot::Sender<std::result::Result<ComputedEmbeddings, ApiError>>,
}

impl PendingTextRequest {
    pub(super) fn remaining_samples(&self) -> usize {
        self.payload.sample_count().saturating_sub(self.next_idx)
    }

    pub(super) fn is_single_coalesceable_batch(&self, max_batch_size: usize) -> bool {
        self.next_idx == 0
            && self.payload.sample_count() < max_batch_size
            && self.payload.total_tokens() <= MAX_TEXT_SUBBATCH_TOKENS
    }
}

impl LiveJob for PendingTextRequest {
    fn meta(&self) -> &JobMeta {
        &self.meta
    }

    fn is_response_closed(&self) -> bool {
        self.response.is_closed()
    }

    fn send_error(self, err: ApiError) {
        let _ = self.response.send(Err(err));
    }
}

/// Incremental state for a single EmbeddingGemma 2 multimodal sample with many media parts,
/// allowing vision and audio towers to execute in bounded preemptible sub-batches before text fusion.
pub(super) struct LargeGemmaSampleState {
    pub(super) input_ids: Vec<u32>,
    pub(super) downscaled_images: Vec<RgbImage>,
    pub(super) next_image: usize,
    pub(super) vision_soft_tokens: Vec<f32>,
    pub(super) preprocessed_audios: Vec<GemmaPreprocessedAudio>,
    pub(super) next_audio: usize,
    pub(super) audio_soft_tokens: Vec<f32>,
}

/// Unified per-model fairness slot for all non-text steppable jobs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum HeavyQueueSlot {
    Gemma = 0,
    Siglip = 1,
    Tagger = 2,
}

impl HeavyQueueSlot {
    pub(super) fn from_embedding_model(model: ModelKind) -> Self {
        match model {
            ModelKind::EmbeddingGemma2 => Self::Gemma,
            ModelKind::Siglip2 => Self::Siglip,
            ModelKind::PixaiTagger => Self::Tagger,
        }
    }

    #[inline]
    fn idx(self) -> usize {
        self as usize
    }
}

pub(super) struct HeavyEmbeddingsState {
    pub(super) request: ParsedRequest,
    pub(super) next_idx: usize,
    pub(super) large_sample: Option<Box<LargeGemmaSampleState>>,
    pub(super) all_vectors: Vec<f32>,
    pub(super) total_tokens: usize,
    pub(super) response: oneshot::Sender<std::result::Result<ComputedEmbeddings, ApiError>>,
}

pub(super) struct HeavyTagState {
    pub(super) request: ParsedTagRequest,
    pub(super) item_meta: Vec<(usize, usize, &'static str)>,
    pub(super) next_idx: usize,
    pub(super) all_probs: Vec<f32>,
    pub(super) response: oneshot::Sender<std::result::Result<ComputedTags, ApiError>>,
}

pub(super) enum HeavyPayload {
    Embeddings(HeavyEmbeddingsState),
    Tag(HeavyTagState),
}

/// Unified multi-step job for all heavy workloads (EmbeddingGemma multimodal, SigLIP2 images, PixAI tagger).
pub(super) struct SteppableJob {
    pub(super) meta: JobMeta,
    pub(super) slot: HeavyQueueSlot,
    pub(super) payload: HeavyPayload,
}

impl LiveJob for SteppableJob {
    fn meta(&self) -> &JobMeta {
        &self.meta
    }

    fn is_response_closed(&self) -> bool {
        match &self.payload {
            HeavyPayload::Embeddings(e) => e.response.is_closed(),
            HeavyPayload::Tag(t) => t.response.is_closed(),
        }
    }

    fn send_error(self, err: ApiError) {
        match self.payload {
            HeavyPayload::Embeddings(e) => {
                let _ = e.response.send(Err(err));
            }
            HeavyPayload::Tag(t) => {
                let _ = t.response.send(Err(err));
            }
        }
    }
}

pub(super) enum WorkItem {
    Text(ModelKind, PendingTextRequest),
    Steppable(SteppableJob),
}

#[derive(Default)]
struct QueueInner {
    text: [VecDeque<PendingTextRequest>; 2],
    heavy: [VecDeque<SteppableJob>; 3],
    consecutive_text_turns: usize,
    prefer_siglip_text: bool,
    heavy_rr: usize,
    closed: bool,
}

impl QueueInner {
    #[inline]
    fn text_queue_mut(&mut self, model: ModelKind) -> &mut VecDeque<PendingTextRequest> {
        match model {
            ModelKind::EmbeddingGemma2 => &mut self.text[0],
            ModelKind::Siglip2 => &mut self.text[1],
            ModelKind::PixaiTagger => unreachable!("tagger does not use text queue"),
        }
    }

    fn has_any(&self) -> bool {
        self.text.iter().any(|q| !q.is_empty()) || self.heavy.iter().any(|q| !q.is_empty())
    }

    fn pop_text(&mut self) -> Option<WorkItem> {
        let order = if self.prefer_siglip_text {
            [ModelKind::Siglip2, ModelKind::EmbeddingGemma2]
        } else {
            [ModelKind::EmbeddingGemma2, ModelKind::Siglip2]
        };
        for kind in order {
            if let Some(live) = pop_live(self.text_queue_mut(kind)) {
                self.prefer_siglip_text = kind == ModelKind::EmbeddingGemma2;
                self.consecutive_text_turns += 1;
                return Some(WorkItem::Text(kind, live));
            }
        }
        None
    }

    fn pop_steppable(&mut self) -> Option<WorkItem> {
        let start = self.heavy_rr % 3;
        for step in 0..3 {
            let slot = (start + step) % 3;
            if let Some(live) = pop_live(&mut self.heavy[slot]) {
                self.heavy_rr = (slot + 1) % 3;
                self.consecutive_text_turns = 0;
                return Some(WorkItem::Steppable(live));
            }
        }
        None
    }
}

pub(super) struct SharedWorkQueue {
    inner: StdMutex<QueueInner>,
    pub(super) work_notify: Notify,
    pub(super) text_coal_notify: Notify,
    /// Wakes the worker turns that watch whether every request of their batch is abandoned.
    pub(super) abandon_notify: Notify,
}

impl SharedWorkQueue {
    pub(super) fn new() -> Self {
        Self {
            inner: StdMutex::new(QueueInner::default()),
            work_notify: Notify::new(),
            text_coal_notify: Notify::new(),
            abandon_notify: Notify::new(),
        }
    }

    pub(super) fn enqueue_text(&self, pending: PendingTextRequest) -> bool {
        {
            let mut inner = self.inner.lock().expect("work queue lock");
            if inner.closed {
                return false;
            }
            inner.text_queue_mut(pending.model).push_back(pending);
        }
        self.text_coal_notify.notify_waiters();
        self.work_notify.notify_one();
        true
    }

    pub(super) fn requeue_text_back(&self, pending: PendingTextRequest) {
        let pushed = {
            let mut inner = self.inner.lock().expect("work queue lock");
            if inner.closed {
                pending.send_error(ApiError::drain_timeout());
                false
            } else {
                inner.text_queue_mut(pending.model).push_back(pending);
                true
            }
        };
        if pushed {
            self.work_notify.notify_one();
        }
    }

    pub(super) fn enqueue_steppable(&self, job: SteppableJob) -> bool {
        {
            let mut inner = self.inner.lock().expect("work queue lock");
            if inner.closed {
                return false;
            }
            inner.heavy[job.slot.idx()].push_back(job);
        }
        self.work_notify.notify_one();
        true
    }

    pub(super) fn requeue_steppable_back(&self, job: SteppableJob) {
        let pushed = {
            let mut inner = self.inner.lock().expect("work queue lock");
            if inner.closed {
                job.send_error(ApiError::drain_timeout());
                false
            } else {
                inner.heavy[job.slot.idx()].push_back(job);
                true
            }
        };
        if pushed {
            self.work_notify.notify_one();
        }
    }

    pub(super) fn is_closed(&self) -> bool {
        self.inner.lock().expect("work queue lock").closed
    }

    /// Immediately evict abandoned or expired entries across all queues so timed-out (504) and
    /// disconnected (499) requests release their `QueueTicket` even while all worker groups are busy.
    ///
    /// A request calls this after it set its abandoned flag, so the call also wakes the worker
    /// turns that compute a batch of several requests.
    pub(super) fn prune_dead(&self) {
        {
            let mut inner = self.inner.lock().expect("work queue lock");
            for q in &mut inner.text {
                prune_queue(q);
            }
            for q in &mut inner.heavy {
                prune_queue(q);
            }
        }
        self.abandon_notify.notify_waiters();
    }

    pub(super) fn close(&self) {
        {
            let mut inner = self.inner.lock().expect("work queue lock");
            inner.closed = true;
            for q in &mut inner.text {
                close_queue(q);
            }
            for q in &mut inner.heavy {
                close_queue(q);
            }
        }
        self.text_coal_notify.notify_waiters();
        self.work_notify.notify_waiters();
    }

    /// Pop the next fair sub-batch work item synchronously (never holds a lock across `.await`).
    pub(super) fn try_pop(&self) -> (Option<WorkItem>, bool) {
        let (picked, has_more, closed) = {
            let mut inner = self.inner.lock().expect("work queue lock");
            let item = if inner.consecutive_text_turns >= 2 {
                inner.pop_steppable().or_else(|| inner.pop_text())
            } else {
                inner.pop_text().or_else(|| inner.pop_steppable())
            };
            (item, inner.has_any(), inner.closed)
        };
        if picked.is_some() && has_more {
            self.work_notify.notify_one();
        }
        (picked, closed)
    }

    /// Coalesce additional single-chunk text requests that fit within BOTH `max_batch_size` samples
    /// and `MAX_TEXT_SUBBATCH_TOKENS` tokens.
    pub(super) fn drain_coalesce_text(
        &self,
        model_kind: ModelKind,
        max_batch_size: usize,
        samples: &mut usize,
        tokens: &mut usize,
        batch: &mut Vec<PendingTextRequest>,
    ) -> bool {
        let (stop, wake_peer) = {
            let mut inner = self.inner.lock().expect("work queue lock");
            if inner.closed {
                return true;
            }
            if model_kind == ModelKind::PixaiTagger {
                return false;
            }
            let q = inner.text_queue_mut(model_kind);
            let mut oversized_waiting = false;
            while *samples < max_batch_size && *tokens < MAX_TEXT_SUBBATCH_TOKENS {
                let Some(front) = q.pop_front() else {
                    break;
                };
                let Some(live) = check_live(front) else {
                    continue;
                };
                let count = live.remaining_samples();
                let req_toks = live.payload.total_tokens();
                if !live.is_single_coalesceable_batch(max_batch_size)
                    || *samples + count > max_batch_size
                    || *tokens + req_toks > MAX_TEXT_SUBBATCH_TOKENS
                {
                    q.push_front(live);
                    oversized_waiting = true;
                    break;
                }
                *samples += count;
                *tokens += req_toks;
                batch.push(live);
            }
            let stop_now = *samples >= max_batch_size
                || *tokens >= MAX_TEXT_SUBBATCH_TOKENS
                || oversized_waiting;
            (stop_now, oversized_waiting || inner.has_any())
        };
        if wake_peer {
            self.work_notify.notify_one();
        }
        stop
    }
}
