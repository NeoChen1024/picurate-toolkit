//! Sequential/bounded-I/O file reading + BLAKE3 hashing + parallel Rayon image preprocessing
//! for both in-process native CPU inference and GPU PyTorch batch prefetching.
//!
//! File reads default to `io_threads = 1` so spinning disks stream sequentially without random
//! head seeks, while a Rayon decode/resize pool saturates CPU cores and drops full-resolution
//! pixel buffers immediately after downscaling.

mod prefetch;
mod stream;
#[cfg(test)]
mod tests;

pub use prefetch::{
    PrefetchedSiglipBatch, PrefetchedTaggerBatch, SiglipBatchPrefetcher, TaggerBatchPrefetcher,
};
pub use stream::{
    EncodedSiglipFileBatch, EncodedTaggerFileBatch, NativeSiglipFileStreamer,
    NativeTaggerFileStreamer,
};

use crate::error::{Error, ErrorKind, Result};
use crate::image::{
    AlphaPolicy, BATCH_MAX_IMAGE_PIXELS, RgbImage, decode_image_with_policy, panic_payload_message,
};
use crate::runtime::WorkerGroup;
use rayon::prelude::*;
use std::fs;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, sync_channel};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, UNIX_EPOCH};

#[derive(Debug, Clone)]
pub struct FileReadMeta {
    pub index: usize,
    pub mtime: f64,
    pub size: u64,
    pub blake3: [u8; 32],
}

#[derive(Debug, Clone)]
pub struct DecodedFileMeta {
    pub index: usize,
    pub mtime: f64,
    pub size: u64,
    pub width: usize,
    pub height: usize,
    pub format: &'static str,
    pub blake3: [u8; 32],
}

#[derive(Debug, Clone)]
pub enum FileFailure {
    /// I/O failure (`fs::metadata` / `fs::read`); Python logs a warning without retrying.
    IoError { index: usize, message: String },
    /// Rust image decoder did not handle this file (truncated JPEG, exotic format, huge pixels, etc.);
    /// includes already-computed `(mtime, size, blake3)` so Python can fall back to Pillow
    /// without re-hashing the file.
    DecodeFallback { meta: FileReadMeta, message: String },
}

pub(super) struct RawReadItem {
    index: usize,
    result: std::result::Result<(FileReadMeta, Vec<u8>), String>,
}

fn decode_with_catch<T, F>(
    read_meta: FileReadMeta,
    f: F,
) -> std::result::Result<(DecodedFileMeta, T), FileFailure>
where
    F: FnOnce(&FileReadMeta) -> std::result::Result<(DecodedFileMeta, T), String>,
{
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&read_meta))) {
        Ok(Ok(pair)) => Ok(pair),
        Ok(Err(message)) => Err(FileFailure::DecodeFallback {
            meta: read_meta,
            message,
        }),
        Err(payload) => Err(FileFailure::DecodeFallback {
            meta: read_meta,
            message: format!("preprocess panicked: {}", panic_payload_message(payload)),
        }),
    }
}

pub(super) fn decode_raw_item<T, F>(
    raw: RawReadItem,
    alpha: AlphaPolicy,
    preprocess: &F,
) -> std::result::Result<(DecodedFileMeta, T), FileFailure>
where
    F: Fn(&RgbImage) -> Result<T> + Sync,
{
    match raw.result {
        Err(message) => Err(FileFailure::IoError {
            index: raw.index,
            message,
        }),
        Ok((read_meta, bytes)) => decode_with_catch(read_meta, |rm| {
            let dec = decode_image_with_policy(&bytes, BATCH_MAX_IMAGE_PIXELS, alpha)
                .map_err(|e| e.to_string())?;
            let item = preprocess(&dec.image).map_err(|e| e.to_string())?;
            Ok((
                DecodedFileMeta {
                    index: rm.index,
                    mtime: rm.mtime,
                    size: rm.size,
                    width: dec.image.width,
                    height: dec.image.height,
                    format: dec.format,
                    blake3: rm.blake3,
                },
                item,
            ))
        }),
    }
}

fn read_and_hash_file(index: usize, path: &str) -> RawReadItem {
    let meta = match fs::metadata(path) {
        Ok(m) => m,
        Err(err) => {
            return RawReadItem {
                index,
                result: Err(format!("{path}: {err}")),
            };
        }
    };
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0.0, |d| d.as_secs_f64());
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(err) => {
            return RawReadItem {
                index,
                result: Err(format!("{path}: {err}")),
            };
        }
    };
    let size = bytes.len() as u64;
    let digest = *blake3::hash(&bytes).as_bytes();
    RawReadItem {
        index,
        result: Ok((
            FileReadMeta {
                index,
                mtime,
                size,
                blake3: digest,
            },
            bytes,
        )),
    }
}

/// Spawn `io_threads` (`1` by default for sequential disk reads) streaming chunked groups of up to
/// `chunk_size` raw files into a bounded `Receiver<Vec<RawReadItem>>`.
pub(super) fn spawn_chunked_file_readers(
    paths: Arc<Vec<String>>,
    io_threads: usize,
    chunk_size: usize,
    cancel: Arc<AtomicBool>,
) -> (Receiver<Vec<RawReadItem>>, Vec<JoinHandle<()>>) {
    let n_io = io_threads.max(1).min(paths.len().max(1));
    let chunk_size = chunk_size.max(1);
    let total_chunks = paths.len().div_ceil(chunk_size);
    let next_chunk = Arc::new(AtomicUsize::new(0));
    let (tx, rx): (SyncSender<Vec<RawReadItem>>, Receiver<Vec<RawReadItem>>) = sync_channel(2);
    let mut handles = Vec::with_capacity(n_io);
    for _ in 0..n_io {
        let paths_ref = Arc::clone(&paths);
        let next_ref = Arc::clone(&next_chunk);
        let cancel_ref = Arc::clone(&cancel);
        let tx_clone = tx.clone();
        handles.push(thread::spawn(move || {
            loop {
                if cancel_ref.load(Ordering::Relaxed) {
                    break;
                }
                let cid = next_ref.fetch_add(1, Ordering::Relaxed);
                if cid >= total_chunks {
                    break;
                }
                let start = cid * chunk_size;
                let end = (start + chunk_size).min(paths_ref.len());
                let mut batch = Vec::with_capacity(end - start);
                for idx in start..end {
                    if cancel_ref.load(Ordering::Relaxed) {
                        return;
                    }
                    batch.push(read_and_hash_file(idx, &paths_ref[idx]));
                }
                if tx_clone.send(batch).is_err() {
                    break;
                }
            }
        }));
    }
    drop(tx);
    (rx, handles)
}

/// Shared lifecycle controller for background batch pipelines:
/// - `shutdown()` cancels, drops the output receiver, and joins the coordinator thread without `&mut self`
///   (so Python can release the GIL via `py.detach(|| inner.shutdown())`).
/// - `finish_eof()` verifies after channel EOF that the background pipeline finished cleanly rather
///   than dying from an unexpected panic.
pub enum RecvPoll<T> {
    Item(std::result::Result<T, Error>),
    Timeout,
    Eof,
}

pub(super) struct PipelineState<T> {
    rx: Mutex<Option<Receiver<T>>>,
    user_cancelled: AtomicBool,
    stop: Arc<AtomicBool>,
    completed: Arc<AtomicBool>,
    error_reported: AtomicBool,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl<T> PipelineState<T> {
    pub(super) fn new(
        rx: Receiver<T>,
        stop: Arc<AtomicBool>,
        completed: Arc<AtomicBool>,
        worker: JoinHandle<()>,
    ) -> Self {
        Self {
            rx: Mutex::new(Some(rx)),
            user_cancelled: AtomicBool::new(false),
            stop,
            completed,
            error_reported: AtomicBool::new(false),
            worker: Mutex::new(Some(worker)),
        }
    }

    fn join_worker(&self) -> bool {
        let handle_opt = self.worker.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(handle) = handle_opt {
            return handle.join().is_ok();
        }
        true
    }

    fn finish_eof(&self) -> RecvPoll<T> {
        let joined_ok = self.join_worker();
        if !self.user_cancelled.load(Ordering::Acquire)
            && (!joined_ok || !self.completed.load(Ordering::Acquire))
            && !self.error_reported.swap(true, Ordering::AcqRel)
        {
            return RecvPoll::Item(Err(Error::internal(
                "background image batch worker terminated unexpectedly",
            )));
        }
        RecvPoll::Eof
    }

    pub(super) fn recv_item(&self) -> Option<std::result::Result<T, Error>> {
        let recv_res = {
            let guard = self.rx.lock().unwrap_or_else(|e| e.into_inner());
            let rx_ref = guard.as_ref()?;
            rx_ref.recv().ok()
        };
        if let Some(item) = recv_res {
            return Some(Ok(item));
        }
        match self.finish_eof() {
            RecvPoll::Item(res) => Some(res),
            RecvPoll::Eof | RecvPoll::Timeout => None,
        }
    }

    pub(super) fn poll_item(&self, timeout: Duration) -> RecvPoll<T> {
        let recv_res = {
            let guard = self.rx.lock().unwrap_or_else(|e| e.into_inner());
            let Some(rx_ref) = guard.as_ref() else {
                return RecvPoll::Eof;
            };
            rx_ref.recv_timeout(timeout)
        };
        match recv_res {
            Ok(item) => RecvPoll::Item(Ok(item)),
            Err(RecvTimeoutError::Timeout) => RecvPoll::Timeout,
            Err(RecvTimeoutError::Disconnected) => self.finish_eof(),
        }
    }

    pub(super) fn shutdown(&self) {
        self.user_cancelled.store(true, Ordering::Release);
        self.stop.store(true, Ordering::Release);
        if let Ok(mut guard) = self.rx.lock() {
            guard.take();
        }
        let _ = self.join_worker();
    }
}

impl<T> Drop for PipelineState<T> {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Join every helper thread of a pipeline and set `completed` only if none of them panicked.
///
/// `completed` is the only signal that tells `PipelineState::finish_eof` a closed output channel
/// means "all files were handled". A helper that dies leaves files unreported, so the flag must
/// stay clear and the consumer gets an error instead of a clean end of stream.
fn join_helpers_and_mark_completed(
    handles: impl IntoIterator<Item = JoinHandle<()>>,
    completed: &AtomicBool,
) {
    let mut all_ok = true;
    for handle in handles {
        all_ok &= handle.join().is_ok();
    }
    if all_ok {
        completed.store(true, Ordering::Release);
    }
}

/// Shared coordinator for background decode-and-preprocess batch prefetchers.
#[allow(clippy::too_many_arguments)]
pub(super) fn spawn_prefetch_pipeline<Item, Batch, FPre, FWrap>(
    paths: Vec<String>,
    batch_size: usize,
    decode_threads: usize,
    io_threads: usize,
    prefetch_batches: usize,
    pool_prefix: &'static str,
    pool_label: &'static str,
    alpha: AlphaPolicy,
    preprocess: FPre,
    wrap_batch: FWrap,
) -> Result<PipelineState<Batch>>
where
    Item: Send + 'static,
    Batch: Send + 'static,
    FPre: Fn(&RgbImage) -> Result<Item> + Send + Sync + 'static,
    FWrap: Fn(Vec<DecodedFileMeta>, Vec<Item>, Vec<FileFailure>) -> Batch + Send + 'static,
{
    let n_decode = if decode_threads == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(16)
    } else {
        decode_threads.max(1)
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(n_decode)
        .thread_name(move |i| format!("{pool_prefix}-{i}"))
        .build()
        .map_err(|err| Error::new(format!("build {pool_label} prefetch pool: {err}")))?;

    let cancel = Arc::new(AtomicBool::new(false));
    let completed = Arc::new(AtomicBool::new(false));
    let cancel_worker = Arc::clone(&cancel);
    let completed_worker = Arc::clone(&completed);
    let (tx, rx) = sync_channel::<Batch>(prefetch_batches.max(1));
    let paths_arc = Arc::new(paths);

    let worker = thread::spawn(move || {
        let chunk_size = (batch_size * 2).max(16);
        let (raw_rx, io_handles) = spawn_chunked_file_readers(
            paths_arc,
            io_threads.max(1),
            chunk_size,
            Arc::clone(&cancel_worker),
        );

        let mut metas = Vec::with_capacity(batch_size);
        let mut items = Vec::with_capacity(batch_size);
        let mut failures = Vec::new();

        for raw_chunk in raw_rx {
            if cancel_worker.load(Ordering::Relaxed) {
                break;
            }
            let decoded_chunk: Vec<std::result::Result<(DecodedFileMeta, Item), FileFailure>> =
                pool.install(|| {
                    raw_chunk
                        .into_par_iter()
                        .map(|raw| decode_raw_item(raw, alpha, &preprocess))
                        .collect()
                });

            for entry in decoded_chunk {
                match entry {
                    Ok((meta, item)) => {
                        metas.push(meta);
                        items.push(item);
                        if items.len() == batch_size {
                            let out = wrap_batch(
                                std::mem::replace(&mut metas, Vec::with_capacity(batch_size)),
                                std::mem::replace(&mut items, Vec::with_capacity(batch_size)),
                                std::mem::take(&mut failures),
                            );
                            if tx.send(out).is_err() {
                                cancel_worker.store(true, Ordering::Release);
                                break;
                            }
                        }
                    }
                    Err(fail) => failures.push(fail),
                }
            }
        }

        if !cancel_worker.load(Ordering::Relaxed) && (!items.is_empty() || !failures.is_empty()) {
            let _ = tx.send(wrap_batch(metas, items, failures));
        }
        join_helpers_and_mark_completed(io_handles, &completed_worker);
    });

    Ok(PipelineState::new(rx, cancel, completed, worker))
}

/// Shared coordinator for fused I/O + decode + NUMA `WorkerGroup` inference streamers.
#[allow(clippy::too_many_arguments)]
pub(super) fn spawn_stream_pipeline<Model, PreItem, OutBatch, FPre, FEmpty, FEnc>(
    paths: Vec<String>,
    groups: Vec<Arc<WorkerGroup>>,
    replicas: Vec<Arc<Model>>,
    replica_for_group: Vec<usize>,
    batch_size: usize,
    io_threads: usize,
    read_chunk_size: usize,
    out_channel_cap: usize,
    decode_pool_prefix: &'static str,
    alpha: AlphaPolicy,
    preprocess: FPre,
    make_empty: FEmpty,
    encode_batch: FEnc,
) -> Result<PipelineState<Result<OutBatch>>>
where
    Model: Send + Sync + 'static,
    PreItem: Send + 'static,
    OutBatch: Send + 'static,
    FPre: Fn(&RgbImage) -> Result<PreItem> + Send + Sync + 'static,
    FEmpty: Fn(&Model, Vec<DecodedFileMeta>, Vec<FileFailure>) -> OutBatch + Send + Sync + 'static,
    FEnc: Fn(
            &Model,
            &WorkerGroup,
            Arc<AtomicBool>,
            Vec<DecodedFileMeta>,
            Vec<PreItem>,
            Vec<FileFailure>,
        ) -> Result<OutBatch>
        + Send
        + Sync
        + 'static,
{
    let batch_size = batch_size.max(1);
    let cancel = Arc::new(AtomicBool::new(false));
    let completed = Arc::new(AtomicBool::new(false));
    let cancel_worker = Arc::clone(&cancel);
    let completed_worker = Arc::clone(&completed);
    let (out_tx, out_rx) = sync_channel::<Result<OutBatch>>(out_channel_cap.max(1));
    let paths_arc = Arc::new(paths);
    let make_empty = Arc::new(make_empty);
    let encode_batch = Arc::new(encode_batch);

    let worker = thread::spawn(move || {
        let n_groups = groups.len();
        let (raw_rx, io_handles) = spawn_chunked_file_readers(
            paths_arc,
            io_threads.max(1),
            read_chunk_size.max(1),
            Arc::clone(&cancel_worker),
        );

        type PreBatch<T> = (Vec<DecodedFileMeta>, Vec<T>, Vec<FileFailure>);
        let (pre_tx, pre_rx) = sync_channel::<PreBatch<PreItem>>((n_groups * 2).max(2));
        let pre_rx = Arc::new(Mutex::new(pre_rx));

        let mut compute_handles = Vec::with_capacity(n_groups);
        for (gid, wg) in groups.iter().cloned().enumerate() {
            let model = Arc::clone(&replicas[replica_for_group[gid]]);
            let rx_shared = Arc::clone(&pre_rx);
            let tx_done = out_tx.clone();
            let cancel_compute = Arc::clone(&cancel_worker);
            let make_empty_ref = Arc::clone(&make_empty);
            let encode_ref = Arc::clone(&encode_batch);
            compute_handles.push(thread::spawn(move || {
                loop {
                    if cancel_compute.load(Ordering::Relaxed) {
                        break;
                    }
                    let next = {
                        let guard = rx_shared.lock().unwrap_or_else(|e| e.into_inner());
                        if cancel_compute.load(Ordering::Relaxed) {
                            break;
                        }
                        guard.recv().ok()
                    };
                    let Some((metas, pre_items, failures)) = next else {
                        break;
                    };
                    if cancel_compute.load(Ordering::Relaxed) {
                        break;
                    }
                    if pre_items.is_empty() {
                        if tx_done
                            .send(Ok(make_empty_ref(&model, metas, failures)))
                            .is_err()
                        {
                            cancel_compute.store(true, Ordering::Release);
                            break;
                        }
                        continue;
                    }
                    let encoded = encode_ref(
                        &model,
                        &wg,
                        Arc::clone(&cancel_compute),
                        metas,
                        pre_items,
                        failures,
                    );
                    if matches!(
                        encoded.as_ref().err().map(Error::kind),
                        Some(ErrorKind::Cancelled)
                    ) && cancel_compute.load(Ordering::Acquire)
                    {
                        break;
                    }
                    if tx_done.send(encoded).is_err() {
                        cancel_compute.store(true, Ordering::Release);
                        break;
                    }
                }
            }));
        }
        // Drop coordinator references to `pre_rx` and `out_tx` immediately so that as soon as
        // all compute threads exit (on completion or cancellation), `pre_tx.send` unblocks with
        // `SendError` instead of deadlocking.
        drop(pre_rx);
        drop(out_tx);

        let n_decode = std::thread::available_parallelism()
            .map(|n| (n.get() / 2).clamp(2, 8))
            .unwrap_or(2);
        let decode_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n_decode)
            .thread_name(move |i| format!("{decode_pool_prefix}-{i}"))
            .build();

        let mut metas = Vec::with_capacity(batch_size);
        let mut pre_items = Vec::with_capacity(batch_size);
        let mut failures = Vec::new();

        for raw_chunk in raw_rx {
            if cancel_worker.load(Ordering::Relaxed) {
                break;
            }
            let decode_one = |raw: RawReadItem| decode_raw_item(raw, alpha, &preprocess);
            let decoded_chunk: Vec<std::result::Result<(DecodedFileMeta, PreItem), FileFailure>> =
                match &decode_pool {
                    Ok(pool) => {
                        pool.install(|| raw_chunk.into_par_iter().map(decode_one).collect())
                    }
                    Err(_) => raw_chunk.into_iter().map(decode_one).collect(),
                };

            for entry in decoded_chunk {
                match entry {
                    Ok((meta, item)) => {
                        metas.push(meta);
                        pre_items.push(item);
                        if pre_items.len() == batch_size {
                            let batch = (
                                std::mem::replace(&mut metas, Vec::with_capacity(batch_size)),
                                std::mem::replace(&mut pre_items, Vec::with_capacity(batch_size)),
                                std::mem::take(&mut failures),
                            );
                            if pre_tx.send(batch).is_err() {
                                cancel_worker.store(true, Ordering::Release);
                                break;
                            }
                        }
                    }
                    Err(fail) => failures.push(fail),
                }
            }
        }

        if !cancel_worker.load(Ordering::Relaxed) && (!pre_items.is_empty() || !failures.is_empty())
        {
            let _ = pre_tx.send((metas, pre_items, failures));
        }
        drop(pre_tx);

        join_helpers_and_mark_completed(
            compute_handles.into_iter().chain(io_handles),
            &completed_worker,
        );
    });

    Ok(PipelineState::new(out_rx, cancel, completed, worker))
}
