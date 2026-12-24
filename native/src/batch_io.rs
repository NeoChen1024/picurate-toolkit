//! Sequential/bounded-I/O file reading + BLAKE3 hashing + parallel Rayon image preprocessing
//! for both in-process native CPU inference and GPU PyTorch batch prefetching.
//!
//! File reads default to `io_threads = 1` so spinning disks stream sequentially without random
//! head seeks, while a Rayon decode/resize pool saturates CPU cores and drops full-resolution
//! pixel buffers immediately after downscaling.

use crate::error::{Error, Result};
use crate::image::{
    AlphaPolicy, BATCH_MAX_IMAGE_PIXELS, SiglipCompactU8, SiglipPreprocessedImage,
    decode_image_with_policy, preprocess_siglip_image, preprocess_siglip_u8_compact,
    preprocess_tagger_u8_chw,
};
use crate::runtime::WorkerGroup;
use crate::siglip2_image::Siglip2Model;
use crate::tagger::PixaiTaggerModel;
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

struct RawReadItem {
    index: usize,
    result: std::result::Result<(FileReadMeta, Vec<u8>), String>,
}

fn panic_payload_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unexpected worker panic".to_owned()
    }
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
fn spawn_chunked_file_readers(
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
/// - `check_eof()` verifies after channel EOF that the background pipeline finished cleanly rather
///   than dying from an unexpected panic (`IO-15`).
pub enum RecvPoll<T> {
    Item(std::result::Result<T, Error>),
    Timeout,
    Eof,
}

struct PipelineState<T> {
    rx: Mutex<Option<Receiver<T>>>,
    user_cancelled: AtomicBool,
    stop: Arc<AtomicBool>,
    completed: Arc<AtomicBool>,
    error_reported: AtomicBool,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl<T> PipelineState<T> {
    fn new(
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

    fn recv_item(&self) -> Option<std::result::Result<T, Error>> {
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

    fn poll_item(&self, timeout: Duration) -> RecvPoll<T> {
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

    fn shutdown(&self) {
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

// ---------------------------------------------------------------------------
// 1. Background GPU SigLIP2 Batch Prefetcher
// ---------------------------------------------------------------------------

pub struct PrefetchedSiglipBatch {
    pub metas: Vec<DecodedFileMeta>,
    pub items: Vec<SiglipCompactU8>,
    pub failures: Vec<FileFailure>,
}

pub struct SiglipBatchPrefetcher {
    state: PipelineState<PrefetchedSiglipBatch>,
    seq_len: usize,
    batch_size: usize,
}

impl SiglipBatchPrefetcher {
    pub fn new(
        paths: Vec<String>,
        seq_len: usize,
        batch_size: usize,
        decode_threads: usize,
        io_threads: usize,
        prefetch_batches: usize,
    ) -> Result<Self> {
        if seq_len == 0 || batch_size == 0 {
            return Err(Error::invalid_input(
                "seq_len and batch_size must be positive",
            ));
        }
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
            .thread_name(|i| format!("picurate-siglip-pre-{i}"))
            .build()
            .map_err(|err| Error::new(format!("build SigLIP2 prefetch pool: {err}")))?;

        let cancel = Arc::new(AtomicBool::new(false));
        let completed = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel);
        let completed_worker = Arc::clone(&completed);
        let (tx, rx) = sync_channel::<PrefetchedSiglipBatch>(prefetch_batches.max(1));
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
                let decoded_chunk: Vec<
                    std::result::Result<(DecodedFileMeta, SiglipCompactU8), FileFailure>,
                > = pool.install(|| {
                    raw_chunk
                        .into_par_iter()
                        .map(|raw| match raw.result {
                            Err(message) => Err(FileFailure::IoError {
                                index: raw.index,
                                message,
                            }),
                            Ok((read_meta, bytes)) => decode_with_catch(read_meta, |rm| {
                                let dec = decode_image_with_policy(
                                    &bytes,
                                    BATCH_MAX_IMAGE_PIXELS,
                                    AlphaPolicy::CompositeGrey128,
                                )
                                .map_err(|e| e.to_string())?;
                                let compact = preprocess_siglip_u8_compact(&dec.image, seq_len)
                                    .map_err(|e| e.to_string())?;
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
                                    compact,
                                ))
                            }),
                        })
                        .collect()
                });

                for entry in decoded_chunk {
                    match entry {
                        Ok((meta, compact)) => {
                            metas.push(meta);
                            items.push(compact);
                            if items.len() == batch_size {
                                let out = PrefetchedSiglipBatch {
                                    metas: std::mem::replace(
                                        &mut metas,
                                        Vec::with_capacity(batch_size),
                                    ),
                                    items: std::mem::replace(
                                        &mut items,
                                        Vec::with_capacity(batch_size),
                                    ),
                                    failures: std::mem::take(&mut failures),
                                };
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

            if !cancel_worker.load(Ordering::Relaxed) && (!items.is_empty() || !failures.is_empty())
            {
                let _ = tx.send(PrefetchedSiglipBatch {
                    metas,
                    items,
                    failures,
                });
            }
            let mut all_ok = true;
            for h in io_handles {
                if h.join().is_err() {
                    all_ok = false;
                }
            }
            if all_ok {
                completed_worker.store(true, Ordering::Release);
            }
        });

        Ok(Self {
            state: PipelineState::new(rx, cancel, completed, worker),
            seq_len,
            batch_size,
        })
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    pub fn next_batch(&self) -> Option<Result<PrefetchedSiglipBatch>> {
        self.state.recv_item()
    }

    pub fn poll_next_batch(&self, timeout: Duration) -> RecvPoll<PrefetchedSiglipBatch> {
        self.state.poll_item(timeout)
    }

    pub fn shutdown(&self) {
        self.state.shutdown();
    }
}

// ---------------------------------------------------------------------------
// 2. Background GPU/CPU Tagger Batch Prefetcher
// ---------------------------------------------------------------------------

pub struct PrefetchedTaggerBatch {
    pub metas: Vec<DecodedFileMeta>,
    pub chw_images: Vec<Vec<u8>>,
    pub failures: Vec<FileFailure>,
}

pub struct TaggerBatchPrefetcher {
    state: PipelineState<PrefetchedTaggerBatch>,
    image_size: usize,
    batch_size: usize,
}

impl TaggerBatchPrefetcher {
    pub fn new(
        paths: Vec<String>,
        image_size: usize,
        batch_size: usize,
        decode_threads: usize,
        io_threads: usize,
        prefetch_batches: usize,
    ) -> Result<Self> {
        if image_size == 0 || batch_size == 0 {
            return Err(Error::invalid_input(
                "image_size and batch_size must be positive",
            ));
        }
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
            .thread_name(|i| format!("picurate-tagger-pre-{i}"))
            .build()
            .map_err(|err| Error::new(format!("build Tagger prefetch pool: {err}")))?;

        let cancel = Arc::new(AtomicBool::new(false));
        let completed = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel);
        let completed_worker = Arc::clone(&completed);
        let (tx, rx) = sync_channel::<PrefetchedTaggerBatch>(prefetch_batches.max(1));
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
            let mut chw_images = Vec::with_capacity(batch_size);
            let mut failures = Vec::new();

            for raw_chunk in raw_rx {
                if cancel_worker.load(Ordering::Relaxed) {
                    break;
                }
                let decoded_chunk: Vec<
                    std::result::Result<(DecodedFileMeta, Vec<u8>), FileFailure>,
                > = pool.install(|| {
                    raw_chunk
                        .into_par_iter()
                        .map(|raw| match raw.result {
                            Err(message) => Err(FileFailure::IoError {
                                index: raw.index,
                                message,
                            }),
                            Ok((read_meta, bytes)) => decode_with_catch(read_meta, |rm| {
                                let dec = decode_image_with_policy(
                                    &bytes,
                                    BATCH_MAX_IMAGE_PIXELS,
                                    AlphaPolicy::CompositeWhite255,
                                )
                                .map_err(|e| e.to_string())?;
                                let chw = preprocess_tagger_u8_chw(&dec.image, image_size)
                                    .map_err(|e| e.to_string())?;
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
                                    chw,
                                ))
                            }),
                        })
                        .collect()
                });

                for entry in decoded_chunk {
                    match entry {
                        Ok((meta, chw)) => {
                            metas.push(meta);
                            chw_images.push(chw);
                            if chw_images.len() == batch_size {
                                let out = PrefetchedTaggerBatch {
                                    metas: std::mem::replace(
                                        &mut metas,
                                        Vec::with_capacity(batch_size),
                                    ),
                                    chw_images: std::mem::replace(
                                        &mut chw_images,
                                        Vec::with_capacity(batch_size),
                                    ),
                                    failures: std::mem::take(&mut failures),
                                };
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

            if !cancel_worker.load(Ordering::Relaxed)
                && (!chw_images.is_empty() || !failures.is_empty())
            {
                let _ = tx.send(PrefetchedTaggerBatch {
                    metas,
                    chw_images,
                    failures,
                });
            }
            let mut all_ok = true;
            for h in io_handles {
                if h.join().is_err() {
                    all_ok = false;
                }
            }
            if all_ok {
                completed_worker.store(true, Ordering::Release);
            }
        });

        Ok(Self {
            state: PipelineState::new(rx, cancel, completed, worker),
            image_size,
            batch_size,
        })
    }

    pub fn image_size(&self) -> usize {
        self.image_size
    }

    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    pub fn next_batch(&self) -> Option<Result<PrefetchedTaggerBatch>> {
        self.state.recv_item()
    }

    pub fn poll_next_batch(&self, timeout: Duration) -> RecvPoll<PrefetchedTaggerBatch> {
        self.state.poll_item(timeout)
    }

    pub fn shutdown(&self) {
        self.state.shutdown();
    }
}

// ---------------------------------------------------------------------------
// 3. Fused Native CPU File -> SigLIP2 Embedding Streaming Pipeline
// ---------------------------------------------------------------------------

pub struct EncodedSiglipFileBatch {
    pub metas: Vec<DecodedFileMeta>,
    pub embeddings: Vec<f32>,
    pub dimensions: usize,
    pub failures: Vec<FileFailure>,
}

/// Fused background CPU file-to-embedding streamer for `NativeSiglip2`.
///
/// Sequential file reads (`io_threads`) feed parallel image decode + NaFlex patchify and
/// NUMA-pinned `WorkerGroup` inference replicas, streaming ready `(metas, embeddings, failures)`
/// batches back to Python for incremental SQLite commits.
pub struct NativeSiglipFileStreamer {
    state: PipelineState<Result<EncodedSiglipFileBatch>>,
}

impl NativeSiglipFileStreamer {
    pub fn new(
        paths: Vec<String>,
        groups: Vec<Arc<WorkerGroup>>,
        replicas: Vec<Arc<Siglip2Model>>,
        replica_for_group: Vec<usize>,
        seq_len: usize,
        batch_size: usize,
        io_threads: usize,
    ) -> Result<Self> {
        if groups.is_empty() || replicas.is_empty() {
            return Err(Error::new("NativeSiglip2 has no active worker groups"));
        }
        let batch_size = batch_size.max(1);
        let cancel = Arc::new(AtomicBool::new(false));
        let completed = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel);
        let completed_worker = Arc::clone(&completed);
        let (out_tx, out_rx) = sync_channel::<Result<EncodedSiglipFileBatch>>(groups.len() * 2);
        let paths_arc = Arc::new(paths);

        let worker = thread::spawn(move || {
            let n_groups = groups.len();
            let chunk_size = (batch_size * n_groups).max(batch_size * 2);
            let (raw_rx, io_handles) = spawn_chunked_file_readers(
                paths_arc,
                io_threads.max(1),
                chunk_size,
                Arc::clone(&cancel_worker),
            );

            type PreBatch = (
                Vec<DecodedFileMeta>,
                Vec<SiglipPreprocessedImage>,
                Vec<FileFailure>,
            );
            let (pre_tx, pre_rx) = sync_channel::<PreBatch>(n_groups * 2);
            let pre_rx = Arc::new(Mutex::new(pre_rx));

            let mut compute_handles = Vec::with_capacity(n_groups);
            for (gid, wg) in groups.iter().cloned().enumerate() {
                let model = Arc::clone(&replicas[replica_for_group[gid]]);
                let rx_shared = Arc::clone(&pre_rx);
                let tx_done = out_tx.clone();
                let cancel_compute = Arc::clone(&cancel_worker);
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
                        let Some((metas, pre_imgs, failures)) = next else {
                            break;
                        };
                        if cancel_compute.load(Ordering::Relaxed) {
                            break;
                        }
                        let dimensions = model.text.config().projection_size;
                        if pre_imgs.is_empty() {
                            if tx_done
                                .send(Ok(EncodedSiglipFileBatch {
                                    metas,
                                    embeddings: Vec::new(),
                                    dimensions,
                                    failures,
                                }))
                                .is_err()
                            {
                                cancel_compute.store(true, Ordering::Release);
                                break;
                            }
                            continue;
                        }
                        let count = pre_imgs.len();
                        let mut patches = Vec::with_capacity(count * seq_len * 768);
                        let mut coords = Vec::with_capacity(count * seq_len * 2);
                        let mut valid = Vec::with_capacity(count * seq_len);
                        for pre in pre_imgs {
                            patches.extend_from_slice(&pre.patches);
                            coords.extend_from_slice(&pre.patch_coord);
                            valid.extend_from_slice(&pre.patch_valid);
                        }
                        let encoded = wg.install_cancellable(Arc::clone(&cancel_compute), || {
                            model.image.encode_with_trace(
                                &patches,
                                &coords,
                                &valid,
                                count,
                                seq_len,
                                |_, _, _| Ok(()),
                            )
                        });
                        if matches!(
                            encoded.as_ref().err().map(Error::kind),
                            Some(crate::error::ErrorKind::Cancelled)
                        ) && cancel_compute.load(Ordering::Acquire)
                        {
                            break;
                        }
                        let msg = encoded.map(|embeddings| EncodedSiglipFileBatch {
                            metas,
                            embeddings,
                            dimensions,
                            failures,
                        });
                        if tx_done.send(msg).is_err() {
                            cancel_compute.store(true, Ordering::Release);
                            break;
                        }
                    }
                }));
            }
            // Drop coordinator references to `pre_rx` and `out_tx` immediately so that as soon as
            // all compute threads exit (on completion or cancellation), `pre_tx.send` unblocks with
            // `SendError` instead of deadlocking (`IO-04`).
            drop(pre_rx);
            drop(out_tx);

            let n_decode = std::thread::available_parallelism()
                .map(|n| (n.get() / 2).clamp(2, 8))
                .unwrap_or(2);
            let decode_pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n_decode)
                .thread_name(|i| format!("picurate-cpu-dec-{i}"))
                .build();

            let mut metas = Vec::with_capacity(batch_size);
            let mut pre_imgs = Vec::with_capacity(batch_size);
            let mut failures = Vec::new();

            for raw_chunk in raw_rx {
                if cancel_worker.load(Ordering::Relaxed) {
                    break;
                }
                let decode_one = |raw: RawReadItem| match raw.result {
                    Err(message) => Err(FileFailure::IoError {
                        index: raw.index,
                        message,
                    }),
                    Ok((read_meta, bytes)) => decode_with_catch(read_meta, |rm| {
                        let dec = decode_image_with_policy(
                            &bytes,
                            BATCH_MAX_IMAGE_PIXELS,
                            AlphaPolicy::CompositeGrey128,
                        )
                        .map_err(|e| e.to_string())?;
                        let pre = preprocess_siglip_image(&dec.image, seq_len)
                            .map_err(|e| e.to_string())?;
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
                            pre,
                        ))
                    }),
                };
                let decoded_chunk: Vec<
                    std::result::Result<(DecodedFileMeta, SiglipPreprocessedImage), FileFailure>,
                > = match &decode_pool {
                    Ok(pool) => {
                        pool.install(|| raw_chunk.into_par_iter().map(decode_one).collect())
                    }
                    Err(_) => raw_chunk.into_iter().map(decode_one).collect(),
                };

                for entry in decoded_chunk {
                    match entry {
                        Ok((meta, pre)) => {
                            metas.push(meta);
                            pre_imgs.push(pre);
                            if pre_imgs.len() == batch_size {
                                let batch = (
                                    std::mem::replace(&mut metas, Vec::with_capacity(batch_size)),
                                    std::mem::replace(
                                        &mut pre_imgs,
                                        Vec::with_capacity(batch_size),
                                    ),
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

            if !cancel_worker.load(Ordering::Relaxed)
                && (!pre_imgs.is_empty() || !failures.is_empty())
            {
                let _ = pre_tx.send((metas, pre_imgs, failures));
            }
            drop(pre_tx);

            let mut all_ok = true;
            for h in compute_handles {
                if h.join().is_err() {
                    all_ok = false;
                }
            }
            for h in io_handles {
                if h.join().is_err() {
                    all_ok = false;
                }
            }
            if all_ok {
                completed_worker.store(true, Ordering::Release);
            }
        });

        Ok(Self {
            state: PipelineState::new(out_rx, cancel, completed, worker),
        })
    }

    pub fn next_batch(&self) -> Option<Result<EncodedSiglipFileBatch>> {
        match self.state.recv_item()? {
            Ok(batch_res) => Some(batch_res),
            Err(worker_err) => Some(Err(worker_err)),
        }
    }

    pub fn poll_next_batch(&self, timeout: Duration) -> RecvPoll<EncodedSiglipFileBatch> {
        match self.state.poll_item(timeout) {
            RecvPoll::Item(Ok(batch_res)) => RecvPoll::Item(batch_res),
            RecvPoll::Item(Err(worker_err)) => RecvPoll::Item(Err(worker_err)),
            RecvPoll::Timeout => RecvPoll::Timeout,
            RecvPoll::Eof => RecvPoll::Eof,
        }
    }

    pub fn shutdown(&self) {
        self.state.shutdown();
    }
}

/// One encoded batch produced by [`NativeTaggerFileStreamer`].
pub struct EncodedTaggerFileBatch {
    pub metas: Vec<DecodedFileMeta>,
    /// Contiguous `[metas.len(), num_classes]` sigmoid probabilities.
    pub probs: Vec<f32>,
    pub num_classes: usize,
    pub failures: Vec<FileFailure>,
}

/// End-to-end Rust CPU streaming tagger: sequential I/O (`io_threads=1`) + `BLAKE3` + Rayon
/// white-composited letterbox resize + NUMA-pinned `WorkerGroup` `PixaiTaggerModel` inference.
pub struct NativeTaggerFileStreamer {
    state: PipelineState<Result<EncodedTaggerFileBatch>>,
}

impl NativeTaggerFileStreamer {
    #[allow(clippy::too_many_arguments)]
    pub fn start(
        paths: Vec<String>,
        replicas: Vec<Arc<PixaiTaggerModel>>,
        groups: Vec<Arc<WorkerGroup>>,
        replica_for_group: Vec<usize>,
        batch_size: usize,
        io_threads: usize,
        prefetch_batches: usize,
    ) -> Result<Self> {
        let batch_size = batch_size.max(1);
        let prefetch = prefetch_batches.max(1);
        let n_groups = groups.len().max(1);
        let img_size = replicas[0].config().img_size;
        let num_classes = replicas[0].config().num_classes;
        let plane_bytes = 3 * img_size * img_size;
        let cancel = Arc::new(AtomicBool::new(false));
        let completed = Arc::new(AtomicBool::new(false));
        let (out_tx, out_rx) = sync_channel::<Result<EncodedTaggerFileBatch>>(prefetch + n_groups);
        let cancel_worker = Arc::clone(&cancel);
        let completed_worker = Arc::clone(&completed);

        let worker = thread::spawn(move || {
            let paths_arc = Arc::new(paths);
            let read_chunk = (batch_size * 2).clamp(4, 16);
            let (raw_rx, io_handles) = spawn_chunked_file_readers(
                paths_arc,
                io_threads,
                read_chunk,
                Arc::clone(&cancel_worker),
            );

            type PreBatch = (Vec<DecodedFileMeta>, Vec<u8>, Vec<FileFailure>);
            let (pre_tx, pre_rx) = sync_channel::<PreBatch>((n_groups * 2).max(2));
            let pre_rx = Arc::new(Mutex::new(pre_rx));

            let mut compute_handles = Vec::with_capacity(n_groups);
            for (gid, wg) in groups.iter().cloned().enumerate() {
                let model = Arc::clone(&replicas[replica_for_group[gid]]);
                let rx_shared = Arc::clone(&pre_rx);
                let tx_done = out_tx.clone();
                let cancel_compute = Arc::clone(&cancel_worker);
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
                        let Some((metas, chw_batch, failures)) = next else {
                            break;
                        };
                        if cancel_compute.load(Ordering::Relaxed) {
                            break;
                        }
                        if metas.is_empty() {
                            if tx_done
                                .send(Ok(EncodedTaggerFileBatch {
                                    metas,
                                    probs: Vec::new(),
                                    num_classes,
                                    failures,
                                }))
                                .is_err()
                            {
                                cancel_compute.store(true, Ordering::Release);
                                break;
                            }
                            continue;
                        }
                        let count = metas.len();
                        let encoded = wg.install_cancellable(Arc::clone(&cancel_compute), || {
                            model.encode_u8_chw_probs(&chw_batch, count)
                        });
                        if matches!(
                            encoded.as_ref().err().map(Error::kind),
                            Some(crate::error::ErrorKind::Cancelled)
                        ) && cancel_compute.load(Ordering::Acquire)
                        {
                            break;
                        }
                        let msg = encoded.map(|probs| EncodedTaggerFileBatch {
                            metas,
                            probs,
                            num_classes,
                            failures,
                        });
                        if tx_done.send(msg).is_err() {
                            cancel_compute.store(true, Ordering::Release);
                            break;
                        }
                    }
                }));
            }
            drop(pre_rx);
            drop(out_tx);

            let n_decode = std::thread::available_parallelism()
                .map(|n| (n.get() / 2).clamp(2, 8))
                .unwrap_or(2);
            let decode_pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n_decode)
                .thread_name(|i| format!("picurate-tag-dec-{i}"))
                .build();

            let mut metas = Vec::with_capacity(batch_size);
            let mut chw_batch = Vec::with_capacity(batch_size * plane_bytes);
            let mut failures = Vec::new();

            for raw_chunk in raw_rx {
                if cancel_worker.load(Ordering::Relaxed) {
                    break;
                }
                let decode_one = |raw: RawReadItem| match raw.result {
                    Err(message) => Err(FileFailure::IoError {
                        index: raw.index,
                        message,
                    }),
                    Ok((read_meta, bytes)) => decode_with_catch(read_meta, |rm| {
                        let dec = decode_image_with_policy(
                            &bytes,
                            BATCH_MAX_IMAGE_PIXELS,
                            AlphaPolicy::CompositeWhite255,
                        )
                        .map_err(|e| e.to_string())?;
                        let chw = preprocess_tagger_u8_chw(&dec.image, img_size)
                            .map_err(|e| e.to_string())?;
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
                            chw,
                        ))
                    }),
                };
                let decoded_chunk: Vec<
                    std::result::Result<(DecodedFileMeta, Vec<u8>), FileFailure>,
                > = match &decode_pool {
                    Ok(pool) => {
                        pool.install(|| raw_chunk.into_par_iter().map(decode_one).collect())
                    }
                    Err(_) => raw_chunk.into_iter().map(decode_one).collect(),
                };

                for entry in decoded_chunk {
                    match entry {
                        Ok((meta, chw)) => {
                            metas.push(meta);
                            chw_batch.extend_from_slice(&chw);
                            if metas.len() == batch_size {
                                let batch = (
                                    std::mem::replace(&mut metas, Vec::with_capacity(batch_size)),
                                    std::mem::replace(
                                        &mut chw_batch,
                                        Vec::with_capacity(batch_size * plane_bytes),
                                    ),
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

            if !cancel_worker.load(Ordering::Relaxed) && (!metas.is_empty() || !failures.is_empty())
            {
                let _ = pre_tx.send((metas, chw_batch, failures));
            }
            drop(pre_tx);

            let mut all_ok = true;
            for h in compute_handles {
                if h.join().is_err() {
                    all_ok = false;
                }
            }
            for h in io_handles {
                if h.join().is_err() {
                    all_ok = false;
                }
            }
            if all_ok {
                completed_worker.store(true, Ordering::Release);
            }
        });

        Ok(Self {
            state: PipelineState::new(out_rx, cancel, completed, worker),
        })
    }

    pub fn next_batch(&self) -> Option<Result<EncodedTaggerFileBatch>> {
        match self.state.recv_item()? {
            Ok(batch_res) => Some(batch_res),
            Err(worker_err) => Some(Err(worker_err)),
        }
    }

    pub fn poll_next_batch(&self, timeout: Duration) -> RecvPoll<EncodedTaggerFileBatch> {
        match self.state.poll_item(timeout) {
            RecvPoll::Item(Ok(batch_res)) => RecvPoll::Item(batch_res),
            RecvPoll::Item(Err(worker_err)) => RecvPoll::Item(Err(worker_err)),
            RecvPoll::Timeout => RecvPoll::Timeout,
            RecvPoll::Eof => RecvPoll::Eof,
        }
    }

    pub fn shutdown(&self) {
        self.state.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn internal_stop_on_compute_panic_still_reports_unexpected_termination() {
        // Guards `RI-02`: setting `stop` inside the coordinator when a compute thread dies and
        // closes `pre_rx` must NOT suppress `PipelineState`'s error reporting (only `shutdown()`
        // sets `user_cancelled`).
        let stop = Arc::new(AtomicBool::new(false));
        let completed = Arc::new(AtomicBool::new(false));
        let (out_tx, out_rx) = sync_channel::<u32>(2);
        let stop_worker = Arc::clone(&stop);
        let completed_worker = Arc::clone(&completed);

        let worker = thread::spawn(move || {
            let (pre_tx, pre_rx) = sync_channel::<u32>(1);
            let compute = thread::spawn(move || {
                let _ = pre_rx.recv();
                panic!("simulated compute worker panic");
            });
            let _ = pre_tx.send(1);
            // Wait for compute thread to panic and drop `pre_rx`, causing `pre_tx.send` to fail.
            let _ = compute.join();
            assert!(pre_tx.send(2).is_err());
            stop_worker.store(true, Ordering::Release);
            drop(out_tx);
            // `all_ok` is false, so `completed_worker` is not set.
            let _ = completed_worker;
        });

        let state = PipelineState::new(out_rx, stop, completed, worker);
        match state.poll_item(Duration::from_secs(5)) {
            RecvPoll::Item(Err(err)) => {
                assert!(err.to_string().contains("terminated unexpectedly"));
            }
            other => panic!(
                "expected Item(Err), got unexpected poll variant ({:?})",
                matches!(other, RecvPoll::Eof)
            ),
        }
    }
}
