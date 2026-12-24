//! Fused native CPU file-to-inference streaming pipelines for SigLIP2 and PixAI Tagger.

use super::{DecodedFileMeta, FileFailure, PipelineState, RecvPoll, spawn_stream_pipeline};
use crate::error::{Error, Result};
use crate::image::{AlphaPolicy, preprocess_siglip_image, preprocess_tagger_u8_chw};
use crate::runtime::WorkerGroup;
use crate::siglip2_image::Siglip2Model;
use crate::tagger::PixaiTaggerModel;
use std::sync::Arc;
use std::time::Duration;

// ---------------------------------------------------------------------------
// 1. Fused Native CPU File -> SigLIP2 Embedding Streaming Pipeline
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
        let n_groups = groups.len();
        let chunk_size = (batch_size * n_groups).max(batch_size * 2);
        let state = spawn_stream_pipeline(
            paths,
            groups,
            replicas,
            replica_for_group,
            batch_size,
            io_threads,
            chunk_size,
            n_groups * 2,
            "picurate-cpu-dec",
            AlphaPolicy::CompositeGrey128,
            move |img| preprocess_siglip_image(img, seq_len),
            |model, metas, failures| EncodedSiglipFileBatch {
                metas,
                embeddings: Vec::new(),
                dimensions: model.text.config().projection_size,
                failures,
            },
            move |model, wg, cancel, metas, pre_imgs, failures| {
                let dimensions = model.text.config().projection_size;
                let count = pre_imgs.len();
                let mut patches = Vec::with_capacity(count * seq_len * 768);
                let mut coords = Vec::with_capacity(count * seq_len * 2);
                let mut valid = Vec::with_capacity(count * seq_len);
                for pre in pre_imgs {
                    patches.extend_from_slice(&pre.patches);
                    coords.extend_from_slice(&pre.patch_coord);
                    valid.extend_from_slice(&pre.patch_valid);
                }
                let embeddings = wg.install_cancellable(cancel, || {
                    model.image.encode_with_trace(
                        &patches,
                        &coords,
                        &valid,
                        count,
                        seq_len,
                        |_, _, _| Ok(()),
                    )
                })?;
                Ok(EncodedSiglipFileBatch {
                    metas,
                    embeddings,
                    dimensions,
                    failures,
                })
            },
        )?;
        Ok(Self { state })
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

// ---------------------------------------------------------------------------
// 2. Fused Native CPU File -> PixAI Tagger Streaming Pipeline
// ---------------------------------------------------------------------------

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
        if groups.is_empty() || replicas.is_empty() {
            return Err(Error::new("NativeTagger has no active worker groups"));
        }
        let batch_size = batch_size.max(1);
        let prefetch = prefetch_batches.max(1);
        let n_groups = groups.len();
        let img_size = replicas[0].config().img_size;
        let num_classes = replicas[0].config().num_classes;
        let plane_bytes = 3 * img_size * img_size;
        let read_chunk = (batch_size * 2).clamp(4, 16);

        let state = spawn_stream_pipeline(
            paths,
            groups,
            replicas,
            replica_for_group,
            batch_size,
            io_threads,
            read_chunk,
            prefetch + n_groups,
            "picurate-tag-dec",
            AlphaPolicy::CompositeWhite255,
            move |img| preprocess_tagger_u8_chw(img, img_size),
            move |_model, metas, failures| EncodedTaggerFileBatch {
                metas,
                probs: Vec::new(),
                num_classes,
                failures,
            },
            move |model, wg, cancel, metas, chws, failures| {
                let count = metas.len();
                let mut chw_batch = Vec::with_capacity(count * plane_bytes);
                for chw in chws {
                    chw_batch.extend_from_slice(&chw);
                }
                let probs = wg
                    .install_cancellable(cancel, || model.encode_u8_chw_probs(&chw_batch, count))?;
                Ok(EncodedTaggerFileBatch {
                    metas,
                    probs,
                    num_classes,
                    failures,
                })
            },
        )?;
        Ok(Self { state })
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
