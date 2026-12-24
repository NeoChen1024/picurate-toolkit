//! Background GPU/CPU batch prefetchers for SigLIP2 and PixAI Tagger.

use super::{DecodedFileMeta, FileFailure, PipelineState, RecvPoll, spawn_prefetch_pipeline};
use crate::error::{Error, Result};
use crate::image::{
    AlphaPolicy, SiglipCompactU8, preprocess_siglip_u8_compact, preprocess_tagger_u8_chw,
};
use std::time::Duration;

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
        let state = spawn_prefetch_pipeline(
            paths,
            batch_size,
            decode_threads,
            io_threads,
            prefetch_batches,
            "picurate-siglip-pre",
            "SigLIP2",
            AlphaPolicy::CompositeGrey128,
            move |img| preprocess_siglip_u8_compact(img, seq_len),
            |metas, items, failures| PrefetchedSiglipBatch {
                metas,
                items,
                failures,
            },
        )?;
        Ok(Self {
            state,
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
        let state = spawn_prefetch_pipeline(
            paths,
            batch_size,
            decode_threads,
            io_threads,
            prefetch_batches,
            "picurate-tagger-pre",
            "Tagger",
            AlphaPolicy::CompositeWhite255,
            move |img| preprocess_tagger_u8_chw(img, image_size),
            |metas, chw_images, failures| PrefetchedTaggerBatch {
                metas,
                chw_images,
                failures,
            },
        )?;
        Ok(Self {
            state,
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
