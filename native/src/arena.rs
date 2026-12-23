//! Thread-local reusable activation buffers for the model forwards.
//!
//! A `ScratchVec` behaves like a zero-initialized `Vec<f32>` while returned buffers are kept
//! on the current worker thread for the next request. The pool is intentionally bounded so
//! pooled image buffers cannot grow without limit.

use std::cell::RefCell;
use std::ops::{Deref, DerefMut};

// Hold up to 512 MiB of pooled activation buffers on the orchestrator thread so batch-4/8
// SigLIP2 forwards (`~193-387 MiB` total across Q/K/V/norm/attn/proj/MLP) reuse hot pages
// without glibc `mmap`/`munmap` minor page faults or cross-core TLB shootdowns.
const MAX_POOL_BYTES: usize = 512 * 1024 * 1024;

#[derive(Default)]
struct Pool {
    buffers: Vec<Vec<f32>>,
    bytes: usize,
}

thread_local! {
    static POOL: RefCell<Pool> = RefCell::new(Pool::default());
}

pub struct ScratchVec {
    buffer: Vec<f32>,
}

impl ScratchVec {
    /// Take a zeroed slice of `len` floats, reusing a pooled allocation when possible.
    pub fn zeroed(len: usize) -> Self {
        let mut buffer = POOL
            .with(|cell| {
                let mut pool = cell.borrow_mut();
                let mut chosen: Option<usize> = None;
                for (index, candidate) in pool.buffers.iter().enumerate() {
                    if candidate.capacity() >= len
                        && chosen
                            .is_none_or(|best| candidate.capacity() < pool.buffers[best].capacity())
                    {
                        chosen = Some(index);
                    }
                }
                chosen.map(|index| {
                    let buffer = pool.buffers.swap_remove(index);
                    pool.bytes = pool
                        .bytes
                        .saturating_sub(buffer.capacity() * size_of::<f32>());
                    buffer
                })
            })
            .unwrap_or_default();
        buffer.clear();
        buffer.resize(len, 0.0);
        Self { buffer }
    }
}

impl Deref for ScratchVec {
    type Target = [f32];

    fn deref(&self) -> &Self::Target {
        &self.buffer
    }
}

impl DerefMut for ScratchVec {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.buffer
    }
}

impl Drop for ScratchVec {
    fn drop(&mut self) {
        let buffer = std::mem::take(&mut self.buffer);
        if buffer.capacity() == 0 {
            return;
        }
        let bytes = buffer.capacity().saturating_mul(size_of::<f32>());
        if bytes > MAX_POOL_BYTES {
            return;
        }
        POOL.with(|cell| {
            let mut pool = cell.borrow_mut();
            if pool.bytes.saturating_add(bytes) <= MAX_POOL_BYTES {
                pool.bytes += bytes;
                pool.buffers.push(buffer);
            }
        });
    }
}
