//! Worker-group-scoped reusable activation buffers for the model forwards.
//!
//! A `ScratchVec` behaves like a zero-initialized `Vec<f32>` while returned buffers are kept
//! in the enclosing `WorkerGroup`'s NUMA-local pool (or a single process-wide fallback pool when
//! called outside any group). Owning one pool per `WorkerGroup` rather than per worker thread
//! bounds steady-state pooled memory to `worker_groups * 512 MiB` instead of `threads * 512 MiB`
//! while keeping hot 2 MiB THP pages pinned to the local NUMA domain.

use std::ops::{Deref, DerefMut};
use std::sync::{Arc, Mutex, OnceLock};

// Hold up to 512 MiB of pooled activation buffers per `WorkerGroup` so batch-4/8 SigLIP2 forwards
// (`~193-387 MiB` total across Q/K/V/norm/attn/proj/MLP) reuse hot pages without glibc
// `mmap`/`munmap` minor page faults or cross-core TLB shootdowns.
const MAX_POOL_BYTES: usize = 512 * 1024 * 1024;

#[derive(Default)]
pub(crate) struct ArenaPool {
    buffers: Vec<Vec<f32>>,
    bytes: usize,
}

impl ArenaPool {
    fn take_best_fit(&mut self, len: usize) -> Option<Vec<f32>> {
        let mut chosen: Option<usize> = None;
        for (index, candidate) in self.buffers.iter().enumerate() {
            if candidate.capacity() >= len
                && chosen.is_none_or(|best| candidate.capacity() < self.buffers[best].capacity())
            {
                chosen = Some(index);
            }
        }
        chosen.map(|index| {
            let buffer = self.buffers.swap_remove(index);
            self.bytes = self
                .bytes
                .saturating_sub(buffer.capacity().saturating_mul(size_of::<f32>()));
            buffer
        })
    }

    fn put_back(&mut self, buffer: Vec<f32>) {
        if buffer.capacity() == 0 {
            return;
        }
        let bytes = buffer.capacity().saturating_mul(size_of::<f32>());
        if bytes > MAX_POOL_BYTES {
            return;
        }
        if self.bytes.saturating_add(bytes) <= MAX_POOL_BYTES {
            self.bytes += bytes;
            self.buffers.push(buffer);
        }
    }
}

fn fallback_pool() -> Arc<Mutex<ArenaPool>> {
    static FALLBACK: OnceLock<Arc<Mutex<ArenaPool>>> = OnceLock::new();
    Arc::clone(FALLBACK.get_or_init(|| Arc::new(Mutex::new(ArenaPool::default()))))
}

pub struct ScratchVec {
    buffer: Vec<f32>,
    owner: Arc<Mutex<ArenaPool>>,
}

impl ScratchVec {
    /// Take a zeroed slice of `len` floats, reusing a pooled allocation from the active `WorkerGroup` when possible.
    pub fn zeroed(len: usize) -> Self {
        let owner = crate::runtime::current_arena_pool().unwrap_or_else(fallback_pool);
        let mut buffer = owner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take_best_fit(len)
            .unwrap_or_default();
        buffer.clear();
        buffer.resize(len, 0.0);
        Self { buffer, owner }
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
        self.owner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .put_back(buffer);
    }
}
