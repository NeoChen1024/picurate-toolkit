//! Worker-group-scoped reusable activation buffers for the model forwards.
//!
//! A `ScratchVec` behaves like a zero-initialized `Vec<f32>` while returned buffers are kept
//! in the enclosing `WorkerGroup`'s NUMA-local pool (or a single process-wide fallback pool when
//! called outside any group). Owning one pool per `WorkerGroup` rather than per worker thread
//! bounds steady-state pooled memory to `worker_groups * 512 MiB` instead of `threads * 512 MiB`
//! while keeping hot 2 MiB THP pages pinned to the local NUMA domain.

use crate::ops::AttentionWorkspace;
use crate::ops::linear::QuantWorkspace;
use std::ops::{Deref, DerefMut};
use std::sync::{Arc, Mutex, OnceLock};

// Hold up to 512 MiB of pooled activation buffers per `WorkerGroup` so batch-4/8 SigLIP2 forwards
// (`~193-387 MiB` total across Q/K/V/norm/attn/proj/MLP) reuse hot pages without glibc
// `mmap`/`munmap` minor page faults or cross-core TLB shootdowns.
const MAX_POOL_BYTES: usize = 512 * 1024 * 1024;
const MAX_ATTN_WORKSPACES: usize = 64;

#[derive(Default)]
pub(crate) struct ArenaPool {
    buffers: Vec<Vec<f32>>,
    bytes: usize,
    fp32_workspace: Option<Vec<f32>>,
    quant_workspace: Option<QuantWorkspace>,
    attn_workspaces: Vec<AttentionWorkspace>,
}

impl ArenaPool {
    pub(crate) fn take_fp32_workspace(&mut self) -> Vec<f32> {
        let buf = self.fp32_workspace.take().unwrap_or_default();
        self.bytes = self
            .bytes
            .saturating_sub(buf.capacity().saturating_mul(size_of::<f32>()));
        buf
    }

    pub(crate) fn put_fp32_workspace(&mut self, buf: Vec<f32>) {
        if buf.capacity() == 0 {
            return;
        }
        let new_bytes = buf.capacity().saturating_mul(size_of::<f32>());
        if new_bytes > MAX_POOL_BYTES {
            return;
        }
        let old_bytes = self
            .fp32_workspace
            .as_ref()
            .map_or(0, |b| b.capacity().saturating_mul(size_of::<f32>()));
        if new_bytes > old_bytes
            && self
                .bytes
                .saturating_sub(old_bytes)
                .saturating_add(new_bytes)
                <= MAX_POOL_BYTES
        {
            self.bytes = self.bytes.saturating_sub(old_bytes) + new_bytes;
            self.fp32_workspace = Some(buf);
        }
    }

    pub(crate) fn take_quant_workspace(&mut self) -> QuantWorkspace {
        let ws = self.quant_workspace.take().unwrap_or_default();
        self.bytes = self.bytes.saturating_sub(ws.capacity_bytes());
        ws
    }

    pub(crate) fn put_quant_workspace(&mut self, ws: QuantWorkspace) {
        let new_bytes = ws.capacity_bytes();
        if new_bytes == 0 || new_bytes > MAX_POOL_BYTES {
            return;
        }
        let old_bytes = self
            .quant_workspace
            .as_ref()
            .map_or(0, QuantWorkspace::capacity_bytes);
        if new_bytes > old_bytes
            && self
                .bytes
                .saturating_sub(old_bytes)
                .saturating_add(new_bytes)
                <= MAX_POOL_BYTES
        {
            self.bytes = self.bytes.saturating_sub(old_bytes) + new_bytes;
            self.quant_workspace = Some(ws);
        }
    }

    pub(crate) fn take_attn_workspace(&mut self) -> AttentionWorkspace {
        self.attn_workspaces.pop().unwrap_or_default()
    }

    pub(crate) fn put_attn_workspace(&mut self, ws: AttentionWorkspace) {
        if self.attn_workspaces.len() < MAX_ATTN_WORKSPACES && ws.scratch.capacity() > 0 {
            self.attn_workspaces.push(ws);
        }
    }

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

pub(crate) fn active_or_fallback_pool() -> Arc<Mutex<ArenaPool>> {
    crate::runtime::current_arena_pool().unwrap_or_else(fallback_pool)
}

pub struct ScratchVec {
    buffer: Vec<f32>,
    owner: Arc<Mutex<ArenaPool>>,
}

impl ScratchVec {
    /// Take a zeroed slice of `len` floats, reusing a pooled allocation from the active `WorkerGroup` when possible.
    pub fn zeroed(len: usize) -> Self {
        let owner = active_or_fallback_pool();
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
