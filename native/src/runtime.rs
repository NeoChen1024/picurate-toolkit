//! Process-wide worker pool for the CPU engine.
//!
//! R5 starts with a small Rayon pool so row-partitioned linear GEMM can run on physical cores
//! without inventing a new task scheduler. Topology discovery and worker binding use `hwloc2`
//! (libhwloc), so SMT siblings and package topology are not guessed from sysfs paths.

use crate::error::{Error, Result};
use hwloc2::{CpuBindFlags, CpuSet, ObjectType, Topology};
use std::sync::OnceLock;

static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();

fn physical_core_cpus() -> Vec<Vec<u32>> {
    let Some(topology) = Topology::new() else {
        return Vec::new();
    };
    let cores = topology
        .objects_with_type(&ObjectType::Core)
        .unwrap_or_default();
    cores
        .into_iter()
        .filter_map(|core| {
            let cpuset = core.cpuset()?;
            let cpus: Vec<u32> = cpuset.into_iter().collect();
            (!cpus.is_empty()).then_some(cpus)
        })
        .collect()
}

fn bind_worker_to_core(cpus: &[u32]) {
    if cpus.is_empty() {
        return;
    }
    let Some(mut topology) = Topology::new() else {
        return;
    };
    let mut set = CpuSet::new();
    for &cpu in cpus {
        set.set(cpu);
    }
    // CPUBIND_THREAD binds only this worker thread; failure is non-fatal in restricted cpusets.
    let _ = topology.set_cpubind(set, CpuBindFlags::CPUBIND_THREAD);
}

/// Initialize the process pool once. `threads == 0` selects one logical CPU per physical core.
pub fn init(threads: usize) -> Result<()> {
    if POOL.get().is_some() {
        return Ok(());
    }
    let cores = physical_core_cpus();
    let count = if threads == 0 {
        cores.len().max(1)
    } else {
        threads
    };
    let worker_cores = cores.clone();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(count)
        .thread_name(|index| format!("picurate-worker-{index}"))
        .start_handler(move |index| {
            if let Some(cpus) = worker_cores.get(index % worker_cores.len().max(1)) {
                bind_worker_to_core(cpus);
            }
        })
        .build()
        .map_err(|error| Error::new(format!("build worker pool: {error}")))?;
    let _ = POOL.set(pool);
    Ok(())
}

pub fn threads() -> usize {
    POOL.get()
        .map(rayon::ThreadPool::current_num_threads)
        .unwrap_or(1)
}

pub fn install<F, R>(f: F) -> R
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    match POOL.get() {
        Some(pool) => pool.install(f),
        None => f(),
    }
}
