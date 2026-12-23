//! Topology-aware worker groups and NUMA/CCD thread pinning for the CPU engine.
//!
//! Topology discovery and worker binding use `hwloc2` (libhwloc), grouping physical cores by
//! `(numa_node, package, l3_domain)` so multi-socket Xeon/EPYC and multi-CCD Ryzen hosts can run
//! isolated per-domain Rayon pools with NUMA-local first-touched 2 MiB THP weight replicas.

use crate::error::{Error, Result};
use hwloc2::{CpuBindFlags, CpuSet, ObjectType, Topology, TopologyObject};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

thread_local! {
    static ACTIVE_GROUP_THREADS: Cell<usize> = const { Cell::new(0) };
}

static GROUPS: OnceLock<Vec<Arc<WorkerGroup>>> = OnceLock::new();

#[derive(Debug, Clone)]
pub struct PhysicalCore {
    pub cpus: Vec<u32>,
    pub numa_node: u32,
    pub package: u32,
    pub l3_domain: u32,
}

pub struct WorkerGroup {
    id: usize,
    numa_node: u32,
    l3_domain: Option<u32>,
    num_threads: usize,
    pool: rayon::ThreadPool,
}

impl WorkerGroup {
    pub fn id(&self) -> usize {
        self.id
    }

    pub fn numa_node(&self) -> u32 {
        self.numa_node
    }

    pub fn l3_domain(&self) -> Option<u32> {
        self.l3_domain
    }

    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Execute `f` inside this worker group's pinned Rayon thread pool.
    ///
    /// Calling `ModelDir::load_ram` inside `group.install(|| ...)` guarantees that Linux
    /// first-touch page faults (`MADV_HUGEPAGE` + `MADV_POPULATE_WRITE`) allocate physical 2 MiB
    /// Transparent Huge Pages on `self.numa_node`.
    pub fn install<F, R>(&self, f: F) -> R
    where
        F: FnOnce() -> R + Send,
        R: Send,
    {
        self.pool.install(f)
    }
}

fn ancestor_index(obj: &TopologyObject, target: ObjectType) -> Option<u32> {
    let mut cur = obj.parent();
    while let Some(parent) = cur {
        if parent.object_type() == target {
            return Some(parent.logical_index());
        }
        cur = parent.parent();
    }
    None
}

pub fn discover_physical_cores() -> Vec<PhysicalCore> {
    let Some(topology) = Topology::new() else {
        return Vec::new();
    };
    let cores = topology
        .objects_with_type(&ObjectType::Core)
        .unwrap_or_default();
    let mut out: Vec<PhysicalCore> = cores
        .into_iter()
        .filter_map(|core| {
            let cpuset = core.cpuset()?;
            let cpus: Vec<u32> = cpuset.into_iter().collect();
            if cpus.is_empty() {
                return None;
            }
            let numa_node = core
                .nodeset()
                .and_then(|ns| ns.into_iter().next())
                .unwrap_or(0);
            let package = ancestor_index(core, ObjectType::Package).unwrap_or(0);
            let l3_domain = ancestor_index(core, ObjectType::L3Cache).unwrap_or(package);
            Some(PhysicalCore {
                cpus,
                numa_node,
                package,
                l3_domain,
            })
        })
        .collect();
    out.sort_by_key(|c| (c.numa_node, c.package, c.l3_domain, c.cpus[0]));
    out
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

fn build_one_group(
    id: usize,
    assigned_cores: Vec<PhysicalCore>,
    num_threads: usize,
) -> Result<Arc<WorkerGroup>> {
    let count = num_threads.max(1);
    let numa_node = assigned_cores.first().map_or(0, |c| c.numa_node);
    let first_l3 = assigned_cores.first().map(|c| c.l3_domain);
    let same_l3 = first_l3.filter(|&d| assigned_cores.iter().all(|c| c.l3_domain == d));
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(count)
        .thread_name(move |index| format!("picurate-g{id}-w{index}"))
        .start_handler(move |index| {
            ACTIVE_GROUP_THREADS.with(|cell| cell.set(count));
            if !assigned_cores.is_empty() {
                let core = &assigned_cores[index % assigned_cores.len()];
                bind_worker_to_core(&core.cpus);
            }
        })
        .build()
        .map_err(|error| Error::new(format!("build worker group {id}: {error}")))?;
    Ok(Arc::new(WorkerGroup {
        id,
        numa_node,
        l3_domain: same_l3,
        num_threads: count,
        pool,
    }))
}

/// Build `WorkerGroup` pools for the given `total_threads` (`0` = all physical cores) and
/// `requested_groups` (`0` = auto-partition by `(numa_node, l3_domain)` when `total_threads == 0`,
/// otherwise `requested_groups` balanced locality slices).
pub fn build_worker_groups(
    total_threads: usize,
    requested_groups: usize,
) -> Result<Vec<Arc<WorkerGroup>>> {
    let cores = discover_physical_cores();
    if cores.is_empty() {
        let fallback_total = if total_threads == 0 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        } else {
            total_threads
        };
        let n_groups = if requested_groups == 0 {
            1
        } else {
            requested_groups.min(fallback_total).max(1)
        };
        let mut out = Vec::with_capacity(n_groups);
        for gid in 0..n_groups {
            let lo = gid * fallback_total / n_groups;
            let hi = (gid + 1) * fallback_total / n_groups;
            out.push(build_one_group(gid, Vec::new(), (hi - lo).max(1))?);
        }
        return Ok(out);
    }

    if requested_groups == 0 && total_threads == 0 {
        let mut buckets: BTreeMap<(u32, u32), Vec<PhysicalCore>> = BTreeMap::new();
        for core in cores {
            buckets
                .entry((core.numa_node, core.l3_domain))
                .or_default()
                .push(core);
        }
        let mut out = Vec::with_capacity(buckets.len());
        for (gid, (_key, bucket_cores)) in buckets.into_iter().enumerate() {
            let n = bucket_cores.len();
            out.push(build_one_group(gid, bucket_cores, n)?);
        }
        return Ok(out);
    }

    let total = if total_threads == 0 {
        cores.len()
    } else {
        total_threads
    };
    let expanded: Vec<PhysicalCore> = (0..total).map(|i| cores[i % cores.len()].clone()).collect();
    let n_groups = if requested_groups == 0 {
        1
    } else {
        requested_groups.min(total).max(1)
    };
    let mut out = Vec::with_capacity(n_groups);
    for gid in 0..n_groups {
        let lo = gid * total / n_groups;
        let hi = (gid + 1) * total / n_groups;
        let slice = expanded[lo..hi].to_vec();
        let n = slice.len();
        out.push(build_one_group(gid, slice, n)?);
    }
    Ok(out)
}

/// Initialize a single default process worker group (`requested_groups = 1`) for CLI commands.
pub fn init(threads: usize) -> Result<()> {
    let _ = init_groups(threads, 1)?;
    Ok(())
}

/// Initialize one or more topology-aware worker groups (`requested_groups == 0` selects `auto`).
pub fn init_groups(threads: usize, requested_groups: usize) -> Result<&'static [Arc<WorkerGroup>]> {
    if let Some(existing) = GROUPS.get() {
        return Ok(existing.as_slice());
    }
    let groups = build_worker_groups(threads, requested_groups)?;
    let _ = GROUPS.set(groups);
    Ok(GROUPS.get().expect("GROUPS initialized").as_slice())
}

pub fn groups() -> &'static [Arc<WorkerGroup>] {
    GROUPS.get().map_or(&[], Vec::as_slice)
}

/// Active thread count of the enclosing `WorkerGroup` (or group 0 when called from outside).
#[inline]
pub fn threads() -> usize {
    let local = ACTIVE_GROUP_THREADS.with(Cell::get);
    if local > 0 {
        return local;
    }
    GROUPS
        .get()
        .and_then(|g| g.first())
        .map_or(1, |wg| wg.num_threads())
}

/// Run `f` inside the enclosing `WorkerGroup` if already on one, otherwise on group 0.
#[inline]
pub fn install<F, R>(f: F) -> R
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    if ACTIVE_GROUP_THREADS.with(Cell::get) > 0 {
        return f();
    }
    match GROUPS.get().and_then(|g| g.first()) {
        Some(wg) => wg.install(f),
        None => f(),
    }
}
