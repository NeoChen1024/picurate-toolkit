//! Topology-aware worker groups and NUMA/CCD thread pinning for the CPU engine.
//!
//! Uses zero-dependency OS-native topology discovery and thread affinity:
//! - Linux: `/sys/devices/system/cpu` + `/sys/devices/system/node` (respecting `sched_getaffinity`)
//!   and `libc::sched_setaffinity`.
//! - Windows: `GetLogicalProcessorInformationEx` and `SetThreadGroupAffinity`.
//! - Other platforms: portable `available_parallelism` fallback without external C libraries.
//!
//! The threads of a group are not equally fast. A hybrid CPU has two core types, an SMT sibling
//! shares its core, and other processes take time from a core. A parallel region therefore makes
//! more tasks than threads, so that a fast thread takes more tasks than a slow thread:
//! - Code that divides work asks [`task_slots`] or [`task_rows`] for the task count, not
//!   [`threads`].
//! - Each parallel loop sets `with_max_len`. Rayon by default divides a loop into about one piece
//!   for each thread, and a thread does not give away a part of its piece.
//! - The job of a group starts on worker 0, which is bound to the first core. The cores of a
//!   group are in order from fast to slow, so the serial parts of the job run on a fast core.
//!
//! The task count and the thread that runs a task do not change the results.

use crate::arena::ArenaPool;
use crate::error::{Error, Result};
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

thread_local! {
    static ACTIVE_GROUP_THREADS: Cell<usize> = const { Cell::new(0) };
    static ACTIVE_GROUP_UID: Cell<Option<usize>> = const { Cell::new(None) };
    static ACTIVE_ARENA_POOL: RefCell<Option<Arc<Mutex<ArenaPool>>>> = const { RefCell::new(None) };
    static ACTIVE_CANCEL_SLOT: RefCell<Option<Arc<Mutex<Option<Arc<AtomicBool>>>>>> = const { RefCell::new(None) };
}

static GROUPS: OnceLock<Vec<Arc<WorkerGroup>>> = OnceLock::new();
static NEXT_GROUP_UID: AtomicUsize = AtomicUsize::new(1);

/// Tasks that a parallel region makes for each thread of its group.
const TASKS_PER_THREAD: usize = 8;
/// Smallest task of a loop over rows, in elements.
const MIN_TASK_ELEMS: usize = 8192;

#[derive(Debug, Clone)]
pub struct PhysicalCore {
    pub cpus: Vec<u32>,
    pub numa_node: u32,
    pub package: u32,
    pub l3_domain: u32,
    /// Speed class of the core type: `0` is the fastest type of the host.
    pub speed_rank: u32,
}

pub struct WorkerGroup {
    id: usize,
    uid: usize,
    numa_node: u32,
    l3_domain: Option<u32>,
    num_threads: usize,
    exec_lock: Mutex<()>,
    arena_pool: Arc<Mutex<ArenaPool>>,
    cancel_slot: Arc<Mutex<Option<Arc<AtomicBool>>>>,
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
    /// Top-level callers from outside this group are serialized so concurrent threads sharing an
    /// engine handle never inject overlapping forwards into the same Rayon pool; nested calls from
    /// inside this specific group (`uid`) run directly without re-locking. Nested calls across two
    /// different `WorkerGroup`s are not supported and panic immediately instead of risking ABBA
    /// deadlock. If the caller is a worker thread of a *foreign* (non-`WorkerGroup`) Rayon pool,
    /// the call hops across a non-Rayon scoped thread so waiting on `self.pool` never re-enters the
    /// caller pool's work-stealing loop while holding `exec_lock`.
    pub fn install<F, R>(&self, f: F) -> R
    where
        F: FnOnce() -> R + Send,
        R: Send,
    {
        let _ = &self.arena_pool;
        match ACTIVE_GROUP_UID.with(Cell::get) {
            Some(active_uid) if active_uid == self.uid => return self.pool.install(f),
            Some(active_uid) => panic!(
                "nested WorkerGroup::install across different worker groups is not supported (active group uid {active_uid}, target group uid {})",
                self.uid
            ),
            None => {}
        }
        let _guard = self.exec_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.run_locked(f)
    }

    /// Execute `f` inside this worker group while installing a cooperative cancellation flag that
    /// model layer loops test via [`check_aborted`].
    pub fn install_cancellable<F, R>(&self, cancel_flag: Arc<AtomicBool>, f: F) -> R
    where
        F: FnOnce() -> R + Send,
        R: Send,
    {
        struct CancelGuard<'a>(&'a Mutex<Option<Arc<AtomicBool>>>);
        impl Drop for CancelGuard<'_> {
            fn drop(&mut self) {
                *self.0.lock().unwrap_or_else(|e| e.into_inner()) = None;
            }
        }

        match ACTIVE_GROUP_UID.with(Cell::get) {
            Some(active_uid) if active_uid == self.uid => return self.pool.install(f),
            Some(active_uid) => panic!(
                "nested WorkerGroup::install_cancellable across different worker groups is not supported (active group uid {active_uid}, target group uid {})",
                self.uid
            ),
            None => {}
        }
        let _guard = self.exec_lock.lock().unwrap_or_else(|e| e.into_inner());
        *self.cancel_slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(cancel_flag);
        let _cancel_guard = CancelGuard(&self.cancel_slot);
        self.run_locked(f)
    }

    fn run_locked<F, R>(&self, f: F) -> R
    where
        F: FnOnce() -> R + Send,
        R: Send,
    {
        if rayon::current_thread_index().is_some() {
            return std::thread::scope(|s| {
                let handle = s.spawn(|| self.run_on_first_worker(f));
                match handle.join() {
                    Ok(val) => val,
                    Err(payload) => std::panic::resume_unwind(payload),
                }
            });
        }
        self.run_on_first_worker(f)
    }

    /// Run `f` on worker 0 and let the other workers take its parallel tasks.
    ///
    /// `ThreadPool::install` gives the job to a worker that Rayon selects, which can be a worker
    /// on a slow core. That worker then runs every serial part of the job.
    fn run_on_first_worker<F, R>(&self, f: F) -> R
    where
        F: FnOnce() -> R + Send,
        R: Send,
    {
        let job = Mutex::new(Some(f));
        let result = Mutex::new(None);
        self.pool.broadcast(|context| {
            if context.index() != 0 {
                return;
            }
            let job = job.lock().unwrap_or_else(|e| e.into_inner()).take();
            if let Some(job) = job {
                let value = job();
                *result.lock().unwrap_or_else(|e| e.into_inner()) = Some(value);
            }
        });
        result
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
            .expect("worker 0 ran the job")
    }
}

pub(crate) fn current_arena_pool() -> Option<Arc<Mutex<ArenaPool>>> {
    ACTIVE_ARENA_POOL.with(|cell| cell.borrow().as_ref().map(Arc::clone))
}

/// Return `Err(Error::cancelled)` if the active `WorkerGroup` job has been marked abandoned.
#[inline]
pub fn check_aborted() -> Result<()> {
    let aborted = ACTIVE_CANCEL_SLOT.with(|cell| {
        let borrow = cell.borrow();
        let Some(slot) = borrow.as_ref() else {
            return false;
        };
        slot.lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
    });
    if aborted {
        Err(Error::cancelled("inference cancelled"))
    } else {
        Ok(())
    }
}

#[cfg(target_os = "linux")]
mod platform {
    use super::PhysicalCore;
    use std::collections::{BTreeMap, BTreeSet};
    use std::fs;
    use std::path::Path;

    fn parse_cpu_list(raw: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for token in raw.trim().split(',') {
            let token = token.trim();
            if token.is_empty() {
                continue;
            }
            if let Some((start, end)) = token.split_once('-') {
                if let (Ok(lo), Ok(hi)) = (start.trim().parse::<u32>(), end.trim().parse::<u32>()) {
                    if lo <= hi {
                        out.extend(lo..=hi);
                    }
                }
            } else if let Ok(cpu) = token.parse::<u32>() {
                out.push(cpu);
            }
        }
        out
    }

    fn read_u32_file(path: &Path) -> Option<u32> {
        fs::read_to_string(path).ok()?.trim().parse::<u32>().ok()
    }

    fn process_allowed_cpus() -> Option<BTreeSet<u32>> {
        let mut set = std::mem::MaybeUninit::<libc::cpu_set_t>::zeroed();
        let rc = unsafe {
            libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), set.as_mut_ptr())
        };
        if rc != 0 {
            return None;
        }
        let set = unsafe { set.assume_init() };
        let mut allowed = BTreeSet::new();
        for cpu in 0..(libc::CPU_SETSIZE as usize) {
            if unsafe { libc::CPU_ISSET(cpu, &set) } {
                allowed.insert(cpu as u32);
            }
        }
        if allowed.is_empty() {
            None
        } else {
            Some(allowed)
        }
    }

    /// CPUs of the efficiency cores of a hybrid Intel CPU. The kernel lists them as the CPUs of
    /// the `cpu_atom` PMU. The set is empty on a host with one core type.
    ///
    /// `cpu_capacity` is not a substitute: a hybrid host can report the same capacity for both
    /// core types.
    fn efficiency_core_cpus() -> BTreeSet<u32> {
        fs::read_to_string("/sys/devices/cpu_atom/cpus")
            .map(|raw| parse_cpu_list(&raw).into_iter().collect())
            .unwrap_or_default()
    }

    fn discover_numa_nodes() -> BTreeMap<u32, u32> {
        let mut map = BTreeMap::new();
        let Ok(entries) = fs::read_dir("/sys/devices/system/node") else {
            return map;
        };
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else {
                continue;
            };
            let Some(id_str) = name_str.strip_prefix("node") else {
                continue;
            };
            let Ok(node_id) = id_str.parse::<u32>() else {
                continue;
            };
            let cpulist_path = entry.path().join("cpulist");
            if let Ok(raw) = fs::read_to_string(cpulist_path) {
                for cpu in parse_cpu_list(&raw) {
                    map.insert(cpu, node_id);
                }
            }
        }
        map
    }

    fn read_l3_key(cpu_dir: &Path, package: u32) -> (u32, u32) {
        let cache_dir = cpu_dir.join("cache");
        let Ok(entries) = fs::read_dir(&cache_dir) else {
            return (0, package);
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if read_u32_file(&path.join("level")) != Some(3) {
                continue;
            }
            if let Ok(shared_raw) = fs::read_to_string(path.join("shared_cpu_list")) {
                if let Some(first_cpu) = parse_cpu_list(&shared_raw).into_iter().min() {
                    return (1, first_cpu);
                }
            }
            if let Some(cache_id) = read_u32_file(&path.join("id")) {
                return (2, cache_id);
            }
        }
        (0, package)
    }

    pub fn discover_physical_cores() -> Vec<PhysicalCore> {
        let online_raw = match fs::read_to_string("/sys/devices/system/cpu/online") {
            Ok(s) => s,
            Err(_) => return Vec::new(),
        };
        let online: BTreeSet<u32> = parse_cpu_list(&online_raw).into_iter().collect();
        if online.is_empty() {
            return Vec::new();
        }
        let allowed = match process_allowed_cpus() {
            Some(mask) => online.intersection(&mask).copied().collect::<BTreeSet<_>>(),
            None => online,
        };
        if allowed.is_empty() {
            return Vec::new();
        }

        let numa_map = discover_numa_nodes();
        let slow_cpus = efficiency_core_cpus();
        let mut seen_cores: BTreeSet<u32> = BTreeSet::new();
        let mut l3_key_to_domain: BTreeMap<(u32, u32, u32), u32> = BTreeMap::new();
        let mut out = Vec::new();

        for &cpu in &allowed {
            let cpu_dir = Path::new("/sys/devices/system/cpu").join(format!("cpu{cpu}"));
            let topo_dir = cpu_dir.join("topology");
            let siblings_raw = fs::read_to_string(topo_dir.join("core_cpus_list"))
                .or_else(|_| fs::read_to_string(topo_dir.join("thread_siblings_list")));
            let mut cpus: Vec<u32> = match siblings_raw {
                Ok(raw) => parse_cpu_list(&raw)
                    .into_iter()
                    .filter(|c| allowed.contains(c))
                    .collect(),
                Err(_) => vec![cpu],
            };
            cpus.sort_unstable();
            cpus.dedup();
            if cpus.is_empty() {
                cpus.push(cpu);
            }
            let core_key = cpus[0];
            if !seen_cores.insert(core_key) {
                continue;
            }

            let numa_node = numa_map.get(&core_key).copied().unwrap_or(0);
            let package = read_u32_file(&topo_dir.join("physical_package_id")).unwrap_or(0);
            let (l3_kind, l3_tag) = read_l3_key(&cpu_dir, package);
            let next_domain = l3_key_to_domain.len() as u32;
            let l3_domain = *l3_key_to_domain
                .entry((numa_node, l3_kind, l3_tag))
                .or_insert(next_domain);

            let speed_rank = u32::from(slow_cpus.contains(&core_key));
            out.push(PhysicalCore {
                cpus,
                numa_node,
                package,
                l3_domain,
                speed_rank,
            });
        }

        out.sort_by_key(|c| (c.numa_node, c.package, c.l3_domain, c.speed_rank, c.cpus[0]));
        out
    }

    pub fn bind_worker_to_core(cpus: &[u32]) {
        if cpus.is_empty() {
            return;
        }
        let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        unsafe {
            libc::CPU_ZERO(&mut set);
            let mut added = false;
            for &cpu in cpus {
                if (cpu as usize) < (libc::CPU_SETSIZE as usize) {
                    libc::CPU_SET(cpu as usize, &mut set);
                    added = true;
                }
            }
            if added {
                // Non-fatal in restricted containers or cpusets.
                let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
            }
        }
    }
}

#[cfg(target_os = "windows")]
mod platform {
    use super::PhysicalCore;
    use std::collections::BTreeMap;
    use windows_sys::Win32::System::SystemInformation::{
        GROUP_AFFINITY, GetLogicalProcessorInformationEx, RelationAll, RelationCache,
        RelationNumaNode, RelationProcessorCore, RelationProcessorPackage,
        SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
    };
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadGroupAffinity};

    fn mask_to_cpus(group: u16, mask: usize) -> Vec<u32> {
        let mut out = Vec::new();
        let bits = usize::BITS as usize;
        for bit in 0..bits {
            if (mask & (1usize << bit)) != 0 {
                out.push((group as u32) * 64 + (bit as u32));
            }
        }
        out
    }

    pub fn discover_physical_cores() -> Vec<PhysicalCore> {
        let mut len: u32 = 0;
        unsafe {
            GetLogicalProcessorInformationEx(RelationAll, std::ptr::null_mut(), &mut len);
        }
        if len == 0 {
            return Vec::new();
        }
        let mut buf = vec![0u8; len as usize];
        let ok = unsafe {
            GetLogicalProcessorInformationEx(
                RelationAll,
                buf.as_mut_ptr() as *mut SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
                &mut len,
            )
        };
        if ok == 0 {
            return Vec::new();
        }

        let mut raw_cores: Vec<Vec<u32>> = Vec::new();
        let mut numa_map: BTreeMap<u32, u32> = BTreeMap::new();
        let mut package_map: BTreeMap<u32, u32> = BTreeMap::new();
        let mut l3_map: BTreeMap<u32, u32> = BTreeMap::new();
        let mut next_package = 0u32;
        let mut next_l3 = 0u32;

        let mut offset = 0usize;
        let total = len as usize;
        while offset + std::mem::size_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>() <= total {
            let info = unsafe {
                &*(buf.as_ptr().add(offset) as *const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)
            };
            let size = info.Size as usize;
            if size == 0 || offset + size > total {
                break;
            }
            #[allow(non_upper_case_globals)]
            match info.Relationship {
                RelationProcessorCore => {
                    let proc = unsafe { &info.Anonymous.Processor };
                    let count = proc.GroupCount as usize;
                    let mut cpus = Vec::new();
                    for i in 0..count {
                        let gm = unsafe { *proc.GroupMask.as_ptr().add(i) };
                        cpus.extend(mask_to_cpus(gm.Group, gm.Mask));
                    }
                    if !cpus.is_empty() {
                        cpus.sort_unstable();
                        raw_cores.push(cpus);
                    }
                }
                RelationNumaNode => {
                    let node = unsafe { &info.Anonymous.NumaNode };
                    let gm = unsafe { node.Anonymous.GroupMask };
                    for cpu in mask_to_cpus(gm.Group, gm.Mask) {
                        numa_map.insert(cpu, node.NodeNumber);
                    }
                }
                RelationProcessorPackage => {
                    let proc = unsafe { &info.Anonymous.Processor };
                    let count = proc.GroupCount as usize;
                    let pkg_id = next_package;
                    next_package += 1;
                    for i in 0..count {
                        let gm = unsafe { *proc.GroupMask.as_ptr().add(i) };
                        for cpu in mask_to_cpus(gm.Group, gm.Mask) {
                            package_map.insert(cpu, pkg_id);
                        }
                    }
                }
                RelationCache => {
                    let cache = unsafe { &info.Anonymous.Cache };
                    if cache.Level == 3 {
                        let l3_id = next_l3;
                        next_l3 += 1;
                        let gm = unsafe { cache.Anonymous.GroupMask };
                        for cpu in mask_to_cpus(gm.Group, gm.Mask) {
                            l3_map.insert(cpu, l3_id);
                        }
                    }
                }
                _ => {}
            }
            offset += size;
        }

        let mut out: Vec<PhysicalCore> = raw_cores
            .into_iter()
            .map(|cpus| {
                let first = cpus[0];
                let numa_node = numa_map.get(&first).copied().unwrap_or(0);
                let package = package_map.get(&first).copied().unwrap_or(0);
                let l3_domain = l3_map.get(&first).copied().unwrap_or(package);
                PhysicalCore {
                    cpus,
                    numa_node,
                    package,
                    l3_domain,
                    speed_rank: 0,
                }
            })
            .collect();
        out.sort_by_key(|c| (c.numa_node, c.package, c.l3_domain, c.cpus[0]));
        out
    }

    pub fn bind_worker_to_core(cpus: &[u32]) {
        let Some(&first) = cpus.first() else {
            return;
        };
        let group = (first / 64) as u16;
        let mut mask = 0usize;
        for &cpu in cpus {
            if (cpu / 64) as u16 == group {
                let bit = (cpu % 64) as usize;
                if bit < (usize::BITS as usize) {
                    mask |= 1usize << bit;
                }
            }
        }
        if mask != 0 {
            let affinity = GROUP_AFFINITY {
                Mask: mask,
                Group: group,
                Reserved: [0; 3],
            };
            unsafe {
                let _ = SetThreadGroupAffinity(GetCurrentThread(), &affinity, std::ptr::null_mut());
            }
        }
    }
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
mod platform {
    use super::PhysicalCore;

    pub fn discover_physical_cores() -> Vec<PhysicalCore> {
        Vec::new()
    }

    pub fn bind_worker_to_core(_cpus: &[u32]) {}
}

pub fn discover_physical_cores() -> Vec<PhysicalCore> {
    platform::discover_physical_cores()
}

fn bind_worker_to_core(cpus: &[u32]) {
    platform::bind_worker_to_core(cpus);
}

fn build_one_group(
    id: usize,
    assigned_cores: Vec<PhysicalCore>,
    num_threads: usize,
) -> Result<Arc<WorkerGroup>> {
    let uid = NEXT_GROUP_UID.fetch_add(1, Ordering::Relaxed);
    let count = num_threads.max(1);
    let numa_node = assigned_cores.first().map_or(0, |c| c.numa_node);
    let first_l3 = assigned_cores.first().map(|c| c.l3_domain);
    let same_l3 = first_l3.filter(|&d| assigned_cores.iter().all(|c| c.l3_domain == d));
    let arena_pool = Arc::new(Mutex::new(ArenaPool::default()));
    let cancel_slot = Arc::new(Mutex::new(None));
    let worker_arena = Arc::clone(&arena_pool);
    let worker_cancel = Arc::clone(&cancel_slot);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(count)
        .thread_name(move |index| format!("picurate-g{id}-w{index}"))
        .start_handler(move |index| {
            ACTIVE_GROUP_THREADS.with(|cell| cell.set(count));
            ACTIVE_GROUP_UID.with(|cell| cell.set(Some(uid)));
            ACTIVE_ARENA_POOL.with(|cell| {
                *cell.borrow_mut() = Some(Arc::clone(&worker_arena));
            });
            ACTIVE_CANCEL_SLOT.with(|cell| {
                *cell.borrow_mut() = Some(Arc::clone(&worker_cancel));
            });
            if !assigned_cores.is_empty() {
                let core = &assigned_cores[index % assigned_cores.len()];
                bind_worker_to_core(&core.cpus);
            }
        })
        .build()
        .map_err(|error| Error::new(format!("build worker group {id}: {error}")))?;
    Ok(Arc::new(WorkerGroup {
        id,
        uid,
        numa_node,
        l3_domain: same_l3,
        num_threads: count,
        exec_lock: Mutex::new(()),
        arena_pool,
        cancel_slot,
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

/// Task count that a parallel region of the active `WorkerGroup` aims for.
#[inline]
pub fn task_slots() -> usize {
    threads() * TASKS_PER_THREAD
}

/// Row count of one task for a loop over `rows` rows of `dim` elements.
#[inline]
pub fn task_rows(rows: usize, dim: usize) -> usize {
    let by_slots = rows.div_ceil(task_slots());
    let by_size = MIN_TASK_ELEMS.div_ceil(dim.max(1));
    by_slots.max(by_size).clamp(1, rows.max(1))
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

/// Run `f` in a group of one thread and in a group of four threads, and require the same bits.
///
/// The engine promises that the task count and the thread that runs a task do not change a result.
#[cfg(test)]
pub(crate) fn same_bits_in_one_thread_and_in_a_group(
    what: &str,
    f: impl Fn() -> Vec<f32> + Send + Sync,
) {
    let run = |thread_count: usize| -> Vec<u32> {
        let groups = build_worker_groups(thread_count, 1).expect("worker group");
        groups[0].install(|| {
            assert_eq!(threads(), thread_count);
            f().iter().map(|v| v.to_bits()).collect()
        })
    };
    let serial = run(1);
    let parallel = run(4);
    assert_eq!(serial.len(), parallel.len(), "{what}: output length");
    let differing = serial.iter().zip(&parallel).filter(|(a, b)| a != b).count();
    assert_eq!(
        differing,
        0,
        "{what}: {differing} of {} values differ between one thread and four threads",
        serial.len()
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;

    #[test]
    fn foreign_rayon_pool_and_same_group_nested_install_do_not_deadlock() {
        let groups_a = build_worker_groups(2, 1).unwrap();
        let groups_b = build_worker_groups(2, 1).unwrap();
        assert_eq!(groups_a[0].id(), 0);
        assert_eq!(groups_b[0].id(), 0);
        assert_ne!(groups_a[0].uid, groups_b[0].uid);

        let foreign = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let target = Arc::clone(&groups_a[0]);
        let sum: usize = foreign.install(|| {
            (0..32usize)
                .into_par_iter()
                .map(|i| {
                    let local_arr = [i, i + 1, i + 2, i + 3];
                    target.install(|| local_arr.par_iter().copied().sum::<usize>())
                })
                .sum()
        });
        assert_eq!(sum, (0..32usize).map(|i| 4 * i + 6).sum::<usize>());

        // Same-group nested install runs directly without re-locking.
        let nested_sum: usize = groups_a[0]
            .install(|| groups_a[0].install(|| (0..16usize).into_par_iter().sum::<usize>()));
        assert_eq!(nested_sum, (0..16usize).sum::<usize>());
    }

    #[test]
    #[should_panic(expected = "across different worker groups")]
    fn cross_group_nested_install_panics() {
        let groups_a = build_worker_groups(2, 1).unwrap();
        let groups_b = build_worker_groups(2, 1).unwrap();
        groups_a[0].install(|| {
            groups_b[0].install(|| 1usize);
        });
    }

    #[test]
    #[should_panic(expected = "across different worker groups")]
    fn cross_group_nested_install_cancellable_panics() {
        let groups_a = build_worker_groups(2, 1).unwrap();
        let groups_b = build_worker_groups(2, 1).unwrap();
        let flag = Arc::new(AtomicBool::new(false));
        groups_a[0].install(|| {
            groups_b[0].install_cancellable(Arc::clone(&flag), || 1usize);
        });
    }

    #[test]
    fn cancellable_install_trips_check_aborted_and_clears_afterward() {
        let groups = build_worker_groups(2, 1).unwrap();
        let flag = Arc::new(AtomicBool::new(false));
        let ok_res = groups[0].install_cancellable(Arc::clone(&flag), || check_aborted());
        assert!(ok_res.is_ok());

        flag.store(true, Ordering::Release);
        let err_res = groups[0].install_cancellable(Arc::clone(&flag), || check_aborted());
        assert_eq!(
            err_res.unwrap_err().kind(),
            crate::error::ErrorKind::Cancelled
        );

        // Subsequent plain `install` must not inherit the old cancelled flag.
        let after_res = groups[0].install(|| check_aborted());
        assert!(after_res.is_ok());
    }
}
