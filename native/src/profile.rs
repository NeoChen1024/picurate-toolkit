//! Optional process-wide phase timing enabled with `PICURATE_CPU_PROFILE=1`.
//!
//! The default path performs one relaxed atomic load per profiled call; enabled runs accumulate
//! nanoseconds into a small fixed table and print one summary to stderr when the process exits.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, OnceLock};
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
#[repr(usize)]
pub enum Phase {
    Linear = 0,
    AttentionScores = 1,
    AttentionSoftmax = 2,
    AttentionValues = 3,
    RmsNorm = 4,
    LayerNorm = 5,
    Gelu = 6,
    LinearPack = 7,
    Quantization = 8,
    Rope = 9,
    Residual = 10,
    Preprocess = 11,
    AttentionQuant = 12,
}

const PHASE_COUNT: usize = 13;
const PHASE_NAMES: [&str; PHASE_COUNT] = [
    "linear",
    "attn_scores",
    "attn_softmax",
    "attn_values",
    "rms_norm",
    "layer_norm",
    "gelu",
    "linear_pack",
    "quantize",
    "rope",
    "residual",
    "preprocess",
    "attn_quant",
];
static NANOS: [AtomicU64; PHASE_COUNT] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];
static START: OnceLock<Instant> = OnceLock::new();

static ENABLED: LazyLock<bool> = LazyLock::new(|| {
    std::env::var_os("PICURATE_CPU_PROFILE").is_some_and(|value| value != "0" && !value.is_empty())
});

fn enabled() -> bool {
    *ENABLED
}

pub fn start() {
    if enabled() {
        let _ = START.get_or_init(Instant::now);
    }
}

pub struct Scope {
    phase: usize,
    start: Option<Instant>,
}

impl Scope {
    #[inline]
    pub fn new(phase: Phase) -> Self {
        Self {
            phase: phase as usize,
            start: enabled().then(Instant::now),
        }
    }
}

impl Drop for Scope {
    #[inline]
    fn drop(&mut self) {
        if let Some(start) = self.start {
            let elapsed = start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
            NANOS[self.phase].fetch_add(elapsed, Ordering::Relaxed);
        }
    }
}

#[inline]
pub fn scope(phase: Phase) -> Scope {
    Scope::new(phase)
}

pub fn report() {
    if !enabled() {
        return;
    }
    let total = START.get().map_or(Duration::ZERO, |start| start.elapsed());
    let total_ns = total.as_nanos().max(1);
    let mut tracked = 0u64;
    eprintln!("profile total {:.3} ms", total.as_secs_f64() * 1000.0);
    for (index, name) in PHASE_NAMES.iter().enumerate() {
        let nanos = NANOS[index].load(Ordering::Relaxed);
        tracked = tracked.saturating_add(nanos);
        eprintln!(
            "profile {name:>10}: {:9.3} ms ({:5.1}%)",
            nanos as f64 / 1e6,
            nanos as f64 * 100.0 / total_ns as f64
        );
    }
    let untracked = (total_ns as u64).saturating_sub(tracked);
    eprintln!(
        "profile {:>10}: {:9.3} ms ({:5.1}%)",
        "untracked",
        untracked as f64 / 1e6,
        untracked as f64 * 100.0 / total_ns as f64
    );
}
