//! Runtime ISA discovery, selection (`--isa {auto,avx2,avx-vnni,avx512f,avx512}`), and zero-cost SIMD traits.

pub mod float;
pub mod int8;

use crate::error::{Error, Result};
use std::fmt;
use std::str::FromStr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, Ordering};

/// User-requested ISA policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IsaChoice {
    #[default]
    Auto,
    Avx2,
    AvxVnni,
    /// AVX-512 FP32 kernels with the AVX2 INT8 kernels: the tier of a CPU that has AVX-512F but
    /// not AVX-512 VNNI. A CPU with VNNI can select it too.
    Avx512F,
    Avx512,
}

impl IsaChoice {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Avx2 => "avx2",
            Self::AvxVnni => "avx-vnni",
            Self::Avx512F => "avx512f",
            Self::Avx512 => "avx512",
        }
    }
}

impl fmt::Display for IsaChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for IsaChoice {
    type Err = String;

    fn from_str(raw: &str) -> std::result::Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "avx2" => Ok(Self::Avx2),
            "avx-vnni" | "avx_vnni" | "avxvnni" => Ok(Self::AvxVnni),
            "avx512f" => Ok(Self::Avx512F),
            "avx512" => Ok(Self::Avx512),
            other => Err(format!(
                "unsupported --isa {other:?}; expected auto, avx2, avx-vnni, avx512f, or avx512"
            )),
        }
    }
}

/// Concrete resolved ISA tier active for the process.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ActiveIsa {
    /// Uninitialized sentinel; resolved lazily as `Auto` on first query.
    Unset = 0,
    /// 256-bit AVX2 + FMA for both FP32 and INT8 (`vpabsb` + `vpsignb` + `vpmaddubsw`).
    Avx2 = 1,
    /// 512-bit AVX512F for FP32; AVX2/AVX-VNNI fallback for INT8 (CPUs with AVX512F without AVX512-VNNI).
    Avx512F = 2,
    /// 512-bit AVX512F for FP32 and AVX512-VNNI (`vpdpbusd`) for INT8.
    Avx512Vnni = 3,
    /// 256-bit AVX2 + FMA for FP32 and 256-bit VEX AVX-VNNI (`{vex} vpdpbusd`) for INT8.
    AvxVnni = 4,
}

impl ActiveIsa {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Unset => "auto",
            Self::Avx2 => "avx2",
            Self::AvxVnni => "avx_vnni",
            Self::Avx512F => "avx512f",
            Self::Avx512Vnni => "avx512_vnni",
        }
    }
}

static ACTIVE_ISA: AtomicU8 = AtomicU8::new(ActiveIsa::Unset as u8);
static EXPLICIT_AVX512_REQUESTED: AtomicU8 = AtomicU8::new(0);
static ISA_STATE: Mutex<IsaState> = Mutex::new(IsaState::new());

#[derive(Debug, Clone, Copy)]
struct CpuCaps {
    avx2_fma: bool,
    avx_vnni: bool,
    avx512f: bool,
    avx512_vnni: bool,
}

impl CpuCaps {
    fn host() -> Self {
        Self {
            avx2_fma: cpu_has_avx2_fma(),
            avx_vnni: cpu_has_avx_vnni(),
            avx512f: cpu_has_avx512f(),
            avx512_vnni: cpu_has_avx512_vnni(),
        }
    }
}

struct IsaState {
    active: ActiveIsa,
    explicit_avx512: bool,
    /// An engine was created: the tier stays for the rest of the process.
    locked: bool,
    /// Engine constructors that hold the tier while they load a model.
    pending: usize,
    /// The selection before the first pending constructor took the tier. It comes back if every
    /// pending constructor fails and no engine exists.
    before_pending: Option<(ActiveIsa, bool)>,
}

impl IsaState {
    const fn new() -> Self {
        Self {
            active: ActiveIsa::Unset,
            explicit_avx512: false,
            locked: false,
            pending: 0,
            before_pending: None,
        }
    }

    fn detect_auto(caps: CpuCaps) -> Result<ActiveIsa> {
        if caps.avx512_vnni {
            Ok(ActiveIsa::Avx512Vnni)
        } else if caps.avx512f {
            Ok(ActiveIsa::Avx512F)
        } else if caps.avx_vnni {
            Ok(ActiveIsa::AvxVnni)
        } else if caps.avx2_fma {
            Ok(ActiveIsa::Avx2)
        } else {
            Err(Error::new(
                "CPU does not support the minimum required x86-64 AVX2 + FMA instruction set",
            ))
        }
    }

    fn resolve(choice: IsaChoice, caps: CpuCaps) -> Result<(ActiveIsa, bool)> {
        match choice {
            IsaChoice::Auto => Ok((Self::detect_auto(caps)?, false)),
            IsaChoice::Avx2 => {
                if !caps.avx2_fma {
                    return Err(Error::new("CPU does not support AVX2 + FMA"));
                }
                Ok((ActiveIsa::Avx2, false))
            }
            IsaChoice::AvxVnni => {
                if !caps.avx_vnni {
                    return Err(Error::new(
                        "requested --isa avx-vnni, but this CPU does not support AVX-VNNI",
                    ));
                }
                Ok((ActiveIsa::AvxVnni, false))
            }
            IsaChoice::Avx512F => {
                if !caps.avx512f {
                    return Err(Error::new(
                        "requested --isa avx512f, but this CPU does not support AVX512F",
                    ));
                }
                Ok((ActiveIsa::Avx512F, false))
            }
            IsaChoice::Avx512 => {
                if !caps.avx512f {
                    return Err(Error::new(
                        "requested --isa avx512, but this CPU does not support AVX512F",
                    ));
                }
                let tier = if caps.avx512_vnni {
                    ActiveIsa::Avx512Vnni
                } else {
                    ActiveIsa::Avx512F
                };
                Ok((tier, true))
            }
        }
    }

    /// Select the tier for `choice`. With `hold`, the caller is an engine constructor: the tier
    /// cannot change until the caller ends the hold with [`Self::commit_hold`] or
    /// [`Self::release_hold`]. A model packs its weights for the tier that is active while it
    /// loads, so the hold starts before the load.
    fn apply(
        &mut self,
        choice: IsaChoice,
        keep_if_auto: bool,
        hold: bool,
        caps: CpuCaps,
    ) -> Result<ActiveIsa> {
        let before = (self.active, self.explicit_avx512);
        let fixed = self.locked || self.pending > 0;
        let resolved = if keep_if_auto && choice == IsaChoice::Auto {
            if self.active == ActiveIsa::Unset {
                let (resolved, _) = Self::resolve(IsaChoice::Auto, caps)?;
                self.active = resolved;
                self.explicit_avx512 = false;
            }
            self.active
        } else {
            let (resolved, explicit_avx512) = Self::resolve(choice, caps)?;
            if fixed {
                let current = if self.active == ActiveIsa::Unset {
                    let (auto, _) = Self::resolve(IsaChoice::Auto, caps)?;
                    self.active = auto;
                    auto
                } else {
                    self.active
                };
                if resolved != current {
                    let reason = if self.locked {
                        "after an engine has been created"
                    } else {
                        "while an engine is being created"
                    };
                    return Err(Error::invalid_input(format!(
                        "cannot change active ISA from {} to {} {reason}",
                        current.as_str(),
                        resolved.as_str()
                    )));
                }
                if explicit_avx512 {
                    self.explicit_avx512 = true;
                }
            } else {
                self.active = resolved;
                self.explicit_avx512 = explicit_avx512;
            }
            self.active
        };
        if hold {
            if !fixed {
                self.before_pending = Some(before);
            }
            self.pending += 1;
        }
        Ok(resolved)
    }

    /// The constructor that held the tier made an engine.
    fn commit_hold(&mut self) {
        self.pending -= 1;
        self.locked = true;
        self.before_pending = None;
    }

    /// The constructor that held the tier failed.
    fn release_hold(&mut self) {
        self.pending -= 1;
        if self.pending == 0
            && !self.locked
            && let Some((active, explicit_avx512)) = self.before_pending.take()
        {
            self.active = active;
            self.explicit_avx512 = explicit_avx512;
        }
    }
}

#[inline]
pub fn cpu_has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
pub fn cpu_has_avx_vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        cpu_has_avx2_fma() && is_x86_feature_detected!("avxvnni")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
pub fn cpu_has_avx512f() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        cpu_has_avx2_fma() && is_x86_feature_detected!("avx512f")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
pub fn cpu_has_avx512_vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        cpu_has_avx512f()
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vnni")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

fn publish_isa_state(state: &IsaState) {
    EXPLICIT_AVX512_REQUESTED.store(u8::from(state.explicit_avx512), Ordering::Relaxed);
    ACTIVE_ISA.store(state.active as u8, Ordering::Release);
}

/// Configure the process-wide ISA tier according to `choice`.
///
/// Can be called repeatedly before an engine locks the process-wide tier (for example in
/// sequential `picurate-cpu bench` sweeps). Once [`lock_isa`] has locked the tier, requests that
/// resolve to a different tier fail with [`crate::error::ErrorKind::InvalidInput`].
pub fn init_isa(choice: IsaChoice) -> Result<ActiveIsa> {
    let mut state = ISA_STATE.lock().unwrap_or_else(|e| e.into_inner());
    let resolved = state.apply(choice, false, false, CpuCaps::host())?;
    publish_isa_state(&state);
    Ok(resolved)
}

/// Hold on the process-wide ISA tier for one engine constructor, from [`lock_isa`].
///
/// [`IsaHold::commit`] locks the tier for the rest of the process. A hold that is dropped without
/// a commit belongs to a constructor that failed: it gives the tier back, and if no engine exists
/// and no other constructor holds the tier, the earlier selection is active again.
#[must_use = "commit the hold when the engine exists; a dropped hold releases the tier"]
pub struct IsaHold {
    isa: ActiveIsa,
    committed: bool,
}

impl IsaHold {
    pub fn isa(&self) -> ActiveIsa {
        self.isa
    }

    pub fn commit(mut self) {
        let mut state = ISA_STATE.lock().unwrap_or_else(|e| e.into_inner());
        state.commit_hold();
        publish_isa_state(&state);
        self.committed = true;
    }
}

impl Drop for IsaHold {
    fn drop(&mut self) {
        if !self.committed {
            let mut state = ISA_STATE.lock().unwrap_or_else(|e| e.into_inner());
            state.release_hold();
            publish_isa_state(&state);
        }
    }
}

/// Configure the process-wide ISA tier for an engine constructor (`IsaChoice::Auto` keeps any tier
/// already active) and hold it while the constructor runs. Later calls cannot change the tier
/// while the hold exists, and never again after [`IsaHold::commit`].
pub fn lock_isa(choice: IsaChoice) -> Result<IsaHold> {
    let mut state = ISA_STATE.lock().unwrap_or_else(|e| e.into_inner());
    let isa = state.apply(choice, true, true, CpuCaps::host())?;
    publish_isa_state(&state);
    Ok(IsaHold {
        isa,
        committed: false,
    })
}

/// Configure the process-wide ISA tier without locking it, keeping the active tier on `Auto`.
pub fn configure_isa_keep_auto(choice: IsaChoice) -> Result<ActiveIsa> {
    let mut state = ISA_STATE.lock().unwrap_or_else(|e| e.into_inner());
    let resolved = state.apply(choice, true, false, CpuCaps::host())?;
    publish_isa_state(&state);
    Ok(resolved)
}

/// Validate that the active ISA selection can run a model with `is_int8` weights.
pub fn validate_model_isa(is_int8: bool) -> Result<()> {
    let active = active_isa();
    if is_int8
        && EXPLICIT_AVX512_REQUESTED.load(Ordering::Relaxed) != 0
        && active != ActiveIsa::Avx512Vnni
    {
        return Err(Error::new(
            "requested --isa avx512 for W8A8 INT8 weights, but CPU lacks AVX512BW/AVX512-VNNI",
        ));
    }
    Ok(())
}

#[inline]
pub fn active_isa() -> ActiveIsa {
    #[cfg(test)]
    if let Some(isa) = THREAD_ISA.get() {
        return isa;
    }
    match ACTIVE_ISA.load(Ordering::Acquire) {
        1 => ActiveIsa::Avx2,
        2 => ActiveIsa::Avx512F,
        3 => ActiveIsa::Avx512Vnni,
        4 => ActiveIsa::AvxVnni,
        _ => {
            let mut state = ISA_STATE.lock().unwrap_or_else(|e| e.into_inner());
            let resolved = state
                .apply(IsaChoice::Auto, true, false, CpuCaps::host())
                .expect("AVX2 + FMA baseline CPU required");
            publish_isa_state(&state);
            resolved
        }
    }
}

#[inline]
pub fn use_avx512_fp32() -> bool {
    matches!(active_isa(), ActiveIsa::Avx512F | ActiveIsa::Avx512Vnni)
}

#[inline]
pub fn use_avx512_int8() -> bool {
    active_isa() == ActiveIsa::Avx512Vnni
}

#[inline]
pub fn use_avx_vnni_int8() -> bool {
    active_isa() == ActiveIsa::AvxVnni
}

#[cfg(test)]
thread_local! {
    /// Tier that kernel dispatch on this thread uses in place of the process-wide tier.
    static THREAD_ISA: std::cell::Cell<Option<ActiveIsa>> = const { std::cell::Cell::new(None) };
}

/// Run `f` once for each tier that the host CPU supports, with kernel dispatch pinned to that tier.
///
/// The tests of this crate share one process and run on parallel threads, so a test must not
/// change the process-wide tier. The pin is local to one thread. `f` runs on the only thread of
/// its own worker group, so every kernel that `f` calls sees the pin.
#[cfg(test)]
pub(crate) fn for_each_host_isa(f: impl Fn(ActiveIsa) + Send + Sync) {
    let mut tiers = vec![ActiveIsa::Avx2];
    if cpu_has_avx_vnni() {
        tiers.push(ActiveIsa::AvxVnni);
    }
    if cpu_has_avx512f() {
        tiers.push(ActiveIsa::Avx512F);
    }
    if cpu_has_avx512_vnni() {
        tiers.push(ActiveIsa::Avx512Vnni);
    }
    let groups = crate::runtime::build_worker_groups(1, 1).expect("one-thread worker group");
    for isa in tiers {
        groups[0].install(|| {
            THREAD_ISA.set(Some(isa));
            assert_eq!(active_isa(), isa);
            assert_eq!(crate::runtime::threads(), 1);
            f(isa);
            THREAD_ISA.set(None);
        });
    }
}

/// Run `f` on each tier of the host CPU, require the same bits from every tier and return them.
///
/// The engine promises that a result does not depend on the tier. A host with one tier makes no
/// comparison here: [`TierGolden`] covers such a host.
#[cfg(test)]
pub(crate) fn same_bits_on_host_tiers(
    what: &str,
    f: impl Fn() -> Vec<f32> + Send + Sync,
) -> Vec<u32> {
    let results = Mutex::new(Vec::new());
    for_each_host_isa(|isa| {
        let bits: Vec<u32> = f().iter().map(|v| v.to_bits()).collect();
        results
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((isa, bits));
    });
    let mut results = results.into_inner().unwrap_or_else(|e| e.into_inner());
    let (first_isa, first) = results.swap_remove(0);
    for (isa, bits) in &results {
        assert_eq!(
            first.len(),
            bits.len(),
            "{what}: output length differs between {} and {}",
            first_isa.as_str(),
            isa.as_str()
        );
        let differing = first.iter().zip(bits).filter(|(a, b)| a != b).count();
        assert_eq!(
            differing,
            0,
            "{what}: {differing} of {} values differ between {} and {}",
            first.len(),
            first_isa.as_str(),
            isa.as_str()
        );
    }
    first
}

/// Golden values of kernel results: one FNV-1a digest of the result bits for each name.
///
/// The golden values are the same on every tier and every host. A host with one tier therefore
/// finds a kernel change that makes its tier disagree with the other tiers. A database binding
/// names no tier and no engine version, so a digest that changes means that stored W8A8 vectors
/// no longer match new ones.
#[cfg(test)]
pub(crate) struct TierGolden {
    rows: Vec<(String, u64, u64)>,
}

#[cfg(test)]
impl TierGolden {
    pub(crate) fn new() -> Self {
        Self { rows: Vec::new() }
    }

    /// Record the digest of `bits` against the golden value `golden`.
    pub(crate) fn record(&mut self, what: &str, bits: &[u32], golden: u64) {
        let mut digest = 0xcbf2_9ce4_8422_2325u64;
        for byte in bits.iter().flat_map(|v| v.to_le_bytes()) {
            digest = (digest ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        self.rows.push((what.to_string(), digest, golden));
    }

    /// Run `f` on each tier of the host, require the same bits and record their digest.
    pub(crate) fn check(
        &mut self,
        what: &str,
        golden: u64,
        f: impl Fn() -> Vec<f32> + Send + Sync,
    ) {
        let bits = same_bits_on_host_tiers(what, f);
        self.record(what, &bits, golden);
    }

    /// Fail if a digest differs from its golden value, and name each one.
    pub(crate) fn finish(self) {
        let changed: Vec<String> = self
            .rows
            .iter()
            .filter(|(_, digest, golden)| digest != golden)
            .map(|(what, digest, golden)| {
                format!("{what}: digest {digest:#018x}, golden {golden:#018x}")
            })
            .collect();
        assert!(
            changed.is_empty(),
            "kernel results changed. If the change is intended, run the tests on an AVX-512 VNNI host \
             and on an AVX-VNNI host, then update the golden values:\n{}",
            changed.join("\n")
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ErrorKind;

    #[test]
    fn isa_state_locks_tier_and_keeps_explicit_choice_on_auto() {
        let caps = CpuCaps {
            avx2_fma: true,
            avx_vnni: false,
            avx512f: true,
            avx512_vnni: true,
        };
        let mut state = IsaState::new();

        // Before lock: explicit tier can switch freely, and auto with keep_if_auto keeps it.
        assert_eq!(
            state.apply(IsaChoice::Avx2, false, false, caps).unwrap(),
            ActiveIsa::Avx2
        );
        assert_eq!(
            state.apply(IsaChoice::Auto, true, false, caps).unwrap(),
            ActiveIsa::Avx2
        );
        assert_eq!(
            state.apply(IsaChoice::Avx512, false, false, caps).unwrap(),
            ActiveIsa::Avx512Vnni
        );

        // Lock to Avx2 (as the first engine constructor does when it succeeds).
        assert_eq!(
            state.apply(IsaChoice::Avx2, true, true, caps).unwrap(),
            ActiveIsa::Avx2
        );
        state.commit_hold();
        assert!(state.locked);

        // Subsequent engines with `auto` or the same tier keep `Avx2`.
        assert_eq!(
            state.apply(IsaChoice::Auto, true, true, caps).unwrap(),
            ActiveIsa::Avx2
        );
        state.commit_hold();
        assert_eq!(
            state.apply(IsaChoice::Avx2, true, true, caps).unwrap(),
            ActiveIsa::Avx2
        );
        state.commit_hold();

        // Requesting a different tier after locking fails with InvalidInput.
        let err = state
            .apply(IsaChoice::Avx512, true, true, caps)
            .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
        assert!(err.to_string().contains("cannot change active ISA"));

        // `init_isa(Auto)` on an AVX512 host also refuses to silently change a locked Avx2 tier.
        let auto_err = state
            .apply(IsaChoice::Auto, false, false, caps)
            .unwrap_err();
        assert_eq!(auto_err.kind(), ErrorKind::InvalidInput);
        assert_eq!(state.active, ActiveIsa::Avx2);
    }

    #[test]
    fn isa_state_gives_the_tier_back_when_every_holding_constructor_fails() {
        let caps = CpuCaps {
            avx2_fma: true,
            avx_vnni: false,
            avx512f: true,
            avx512_vnni: true,
        };

        // A failed first constructor leaves a fresh process without a selection.
        let mut state = IsaState::new();
        state.apply(IsaChoice::Avx2, true, true, caps).unwrap();
        state.release_hold();
        assert_eq!((state.active, state.locked), (ActiveIsa::Unset, false));

        // An earlier explicit selection comes back too.
        state.apply(IsaChoice::Avx512, false, false, caps).unwrap();
        assert_eq!(
            state.apply(IsaChoice::Avx2, true, true, caps).unwrap(),
            ActiveIsa::Avx2
        );

        // While a constructor loads its model, the tier is fixed for every other caller.
        let err = state
            .apply(IsaChoice::Avx512, true, true, caps)
            .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
        assert!(err.to_string().contains("while an engine is being created"));
        assert_eq!(
            state.apply(IsaChoice::Auto, true, true, caps).unwrap(),
            ActiveIsa::Avx2
        );

        // The first constructor fails: the second one still holds the tier.
        state.release_hold();
        assert_eq!(state.active, ActiveIsa::Avx2);
        assert!(state.apply(IsaChoice::Avx512, false, false, caps).is_err());

        // The second one fails too: nothing holds the tier, and the earlier selection is back.
        state.release_hold();
        assert_eq!(
            (state.active, state.explicit_avx512, state.locked),
            (ActiveIsa::Avx512Vnni, true, false)
        );

        // An engine exists: a later constructor that fails does not release the lock.
        state.apply(IsaChoice::Avx512, true, true, caps).unwrap();
        state.commit_hold();
        state.apply(IsaChoice::Auto, true, true, caps).unwrap();
        state.release_hold();
        assert_eq!((state.active, state.locked), (ActiveIsa::Avx512Vnni, true));
        assert!(state.apply(IsaChoice::Avx2, true, true, caps).is_err());
    }
}
