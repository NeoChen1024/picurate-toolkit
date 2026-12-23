//! Runtime ISA discovery, selection (`--isa {auto,avx2,avx-vnni,avx512}`), and zero-cost SIMD traits.

pub mod float;
pub mod int8;

use crate::error::{Error, Result};
use std::fmt;
use std::str::FromStr;
use std::sync::atomic::{AtomicU8, Ordering};

/// User-requested ISA policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IsaChoice {
    #[default]
    Auto,
    Avx2,
    AvxVnni,
    Avx512,
}

impl IsaChoice {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Avx2 => "avx2",
            Self::AvxVnni => "avx-vnni",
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
            "avx512" => Ok(Self::Avx512),
            other => Err(format!(
                "unsupported --isa {other:?}; expected auto, avx2, avx-vnni, or avx512"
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

fn detect_auto() -> Result<ActiveIsa> {
    if cpu_has_avx512_vnni() {
        Ok(ActiveIsa::Avx512Vnni)
    } else if cpu_has_avx512f() {
        Ok(ActiveIsa::Avx512F)
    } else if cpu_has_avx_vnni() {
        Ok(ActiveIsa::AvxVnni)
    } else if cpu_has_avx2_fma() {
        Ok(ActiveIsa::Avx2)
    } else {
        Err(Error::new(
            "CPU does not support the minimum required x86-64 AVX2 + FMA instruction set",
        ))
    }
}

/// Configure the process-wide ISA tier according to `choice`.
///
/// Can be called repeatedly (for example to compare `--isa avx2`, `--isa avx-vnni`, and `--isa avx512` in tests).
pub fn init_isa(choice: IsaChoice) -> Result<ActiveIsa> {
    let resolved = match choice {
        IsaChoice::Auto => {
            EXPLICIT_AVX512_REQUESTED.store(0, Ordering::Relaxed);
            detect_auto()?
        }
        IsaChoice::Avx2 => {
            if !cpu_has_avx2_fma() {
                return Err(Error::new("CPU does not support AVX2 + FMA"));
            }
            EXPLICIT_AVX512_REQUESTED.store(0, Ordering::Relaxed);
            ActiveIsa::Avx2
        }
        IsaChoice::AvxVnni => {
            if !cpu_has_avx_vnni() {
                return Err(Error::new(
                    "requested --isa avx-vnni, but this CPU does not support AVX-VNNI",
                ));
            }
            EXPLICIT_AVX512_REQUESTED.store(0, Ordering::Relaxed);
            ActiveIsa::AvxVnni
        }
        IsaChoice::Avx512 => {
            if !cpu_has_avx512f() {
                return Err(Error::new(
                    "requested --isa avx512, but this CPU does not support AVX512F",
                ));
            }
            EXPLICIT_AVX512_REQUESTED.store(1, Ordering::Relaxed);
            if cpu_has_avx512_vnni() {
                ActiveIsa::Avx512Vnni
            } else {
                ActiveIsa::Avx512F
            }
        }
    };
    ACTIVE_ISA.store(resolved as u8, Ordering::Relaxed);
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
    match ACTIVE_ISA.load(Ordering::Relaxed) {
        1 => ActiveIsa::Avx2,
        2 => ActiveIsa::Avx512F,
        3 => ActiveIsa::Avx512Vnni,
        4 => ActiveIsa::AvxVnni,
        _ => {
            let resolved = detect_auto().expect("AVX2 + FMA baseline CPU required");
            ACTIVE_ISA.store(resolved as u8, Ordering::Relaxed);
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
