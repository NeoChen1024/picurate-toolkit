//! Standard model directory loader (`config.json`, `tokenizer.json`, `model.safetensors`).
//!
//! All 2-D linear weights are pre-packed offline by `native/tools/pack_model.py` into 16-column
//! panels (`<name>.fp32_packed` with shape `[out/16, in, 16]` or `<name>.int8_packed` with shape
//! `[out/16, in/4, 16, 4]`). Both file-backed `mmap` and THP-backed RAM loading expose zero-copy
//! immutable slices directly from `model.safetensors` with no runtime mutation.

use crate::error::{Error, Result};
use crate::memory::HugeBuffer;
use crate::simd::ActiveIsa;
use memmap2::Mmap;
use safetensors::Dtype;
use safetensors::tensor::{Metadata, SafeTensors, TensorInfo};
use serde::Deserialize;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const PACKED_FORMAT: &str = "picurate-packed-v1";

/// Pre-packed W8A8 INT8 linear weight (`[out/16, in/4, 16, 4]`), shared by AVX2 and AVX512-VNNI.
#[derive(Clone, Copy)]
pub struct Int8LinearWeight<'a> {
    pub packed: &'a [i8],
    pub scales: &'a [f32],
    pub colsums: &'a [f32],
    /// Optional runtime activation SmoothQuant scale (`None` when folded into Pre-Norm or identity).
    pub smooth_inv: Option<&'a [f32]>,
    pub out_dim: usize,
    pub in_dim: usize,
}

/// Pre-packed linear weight slice borrowed from `model.safetensors`.
#[derive(Clone, Copy)]
pub enum LinearWeight<'a> {
    /// FP32 panels in `[out_dim / 16, in_dim, 16]` layout.
    Fp32Packed(&'a [f32]),
    /// W8A8 INT8 panels in `[out_dim / 16, in_dim / 4, 16, 4]` layout.
    Int8Packed(Int8LinearWeight<'a>),
}

/// Precision token of a database binding: `native-fp32`, or `native-w8a8+<tier>` for a W8A8 model.
///
/// Rounding to INT8 turns last-bit FP32 differences between ISA tiers into whole quantization steps, so W8A8
/// vectors of one input are only comparable inside one tier. FP32 vectors agree across tiers to rounding error.
pub fn native_dtype_name(precision: &str, isa: ActiveIsa) -> String {
    if precision == "w8a8" {
        format!("native-w8a8+{}", isa.as_str())
    } else {
        format!("native-{precision}")
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelMetadata {
    pub format: u32,
    pub model: String,
    #[serde(default = "default_precision")]
    pub precision: String,
    #[serde(default)]
    pub repo: Option<String>,
    #[serde(default)]
    pub revision: Option<String>,
    #[serde(default)]
    pub config: serde_json::Value,
    #[serde(default)]
    pub extra: serde_json::Value,
}

fn default_precision() -> String {
    "fp32".to_owned()
}

enum WeightBacking {
    Mmap(Mmap),
    Ram(HugeBuffer),
}

impl WeightBacking {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Mmap(mmap) => &mmap[..],
            Self::Ram(ram) => ram.as_slice(),
        }
    }
}

/// Validated byte span inside `WeightBacking`'s tensor data region.
#[derive(Clone, Copy, Debug)]
pub struct TensorSpan {
    start: usize,
    end: usize,
}

#[derive(Clone, Copy, Debug)]
pub enum LinearSpan {
    Fp32Packed {
        packed: TensorSpan,
        out_dim: usize,
        in_dim: usize,
    },
    Int8Packed {
        packed: TensorSpan,
        scales: TensorSpan,
        colsums: TensorSpan,
        smooth_inv: Option<TensorSpan>,
        out_dim: usize,
        in_dim: usize,
    },
}

struct Inner {
    dir: PathBuf,
    backing: WeightBacking,
    data_offset: usize,
    st_meta: Metadata,
    metadata: ModelMetadata,
}

/// Loaded model directory owning its backing weight buffer (`mmap` or 2 MiB THP RAM).
///
/// Cloning `ModelDir` shares the underlying `Arc` without copying weights.
#[derive(Clone)]
pub struct ModelDir {
    inner: Arc<Inner>,
}

impl ModelDir {
    fn from_backing(dir: &Path, backing: WeightBacking) -> Result<Self> {
        let config_path = dir.join("config.json");
        let config_bytes = fs::read(&config_path)
            .map_err(|error| Error::new(format!("read {}: {error}", config_path.display())))?;
        let metadata: ModelMetadata = serde_json::from_slice(&config_bytes)
            .map_err(|error| Error::new(format!("parse {}: {error}", config_path.display())))?;
        if metadata.format != 1 {
            return Err(Error::new(format!(
                "{}: unsupported model config format {}",
                config_path.display(),
                metadata.format
            )));
        }

        let bytes = backing.as_slice();
        let (header_size, st_meta) = SafeTensors::read_metadata(bytes).map_err(|error| {
            Error::new(format!(
                "parse {}/model.safetensors: {error}",
                dir.display()
            ))
        })?;
        if let Some(st_header_meta) = st_meta.metadata() {
            if let Some(fmt) = st_header_meta.get("format") {
                if fmt != PACKED_FORMAT {
                    return Err(Error::new(format!(
                        "{}/model.safetensors: unsupported packed format {fmt:?}, expected {PACKED_FORMAT:?}",
                        dir.display()
                    )));
                }
            }
        }
        let data_offset = 8usize
            .checked_add(header_size)
            .ok_or_else(|| Error::new("safetensors header offset overflow"))?;

        Ok(Self {
            inner: Arc::new(Inner {
                dir: dir.to_path_buf(),
                backing,
                data_offset,
                st_meta,
                metadata,
            }),
        })
    }

    /// Map `<dir>/model.safetensors` read-only with `mmap` and parse `config.json`.
    pub fn open(dir: &Path) -> Result<Self> {
        let weights_path = dir.join("model.safetensors");
        let file = File::open(&weights_path)
            .map_err(|error| Error::new(format!("open {}: {error}", weights_path.display())))?;
        let mmap = unsafe { Mmap::map(&file)? };
        Self::from_backing(dir, WeightBacking::Mmap(mmap))
    }

    /// Eagerly read `<dir>/model.safetensors` into a 2 MiB-aligned THP RAM buffer.
    pub fn load_ram(dir: &Path) -> Result<Self> {
        let weights_path = dir.join("model.safetensors");
        let ram = HugeBuffer::read_file(&weights_path)
            .map_err(|error| Error::new(format!("load {}: {error}", weights_path.display())))?;
        Self::from_backing(dir, WeightBacking::Ram(ram))
    }

    pub fn dir(&self) -> &Path {
        &self.inner.dir
    }

    pub fn tokenizer_path(&self) -> PathBuf {
        self.inner.dir.join("tokenizer.json")
    }

    pub fn metadata(&self) -> &ModelMetadata {
        &self.inner.metadata
    }

    pub fn is_w8a8_quantized(&self) -> bool {
        self.inner.metadata.precision == "w8a8"
            || self
                .inner
                .metadata
                .extra
                .get("quantization")
                .is_some_and(|value| !value.is_null())
    }

    fn tensor_info(&self, name: &str) -> Result<&TensorInfo> {
        self.inner
            .st_meta
            .tensors()
            .get(name)
            .copied()
            .ok_or_else(|| Error::new(format!("missing tensor {name:?} in model.safetensors")))
    }

    /// Validate a tensor's dtype and shape once, returning a lightweight [`TensorSpan`].
    pub fn span_exact(
        &self,
        name: &str,
        expected_shape: &[usize],
        expected_dtype: Dtype,
    ) -> Result<TensorSpan> {
        let info = self.tensor_info(name)?;
        if info.dtype != expected_dtype || info.shape != expected_shape {
            return Err(Error::new(format!(
                "tensor {name}: dtype/shape {:?}/{:?} != expected {:?}/{:?}",
                info.dtype, info.shape, expected_dtype, expected_shape
            )));
        }
        let start = self
            .inner
            .data_offset
            .checked_add(info.data_offsets.0)
            .ok_or_else(|| Error::new(format!("tensor {name}: start offset overflow")))?;
        let end = self
            .inner
            .data_offset
            .checked_add(info.data_offsets.1)
            .ok_or_else(|| Error::new(format!("tensor {name}: end offset overflow")))?;
        let bytes = self.inner.backing.as_slice();
        if start > end || end > bytes.len() {
            return Err(Error::new(format!("tensor {name}: span out of bounds")));
        }
        let align = match expected_dtype {
            Dtype::F32 => align_of::<f32>(),
            Dtype::I8 | Dtype::U8 => 1,
            _ => 1,
        };
        if (bytes.as_ptr() as usize + start) % align != 0 {
            return Err(Error::new(format!(
                "tensor {name}: byte offset {start} is not {align}-byte aligned"
            )));
        }
        Ok(TensorSpan { start, end })
    }

    pub fn f32_span(&self, name: &str, expected_shape: &[usize]) -> Result<TensorSpan> {
        self.span_exact(name, expected_shape, Dtype::F32)
    }

    /// Read a scalar (`[]` or `[1]`) `F32` tensor value directly at model load time.
    pub fn f32_scalar(&self, name: &str) -> Result<f32> {
        let info = self.tensor_info(name)?;
        let is_scalar = info.shape.is_empty() || info.shape == [1];
        if info.dtype != Dtype::F32 || !is_scalar {
            return Err(Error::new(format!(
                "scalar tensor {name}: dtype/shape {:?}/{:?} != F32 scalar",
                info.dtype, info.shape
            )));
        }
        let span = self.span_exact(name, &info.shape, Dtype::F32)?;
        Ok(self.f32_slice(span)[0])
    }

    /// Validate a pre-packed 2-D linear weight (`[out_dim, in_dim]`), returning a [`LinearSpan`].
    pub fn linear_span(&self, name: &str, out_dim: usize, in_dim: usize) -> Result<LinearSpan> {
        if out_dim == 0 || out_dim % 16 != 0 {
            return Err(Error::new(format!(
                "linear tensor {name}: out_dim {out_dim} must be a positive multiple of 16"
            )));
        }
        let int8_name = format!("{name}.int8_packed");
        if self
            .inner
            .st_meta
            .tensors()
            .contains_key(int8_name.as_str())
        {
            if in_dim == 0 || in_dim % 4 != 0 {
                return Err(Error::new(format!(
                    "INT8 tensor {name}: in_dim {in_dim} must be a positive multiple of 4"
                )));
            }
            let packed =
                self.span_exact(&int8_name, &[out_dim / 16, in_dim / 4, 16, 4], Dtype::I8)?;
            let scales = self.f32_span(&format!("{name}.weight_scale"), &[out_dim])?;
            let colsums = self.f32_span(&format!("{name}.weight_colsum"), &[out_dim])?;
            let smooth_name = format!("{name}.smooth_inv");
            let smooth_inv = if self
                .inner
                .st_meta
                .tensors()
                .contains_key(smooth_name.as_str())
            {
                Some(self.f32_span(&smooth_name, &[in_dim])?)
            } else {
                None
            };
            return Ok(LinearSpan::Int8Packed {
                packed,
                scales,
                colsums,
                smooth_inv,
                out_dim,
                in_dim,
            });
        }
        let fp32_name = format!("{name}.fp32_packed");
        let packed = self.f32_span(&fp32_name, &[out_dim / 16, in_dim, 16])?;
        Ok(LinearSpan::Fp32Packed {
            packed,
            out_dim,
            in_dim,
        })
    }

    /// Slice an FP32 packed linear span along output rows at 16-row panel boundaries
    /// (used for SigLIP2 MAP pool's concatenated `in_proj_weight` `[3*H, H]` -> `Q` `[H, H]` + `KV` `[2*H, H]`).
    pub fn slice_fp32_linear_span(
        span: LinearSpan,
        row_offset: usize,
        rows: usize,
    ) -> Result<LinearSpan> {
        let LinearSpan::Fp32Packed {
            packed,
            out_dim,
            in_dim,
        } = span
        else {
            return Err(Error::new(
                "cannot row-slice an INT8 linear span without separate scales",
            ));
        };
        if row_offset % 16 != 0 || rows % 16 != 0 || row_offset + rows > out_dim {
            return Err(Error::new(
                "packed linear row slice must align to 16-row panels",
            ));
        }
        let bytes_per_row = in_dim * size_of::<f32>();
        let start = packed.start + row_offset * bytes_per_row;
        let end = start + rows * bytes_per_row;
        Ok(LinearSpan::Fp32Packed {
            packed: TensorSpan { start, end },
            out_dim: rows,
            in_dim,
        })
    }

    #[inline]
    pub fn f32_slice(&self, span: TensorSpan) -> &[f32] {
        let raw = &self.inner.backing.as_slice()[span.start..span.end];
        bytemuck::cast_slice(raw)
    }

    #[inline]
    pub fn i8_slice(&self, span: TensorSpan) -> &[i8] {
        let raw = &self.inner.backing.as_slice()[span.start..span.end];
        bytemuck::cast_slice(raw)
    }

    #[inline]
    pub fn linear_weight(&self, span: LinearSpan) -> LinearWeight<'_> {
        match span {
            LinearSpan::Fp32Packed { packed, .. } => {
                LinearWeight::Fp32Packed(self.f32_slice(packed))
            }
            LinearSpan::Int8Packed {
                packed,
                scales,
                colsums,
                smooth_inv,
                out_dim,
                in_dim,
            } => LinearWeight::Int8Packed(Int8LinearWeight {
                packed: self.i8_slice(packed),
                scales: self.f32_slice(scales),
                colsums: self.f32_slice(colsums),
                smooth_inv: smooth_inv.map(|s| self.f32_slice(s)),
                out_dim,
                in_dim,
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::native_dtype_name;
    use crate::simd::ActiveIsa;

    #[test]
    fn w8a8_binding_token_names_the_tier_and_fp32_does_not() {
        assert_eq!(
            native_dtype_name("fp32", ActiveIsa::Avx512Vnni),
            "native-fp32"
        );
        assert_eq!(native_dtype_name("fp32", ActiveIsa::Avx2), "native-fp32");
        let tiers = [
            ActiveIsa::Avx2,
            ActiveIsa::AvxVnni,
            ActiveIsa::Avx512F,
            ActiveIsa::Avx512Vnni,
        ];
        let tokens: Vec<String> = tiers
            .iter()
            .map(|t| native_dtype_name("w8a8", *t))
            .collect();
        assert_eq!(tokens[0], "native-w8a8+avx2");
        assert_eq!(tokens[3], "native-w8a8+avx512_vnni");
        for (i, a) in tokens.iter().enumerate() {
            for b in &tokens[i + 1..] {
                assert_ne!(a, b);
            }
        }
    }
}
