//! Image decoding and the two models' official preprocessing paths.
//!
//! EmbeddingGemma 2 preprocessing matches the Torchvision v2 uint8 resize used by the official processor:
//! bicubic antialiasing with PyTorch's 16-bit fixed-point weights, two passes with uint8 intermediate values.
//! SigLIP2 NaFlex preprocessing matches the repository's PIL path: bilinear antialiasing with Pillow's 22-bit
//! fixed-point weights and Pillow's pass ordering.

use crate::error::{Error, Result};
use rayon::prelude::*;

pub const GEMMA_PATCH: usize = 16;
pub const GEMMA_POOLING: usize = 3;
pub const GEMMA_SOFT_TOKEN_BUDGETS: [usize; 5] = [70, 140, 280, 560, 1120];
pub const SIGLIP_PATCH: usize = 16;
pub const DEFAULT_SIGLIP_SEQ_LEN: usize = 1024;
const PILLOW_PRECISION_BITS: u32 = 22;

#[derive(Debug, Clone)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

impl RgbImage {
    pub fn new(width: usize, height: usize, rgb: Vec<u8>) -> Result<Self> {
        if width == 0 || height == 0 || rgb.len() != width * height * 3 {
            return Err(Error::new(format!(
                "invalid RGB image shape {width}x{height} with {} bytes",
                rgb.len()
            )));
        }
        Ok(Self { width, height, rgb })
    }
}

/// Decode an encoded image into RGB8 with a defensive pixel-count cap.
pub fn decode_image(bytes: &[u8], max_pixels: usize) -> Result<RgbImage> {
    let _profile = crate::profile::scope(crate::profile::Phase::Preprocess);
    if bytes.is_empty() {
        return Err(Error::new("image data is empty"));
    }
    let decoded = image::load_from_memory(bytes)
        .map_err(|error| Error::new(format!("decode image: {error}")))?;
    let width = decoded.width() as usize;
    let height = decoded.height() as usize;
    if width == 0 || height == 0 {
        return Err(Error::new("decoded image has zero dimension"));
    }
    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| Error::new("decoded image dimensions overflow"))?;
    if pixels > max_pixels {
        return Err(Error::new(format!(
            "decoded image has {pixels} pixels, exceeding limit {max_pixels}"
        )));
    }
    let rgb = decoded.to_rgb8().into_raw();
    RgbImage::new(width, height, rgb)
}

fn pillow_bilinear_filter(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 { 1.0 - x } else { 0.0 }
}

struct PillowAxisPlan {
    ksize: usize,
    xmin: Vec<usize>,
    xsize: Vec<usize>,
    coeffs: Vec<i64>,
}

fn pillow_axis_plan(in_size: usize, out_size: usize) -> Result<PillowAxisPlan> {
    if in_size == 0 || out_size == 0 {
        return Err(Error::new("image resize dimension must be positive"));
    }
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = filterscale;
    let ksize = (support.ceil() as usize) * 2 + 1;
    let inv_filterscale = 1.0 / filterscale;
    let mut xmin_vec = Vec::with_capacity(out_size);
    let mut xsize_vec = Vec::with_capacity(out_size);
    let mut coeffs = vec![0i64; out_size * ksize];
    for i in 0..out_size {
        let center = (i as f64 + 0.5) * scale;
        let raw_xmin = (center - support + 0.5) as i64;
        let xmin = raw_xmin.max(0).min(in_size as i64) as usize;
        let raw_xmax = (center + support + 0.5) as i64;
        let xmax = raw_xmax.max(0).min(in_size as i64) as usize;
        let xsize = xmax.saturating_sub(xmin).min(ksize);
        let mut weights = vec![0.0f64; xsize];
        let mut total = 0.0f64;
        for (j, weight) in weights.iter_mut().enumerate() {
            let w =
                pillow_bilinear_filter((j as f64 + xmin as f64 - center + 0.5) * inv_filterscale);
            *weight = w;
            total += w;
        }
        if total != 0.0 {
            for weight in &mut weights {
                *weight /= total;
            }
        }
        for (j, &weight) in weights.iter().enumerate() {
            let scaled = weight * f64::from(1u32 << PILLOW_PRECISION_BITS);
            let quantized = if scaled < 0.0 {
                (-0.5 + scaled) as i64
            } else {
                (0.5 + scaled) as i64
            };
            coeffs[i * ksize + j] = quantized;
        }
        xmin_vec.push(xmin);
        xsize_vec.push(xsize);
    }
    Ok(PillowAxisPlan {
        ksize,
        xmin: xmin_vec,
        xsize: xsize_vec,
        coeffs,
    })
}

fn pillow_horizontal_row(src_row: &[u8], dst_row: &mut [u8], out_w: usize, plan: &PillowAxisPlan) {
    let round = 1i64 << (PILLOW_PRECISION_BITS - 1);
    for x in 0..out_w {
        let coeff_row = &plan.coeffs[x * plan.ksize..(x + 1) * plan.ksize];
        let xmin = plan.xmin[x];
        let xsize = plan.xsize[x];
        let mut sums = [round; 3];
        for j in 0..xsize {
            let weight = coeff_row[j];
            let pixel = &src_row[(xmin + j) * 3..(xmin + j) * 3 + 3];
            for c in 0..3 {
                sums[c] += i64::from(pixel[c]) * weight;
            }
        }
        for c in 0..3 {
            dst_row[x * 3 + c] = (sums[c] >> PILLOW_PRECISION_BITS).clamp(0, 255) as u8;
        }
    }
}

fn pillow_vertical_row(
    src: &[u8],
    width: usize,
    y: usize,
    dst_row: &mut [u8],
    plan: &PillowAxisPlan,
) {
    let round = 1i64 << (PILLOW_PRECISION_BITS - 1);
    let coeff_row = &plan.coeffs[y * plan.ksize..(y + 1) * plan.ksize];
    let ymin = plan.xmin[y];
    let ysize = plan.xsize[y];
    for x in 0..width {
        let mut sums = [round; 3];
        for j in 0..ysize {
            let weight = coeff_row[j];
            let start = ((ymin + j) * width + x) * 3;
            for c in 0..3 {
                sums[c] += i64::from(src[start + c]) * weight;
            }
        }
        let out_start = x * 3;
        for c in 0..3 {
            dst_row[out_start + c] = (sums[c] >> PILLOW_PRECISION_BITS).clamp(0, 255) as u8;
        }
    }
}

fn pillow_pass_horizontal(
    src: &[u8],
    in_w: usize,
    in_h: usize,
    out_w: usize,
    plan: &PillowAxisPlan,
) -> Vec<u8> {
    let mut dst = vec![0u8; out_w * in_h * 3];
    let row_bytes = out_w * 3;
    if crate::runtime::threads() > 1 && in_h * row_bytes >= 65_536 && in_h >= 4 {
        crate::runtime::install(|| {
            dst.par_chunks_mut(row_bytes)
                .enumerate()
                .for_each(|(y, dst_row)| {
                    let src_row = &src[y * in_w * 3..(y + 1) * in_w * 3];
                    pillow_horizontal_row(src_row, dst_row, out_w, plan);
                });
        });
    } else {
        for (y, dst_row) in dst.chunks_exact_mut(row_bytes).enumerate() {
            let src_row = &src[y * in_w * 3..(y + 1) * in_w * 3];
            pillow_horizontal_row(src_row, dst_row, out_w, plan);
        }
    }
    dst
}

fn pillow_pass_vertical(src: &[u8], width: usize, out_h: usize, plan: &PillowAxisPlan) -> Vec<u8> {
    let mut dst = vec![0u8; width * out_h * 3];
    let row_bytes = width * 3;
    if crate::runtime::threads() > 1 && out_h * row_bytes >= 65_536 && out_h >= 4 {
        crate::runtime::install(|| {
            dst.par_chunks_mut(row_bytes)
                .enumerate()
                .for_each(|(y, dst_row)| {
                    pillow_vertical_row(src, width, y, dst_row, plan);
                });
        });
    } else {
        for (y, dst_row) in dst.chunks_exact_mut(row_bytes).enumerate() {
            pillow_vertical_row(src, width, y, dst_row, plan);
        }
    }
    dst
}

fn resize_u8_pillow(image: &RgbImage, out_w: usize, out_h: usize) -> Result<RgbImage> {
    if out_w == 0 || out_h == 0 {
        return Err(Error::new("target image dimension must be positive"));
    }
    let in_w = image.width;
    let in_h = image.height;
    let need_h = out_w != in_w;
    let need_v = out_h != in_h;
    if !need_h && !need_v {
        return Ok(image.clone());
    }
    // Pillow runs the vertical pass first when height is downscaled by more than twice the width reduction.
    let horizontal_first = !((in_h as i64 - out_h as i64) > 0
        && (in_h as i64 - out_h as i64) > (in_w as i64 - out_w as i64) * 2);
    let mut current = image.rgb.clone();
    let mut current_w = in_w;
    let mut current_h = in_h;
    if horizontal_first {
        if need_h {
            let plan = pillow_axis_plan(current_w, out_w)?;
            current = pillow_pass_horizontal(&current, current_w, current_h, out_w, &plan);
            current_w = out_w;
        }
        if need_v {
            let plan = pillow_axis_plan(current_h, out_h)?;
            current = pillow_pass_vertical(&current, current_w, out_h, &plan);
            current_h = out_h;
        }
    } else {
        if need_v {
            let plan = pillow_axis_plan(current_h, out_h)?;
            current = pillow_pass_vertical(&current, current_w, out_h, &plan);
            current_h = out_h;
        }
        if need_h {
            let plan = pillow_axis_plan(current_w, out_w)?;
            current = pillow_pass_horizontal(&current, current_w, current_h, out_w, &plan);
            current_w = out_w;
        }
    }
    RgbImage::new(current_w, current_h, current)
}

fn torch_bicubic_filter(x: f64) -> f64 {
    let x = x.abs();
    let a = -0.5;
    if x < 1.0 {
        ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a
    } else {
        0.0
    }
}

struct TorchAxisPlan {
    xmin: Vec<usize>,
    xsize: Vec<usize>,
    weights: Vec<i64>,
    max_size: usize,
    precision: u32,
}

fn torch_axis_plan(in_size: usize, out_size: usize) -> Result<TorchAxisPlan> {
    if in_size == 0 || out_size == 0 {
        return Err(Error::new("image resize dimension must be positive"));
    }
    let scale = in_size as f64 / out_size as f64;
    let support = if scale >= 1.0 { 2.0 * scale } else { 2.0 };
    let max_size = (support.ceil() as usize) * 2 + 1;
    let invscale = if scale >= 1.0 { 1.0 / scale } else { 1.0 };
    let mut xmin_vec = Vec::with_capacity(out_size);
    let mut xsize_vec = Vec::with_capacity(out_size);
    let mut weights = vec![0.0f64; out_size * max_size];
    let mut wt_max = 0.0f64;
    for i in 0..out_size {
        let center = scale * (i as f64 + 0.5);
        let xmin_raw = (center - support + 0.5) as i64;
        let xmin = xmin_raw.max(0).min(in_size as i64) as usize;
        let xmax_raw = (center + support + 0.5) as i64;
        let xmax = xmax_raw.max(0).min(in_size as i64) as usize;
        let xsize = xmax.saturating_sub(xmin).min(max_size);
        let row = &mut weights[i * max_size..(i + 1) * max_size];
        let mut total = 0.0f64;
        for (j, weight) in row.iter_mut().take(xsize).enumerate() {
            let w = torch_bicubic_filter((j as f64 + xmin as f64 - center + 0.5) * invscale);
            *weight = w;
            total += w;
        }
        if total != 0.0 {
            for weight in row.iter_mut().take(xsize) {
                *weight /= total;
                wt_max = wt_max.max(*weight);
            }
        }
        xmin_vec.push(xmin);
        xsize_vec.push(xsize);
    }
    let mut precision = 0u32;
    while precision < 22 {
        let next = (0.5 + wt_max * f64::from(1u32 << (precision + 1))) as i64;
        if next >= (1 << 15) {
            break;
        }
        precision += 1;
    }
    let precision = precision.max(1);
    let scale_int = 1i64 << precision;
    let mut int_weights = vec![0i64; weights.len()];
    for (dst, &w) in int_weights.iter_mut().zip(weights.iter()) {
        let v = w * scale_int as f64;
        *dst = if v < 0.0 {
            (-0.5 + v) as i64
        } else {
            (0.5 + v) as i64
        };
    }
    Ok(TorchAxisPlan {
        xmin: xmin_vec,
        xsize: xsize_vec,
        weights: int_weights,
        max_size,
        precision,
    })
}

fn torch_horizontal_row(src_row: &[u8], dst_row: &mut [u8], out_w: usize, plan: &TorchAxisPlan) {
    let round = 1i64 << (plan.precision - 1);
    for x in 0..out_w {
        let coeffs = &plan.weights[x * plan.max_size..(x + 1) * plan.max_size];
        let xmin = plan.xmin[x];
        let xsize = plan.xsize[x];
        let mut sums = [round; 3];
        for j in 0..xsize {
            let weight = coeffs[j];
            let pixel = &src_row[(xmin + j) * 3..(xmin + j) * 3 + 3];
            for c in 0..3 {
                sums[c] += i64::from(pixel[c]) * weight;
            }
        }
        for c in 0..3 {
            dst_row[x * 3 + c] = (sums[c] >> plan.precision).clamp(0, 255) as u8;
        }
    }
}

fn torch_vertical_row(
    src: &[u8],
    width: usize,
    y: usize,
    dst_row: &mut [u8],
    plan: &TorchAxisPlan,
) {
    let round = 1i64 << (plan.precision - 1);
    let coeffs = &plan.weights[y * plan.max_size..(y + 1) * plan.max_size];
    let ymin = plan.xmin[y];
    let ysize = plan.xsize[y];
    for x in 0..width {
        let mut sums = [round; 3];
        for j in 0..ysize {
            let weight = coeffs[j];
            let start = ((ymin + j) * width + x) * 3;
            for c in 0..3 {
                sums[c] += i64::from(src[start + c]) * weight;
            }
        }
        let out_start = x * 3;
        for c in 0..3 {
            dst_row[out_start + c] = (sums[c] >> plan.precision).clamp(0, 255) as u8;
        }
    }
}

fn torch_pass_horizontal(
    src: &[u8],
    in_w: usize,
    in_h: usize,
    out_w: usize,
    plan: &TorchAxisPlan,
) -> Vec<u8> {
    let mut dst = vec![0u8; out_w * in_h * 3];
    let row_bytes = out_w * 3;
    if crate::runtime::threads() > 1 && in_h * row_bytes >= 65_536 && in_h >= 4 {
        crate::runtime::install(|| {
            dst.par_chunks_mut(row_bytes)
                .enumerate()
                .for_each(|(y, dst_row)| {
                    let src_row = &src[y * in_w * 3..(y + 1) * in_w * 3];
                    torch_horizontal_row(src_row, dst_row, out_w, plan);
                });
        });
    } else {
        for (y, dst_row) in dst.chunks_exact_mut(row_bytes).enumerate() {
            let src_row = &src[y * in_w * 3..(y + 1) * in_w * 3];
            torch_horizontal_row(src_row, dst_row, out_w, plan);
        }
    }
    dst
}

fn torch_pass_vertical(src: &[u8], width: usize, out_h: usize, plan: &TorchAxisPlan) -> Vec<u8> {
    let mut dst = vec![0u8; width * out_h * 3];
    let row_bytes = width * 3;
    if crate::runtime::threads() > 1 && out_h * row_bytes >= 65_536 && out_h >= 4 {
        crate::runtime::install(|| {
            dst.par_chunks_mut(row_bytes)
                .enumerate()
                .for_each(|(y, dst_row)| {
                    torch_vertical_row(src, width, y, dst_row, plan);
                });
        });
    } else {
        for (y, dst_row) in dst.chunks_exact_mut(row_bytes).enumerate() {
            torch_vertical_row(src, width, y, dst_row, plan);
        }
    }
    dst
}

fn resize_u8_torch_bicubic(image: &RgbImage, out_w: usize, out_h: usize) -> Result<RgbImage> {
    if out_w == 0 || out_h == 0 {
        return Err(Error::new("target image dimension must be positive"));
    }
    let in_w = image.width;
    let in_h = image.height;
    if out_w == in_w && out_h == in_h {
        return Ok(image.clone());
    }
    let mut current = image.rgb.clone();
    let mut current_w = in_w;
    let mut current_h = in_h;
    if out_w != in_w {
        let plan = torch_axis_plan(current_w, out_w)?;
        current = torch_pass_horizontal(&current, current_w, current_h, out_w, &plan);
        current_w = out_w;
    }
    if out_h != in_h {
        let plan = torch_axis_plan(current_h, out_h)?;
        current = torch_pass_vertical(&current, current_w, out_h, &plan);
        current_h = out_h;
    }
    RgbImage::new(current_w, current_h, current)
}

struct FloatAxisPlan {
    xmin: Vec<usize>,
    xsize: Vec<usize>,
    weights: Vec<f32>,
    max_size: usize,
}

fn float_bilinear_axis_plan(in_size: usize, out_size: usize) -> Result<FloatAxisPlan> {
    if in_size == 0 || out_size == 0 {
        return Err(Error::new("position resize dimension must be positive"));
    }
    let scale = in_size as f32 / out_size as f32;
    let support = if scale >= 1.0 { scale } else { 1.0 };
    let max_size = (support.ceil() as usize) * 2 + 1;
    let invscale = if scale >= 1.0 { 1.0 / scale } else { 1.0 };
    let mut xmin_vec = Vec::with_capacity(out_size);
    let mut xsize_vec = Vec::with_capacity(out_size);
    let mut weights = vec![0.0f32; out_size * max_size];
    for i in 0..out_size {
        let center = scale * (i as f32 + 0.5);
        let xmin = ((center - support + 0.5) as i64).max(0).min(in_size as i64) as usize;
        let xmax = ((center + support + 0.5) as i64).max(0).min(in_size as i64) as usize;
        let xsize = xmax.saturating_sub(xmin).min(max_size);
        let row = &mut weights[i * max_size..(i + 1) * max_size];
        let mut total = 0.0f32;
        for (j, weight) in row.iter_mut().take(xsize).enumerate() {
            let x = ((j as f32 + xmin as f32 - center + 0.5) * invscale).abs();
            let w = if x < 1.0 { 1.0 - x } else { 0.0 };
            *weight = w;
            total += w;
        }
        if total != 0.0 {
            for weight in row.iter_mut().take(xsize) {
                *weight /= total;
            }
        }
        xmin_vec.push(xmin);
        xsize_vec.push(xsize);
    }
    Ok(FloatAxisPlan {
        xmin: xmin_vec,
        xsize: xsize_vec,
        weights,
        max_size,
    })
}

/// Bilinear antialias resize for a float HWC tensor, matching `F.interpolate(..., mode="bilinear",
/// align_corners=False, antialias=True)` used by SigLIP2's learned position embedding.
pub fn resize_f32_bilinear_aa_hwc(
    input: &[f32],
    in_h: usize,
    in_w: usize,
    channels: usize,
    out_h: usize,
    out_w: usize,
) -> Result<Vec<f32>> {
    if input.len() != in_h * in_w * channels {
        return Err(Error::new("position embedding shape mismatch"));
    }
    if out_h == 0 || out_w == 0 || channels == 0 {
        return Err(Error::new("position resize has zero dimension"));
    }
    if in_h == out_h && in_w == out_w {
        return Ok(input.to_vec());
    }
    let mut current = input.to_vec();
    let mut current_w = in_w;
    let current_h = in_h;
    if out_w != in_w {
        let plan = float_bilinear_axis_plan(current_w, out_w)?;
        let mut next = vec![0.0f32; current_h * out_w * channels];
        let row_len = out_w * channels;
        let process_row = |y: usize, dst_row: &mut [f32]| {
            let src_row = &current[y * current_w * channels..(y + 1) * current_w * channels];
            for x in 0..out_w {
                let weights = &plan.weights[x * plan.max_size..(x + 1) * plan.max_size];
                let xmin = plan.xmin[x];
                let xsize = plan.xsize[x];
                let dst = &mut dst_row[x * channels..(x + 1) * channels];
                for c in 0..channels {
                    let mut acc = if xsize > 0 {
                        src_row[xmin * channels + c] * weights[0]
                    } else {
                        0.0
                    };
                    for j in 1..xsize {
                        acc += src_row[(xmin + j) * channels + c] * weights[j];
                    }
                    dst[c] = acc;
                }
            }
        };
        if crate::runtime::threads() > 1 && current_h * row_len >= 16_384 && current_h >= 4 {
            crate::runtime::install(|| {
                next.par_chunks_mut(row_len)
                    .enumerate()
                    .for_each(|(y, dst_row)| process_row(y, dst_row));
            });
        } else {
            for (y, dst_row) in next.chunks_exact_mut(row_len).enumerate() {
                process_row(y, dst_row);
            }
        }
        current = next;
        current_w = out_w;
    }
    if out_h != in_h {
        let plan = float_bilinear_axis_plan(current_h, out_h)?;
        let mut next = vec![0.0f32; out_h * current_w * channels];
        let row_len = current_w * channels;
        let process_row = |y: usize, dst_row: &mut [f32]| {
            let weights = &plan.weights[y * plan.max_size..(y + 1) * plan.max_size];
            let ymin = plan.xmin[y];
            let ysize = plan.xsize[y];
            for x in 0..current_w {
                let dst = &mut dst_row[x * channels..(x + 1) * channels];
                for c in 0..channels {
                    let mut acc = if ysize > 0 {
                        current[(ymin * current_w + x) * channels + c] * weights[0]
                    } else {
                        0.0
                    };
                    for j in 1..ysize {
                        acc += current[((ymin + j) * current_w + x) * channels + c] * weights[j];
                    }
                    dst[c] = acc;
                }
            }
        };
        if crate::runtime::threads() > 1 && out_h * row_len >= 16_384 && out_h >= 4 {
            crate::runtime::install(|| {
                next.par_chunks_mut(row_len)
                    .enumerate()
                    .for_each(|(y, dst_row)| process_row(y, dst_row));
            });
        } else {
            for (y, dst_row) in next.chunks_exact_mut(row_len).enumerate() {
                process_row(y, dst_row);
            }
        }
        current = next;
    }
    Ok(current)
}

/// EmbeddingGemma 2's `get_aspect_ratio_preserving_size`.
pub fn gemma_aspect_ratio_preserving_size(
    height: usize,
    width: usize,
    max_patches: usize,
) -> Result<(usize, usize)> {
    if height == 0 || width == 0 || max_patches == 0 {
        return Err(Error::new("invalid image dimensions or patch budget"));
    }
    let side_mult = GEMMA_POOLING * GEMMA_PATCH;
    let total_px = (height as f64) * (width as f64);
    let target_px = (max_patches as f64) * (GEMMA_PATCH * GEMMA_PATCH) as f64;
    let factor = (target_px / total_px).sqrt();
    let mut target_height =
        (factor * height as f64 / side_mult as f64).floor() as i64 * side_mult as i64;
    let mut target_width =
        (factor * width as f64 / side_mult as f64).floor() as i64 * side_mult as i64;
    if target_height == 0 && target_width == 0 {
        return Err(Error::new(
            "aspect-ratio preserving resize rounds both dimensions to zero",
        ));
    }
    let max_side_length = (max_patches / (GEMMA_POOLING * GEMMA_POOLING)) * side_mult;
    if target_height == 0 {
        target_height = side_mult as i64;
        let scaled = (width as f64 / height as f64).floor() as i64 * side_mult as i64;
        target_width = scaled.min(max_side_length as i64);
    } else if target_width == 0 {
        target_width = side_mult as i64;
        let scaled = (height as f64 / width as f64).floor() as i64 * side_mult as i64;
        target_height = scaled.min(max_side_length as i64);
    }
    if target_height <= 0 || target_width <= 0 {
        return Err(Error::new(
            "aspect-ratio preserving resize produced empty target",
        ));
    }
    if target_height * target_width > target_px as i64 {
        return Err(Error::new(
            "aspect-ratio preserving resize exceeds the patch budget",
        ));
    }
    Ok((target_height as usize, target_width as usize))
}

/// SigLIP2 NaFlex's `image_size_for_seq` binary search.
pub fn siglip_image_size_for_seq(
    height: usize,
    width: usize,
    seq_len: usize,
) -> Result<(usize, usize)> {
    if height == 0 || width == 0 || seq_len == 0 {
        return Err(Error::new(
            "invalid SigLIP2 image dimensions or sequence length",
        ));
    }
    let patch = SIGLIP_PATCH;
    let target = |ratio: f64| -> (usize, usize) {
        let h = patch * ((height as f64 * ratio / patch as f64).ceil() as usize).max(1);
        let w = patch * ((width as f64 * ratio / patch as f64).ceil() as usize).max(1);
        (h, w)
    };
    let mut low = 1e-6f64;
    let mut high = 100.0f64;
    let eps = 1e-5f64;
    while high - low >= eps {
        let mid = (low + high) / 2.0;
        let (h, w) = target(mid);
        if (h / patch) * (w / patch) <= seq_len {
            low = mid;
        } else {
            high = mid;
        }
    }
    if low <= eps {
        return Err(Error::new(
            "SigLIP2 image is too large for the patch budget",
        ));
    }
    if low >= 100.0 {
        return Err(Error::new(
            "SigLIP2 image is too small for the patch budget",
        ));
    }
    Ok(target(low))
}

pub struct GemmaPreprocessedImage {
    pub pixel_values: Vec<f32>,
    pub position_ids: Vec<i64>,
    pub num_soft_tokens: usize,
    pub target_height: usize,
    pub target_width: usize,
}

pub fn preprocess_gemma_image(
    image: &RgbImage,
    max_soft_tokens: usize,
) -> Result<GemmaPreprocessedImage> {
    let _profile = crate::profile::scope(crate::profile::Phase::Preprocess);
    if !GEMMA_SOFT_TOKEN_BUDGETS.contains(&max_soft_tokens) {
        return Err(Error::new(format!(
            "max_soft_tokens must be one of {GEMMA_SOFT_TOKEN_BUDGETS:?}, got {max_soft_tokens}"
        )));
    }
    let max_patches = max_soft_tokens * GEMMA_POOLING * GEMMA_POOLING;
    let (target_height, target_width) =
        gemma_aspect_ratio_preserving_size(image.height, image.width, max_patches)?;
    let resized = resize_u8_torch_bicubic(image, target_width, target_height)?;
    let patch_rows = target_height / GEMMA_PATCH;
    let patch_cols = target_width / GEMMA_PATCH;
    if patch_rows == 0 || patch_cols == 0 || patch_rows * patch_cols > max_patches {
        return Err(Error::new("resized image cannot fit the patch budget"));
    }
    let valid_patches = patch_rows * patch_cols;
    let patch_pixels = GEMMA_PATCH * GEMMA_PATCH * 3;
    let mut pixel_values = vec![0.0f32; max_patches * patch_pixels];
    let mut position_ids = vec![-1i64; max_patches * 2];
    let scale = 1.0f32 / 255.0f32;
    let fill_patch = |index: usize, dst_patch: &mut [f32]| {
        let row = index / patch_cols;
        let col = index % patch_cols;
        for py in 0..GEMMA_PATCH {
            for px in 0..GEMMA_PATCH {
                let src = ((row * GEMMA_PATCH + py) * target_width + col * GEMMA_PATCH + px) * 3;
                let dst = (py * GEMMA_PATCH + px) * 3;
                for c in 0..3 {
                    dst_patch[dst + c] = resized.rgb[src + c] as f32 * scale;
                }
            }
        }
    };
    let fill_position = |index: usize, position: &mut [i64]| {
        let row = (index / patch_cols) as i64;
        let col = (index % patch_cols) as i64;
        position[0] = col;
        position[1] = row;
    };
    if crate::runtime::threads() > 1 && valid_patches >= 64 {
        crate::runtime::install(|| {
            pixel_values[..valid_patches * patch_pixels]
                .par_chunks_mut(patch_pixels)
                .enumerate()
                .for_each(|(index, dst_patch)| fill_patch(index, dst_patch));
            position_ids[..valid_patches * 2]
                .par_chunks_mut(2)
                .enumerate()
                .for_each(|(index, position)| fill_position(index, position));
        });
    } else {
        for (index, dst_patch) in pixel_values[..valid_patches * patch_pixels]
            .chunks_exact_mut(patch_pixels)
            .enumerate()
        {
            fill_patch(index, dst_patch);
        }
        for (index, position) in position_ids[..valid_patches * 2]
            .chunks_exact_mut(2)
            .enumerate()
        {
            fill_position(index, position);
        }
    }
    let num_soft_tokens = valid_patches / (GEMMA_POOLING * GEMMA_POOLING);
    Ok(GemmaPreprocessedImage {
        pixel_values,
        position_ids,
        num_soft_tokens,
        target_height,
        target_width,
    })
}

pub struct SiglipPreprocessedImage {
    pub patches: Vec<f32>,
    pub raw_patches: Vec<u8>,
    pub raw_coords: Vec<i32>,
    pub patch_coord: Vec<i64>,
    pub patch_valid: Vec<u8>,
    pub rows: usize,
    pub cols: usize,
    pub valid_patches: usize,
    pub seq_len: usize,
}

pub fn preprocess_siglip_image(
    image: &RgbImage,
    seq_len: usize,
) -> Result<SiglipPreprocessedImage> {
    let _profile = crate::profile::scope(crate::profile::Phase::Preprocess);
    if seq_len == 0 {
        return Err(Error::new("SigLIP2 seq_len must be positive"));
    }
    let (target_height, target_width) =
        siglip_image_size_for_seq(image.height, image.width, seq_len)?;
    let resized = resize_u8_pillow(image, target_width, target_height)?;
    let rows = target_height / SIGLIP_PATCH;
    let cols = target_width / SIGLIP_PATCH;
    let valid_patches = rows * cols;
    if rows == 0 || cols == 0 || valid_patches > seq_len {
        return Err(Error::new("SigLIP2 resized image exceeds seq_len"));
    }
    let patch_pixels = SIGLIP_PATCH * SIGLIP_PATCH * 3;
    let mut patches = vec![0.0f32; seq_len * patch_pixels];
    let mut raw_patches = vec![0u8; valid_patches * patch_pixels];
    let mut raw_coords = vec![0i32; valid_patches * 2];
    let mut patch_coord = vec![0i64; seq_len * 2];
    let mut patch_valid = vec![0u8; seq_len];
    let fill_patch = |index: usize,
                      dst_patch: &mut [f32],
                      raw_dst: &mut [u8],
                      raw_coord: &mut [i32],
                      coord: &mut [i64],
                      valid: &mut [u8]| {
        let row = index / cols;
        let col = index % cols;
        raw_coord[0] = row as i32;
        raw_coord[1] = col as i32;
        coord[0] = row as i64;
        coord[1] = col as i64;
        valid[0] = 1;
        for py in 0..SIGLIP_PATCH {
            for px in 0..SIGLIP_PATCH {
                let src = ((row * SIGLIP_PATCH + py) * target_width + col * SIGLIP_PATCH + px) * 3;
                let local = (py * SIGLIP_PATCH + px) * 3;
                for c in 0..3 {
                    let raw = resized.rgb[src + c];
                    raw_dst[local + c] = raw;
                    dst_patch[local + c] = ((raw as f32 / 255.0) - 0.5) / 0.5;
                }
            }
        }
    };
    if crate::runtime::threads() > 1 && valid_patches >= 64 {
        crate::runtime::install(|| {
            patches[..valid_patches * patch_pixels]
                .par_chunks_mut(patch_pixels)
                .zip(raw_patches.par_chunks_mut(patch_pixels))
                .zip(raw_coords.par_chunks_mut(2))
                .zip(patch_coord[..valid_patches * 2].par_chunks_mut(2))
                .zip(patch_valid[..valid_patches].par_chunks_mut(1))
                .enumerate()
                .for_each(|(index, ((((dst, raw), raw_coord), coord), valid))| {
                    fill_patch(index, dst, raw, raw_coord, coord, valid);
                });
        });
    } else {
        for index in 0..valid_patches {
            fill_patch(
                index,
                &mut patches[index * patch_pixels..(index + 1) * patch_pixels],
                &mut raw_patches[index * patch_pixels..(index + 1) * patch_pixels],
                &mut raw_coords[index * 2..(index + 1) * 2],
                &mut patch_coord[index * 2..(index + 1) * 2],
                &mut patch_valid[index..index + 1],
            );
        }
    }
    Ok(SiglipPreprocessedImage {
        patches,
        raw_patches,
        raw_coords,
        patch_coord,
        patch_valid,
        rows,
        cols,
        valid_patches,
        seq_len,
    })
}
