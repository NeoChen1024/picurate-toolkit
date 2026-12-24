//! AVX2-accelerated `u8` RGB resampling (`fast_image_resize`) and FP32 antialiased bilinear
//! interpolation for SigLIP2's 1152-channel learned position-embedding grid.

use super::RgbImage;
use crate::error::{Error, Result};
use crate::simd::{ActiveIsa, active_isa};
use fast_image_resize::images::{Image as FirImage, ImageRef as FirImageRef};
use fast_image_resize::{CpuExtensions, FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use rayon::prelude::*;

pub(super) fn resize_u8_rgb(
    image: &RgbImage,
    out_w: usize,
    out_h: usize,
    filter: FilterType,
    pillow_pass_order: bool,
) -> Result<RgbImage> {
    if out_w == 0 || out_h == 0 {
        return Err(Error::new("target image dimension must be positive"));
    }
    if out_w == image.width && out_h == image.height {
        return Ok(image.clone());
    }
    let in_w = u32::try_from(image.width).map_err(|_| Error::new("source width overflows u32"))?;
    let in_h =
        u32::try_from(image.height).map_err(|_| Error::new("source height overflows u32"))?;
    let dst_w = u32::try_from(out_w).map_err(|_| Error::new("target width overflows u32"))?;
    let dst_h = u32::try_from(out_h).map_err(|_| Error::new("target height overflows u32"))?;

    let mut resizer = Resizer::new();
    #[cfg(target_arch = "x86_64")]
    {
        let _ = active_isa() == ActiveIsa::Avx2;
        if CpuExtensions::Avx2.is_supported() {
            unsafe {
                resizer.set_cpu_extensions(CpuExtensions::Avx2);
            }
        }
    }
    let options = ResizeOptions::new()
        .resize_alg(ResizeAlg::Convolution(filter))
        .use_alpha(false);

    let horizontal_first = if pillow_pass_order {
        !((image.height as i64 - out_h as i64) > 0
            && (image.height as i64 - out_h as i64) > (image.width as i64 - out_w as i64) * 2)
    } else {
        true
    };

    let src_view = FirImageRef::new(in_w, in_h, &image.rgb, PixelType::U8x3)
        .map_err(|error| Error::new(format!("wrap source image: {error}")))?;
    let mut dst_image = FirImage::new(dst_w, dst_h, PixelType::U8x3);

    if in_w != dst_w && in_h != dst_h && horizontal_first {
        let mut mid_image = FirImage::new(dst_w, in_h, PixelType::U8x3);
        resizer
            .resize(&src_view, &mut mid_image, &options)
            .map_err(|error| Error::new(format!("resize image horizontally: {error}")))?;
        resizer
            .resize(&mid_image, &mut dst_image, &options)
            .map_err(|error| Error::new(format!("resize image vertically: {error}")))?;
    } else {
        resizer
            .resize(&src_view, &mut dst_image, &options)
            .map_err(|error| Error::new(format!("resize image: {error}")))?;
    }
    RgbImage::new(out_w, out_h, dst_image.into_vec())
}

/// Resize an `RgbImage` with Pillow-compatible `Resampling.BOX` (`FilterType::Box`).
pub fn resize_u8_rgb_box(image: &RgbImage, out_w: usize, out_h: usize) -> Result<RgbImage> {
    resize_u8_rgb(image, out_w, out_h, FilterType::Box, true)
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
    let support = scale.max(1.0);
    let max_size = (support.ceil() as usize) * 2 + 1;
    let invscale = 1.0 / support;
    let mut xmin_vec = Vec::with_capacity(out_size);
    let mut xsize_vec = Vec::with_capacity(out_size);
    let mut weights = vec![0.0f32; out_size * max_size];
    for i in 0..out_size {
        let center = scale * (i as f32 + 0.5);
        let xmin = ((center - support + 0.5) as i64).clamp(0, in_size as i64) as usize;
        let xmax = ((center + support + 0.5) as i64).clamp(0, in_size as i64) as usize;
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

/// Bilinear antialias resize for an arbitrary-channel `f32` HWC tensor, matching
/// `F.interpolate(..., mode="bilinear", align_corners=False, antialias=True)` for SigLIP2's
/// 16x16x1152 learned position embedding grid.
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
    if out_w != in_w {
        let plan = float_bilinear_axis_plan(current_w, out_w)?;
        let mut next = vec![0.0f32; in_h * out_w * channels];
        let row_len = out_w * channels;
        let process_row = |y: usize, dst_row: &mut [f32]| {
            let src_row = &current[y * current_w * channels..(y + 1) * current_w * channels];
            for x in 0..out_w {
                let weights = &plan.weights[x * plan.max_size..(x + 1) * plan.max_size];
                let xmin = plan.xmin[x];
                let xsize = plan.xsize[x];
                let dst = &mut dst_row[x * channels..(x + 1) * channels];
                dst.fill(0.0);
                for (j, &w) in weights[..xsize].iter().enumerate() {
                    crate::ops::axpy_scaled(
                        dst,
                        &src_row[(xmin + j) * channels..(xmin + j + 1) * channels],
                        w,
                    );
                }
            }
        };
        if crate::runtime::threads() > 1 && in_h * row_len >= 16_384 && in_h >= 4 {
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
        let plan = float_bilinear_axis_plan(in_h, out_h)?;
        let mut next = vec![0.0f32; out_h * current_w * channels];
        let row_len = current_w * channels;
        let process_row = |y: usize, dst_row: &mut [f32]| {
            let weights = &plan.weights[y * plan.max_size..(y + 1) * plan.max_size];
            let ymin = plan.xmin[y];
            let ysize = plan.xsize[y];
            for x in 0..current_w {
                let dst = &mut dst_row[x * channels..(x + 1) * channels];
                dst.fill(0.0);
                for (j, &w) in weights[..ysize].iter().enumerate() {
                    let src_start = ((ymin + j) * current_w + x) * channels;
                    crate::ops::axpy_scaled(dst, &current[src_start..src_start + channels], w);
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
