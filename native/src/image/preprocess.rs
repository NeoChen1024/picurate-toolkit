//! Model-specific aspect-preserving sizing, downscaling, patchification, and letterboxing
//! for EmbeddingGemma 2, SigLIP2 NaFlex, and PixAI Tagger.

use super::resize::resize_u8_rgb;
use super::{GEMMA_PATCH, GEMMA_POOLING, GEMMA_SOFT_TOKEN_BUDGETS, RgbImage, SIGLIP_PATCH};
use crate::error::{Error, Result};
use fast_image_resize::FilterType;
use rayon::prelude::*;

/// EmbeddingGemma 2's `get_aspect_ratio_preserving_size`.
pub fn gemma_aspect_ratio_preserving_size(
    height: usize,
    width: usize,
    max_patches: usize,
) -> Result<(usize, usize)> {
    if height == 0 || width == 0 || max_patches == 0 {
        return Err(Error::invalid_input(
            "invalid image dimensions or patch budget",
        ));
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
        return Err(Error::invalid_input(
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
        return Err(Error::invalid_input(
            "SigLIP2 image is too large for the patch budget",
        ));
    }
    if low >= 100.0 {
        return Err(Error::invalid_input(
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

/// Downscale a decoded `RgbImage` immediately to EmbeddingGemma 2's target `u8` resolution.
pub fn downscale_gemma_image(image: &RgbImage, max_soft_tokens: usize) -> Result<RgbImage> {
    let _profile = crate::profile::scope(crate::profile::Phase::Preprocess);
    if !GEMMA_SOFT_TOKEN_BUDGETS.contains(&max_soft_tokens) {
        return Err(Error::invalid_input(format!(
            "max_soft_tokens must be one of {GEMMA_SOFT_TOKEN_BUDGETS:?}, got {max_soft_tokens}"
        )));
    }
    let max_patches = max_soft_tokens * GEMMA_POOLING * GEMMA_POOLING;
    let (target_height, target_width) =
        gemma_aspect_ratio_preserving_size(image.height, image.width, max_patches)?;
    resize_u8_rgb(
        image,
        target_width,
        target_height,
        FilterType::CatmullRom,
        false,
    )
}

/// Convert an already-downscaled EmbeddingGemma 2 `RgbImage` into `f32` patches and `i64` positions.
pub fn patchify_gemma_downscaled(
    resized: &RgbImage,
    max_soft_tokens: usize,
) -> Result<GemmaPreprocessedImage> {
    let _profile = crate::profile::scope(crate::profile::Phase::Preprocess);
    if !GEMMA_SOFT_TOKEN_BUDGETS.contains(&max_soft_tokens) {
        return Err(Error::invalid_input(format!(
            "max_soft_tokens must be one of {GEMMA_SOFT_TOKEN_BUDGETS:?}, got {max_soft_tokens}"
        )));
    }
    let max_patches = max_soft_tokens * GEMMA_POOLING * GEMMA_POOLING;
    let target_height = resized.height;
    let target_width = resized.width;
    if target_height % GEMMA_PATCH != 0 || target_width % GEMMA_PATCH != 0 {
        return Err(Error::new(
            "downscaled EmbeddingGemma 2 image dimensions are not multiples of patch size",
        ));
    }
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
        position[0] = (index % patch_cols) as i64;
        position[1] = (index / patch_cols) as i64;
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

pub fn preprocess_gemma_image(
    image: &RgbImage,
    max_soft_tokens: usize,
) -> Result<GemmaPreprocessedImage> {
    let resized = downscale_gemma_image(image, max_soft_tokens)?;
    patchify_gemma_downscaled(&resized, max_soft_tokens)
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

/// Downscale a decoded `RgbImage` immediately to SigLIP2 NaFlex's target `u8` resolution.
pub fn downscale_siglip_image(image: &RgbImage, seq_len: usize) -> Result<RgbImage> {
    let _profile = crate::profile::scope(crate::profile::Phase::Preprocess);
    if seq_len == 0 {
        return Err(Error::new("SigLIP2 seq_len must be positive"));
    }
    let (target_height, target_width) =
        siglip_image_size_for_seq(image.height, image.width, seq_len)?;
    resize_u8_rgb(
        image,
        target_width,
        target_height,
        FilterType::Bilinear,
        true,
    )
}

/// Convert an already-downscaled SigLIP2 `RgbImage` into normalized `f32` patches and coordinates.
pub fn patchify_siglip_downscaled(
    resized: &RgbImage,
    seq_len: usize,
) -> Result<SiglipPreprocessedImage> {
    let _profile = crate::profile::scope(crate::profile::Phase::Preprocess);
    if seq_len == 0 {
        return Err(Error::new("SigLIP2 seq_len must be positive"));
    }
    let target_height = resized.height;
    let target_width = resized.width;
    if target_height % SIGLIP_PATCH != 0 || target_width % SIGLIP_PATCH != 0 {
        return Err(Error::new(
            "downscaled SigLIP2 image dimensions are not multiples of patch size",
        ));
    }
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

pub fn preprocess_siglip_image(
    image: &RgbImage,
    seq_len: usize,
) -> Result<SiglipPreprocessedImage> {
    let resized = downscale_siglip_image(image, seq_len)?;
    patchify_siglip_downscaled(&resized, seq_len)
}

/// Compact `u8` SigLIP2 NaFlex patch + `i32` coordinate extraction for GPU batch prefetching.
pub struct SiglipCompactU8 {
    pub patches: Vec<u8>,
    pub coords: Vec<i32>,
    pub rows: usize,
    pub cols: usize,
    pub valid_patches: usize,
}

pub fn preprocess_siglip_u8_compact(image: &RgbImage, seq_len: usize) -> Result<SiglipCompactU8> {
    let resized = downscale_siglip_image(image, seq_len)?;
    let rows = resized.height / SIGLIP_PATCH;
    let cols = resized.width / SIGLIP_PATCH;
    let valid_patches = rows * cols;
    if rows == 0 || cols == 0 || valid_patches > seq_len {
        return Err(Error::new("SigLIP2 resized image exceeds seq_len"));
    }
    let patch_bytes = SIGLIP_PATCH * SIGLIP_PATCH * 3;
    let row_bytes = SIGLIP_PATCH * 3;
    let mut patches = vec![0u8; valid_patches * patch_bytes];
    let mut coords = vec![0i32; valid_patches * 2];
    let stride = resized.width * 3;
    for row in 0..rows {
        for col in 0..cols {
            let idx = row * cols + col;
            coords[idx * 2] = row as i32;
            coords[idx * 2 + 1] = col as i32;
            let dst_patch = &mut patches[idx * patch_bytes..(idx + 1) * patch_bytes];
            let base_y = row * SIGLIP_PATCH;
            let base_x_bytes = col * row_bytes;
            for py in 0..SIGLIP_PATCH {
                let src_off = (base_y + py) * stride + base_x_bytes;
                let dst_off = py * row_bytes;
                dst_patch[dst_off..dst_off + row_bytes]
                    .copy_from_slice(&resized.rgb[src_off..src_off + row_bytes]);
            }
        }
    }
    Ok(SiglipCompactU8 {
        patches,
        coords,
        rows,
        cols,
        valid_patches,
    })
}

/// Preprocess a decoded white-composited `RgbImage` into `ViTDetTagger`'s `[3, size, size]` `u8` CHW
/// letterboxed layout (aspect-preserving horizontal-first antialiased bilinear resize centered on
/// black `0` padding, ready for `(x / 127.5) - 1.0`).
pub fn preprocess_tagger_u8_chw(image: &RgbImage, size: usize) -> Result<Vec<u8>> {
    if size == 0 {
        return Err(Error::new("tagger target size must be positive"));
    }
    let h = image.height;
    let w = image.width;
    let (resized, nh, nw, left, top) = if h == size && w == size {
        (None, size, size, 0usize, 0usize)
    } else {
        let r = (size as f64 / h as f64).min(size as f64 / w as f64);
        let nh = ((h as f64 * r) as usize).max(1).min(size);
        let nw = ((w as f64 * r) as usize).max(1).min(size);
        let left = (size - nw) / 2;
        let top = (size - nh) / 2;
        let img = resize_u8_rgb(image, nw, nh, FilterType::Bilinear, false)?;
        (Some(img), nh, nw, left, top)
    };
    let src_rgb = resized
        .as_ref()
        .map_or(image.rgb.as_slice(), |r| r.rgb.as_slice());
    let plane = size * size;
    let mut chw = vec![0u8; 3 * plane];
    let (r_plane, rest) = chw.split_at_mut(plane);
    let (g_plane, b_plane) = rest.split_at_mut(plane);
    for y in 0..nh {
        let dst_row = (top + y) * size + left;
        let src_row = y * nw * 3;
        for x in 0..nw {
            let s = src_row + x * 3;
            let d = dst_row + x;
            r_plane[d] = src_rgb[s];
            g_plane[d] = src_rgb[s + 1];
            b_plane[d] = src_rgb[s + 2];
        }
    }
    Ok(chw)
}
