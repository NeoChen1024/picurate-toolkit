//! Image decoding (with strict pre-allocation dimension limits) and official model preprocessing.
//!
//! Uint8 RGB resizing uses `fast_image_resize` (`CatmullRom` antialiased convolution for
//! EmbeddingGemma 2, `Bilinear` antialiased convolution for SigLIP2 NaFlex). Arbitrary-channel
//! `f32` bilinear antialias resampling is kept for SigLIP2's 1152-channel position-embedding grid.

use crate::error::{Error, Result};
use crate::simd::{ActiveIsa, active_isa};
use fast_image_resize::images::{Image as FirImage, ImageRef as FirImageRef};
use fast_image_resize::{CpuExtensions, FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use image::{ColorType, DynamicImage, ImageFormat, ImageReader, Limits};
use rayon::prelude::*;
use std::io::Cursor;

pub const GEMMA_PATCH: usize = 16;
pub const GEMMA_POOLING: usize = 3;
pub const GEMMA_SOFT_TOKEN_BUDGETS: [usize; 5] = [70, 140, 280, 560, 1120];
pub const SIGLIP_PATCH: usize = 16;
pub const DEFAULT_SIGLIP_SEQ_LEN: usize = 1024;

/// How alpha channels are converted to 3-channel RGB8 during image decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AlphaPolicy {
    /// Drop alpha (`PIL.Image.convert("RGB")`), used by SigLIP2 and EmbeddingGemma 2.
    #[default]
    Drop,
    /// Alpha-composite over mid-grey `(128, 128, 128)`, used by `pixel_check`.
    CompositeGrey128,
    /// Alpha-composite over white `(255, 255, 255)`, used by `ViTDetTagger`.
    CompositeWhite255,
}

#[derive(Debug, Clone)]
pub struct DecodedRgbImage {
    pub image: RgbImage,
    /// Uppercase PIL format name (`"JPEG"`, `"PNG"`, `"WEBP"`, `"GIF"`, `"BMP"`, `"TIFF"`, `"ICO"`).
    pub format: &'static str,
}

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

/// Inspect encoded image dimensions without allocating a pixel buffer (including bad-CRC PNGs).
pub fn peek_image_dimensions(bytes: &[u8]) -> Result<(usize, usize)> {
    if bytes.is_empty() {
        return Err(Error::new("image data is empty"));
    }
    let is_png = bytes.starts_with(b"\x89PNG\r\n\x1a\n");
    let std_dims = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|error| Error::new(format!("detect image format: {error}")))
        .and_then(|reader| {
            reader
                .into_dimensions()
                .map_err(|error| Error::new(format!("read image dimensions: {error}")))
        });
    let (raw_w, raw_h) = match std_dims {
        Ok(dims) => dims,
        Err(err) if is_png => {
            let mut decoder = png::Decoder::new(Cursor::new(bytes));
            decoder.ignore_checksums(true);
            let reader = decoder.read_info().map_err(|fb| {
                Error::new(format!("{err} (lenient PNG header also failed: {fb})"))
            })?;
            reader.info().size()
        }
        Err(err) => return Err(err),
    };
    let width = raw_w as usize;
    let height = raw_h as usize;
    if width == 0 || height == 0 {
        return Err(Error::new("decoded image has zero dimension"));
    }
    Ok((width, height))
}

/// Decode an encoded image (JPEG, PNG, WebP, GIF, BMP, TIFF, ICO) into RGB8, enforcing
/// `max_pixels` before pixel allocation and falling back to checksum-ignoring PNG decoding
/// for files with broken ancillary/CRC chunks (such as Pixiv `iCCP` metadata).
pub fn decode_image(bytes: &[u8], max_pixels: usize) -> Result<RgbImage> {
    Ok(decode_image_with_policy(bytes, max_pixels, AlphaPolicy::Drop)?.image)
}

fn pil_format_name(format: ImageFormat) -> Option<&'static str> {
    match format {
        ImageFormat::Jpeg => Some("JPEG"),
        ImageFormat::Png => Some("PNG"),
        ImageFormat::Gif => Some("GIF"),
        ImageFormat::WebP => Some("WEBP"),
        ImageFormat::Bmp => Some("BMP"),
        ImageFormat::Tiff => Some("TIFF"),
        ImageFormat::Ico => Some("ICO"),
        _ => None,
    }
}

#[inline]
fn blend_over_u8(src: u8, alpha: u8, bg: u8) -> u8 {
    let s = src as u32;
    let a = alpha as u32;
    let b = bg as u32;
    ((s * a + b * (255 - a) + 127) / 255) as u8
}

fn composite_rgba8_to_rgb8(rgba: &[u8], bg: u8) -> Vec<u8> {
    let pixels = rgba.len() / 4;
    let mut rgb = vec![0u8; pixels * 3];
    for (src, dst) in rgba.chunks_exact(4).zip(rgb.chunks_exact_mut(3)) {
        let a = src[3];
        if a == 255 {
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
        } else if a == 0 {
            dst[0] = bg;
            dst[1] = bg;
            dst[2] = bg;
        } else {
            dst[0] = blend_over_u8(src[0], a, bg);
            dst[1] = blend_over_u8(src[1], a, bg);
            dst[2] = blend_over_u8(src[2], a, bg);
        }
    }
    rgb
}

fn dynamic_image_to_rgb(decoded: DynamicImage, policy: AlphaPolicy) -> Vec<u8> {
    let has_alpha = matches!(
        decoded.color(),
        ColorType::La8
            | ColorType::Rgba8
            | ColorType::La16
            | ColorType::Rgba16
            | ColorType::Rgba32F
    );
    match (policy, has_alpha) {
        (AlphaPolicy::Drop, _) | (_, false) => decoded.to_rgb8().into_raw(),
        (AlphaPolicy::CompositeGrey128, true) => {
            let rgba = decoded.to_rgba8();
            composite_rgba8_to_rgb8(rgba.as_raw(), 128)
        }
        (AlphaPolicy::CompositeWhite255, true) => {
            let rgba = decoded.to_rgba8();
            composite_rgba8_to_rgb8(rgba.as_raw(), 255)
        }
    }
}

/// Decode an encoded image into RGB8 with an explicit [`AlphaPolicy`] and uppercase PIL format name.
pub fn decode_image_with_policy(
    bytes: &[u8],
    max_pixels: usize,
    policy: AlphaPolicy,
) -> Result<DecodedRgbImage> {
    let _profile = crate::profile::scope(crate::profile::Phase::Preprocess);
    if bytes.is_empty() {
        return Err(Error::new("image data is empty"));
    }
    let is_png = bytes.starts_with(b"\x89PNG\r\n\x1a\n");
    match decode_image_standard(bytes, max_pixels, policy) {
        Ok(img) => Ok(img),
        Err(primary_err) if is_png => {
            decode_png_lenient(bytes, max_pixels, policy).map_err(|fallback_err| {
                Error::new(format!(
                    "{primary_err} (lenient PNG fallback also failed: {fallback_err})"
                ))
            })
        }
        Err(err) => Err(err),
    }
}

fn decode_image_standard(
    bytes: &[u8],
    max_pixels: usize,
    policy: AlphaPolicy,
) -> Result<DecodedRgbImage> {
    let header_reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|error| Error::new(format!("detect image format: {error}")))?;
    let format = header_reader
        .format()
        .and_then(pil_format_name)
        .ok_or_else(|| Error::new("unsupported or unrecognized image format"))?;
    let (raw_w, raw_h) = header_reader
        .into_dimensions()
        .map_err(|error| Error::new(format!("read image dimensions: {error}")))?;
    let width = raw_w as usize;
    let height = raw_h as usize;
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

    let mut limits = Limits::default();
    limits.max_image_width = Some(raw_w);
    limits.max_image_height = Some(raw_h);
    limits.max_alloc = Some(((pixels as u64).saturating_mul(24)).max(256 * 1024 * 1024));

    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|error| Error::new(format!("detect image format: {error}")))?;
    reader.limits(limits);
    let decoded = reader
        .decode()
        .map_err(|error| Error::new(format!("decode image: {error}")))?;
    let rgb = dynamic_image_to_rgb(decoded, policy);
    Ok(DecodedRgbImage {
        image: RgbImage::new(width, height, rgb)?,
        format,
    })
}

fn decode_png_lenient(
    bytes: &[u8],
    max_pixels: usize,
    policy: AlphaPolicy,
) -> Result<DecodedRgbImage> {
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    decoder.ignore_checksums(true);
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder
        .read_info()
        .map_err(|error| Error::new(format!("read PNG header: {error}")))?;
    let (raw_w, raw_h) = reader.info().size();
    let width = raw_w as usize;
    let height = raw_h as usize;
    if width == 0 || height == 0 {
        return Err(Error::new("decoded PNG has zero dimension"));
    }
    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| Error::new("decoded PNG dimensions overflow"))?;
    if pixels > max_pixels {
        return Err(Error::new(format!(
            "decoded PNG has {pixels} pixels, exceeding limit {max_pixels}"
        )));
    }
    let buf_len = reader
        .output_buffer_size()
        .ok_or_else(|| Error::new("PNG output buffer size overflow"))?;
    let mut raw = vec![0u8; buf_len];
    let info = reader
        .next_frame(&mut raw)
        .map_err(|error| Error::new(format!("decode PNG frame: {error}")))?;
    let frame = &raw[..info.buffer_size()];
    let bg_opt = match policy {
        AlphaPolicy::Drop => None,
        AlphaPolicy::CompositeGrey128 => Some(128u8),
        AlphaPolicy::CompositeWhite255 => Some(255u8),
    };
    let rgb = match info.color_type {
        png::ColorType::Rgb => frame.to_vec(),
        png::ColorType::Rgba => match bg_opt {
            None => {
                let mut out = Vec::with_capacity(pixels * 3);
                for px in frame.chunks_exact(4) {
                    out.extend_from_slice(&px[..3]);
                }
                out
            }
            Some(bg) => composite_rgba8_to_rgb8(frame, bg),
        },
        png::ColorType::Grayscale => {
            let mut out = Vec::with_capacity(pixels * 3);
            for &g in frame.iter().take(pixels) {
                out.extend_from_slice(&[g, g, g]);
            }
            out
        }
        png::ColorType::GrayscaleAlpha => {
            let mut out = Vec::with_capacity(pixels * 3);
            for px in frame.chunks_exact(2) {
                let g = match bg_opt {
                    None => px[0],
                    Some(bg) => blend_over_u8(px[0], px[1], bg),
                };
                out.extend_from_slice(&[g, g, g]);
            }
            out
        }
        png::ColorType::Indexed => {
            return Err(Error::new("PNG EXPAND left indexed color"));
        }
    };
    Ok(DecodedRgbImage {
        image: RgbImage::new(width, height, rgb)?,
        format: "PNG",
    })
}

fn resize_u8_rgb(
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
        // `fast_image_resize` supports up to AVX2 on x86_64; pin to AVX2 so both `--isa avx2` and
        // `--isa avx512` produce deterministic SIMD output.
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

    // `fast_image_resize` defaults to vertical-first for 2-D `u8` resizes, whereas Torchvision
    // always runs horizontal-first and Pillow runs horizontal-first unless height shrinks by more
    // than twice the width reduction. For bicubic filters with negative lobes, intermediate `u8`
    // clamping makes pass order significant (up to 16/255 at sharp corners), so invoke the two 1-D
    // passes explicitly in the reference order.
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

/// Downscale a decoded `RgbImage` immediately to EmbeddingGemma 2's target `u8` resolution
/// (`<= 1.85 MiB` at budget 280, `<= 7.38 MiB` at budget 1120) so full-resolution pixels can drop.
pub fn downscale_gemma_image(image: &RgbImage, max_soft_tokens: usize) -> Result<RgbImage> {
    let _profile = crate::profile::scope(crate::profile::Phase::Preprocess);
    if !GEMMA_SOFT_TOKEN_BUDGETS.contains(&max_soft_tokens) {
        return Err(Error::new(format!(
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
        return Err(Error::new(format!(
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

/// Downscale a decoded `RgbImage` immediately to SigLIP2 NaFlex's target `u8` resolution
/// (`<= 768 KiB` at `seq_len = 1024`) so full-resolution pixels can be dropped before queuing.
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

/// Resize an `RgbImage` with Pillow-compatible `Resampling.BOX` (`FilterType::Box`).
pub fn resize_u8_rgb_box(image: &RgbImage, out_w: usize, out_h: usize) -> Result<RgbImage> {
    resize_u8_rgb(image, out_w, out_h, FilterType::Box, true)
}

/// Compact `u8` SigLIP2 NaFlex patch + `i32` coordinate extraction for GPU batch prefetching.
///
/// Only the `valid_patches = rows * cols` slots are allocated (no `f32` expansion or padding).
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
