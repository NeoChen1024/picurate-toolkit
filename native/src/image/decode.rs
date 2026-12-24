//! Canonical EXIF-oriented RGB8 decoding with strict pre-allocation limits, 16-bit rounding,
//! straight and associated-alpha compositing, and lenient-CRC PNG fallback.

use super::headers::{
    TiffHeaderInfo, extract_exif_orientation, inspect_jpeg_header, inspect_png_chunks,
    inspect_tiff_ifd0,
};
use super::{AlphaPolicy, DecodedRgbImage, RgbImage, panic_payload_message};
use crate::error::{Error, Result};
use image::{ColorType, DynamicImage, ImageFormat, ImageReader, Limits};
use std::io::Cursor;

fn apply_exif_orientation_rgb(
    width: usize,
    height: usize,
    mut rgb: Vec<u8>,
    orientation: u8,
) -> (usize, usize, Vec<u8>) {
    match orientation {
        2 => {
            let row_bytes = width * 3;
            for row in rgb.chunks_exact_mut(row_bytes) {
                for x in 0..(width / 2) {
                    let a = x * 3;
                    let b = (width - 1 - x) * 3;
                    row.swap(a, b);
                    row.swap(a + 1, b + 1);
                    row.swap(a + 2, b + 2);
                }
            }
            (width, height, rgb)
        }
        3 => {
            let pixels = width * height;
            for i in 0..(pixels / 2) {
                let a = i * 3;
                let b = (pixels - 1 - i) * 3;
                rgb.swap(a, b);
                rgb.swap(a + 1, b + 1);
                rgb.swap(a + 2, b + 2);
            }
            (width, height, rgb)
        }
        4 => {
            let row_bytes = width * 3;
            for y in 0..(height / 2) {
                let top = y * row_bytes;
                let bot = (height - 1 - y) * row_bytes;
                let (head, tail) = rgb.split_at_mut(bot);
                head[top..top + row_bytes].swap_with_slice(&mut tail[..row_bytes]);
            }
            (width, height, rgb)
        }
        5 => {
            let (out_w, out_h) = (height, width);
            let mut out = vec![0u8; rgb.len()];
            for oy in 0..out_h {
                for ox in 0..out_w {
                    let src_idx = (ox * width + oy) * 3;
                    let dst_idx = (oy * out_w + ox) * 3;
                    out[dst_idx..dst_idx + 3].copy_from_slice(&rgb[src_idx..src_idx + 3]);
                }
            }
            (out_w, out_h, out)
        }
        6 => {
            let (out_w, out_h) = (height, width);
            let mut out = vec![0u8; rgb.len()];
            for oy in 0..out_h {
                for ox in 0..out_w {
                    let src_idx = ((height - 1 - ox) * width + oy) * 3;
                    let dst_idx = (oy * out_w + ox) * 3;
                    out[dst_idx..dst_idx + 3].copy_from_slice(&rgb[src_idx..src_idx + 3]);
                }
            }
            (out_w, out_h, out)
        }
        7 => {
            let (out_w, out_h) = (height, width);
            let mut out = vec![0u8; rgb.len()];
            for oy in 0..out_h {
                let sx = width - 1 - oy;
                for ox in 0..out_w {
                    let src_idx = ((height - 1 - ox) * width + sx) * 3;
                    let dst_idx = (oy * out_w + ox) * 3;
                    out[dst_idx..dst_idx + 3].copy_from_slice(&rgb[src_idx..src_idx + 3]);
                }
            }
            (out_w, out_h, out)
        }
        8 => {
            let (out_w, out_h) = (height, width);
            let mut out = vec![0u8; rgb.len()];
            for oy in 0..out_h {
                let sx = width - 1 - oy;
                for ox in 0..out_w {
                    let src_idx = (ox * width + sx) * 3;
                    let dst_idx = (oy * out_w + ox) * 3;
                    out[dst_idx..dst_idx + 3].copy_from_slice(&rgb[src_idx..src_idx + 3]);
                }
            }
            (out_w, out_h, out)
        }
        _ => (width, height, rgb),
    }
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

#[inline]
fn u16_to_u8_channel(v: u16) -> u8 {
    ((v as u32 * 255 + 32767) / 65535) as u8
}

#[inline]
fn blend_associated_over_u8(premul_src: u8, alpha: u8, bg: u8) -> u8 {
    if alpha == 0 {
        return bg;
    }
    if alpha == 255 {
        return premul_src;
    }
    let unpremul = ((u32::from(premul_src) * 255) / u32::from(alpha)).min(255) as u8;
    blend_over_u8(unpremul, alpha, bg)
}

/// Consume an RGBA8 buffer in place (`4 B/px` -> `3 B/px`) without allocating a second full-image buffer.
fn rgba8_vec_into_rgb8(mut rgba: Vec<u8>, bg: Option<u8>, associated_alpha: bool) -> Vec<u8> {
    let pixels = rgba.len() / 4;
    match bg {
        None => {
            for i in 0..pixels {
                let s = i * 4;
                let d = i * 3;
                rgba[d] = rgba[s];
                rgba[d + 1] = rgba[s + 1];
                rgba[d + 2] = rgba[s + 2];
            }
        }
        Some(bg) => {
            for i in 0..pixels {
                let s = i * 4;
                let d = i * 3;
                let r = rgba[s];
                let g = rgba[s + 1];
                let b = rgba[s + 2];
                let a = rgba[s + 3];
                if a == 255 {
                    rgba[d] = r;
                    rgba[d + 1] = g;
                    rgba[d + 2] = b;
                } else if a == 0 {
                    rgba[d] = bg;
                    rgba[d + 1] = bg;
                    rgba[d + 2] = bg;
                } else if associated_alpha {
                    rgba[d] = blend_associated_over_u8(r, a, bg);
                    rgba[d + 1] = blend_associated_over_u8(g, a, bg);
                    rgba[d + 2] = blend_associated_over_u8(b, a, bg);
                } else {
                    rgba[d] = blend_over_u8(r, a, bg);
                    rgba[d + 1] = blend_over_u8(g, a, bg);
                    rgba[d + 2] = blend_over_u8(b, a, bg);
                }
            }
        }
    }
    rgba.truncate(pixels * 3);
    rgba.shrink_to_fit();
    rgba
}

fn dynamic_image_to_rgb(
    decoded: DynamicImage,
    policy: AlphaPolicy,
    associated_alpha: bool,
) -> Vec<u8> {
    let bg_opt = match policy {
        AlphaPolicy::Drop => None,
        AlphaPolicy::CompositeGrey128 => Some(128u8),
        AlphaPolicy::CompositeWhite255 => Some(255u8),
    };
    match decoded {
        DynamicImage::ImageRgb8(img) => img.into_raw(),
        DynamicImage::ImageRgba8(img) => {
            rgba8_vec_into_rgb8(img.into_raw(), bg_opt, associated_alpha)
        }
        DynamicImage::ImageLuma8(img) => {
            let luma = img.into_raw();
            let mut rgb = Vec::with_capacity(luma.len() * 3);
            for g in luma {
                rgb.extend_from_slice(&[g, g, g]);
            }
            rgb
        }
        DynamicImage::ImageLumaA8(img) => {
            let la = img.into_raw();
            let mut rgb = Vec::with_capacity((la.len() / 2) * 3);
            for px in la.chunks_exact(2) {
                let g = match bg_opt {
                    None => px[0],
                    Some(bg) if associated_alpha => blend_associated_over_u8(px[0], px[1], bg),
                    Some(bg) => blend_over_u8(px[0], px[1], bg),
                };
                rgb.extend_from_slice(&[g, g, g]);
            }
            rgb
        }
        DynamicImage::ImageRgb16(img) => {
            let raw16 = img.into_raw();
            let mut rgb = Vec::with_capacity(raw16.len());
            for v in raw16 {
                rgb.push(u16_to_u8_channel(v));
            }
            rgb
        }
        DynamicImage::ImageRgba16(img) => {
            let raw16 = img.into_raw();
            let mut rgb = Vec::with_capacity((raw16.len() / 4) * 3);
            for px in raw16.chunks_exact(4) {
                let r = u16_to_u8_channel(px[0]);
                let g = u16_to_u8_channel(px[1]);
                let b = u16_to_u8_channel(px[2]);
                match bg_opt {
                    None => rgb.extend_from_slice(&[r, g, b]),
                    Some(bg) => {
                        let a = u16_to_u8_channel(px[3]);
                        if a == 255 {
                            rgb.extend_from_slice(&[r, g, b]);
                        } else if a == 0 {
                            rgb.extend_from_slice(&[bg, bg, bg]);
                        } else if associated_alpha {
                            rgb.extend_from_slice(&[
                                blend_associated_over_u8(r, a, bg),
                                blend_associated_over_u8(g, a, bg),
                                blend_associated_over_u8(b, a, bg),
                            ]);
                        } else {
                            rgb.extend_from_slice(&[
                                blend_over_u8(r, a, bg),
                                blend_over_u8(g, a, bg),
                                blend_over_u8(b, a, bg),
                            ]);
                        }
                    }
                }
            }
            rgb
        }
        DynamicImage::ImageLuma16(img) => {
            let raw16 = img.into_raw();
            let mut rgb = Vec::with_capacity(raw16.len() * 3);
            for v in raw16 {
                let g = u16_to_u8_channel(v);
                rgb.extend_from_slice(&[g, g, g]);
            }
            rgb
        }
        DynamicImage::ImageLumaA16(img) => {
            let raw16 = img.into_raw();
            let mut rgb = Vec::with_capacity((raw16.len() / 2) * 3);
            for px in raw16.chunks_exact(2) {
                let l = u16_to_u8_channel(px[0]);
                let g = match bg_opt {
                    None => l,
                    Some(bg) if associated_alpha => {
                        blend_associated_over_u8(l, u16_to_u8_channel(px[1]), bg)
                    }
                    Some(bg) => blend_over_u8(l, u16_to_u8_channel(px[1]), bg),
                };
                rgb.extend_from_slice(&[g, g, g]);
            }
            rgb
        }
        other => {
            let has_alpha = matches!(other.color(), ColorType::Rgba32F);
            match (bg_opt, has_alpha) {
                (Some(bg), true) => {
                    rgba8_vec_into_rgb8(other.into_rgba8().into_raw(), Some(bg), associated_alpha)
                }
                _ => other.into_rgb8().into_raw(),
            }
        }
    }
}

/// Decode an encoded image (JPEG, PNG, WebP, GIF, BMP, TIFF, ICO) into EXIF-oriented RGB8 with
/// mid-grey `(128, 128, 128)` alpha compositing (the canonical policy for SigLIP2 and EmbeddingGemma 2).
pub fn decode_image(bytes: &[u8], max_pixels: usize) -> Result<RgbImage> {
    Ok(decode_image_with_policy(bytes, max_pixels, AlphaPolicy::CompositeGrey128)?.image)
}

/// Decode an encoded image into RGB8 with an explicit [`AlphaPolicy`] and uppercase PIL format name.
pub fn decode_image_with_policy(
    bytes: &[u8],
    max_pixels: usize,
    policy: AlphaPolicy,
) -> Result<DecodedRgbImage> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        decode_image_with_policy_inner(bytes, max_pixels, policy)
    }))
    .unwrap_or_else(|payload| {
        Err(Error::invalid_input(format!(
            "image decoder panicked on malformed input: {}",
            panic_payload_message(payload)
        )))
    })
}

fn decode_image_with_policy_inner(
    bytes: &[u8],
    max_pixels: usize,
    policy: AlphaPolicy,
) -> Result<DecodedRgbImage> {
    let _profile = crate::profile::scope(crate::profile::Phase::Preprocess);
    if bytes.is_empty() {
        return Err(Error::invalid_input("image data is empty"));
    }
    let is_png = bytes.starts_with(b"\x89PNG\r\n\x1a\n");
    if is_png && inspect_png_chunks(bytes).has_bad_trns_crc {
        return decode_png_lenient(bytes, max_pixels, policy);
    }
    match decode_image_standard(bytes, max_pixels, policy) {
        Ok(img) => Ok(img),
        Err(primary_err) if is_png => {
            if primary_err.kind() == crate::error::ErrorKind::TooLarge {
                return Err(primary_err);
            }
            decode_png_lenient(bytes, max_pixels, policy).map_err(|fallback_err| {
                if fallback_err.kind() == crate::error::ErrorKind::TooLarge {
                    fallback_err
                } else {
                    Error::invalid_input(format!(
                        "{primary_err} (lenient PNG fallback also failed: {fallback_err})"
                    ))
                }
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
        .map_err(|error| Error::invalid_input(format!("detect image format: {error}")))?;
    let format = header_reader
        .format()
        .and_then(pil_format_name)
        .ok_or_else(|| Error::invalid_input("unsupported or unrecognized image format"))?;
    let (raw_w, raw_h) = header_reader
        .into_dimensions()
        .map_err(|error| Error::invalid_input(format!("read image dimensions: {error}")))?;
    let width = raw_w as usize;
    let height = raw_h as usize;
    if width == 0 || height == 0 {
        return Err(Error::invalid_input("decoded image has zero dimension"));
    }
    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| Error::too_large("decoded image dimensions overflow"))?;
    if pixels > max_pixels {
        return Err(Error::too_large(format!(
            "decoded image has {pixels} pixels, exceeding limit {max_pixels}"
        )));
    }

    let max_lossless_expanded = bytes
        .len()
        .saturating_mul(1032 * 32)
        .saturating_add(1024 * 1024);
    let mut tiff_info = TiffHeaderInfo::default();
    match format {
        "PNG" => {
            let min_out_bytes = pixels.saturating_mul(3);
            if min_out_bytes > max_lossless_expanded {
                return Err(Error::invalid_input(format!(
                    "PNG header claims {width}x{height} ({min_out_bytes} bytes), exceeding compressed stream capacity"
                )));
            }
        }
        "TIFF" => {
            tiff_info = inspect_tiff_ifd0(bytes, true).unwrap_or_default();
            if tiff_info.compression == 1 {
                let min_raw_bytes = pixels
                    .saturating_mul(tiff_info.bits_per_sample.max(1))
                    .saturating_mul(tiff_info.samples_per_pixel.max(1))
                    / 8;
                if bytes.len() < min_raw_bytes {
                    return Err(Error::invalid_input(format!(
                        "uncompressed TIFF claims {width}x{height} ({min_raw_bytes} bytes), but stream has {} bytes",
                        bytes.len()
                    )));
                }
            } else if pixels.saturating_mul(3) > max_lossless_expanded {
                return Err(Error::invalid_input(format!(
                    "TIFF header claims {width}x{height}, exceeding compressed stream capacity"
                )));
            }
        }
        "BMP" => {
            let bmp_comp = if bytes.len() >= 34 {
                u32::from_le_bytes([bytes[30], bytes[31], bytes[32], bytes[33]])
            } else {
                0
            };
            if bmp_comp == 0 && bytes.len() < pixels / 8 {
                return Err(Error::invalid_input(format!(
                    "uncompressed BMP claims {width}x{height}, exceeding {} stream bytes",
                    bytes.len()
                )));
            }
        }
        "JPEG" => {
            let j = inspect_jpeg_header(bytes);
            if !j.has_sos || !j.has_eoi_after_sos {
                return Err(Error::invalid_input(
                    "truncated JPEG stream (missing SOS or EOI marker)",
                ));
            }
            if pixels
                > bytes
                    .len()
                    .saturating_mul(2048)
                    .saturating_add(4 * 1024 * 1024)
            {
                return Err(Error::invalid_input(format!(
                    "JPEG header claims {width}x{height} ({pixels} pixels) with insufficient entropy data ({} bytes)",
                    bytes.len()
                )));
            }
        }
        _ => {}
    }

    let mut limits = Limits::default();
    limits.max_image_width = Some(raw_w);
    limits.max_image_height = Some(raw_h);
    let alloc_per_px: u64 = match format {
        "GIF" => 6,
        "TIFF" => {
            let src_bpp = (tiff_info.bits_per_sample.max(8).div_ceil(8)
                * tiff_info.samples_per_pixel.max(3)) as u64;
            src_bpp.saturating_mul(3).saturating_add(8).max(24)
        }
        _ => 24,
    };
    let alloc_slack: u64 = if format == "GIF" {
        4 * 1024 * 1024
    } else {
        16 * 1024 * 1024
    };
    limits.max_alloc = Some(
        (pixels as u64)
            .saturating_mul(alloc_per_px)
            .saturating_add(alloc_slack),
    );

    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|error| Error::invalid_input(format!("detect image format: {error}")))?;
    reader.limits(limits);
    let decoded = reader
        .decode()
        .map_err(|error| Error::invalid_input(format!("decode image: {error}")))?;
    if decoded.width() as usize != width || decoded.height() as usize != height {
        return Err(Error::invalid_input(format!(
            "decoded frame dimensions {}x{} do not match header dimensions {width}x{height}",
            decoded.width(),
            decoded.height()
        )));
    }
    let orient = if format == "TIFF" {
        tiff_info.orientation
    } else {
        extract_exif_orientation(bytes)
    };
    let assoc_alpha = format == "TIFF" && tiff_info.associated_alpha;
    let rgb = dynamic_image_to_rgb(decoded, policy, assoc_alpha);
    let (out_w, out_h, oriented_rgb) = apply_exif_orientation_rgb(width, height, rgb, orient);
    Ok(DecodedRgbImage {
        image: RgbImage::new(out_w, out_h, oriented_rgb)?,
        format,
    })
}

fn decode_png_lenient(
    bytes: &[u8],
    max_pixels: usize,
    policy: AlphaPolicy,
) -> Result<DecodedRgbImage> {
    let orient = extract_exif_orientation(bytes);
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    decoder.ignore_checksums(true);
    decoder.set_transformations(png::Transformations::EXPAND);
    let mut reader = decoder
        .read_info()
        .map_err(|error| Error::invalid_input(format!("read PNG header: {error}")))?;
    let (raw_w, raw_h) = reader.info().size();
    let width = raw_w as usize;
    let height = raw_h as usize;
    if width == 0 || height == 0 {
        return Err(Error::invalid_input("decoded PNG has zero dimension"));
    }
    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| Error::too_large("decoded PNG dimensions overflow"))?;
    if pixels > max_pixels {
        return Err(Error::too_large(format!(
            "decoded PNG has {pixels} pixels, exceeding limit {max_pixels}"
        )));
    }
    let buf_len = reader
        .output_buffer_size()
        .ok_or_else(|| Error::too_large("PNG output buffer size overflow"))?;
    let max_deflate_expanded = bytes
        .len()
        .saturating_mul(1032 * 32)
        .saturating_add(1024 * 1024);
    if buf_len > max_deflate_expanded {
        return Err(Error::invalid_input(format!(
            "PNG header claims {width}x{height} ({buf_len} bytes), exceeding compressed stream capacity"
        )));
    }
    let mut raw = Vec::new();
    raw.try_reserve_exact(buf_len)
        .map_err(|_| Error::too_large(format!("cannot allocate {buf_len} bytes for PNG frame")))?;
    raw.resize(buf_len, 0);
    let info = reader
        .next_frame(&mut raw)
        .map_err(|error| Error::invalid_input(format!("decode PNG frame: {error}")))?;
    let frame_len = info.buffer_size();
    let bg_opt = match policy {
        AlphaPolicy::Drop => None,
        AlphaPolicy::CompositeGrey128 => Some(128u8),
        AlphaPolicy::CompositeWhite255 => Some(255u8),
    };
    let is_16bit = info.bit_depth == png::BitDepth::Sixteen;
    let rgb = match (info.color_type, is_16bit) {
        (png::ColorType::Rgb, false) => {
            raw.truncate(frame_len);
            raw
        }
        (png::ColorType::Rgb, true) => {
            let frame = &raw[..frame_len];
            let mut out = Vec::with_capacity(pixels * 3);
            for b in frame.chunks_exact(2).take(pixels * 3) {
                out.push(u16_to_u8_channel(u16::from_be_bytes([b[0], b[1]])));
            }
            out
        }
        (png::ColorType::Rgba, false) => {
            raw.truncate(frame_len);
            rgba8_vec_into_rgb8(raw, bg_opt, false)
        }
        (png::ColorType::Rgba, true) => {
            let frame = &raw[..frame_len];
            let mut out = Vec::with_capacity(pixels * 3);
            for px in frame.chunks_exact(8).take(pixels) {
                let r = u16_to_u8_channel(u16::from_be_bytes([px[0], px[1]]));
                let g = u16_to_u8_channel(u16::from_be_bytes([px[2], px[3]]));
                let b = u16_to_u8_channel(u16::from_be_bytes([px[4], px[5]]));
                match bg_opt {
                    None => out.extend_from_slice(&[r, g, b]),
                    Some(bg) => {
                        let a = u16_to_u8_channel(u16::from_be_bytes([px[6], px[7]]));
                        if a == 255 {
                            out.extend_from_slice(&[r, g, b]);
                        } else if a == 0 {
                            out.extend_from_slice(&[bg, bg, bg]);
                        } else {
                            out.extend_from_slice(&[
                                blend_over_u8(r, a, bg),
                                blend_over_u8(g, a, bg),
                                blend_over_u8(b, a, bg),
                            ]);
                        }
                    }
                }
            }
            out
        }
        (png::ColorType::Grayscale, false) => {
            let frame = &raw[..frame_len];
            let mut out = Vec::with_capacity(pixels * 3);
            for &g in frame.iter().take(pixels) {
                out.extend_from_slice(&[g, g, g]);
            }
            out
        }
        (png::ColorType::Grayscale, true) => {
            let frame = &raw[..frame_len];
            let mut out = Vec::with_capacity(pixels * 3);
            for b in frame.chunks_exact(2).take(pixels) {
                let g = u16_to_u8_channel(u16::from_be_bytes([b[0], b[1]]));
                out.extend_from_slice(&[g, g, g]);
            }
            out
        }
        (png::ColorType::GrayscaleAlpha, false) => {
            let frame = &raw[..frame_len];
            let mut out = Vec::with_capacity(pixels * 3);
            for px in frame.chunks_exact(2).take(pixels) {
                let g = match bg_opt {
                    None => px[0],
                    Some(bg) => blend_over_u8(px[0], px[1], bg),
                };
                out.extend_from_slice(&[g, g, g]);
            }
            out
        }
        (png::ColorType::GrayscaleAlpha, true) => {
            let frame = &raw[..frame_len];
            let mut out = Vec::with_capacity(pixels * 3);
            for px in frame.chunks_exact(4).take(pixels) {
                let l = u16_to_u8_channel(u16::from_be_bytes([px[0], px[1]]));
                let g = match bg_opt {
                    None => l,
                    Some(bg) => {
                        let a = u16_to_u8_channel(u16::from_be_bytes([px[2], px[3]]));
                        blend_over_u8(l, a, bg)
                    }
                };
                out.extend_from_slice(&[g, g, g]);
            }
            out
        }
        (png::ColorType::Indexed, _) => {
            return Err(Error::invalid_input("PNG EXPAND left indexed color"));
        }
    };
    let (out_w, out_h, oriented_rgb) = apply_exif_orientation_rgb(width, height, rgb, orient);
    Ok(DecodedRgbImage {
        image: RgbImage::new(out_w, out_h, oriented_rgb)?,
        format: "PNG",
    })
}
