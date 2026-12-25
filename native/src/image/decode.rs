//! Canonical EXIF-oriented RGB8 decoding with strict pre-allocation limits, 16-bit rounding,
//! straight and associated-alpha compositing, and lenient-CRC PNG fallback.

use super::headers::{
    GifFirstFrame, TiffHeaderInfo, extract_exif_orientation, inspect_bmp_header,
    inspect_gif_first_frame, inspect_jpeg_header, inspect_png_chunks, inspect_png_ihdr,
    inspect_tiff_ifd0, peek_image_decode_info,
};
use super::{AlphaPolicy, DecodedRgbImage, RgbImage, panic_payload_message};
use crate::error::{Error, Result};
use image::{ColorType, DynamicImage, ImageBuffer, ImageDecoder, ImageFormat, ImageReader, Limits};
use std::io::Cursor;

/// Most bytes that one byte of a deflate stream can produce: a 258-byte match costs two bits.
const DEFLATE_MAX_EXPANSION: usize = 1032;
/// Most bytes that one byte of an LZW stream can produce: a 12-bit code stands for fewer than
/// 4096 bytes.
const LZW_MAX_EXPANSION: usize = 2731;
/// Most bytes that one byte of a PackBits stream can produce: a two-byte run holds 128 bytes.
const PACKBITS_MAX_EXPANSION: usize = 64;
/// Pixels that a JPEG stream is allowed to claim for each byte, plus a fixed allowance.
const JPEG_MAX_PIXELS_PER_BYTE: usize = 2048;
const JPEG_PIXEL_ALLOWANCE: usize = 4 * 1024 * 1024;

/// A buffer whose size comes from header fields. A refused allocation is an error for this
/// file, not a process abort.
fn try_zeroed<T: Clone + Default>(len: usize) -> Result<Vec<T>> {
    let mut buf = try_with_capacity(len)?;
    buf.resize(len, T::default());
    Ok(buf)
}

fn try_with_capacity<T>(len: usize) -> Result<Vec<T>> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(len).map_err(|_| {
        Error::too_large(format!(
            "cannot allocate {} bytes for the decoded image",
            len.saturating_mul(size_of::<T>())
        ))
    })?;
    Ok(buf)
}

/// Ask the allocator once for the estimated transient memory of this decode, and give it back.
///
/// The decoder crates allocate their own buffers and abort the process if an allocation is
/// refused. If the host cannot provide the estimate (an address-space limit, strict overcommit),
/// this request fails first, and the file gets an error instead. The request only reserves
/// address space: nothing writes to the pages, so it costs no memory.
///
/// This lowers the risk and is not a guarantee. The estimate can be too low, another thread can
/// take the memory between this request and the decode, and one large block is not the same as
/// the several blocks that the decoder asks for.
fn probe_decode_memory(bytes: &[u8], policy: AlphaPolicy) -> Result<()> {
    // A header that the estimate cannot read gets its error from the decoder.
    let Ok((width, height, bytes_per_pixel)) = peek_image_decode_info(bytes, policy) else {
        return Ok(());
    };
    let estimate = width.saturating_mul(height).saturating_mul(bytes_per_pixel);
    Vec::<u8>::new().try_reserve_exact(estimate).map_err(|_| {
        Error::too_large(format!(
            "cannot allocate the estimated {estimate} bytes to decode this {width}x{height} image"
        ))
    })
}

fn apply_exif_orientation_rgb(
    width: usize,
    height: usize,
    mut rgb: Vec<u8>,
    orientation: u8,
) -> Result<(usize, usize, Vec<u8>)> {
    Ok(match orientation {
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
            let mut out = try_zeroed::<u8>(rgb.len())?;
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
            let mut out = try_zeroed::<u8>(rgb.len())?;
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
            let mut out = try_zeroed::<u8>(rgb.len())?;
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
            let mut out = try_zeroed::<u8>(rgb.len())?;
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
    })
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
) -> Result<Vec<u8>> {
    let bg_opt = match policy {
        AlphaPolicy::Drop => None,
        AlphaPolicy::CompositeGrey128 => Some(128u8),
        AlphaPolicy::CompositeWhite255 => Some(255u8),
    };
    Ok(match decoded {
        DynamicImage::ImageRgb8(img) => img.into_raw(),
        DynamicImage::ImageRgba8(img) => {
            rgba8_vec_into_rgb8(img.into_raw(), bg_opt, associated_alpha)
        }
        DynamicImage::ImageLuma8(img) => {
            let luma = img.into_raw();
            let mut rgb = try_with_capacity(luma.len() * 3)?;
            for g in luma {
                rgb.extend_from_slice(&[g, g, g]);
            }
            rgb
        }
        DynamicImage::ImageLumaA8(img) => {
            let la = img.into_raw();
            let mut rgb = try_with_capacity((la.len() / 2) * 3)?;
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
            let mut rgb = try_with_capacity(raw16.len())?;
            for v in raw16 {
                rgb.push(u16_to_u8_channel(v));
            }
            rgb
        }
        DynamicImage::ImageRgba16(img) => {
            let raw16 = img.into_raw();
            let mut rgb = try_with_capacity((raw16.len() / 4) * 3)?;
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
            let mut rgb = try_with_capacity(raw16.len() * 3)?;
            for v in raw16 {
                let g = u16_to_u8_channel(v);
                rgb.extend_from_slice(&[g, g, g]);
            }
            rgb
        }
        DynamicImage::ImageLumaA16(img) => {
            let raw16 = img.into_raw();
            let mut rgb = try_with_capacity((raw16.len() / 2) * 3)?;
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
    })
}

/// Decode an encoded image (JPEG, PNG, WebP, GIF, BMP, TIFF, ICO) into EXIF-oriented RGB8 with
/// mid-grey `(128, 128, 128)` alpha compositing (the canonical policy for SigLIP2 and EmbeddingGemma 2).
pub fn decode_image(bytes: &[u8], max_pixels: usize) -> Result<RgbImage> {
    Ok(decode_image_with_policy(bytes, max_pixels, AlphaPolicy::CompositeGrey128)?.image)
}

/// Decode an encoded image into RGB8 with an explicit [`AlphaPolicy`] and uppercase PIL format name.
///
/// Every caller decodes through this function. Both decoder paths behind it (`image` and the
/// lenient PNG reader) check the header claims first and then call `probe_decode_memory`, so
/// the result of a header check does not depend on the free memory of the host.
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

    let tiff_info = if format == "TIFF" {
        inspect_tiff_ifd0(bytes, true).unwrap_or_default()
    } else {
        TiffHeaderInfo::default()
    };
    let gif_frame = if format == "GIF" {
        inspect_gif_first_frame(bytes)
    } else {
        None
    };
    check_stream_capacity(format, bytes, width, height, &tiff_info, gif_frame.as_ref())?;

    let mut limits = Limits::default();
    limits.max_image_width = Some(raw_w);
    limits.max_image_height = Some(raw_h);
    limits.max_alloc = Some(match format {
        // The RGBA canvas plus the RGBA buffer of a frame that does not span the screen width.
        "GIF" => {
            let frame_pixels = gif_frame.map_or(0, |f| f.frame_pixels());
            (pixels as u64)
                .saturating_add(frame_pixels as u64)
                .saturating_mul(4)
                .saturating_add(1024 * 1024)
        }
        "TIFF" => {
            let src_bpp = (tiff_info.bits_per_sample.max(8).div_ceil(8)
                * tiff_info.samples_per_pixel.max(3)) as u64;
            (pixels as u64)
                .saturating_mul(src_bpp.saturating_mul(3).saturating_add(8).max(24))
                .saturating_add(16 * 1024 * 1024)
        }
        _ => (pixels as u64)
            .saturating_mul(24)
            .saturating_add(16 * 1024 * 1024),
    });

    probe_decode_memory(bytes, policy)?;
    let decoded = decode_to_dynamic_image(bytes, limits)?;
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
    let rgb = dynamic_image_to_rgb(decoded, policy, assoc_alpha)?;
    let (out_w, out_h, oriented_rgb) = apply_exif_orientation_rgb(width, height, rgb, orient)?;
    Ok(DecodedRgbImage {
        image: RgbImage::new(out_w, out_h, oriented_rgb)?,
        format,
    })
}

/// Reject a PNG whose scanlines cannot come out of an `IDAT` stream of this length.
fn check_png_stream_capacity(bytes: &[u8], width: usize, height: usize) -> Result<()> {
    let Some(ihdr) = inspect_png_ihdr(bytes) else {
        return Ok(());
    };
    let min_raw_bytes = ihdr.min_raw_bytes();
    if min_raw_bytes > bytes.len().saturating_mul(DEFLATE_MAX_EXPANSION) {
        return Err(Error::invalid_input(format!(
            "PNG header claims {width}x{height} ({min_raw_bytes} bytes), exceeding compressed stream capacity"
        )));
    }
    Ok(())
}

/// Reject a file whose header claims more pixel data than its stream can hold, before any
/// buffer of the claimed size exists. Each rule is a property of the compression method, so a
/// valid file passes whatever its content is. WebP, run-length BMP and the GIF logical screen
/// have no such bound: a constant-colour image of any size fits in a few bytes.
fn check_stream_capacity(
    format: &str,
    bytes: &[u8],
    width: usize,
    height: usize,
    tiff_info: &TiffHeaderInfo,
    gif_frame: Option<&GifFirstFrame>,
) -> Result<()> {
    let pixels = width.saturating_mul(height);
    let stream_len = bytes.len();
    match format {
        "PNG" => check_png_stream_capacity(bytes, width, height)?,
        "TIFF" => {
            let min_raw_bytes = pixels
                .saturating_mul(tiff_info.bits_per_sample.max(1))
                .saturating_mul(tiff_info.samples_per_pixel.max(1))
                / 8;
            let max_expansion = match tiff_info.compression {
                1 => {
                    if stream_len < min_raw_bytes {
                        return Err(Error::invalid_input(format!(
                            "uncompressed TIFF claims {width}x{height} ({min_raw_bytes} bytes), but stream has {stream_len} bytes"
                        )));
                    }
                    return Ok(());
                }
                // CCITT Group 4 codes a row that repeats the row above in one bit, so only the
                // row count is bounded.
                4 => {
                    if height > stream_len.saturating_mul(8) {
                        return Err(Error::invalid_input(format!(
                            "TIFF header claims {height} Group 4 rows, exceeding compressed stream capacity"
                        )));
                    }
                    return Ok(());
                }
                5 => LZW_MAX_EXPANSION,
                7 => {
                    return check_jpeg_pixel_capacity(stream_len, width, height);
                }
                8 | 0x80B2 => DEFLATE_MAX_EXPANSION,
                0x8005 => PACKBITS_MAX_EXPANSION,
                // The `tiff` crate is built with the methods above only (its `deflate`, `fax`,
                // `jpeg` and `lzw` features), so it refuses every other method as well.
                other => {
                    return Err(Error::invalid_input(format!(
                        "unsupported TIFF compression method {other}"
                    )));
                }
            };
            if min_raw_bytes > stream_len.saturating_mul(max_expansion) {
                return Err(Error::invalid_input(format!(
                    "TIFF header claims {width}x{height} ({min_raw_bytes} bytes), exceeding compressed stream capacity"
                )));
            }
        }
        "BMP" => {
            // Uncompressed layouts only; a run-length stream can skip any number of pixels.
            if let Some((bit_count, 0 | 3 | 6)) = inspect_bmp_header(bytes)
                && stream_len < pixels.saturating_mul(bit_count) / 8
            {
                return Err(Error::invalid_input(format!(
                    "uncompressed BMP claims {width}x{height}, exceeding {stream_len} stream bytes"
                )));
            }
        }
        "GIF" => {
            // The frame holds one LZW-coded index per pixel. The logical screen around a
            // smaller frame has no data, so the stream length does not bound it.
            if let Some(frame) = gif_frame
                && frame.frame_pixels() > stream_len.saturating_mul(LZW_MAX_EXPANSION)
            {
                return Err(Error::invalid_input(format!(
                    "GIF frame claims {}x{}, exceeding compressed stream capacity",
                    frame.width, frame.height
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
            check_jpeg_pixel_capacity(stream_len, width, height)?;
        }
        _ => {}
    }
    Ok(())
}

fn check_jpeg_pixel_capacity(stream_len: usize, width: usize, height: usize) -> Result<()> {
    let pixels = width.saturating_mul(height);
    if pixels
        > stream_len
            .saturating_mul(JPEG_MAX_PIXELS_PER_BYTE)
            .saturating_add(JPEG_PIXEL_ALLOWANCE)
    {
        return Err(Error::invalid_input(format!(
            "JPEG header claims {width}x{height} ({pixels} pixels) with insufficient entropy data ({stream_len} bytes)"
        )));
    }
    Ok(())
}

/// Decode with `image`, with the output buffer allocated here so that a refused allocation is an
/// error. The output buffer counts against `limits.max_alloc` before the decoder gets the rest,
/// as in `ImageReader::decode`.
fn decode_to_dynamic_image(bytes: &[u8], limits: Limits) -> Result<DynamicImage> {
    let decode_error = |error| Error::invalid_input(format!("decode image: {error}"));
    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|error| Error::invalid_input(format!("detect image format: {error}")))?;
    reader.limits(limits.clone());
    let mut decoder = reader.into_decoder().map_err(decode_error)?;
    let (width, height) = decoder.dimensions();
    let color = decoder.color_type();
    let total_bytes = decoder.total_bytes();
    let mut remaining = limits;
    remaining.reserve(total_bytes).map_err(decode_error)?;
    decoder.set_limits(remaining).map_err(decode_error)?;
    let total_bytes = usize::try_from(total_bytes)
        .map_err(|_| Error::too_large("decoded image size overflows"))?;

    macro_rules! read_into {
        ($sample:ty, $variant:ident) => {{
            let mut buf = try_zeroed::<$sample>(total_bytes / size_of::<$sample>())?;
            decoder
                .read_image(bytemuck::cast_slice_mut(buf.as_mut_slice()))
                .map_err(decode_error)?;
            ImageBuffer::from_raw(width, height, buf).map(DynamicImage::$variant)
        }};
    }
    let image = match color {
        ColorType::L8 => read_into!(u8, ImageLuma8),
        ColorType::La8 => read_into!(u8, ImageLumaA8),
        ColorType::Rgb8 => read_into!(u8, ImageRgb8),
        ColorType::Rgba8 => read_into!(u8, ImageRgba8),
        ColorType::L16 => read_into!(u16, ImageLuma16),
        ColorType::La16 => read_into!(u16, ImageLumaA16),
        ColorType::Rgb16 => read_into!(u16, ImageRgb16),
        ColorType::Rgba16 => read_into!(u16, ImageRgba16),
        ColorType::Rgb32F => read_into!(f32, ImageRgb32F),
        ColorType::Rgba32F => read_into!(f32, ImageRgba32F),
        other => {
            return Err(Error::invalid_input(format!(
                "unsupported decoded color type {other:?}"
            )));
        }
    };
    image.ok_or_else(|| Error::invalid_input("decoded buffer does not match image dimensions"))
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
    check_png_stream_capacity(bytes, width, height)?;
    probe_decode_memory(bytes, policy)?;
    let mut raw = try_zeroed::<u8>(buf_len)?;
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
            let mut out = try_with_capacity(pixels * 3)?;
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
            let mut out = try_with_capacity(pixels * 3)?;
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
            let mut out = try_with_capacity(pixels * 3)?;
            for &g in frame.iter().take(pixels) {
                out.extend_from_slice(&[g, g, g]);
            }
            out
        }
        (png::ColorType::Grayscale, true) => {
            let frame = &raw[..frame_len];
            let mut out = try_with_capacity(pixels * 3)?;
            for b in frame.chunks_exact(2).take(pixels) {
                let g = u16_to_u8_channel(u16::from_be_bytes([b[0], b[1]]));
                out.extend_from_slice(&[g, g, g]);
            }
            out
        }
        (png::ColorType::GrayscaleAlpha, false) => {
            let frame = &raw[..frame_len];
            let mut out = try_with_capacity(pixels * 3)?;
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
            let mut out = try_with_capacity(pixels * 3)?;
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
    let (out_w, out_h, oriented_rgb) = apply_exif_orientation_rgb(width, height, rgb, orient)?;
    Ok(DecodedRgbImage {
        image: RgbImage::new(out_w, out_h, oriented_rgb)?,
        format: "PNG",
    })
}
