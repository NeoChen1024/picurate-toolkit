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
/// Upper bound on pixels decoded in Rust for local batch tools; larger files return an error so
/// Python callers fall back to Pillow or skip cleanly instead of hitting an OOM process abort.
pub const BATCH_MAX_IMAGE_PIXELS: usize = 512_000_000;

fn panic_payload_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unexpected image decoder panic".to_owned()
    }
}

/// How alpha channels and `tRNS` color-key transparency are converted to 3-channel RGB8 during image decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AlphaPolicy {
    /// Alpha-composite over mid-grey `(128, 128, 128)`, used by SigLIP2, EmbeddingGemma 2, and `pixel_check`.
    #[default]
    CompositeGrey128,
    /// Alpha-composite over white `(255, 255, 255)`, used by `ViTDetTagger` and Dataset Editor.
    CompositeWhite255,
    /// Drop alpha without compositing.
    Drop,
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
        if width == 0 || height == 0 || rgb.len() != width.saturating_mul(height).saturating_mul(3)
        {
            return Err(Error::invalid_input(format!(
                "invalid RGB image shape {width}x{height} with {} bytes",
                rgb.len()
            )));
        }
        Ok(Self { width, height, rgb })
    }
}

/// Inspect encoded image dimensions and conservative transient decode bytes-per-pixel without
/// allocating a pixel buffer (including bad-CRC PNGs).
pub fn peek_image_decode_info(bytes: &[u8], policy: AlphaPolicy) -> Result<(usize, usize, usize)> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        peek_image_decode_info_inner(bytes, policy)
    }))
    .unwrap_or_else(|payload| {
        Err(Error::invalid_input(format!(
            "image header inspection panicked: {}",
            panic_payload_message(payload)
        )))
    })
}

fn crc32_png_chunk(chunk_type: &[u8], data: &[u8]) -> u32 {
    const TABLE: [u32; 16] = [
        0x0000_0000,
        0x1DB7_1064,
        0x3B6E_20C8,
        0x26D9_30AC,
        0x76DC_4190,
        0x6B6B_51F4,
        0x4DB2_6158,
        0x5005_713C,
        0xEDB8_8320,
        0xF00F_9344,
        0xD6D6_A3E8,
        0xCB61_B38C,
        0x9B64_C2B0,
        0x86D3_D2D4,
        0xA00A_E278,
        0xBDBDF21C,
    ];
    let mut crc = 0xFFFF_FFFFu32;
    for &b in chunk_type.iter().chain(data.iter()) {
        crc = TABLE[((crc ^ u32::from(b)) & 0x0F) as usize] ^ (crc >> 4);
        crc = TABLE[((crc ^ (u32::from(b) >> 4)) & 0x0F) as usize] ^ (crc >> 4);
    }
    !crc
}

#[derive(Debug, Clone, Copy)]
struct TiffHeaderInfo {
    orientation: u8,
    bits_per_sample: usize,
    samples_per_pixel: usize,
    compression: u16,
    associated_alpha: bool,
    sample_format: u16,
}

impl Default for TiffHeaderInfo {
    fn default() -> Self {
        Self {
            orientation: 1,
            bits_per_sample: 8,
            samples_per_pixel: 3,
            compression: 1,
            associated_alpha: false,
            sample_format: 1,
        }
    }
}

fn inspect_tiff_ifd0(tiff: &[u8], allow_long_orient: bool) -> Option<TiffHeaderInfo> {
    if tiff.len() < 8 {
        return None;
    }
    let le = match &tiff[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let read_u16 = |off: usize| -> Option<u16> {
        let b = tiff.get(off..off + 2)?;
        Some(if le {
            u16::from_le_bytes([b[0], b[1]])
        } else {
            u16::from_be_bytes([b[0], b[1]])
        })
    };
    let read_u32 = |off: usize| -> Option<u32> {
        let b = tiff.get(off..off + 4)?;
        Some(if le {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        } else {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        })
    };
    if read_u16(2)? != 42 {
        return None;
    }
    let ifd0_off = read_u32(4)? as usize;
    let entry_count = (read_u16(ifd0_off)? as usize).min(512);
    let entries_base = ifd0_off.checked_add(2)?;
    let mut info = TiffHeaderInfo::default();
    let mut saw_spp = false;
    let mut bps_count = 0usize;

    let read_short_or_long_first = |field_type: u16, count: usize, val_off: usize| -> Option<u32> {
        if count == 0 {
            return None;
        }
        match field_type {
            3 => {
                if count <= 2 {
                    read_u16(val_off).map(u32::from)
                } else {
                    let ptr = read_u32(val_off)? as usize;
                    read_u16(ptr).map(u32::from)
                }
            }
            4 => {
                if count == 1 {
                    read_u32(val_off)
                } else {
                    let ptr = read_u32(val_off)? as usize;
                    read_u32(ptr)
                }
            }
            _ => None,
        }
    };

    for idx in 0..entry_count {
        let entry_off = entries_base.checked_add(idx * 12)?;
        if entry_off.checked_add(12)? > tiff.len() {
            break;
        }
        let tag = read_u16(entry_off)?;
        let field_type = read_u16(entry_off + 2)?;
        let count = read_u32(entry_off + 4)? as usize;
        let val_off = entry_off + 8;
        match tag {
            0x0102 if field_type == 3 && count > 0 => {
                bps_count = count.min(16);
                let mut max_bps = 0usize;
                if count <= 2 {
                    for c in 0..count {
                        if let Some(v) = read_u16(val_off + c * 2) {
                            max_bps = max_bps.max(usize::from(v));
                        }
                    }
                } else if let Some(ptr) = read_u32(val_off) {
                    let base = ptr as usize;
                    for c in 0..bps_count {
                        if let Some(v) = read_u16(base.saturating_add(c * 2)) {
                            max_bps = max_bps.max(usize::from(v));
                        }
                    }
                }
                if max_bps > 0 {
                    info.bits_per_sample = max_bps.min(64);
                }
            }
            0x0103 => {
                if let Some(v) = read_short_or_long_first(field_type, count, val_off) {
                    info.compression = u16::try_from(v).unwrap_or(1);
                }
            }
            0x0112 if count == 1 => {
                let val = match field_type {
                    3 => read_u16(val_off).map(u32::from),
                    4 if allow_long_orient => read_u32(val_off),
                    _ => None,
                };
                if let Some(v) = val
                    && (1..=8).contains(&v)
                {
                    info.orientation = v as u8;
                }
            }
            0x0115 => {
                if let Some(v) = read_short_or_long_first(field_type, count, val_off)
                    && v > 0
                {
                    info.samples_per_pixel = (v as usize).min(16);
                    saw_spp = true;
                }
            }
            0x0152 => {
                let first = match field_type {
                    1 if count <= 4 => tiff.get(val_off).copied().map(u32::from),
                    1 => read_u32(val_off)
                        .and_then(|p| tiff.get(p as usize).copied())
                        .map(u32::from),
                    _ => read_short_or_long_first(field_type, count, val_off),
                };
                if first == Some(1) {
                    info.associated_alpha = true;
                }
            }
            0x0153 => {
                if let Some(v) = read_short_or_long_first(field_type, count, val_off) {
                    info.sample_format = u16::try_from(v).unwrap_or(1);
                }
            }
            _ => {}
        }
    }
    if !saw_spp && bps_count > 0 {
        info.samples_per_pixel = bps_count;
    }
    Some(info)
}

fn parse_tiff_orientation(tiff: &[u8], allow_long_orient: bool) -> Option<u8> {
    inspect_tiff_ifd0(tiff, allow_long_orient).map(|i| i.orientation)
}

#[derive(Debug, Clone, Copy)]
struct JpegHeaderInfo {
    orientation: u8,
    is_progressive: bool,
    components: u8,
    has_sos: bool,
    has_eoi_after_sos: bool,
}

impl Default for JpegHeaderInfo {
    fn default() -> Self {
        Self {
            orientation: 1,
            is_progressive: false,
            components: 3,
            has_sos: false,
            has_eoi_after_sos: false,
        }
    }
}

fn inspect_jpeg_header(bytes: &[u8]) -> JpegHeaderInfo {
    let mut info = JpegHeaderInfo::default();
    if !bytes.starts_with(&[0xFF, 0xD8]) {
        return info;
    }
    let mut pos = 2usize;
    let mut seen_exif_app1 = false;
    while pos + 1 < bytes.len() {
        if bytes[pos] != 0xFF {
            break;
        }
        while pos < bytes.len() && bytes[pos] == 0xFF {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let marker = bytes[pos];
        pos += 1;
        if marker == 0xD9 {
            break;
        }
        if marker == 0x00 || marker == 0x01 || (0xD0..=0xD8).contains(&marker) {
            continue;
        }
        let Some(len_bytes) = bytes.get(pos..pos + 2) else {
            break;
        };
        let seg_len = u16::from_be_bytes([len_bytes[0], len_bytes[1]]) as usize;
        if seg_len < 2 {
            break;
        }
        let Some(seg_end) = pos.checked_add(seg_len) else {
            break;
        };
        let Some(payload) = bytes.get(pos + 2..seg_end) else {
            break;
        };
        if marker == 0xDA {
            info.has_sos = true;
            info.has_eoi_after_sos = bytes[seg_end..].windows(2).rev().any(|w| w == [0xFF, 0xD9]);
            break;
        }
        if marker == 0xE1
            && !seen_exif_app1
            && let Some(tiff) = payload.strip_prefix(b"Exif\0\0")
        {
            // Inspect only the first Exif APP1 segment (`RI-07`), matching Exif 2.32 and Pillow.
            seen_exif_app1 = true;
            if let Some(o) = parse_tiff_orientation(tiff, false) {
                info.orientation = o;
            }
        } else if matches!(
            marker,
            0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF
        ) {
            if matches!(marker, 0xC2 | 0xC6 | 0xCA | 0xCE) {
                info.is_progressive = true;
            }
            if let Some(&nf) = payload.get(5)
                && nf > 0
            {
                info.components = nf;
            }
        }
        pos = seg_end;
    }
    info
}

#[derive(Debug, Clone, Copy)]
struct PngHeaderInfo {
    orientation: u8,
    has_bad_trns_crc: bool,
}

fn inspect_png_chunks(bytes: &[u8]) -> PngHeaderInfo {
    let mut info = PngHeaderInfo {
        orientation: 1,
        has_bad_trns_crc: false,
    };
    if !bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return info;
    }
    let mut pos = 8usize;
    while let Some(hdr) = bytes.get(pos..pos + 8) {
        let chunk_len = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as usize;
        let chunk_type = &hdr[4..8];
        let Some(data_start) = pos.checked_add(8) else {
            break;
        };
        let Some(data_end) = data_start.checked_add(chunk_len) else {
            break;
        };
        let Some(next_pos) = data_end.checked_add(4) else {
            break;
        };
        if next_pos > bytes.len() {
            break;
        }
        let data = &bytes[data_start..data_end];
        let crc_bytes = &bytes[data_end..next_pos];
        let stored_crc =
            u32::from_be_bytes([crc_bytes[0], crc_bytes[1], crc_bytes[2], crc_bytes[3]]);
        if chunk_type == b"eXIf" {
            // Use the last valid-CRC `eXIf` chunk (`RI-07`), matching Pillow's `PngImagePlugin`.
            if crc32_png_chunk(chunk_type, data) == stored_crc {
                let tiff = data.strip_prefix(b"Exif\0\0").unwrap_or(data);
                info.orientation = parse_tiff_orientation(tiff, false).unwrap_or(1);
            }
        } else if chunk_type == b"tRNS" {
            if crc32_png_chunk(chunk_type, data) != stored_crc {
                info.has_bad_trns_crc = true;
            }
        } else if chunk_type == b"IEND" {
            break;
        }
        pos = next_pos;
    }
    info
}

#[derive(Debug, Clone, Copy)]
struct WebpHeaderInfo {
    orientation: u8,
    bpp: usize,
}

fn inspect_webp_header(bytes: &[u8]) -> WebpHeaderInfo {
    let mut info = WebpHeaderInfo {
        orientation: 1,
        bpp: 11,
    };
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WEBP" {
        return info;
    }
    let mut pos = 12usize;
    let mut saw_first_image_chunk = false;
    let mut exif_allowed = true;
    while let Some(hdr) = bytes.get(pos..pos + 8) {
        let chunk_type = &hdr[0..4];
        let chunk_len = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
        let Some(data_start) = pos.checked_add(8) else {
            break;
        };
        let Some(data_end) = data_start.checked_add(chunk_len) else {
            break;
        };
        if data_end > bytes.len() {
            break;
        }
        let data = &bytes[data_start..data_end];
        if !saw_first_image_chunk {
            match chunk_type {
                b"VP8X" => {
                    saw_first_image_chunk = true;
                    let flags = data.first().copied().unwrap_or(0);
                    let animated = (flags & 0x02) != 0;
                    let has_alpha = (flags & 0x10) != 0;
                    exif_allowed = (flags & 0x08) != 0;
                    info.bpp = if animated {
                        13
                    } else if has_alpha {
                        11
                    } else {
                        6
                    };
                }
                b"VP8 " | b"VP8L" => {
                    saw_first_image_chunk = true;
                    info.bpp = 6;
                }
                _ => {}
            }
        }
        if chunk_type == b"EXIF" && exif_allowed {
            let tiff = data.strip_prefix(b"Exif\0\0").unwrap_or(data);
            if let Some(o) = parse_tiff_orientation(tiff, false) {
                info.orientation = o;
                break;
            }
        }
        let padded = chunk_len.saturating_add(chunk_len & 1);
        let Some(next_pos) = data_start.checked_add(padded) else {
            break;
        };
        pos = next_pos;
    }
    info
}

/// Extract EXIF Orientation (`1..=8`, defaulting to `1`) from JPEG APP1, PNG `eXIf`, WebP `EXIF`, or TIFF IFD0.
pub fn extract_exif_orientation(bytes: &[u8]) -> u8 {
    if bytes.starts_with(b"II\x2a\x00") || bytes.starts_with(b"MM\x00\x2a") {
        return parse_tiff_orientation(bytes, true).unwrap_or(1);
    }
    if bytes.starts_with(&[0xFF, 0xD8]) {
        return inspect_jpeg_header(bytes).orientation;
    }
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return inspect_png_chunks(bytes).orientation;
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return inspect_webp_header(bytes).orientation;
    }
    1
}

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
            // Transpose: out(ox, oy) = src(oy, ox), shape (height, width)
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
            // Rotate 90 CW: out(ox, oy) = src(oy, height - 1 - ox), shape (height, width)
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
            // Transverse: out(ox, oy) = src(width - 1 - oy, height - 1 - ox), shape (height, width)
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
            // Rotate 270 CW (90 CCW): out(ox, oy) = src(width - 1 - oy, ox), shape (height, width)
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

fn peek_image_decode_info_inner(
    bytes: &[u8],
    policy: AlphaPolicy,
) -> Result<(usize, usize, usize)> {
    if bytes.is_empty() {
        return Err(Error::invalid_input("image data is empty"));
    }
    let orient = extract_exif_orientation(bytes);
    let swaps_axes = (5..=8).contains(&orient);
    let orient_extra_bpp = if swaps_axes { 3usize } else { 0usize };
    let is_png = bytes.starts_with(b"\x89PNG\r\n\x1a\n");
    if is_png && bytes.len() >= 26 && &bytes[12..16] == b"IHDR" {
        let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as usize;
        let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]) as usize;
        let bit_depth = bytes[24];
        let color_type = bytes[25];
        if w > 0 && h > 0 {
            let bpp = match (bit_depth, color_type, policy) {
                (16, 6, _) => 11, // Rgba16 (8 B/px) + RGB8 output (3 B/px)
                (16, 2, _) => 11, // Rgb16 (6 B/px; +tRNS -> 8 B/px) + RGB8 output (3 B/px)
                (16, 4, _) => 7,  // La16 (4 B/px) + RGB8 output (3 B/px)
                (16, _, _) => 7,  // L16 (2 B/px; +tRNS -> 4 B/px) + RGB8 output (3 B/px)
                (_, 6, _) => 5,   // Rgba8 consumed in-place (4 B/px + decoder row slack)
                (_, 2, _) => 6,   // Rgb8 (tRNS may expand to Rgba8: <= 4-6 B/px)
                _ => 6,
            } + orient_extra_bpp;
            let (out_w, out_h) = if swaps_axes { (h, w) } else { (w, h) };
            return Ok((out_w, out_h, bpp));
        }
    }
    let std_reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|error| Error::invalid_input(format!("detect image format: {error}")))?;
    let fmt = std_reader.format();
    let std_dims = std_reader
        .into_dimensions()
        .map_err(|error| Error::invalid_input(format!("read image dimensions: {error}")));
    let (raw_w, raw_h) = match std_dims {
        Ok(dims) => dims,
        Err(err) if is_png => {
            let mut decoder = png::Decoder::new(Cursor::new(bytes));
            decoder.ignore_checksums(true);
            let reader = decoder.read_info().map_err(|fb| {
                Error::invalid_input(format!("{err} (lenient PNG header also failed: {fb})"))
            })?;
            reader.info().size()
        }
        Err(err) => return Err(err),
    };
    let width = raw_w as usize;
    let height = raw_h as usize;
    if width == 0 || height == 0 {
        return Err(Error::invalid_input("decoded image has zero dimension"));
    }
    // Derive container transient bytes/pixel from cheap header fields (`SH-11`, `RI-10`):
    // - Baseline YCbCr JPEG uses ~3 B/px (`4 B/px` budget admits the full 179 Mpx default under 1 GiB),
    //   while progressive 4:4:4 (~9 B/px) and progressive 4-component CMYK (~11.3 B/px) get 10-13 B/px.
    // - Opaque/lossless WebP uses ~4 B/px (`6 B/px`), lossy alpha 11 B/px, animated alpha 13 B/px.
    // - TIFF scales with IFD0 `BitsPerSample * SamplesPerPixel` (`2 * src_bpp + 3`, covering 16-24 B/px
    //   for RGBA16 and float32 TIFFs).
    let bpp = match fmt {
        Some(ImageFormat::Jpeg) => {
            let j = inspect_jpeg_header(bytes);
            match (j.is_progressive, j.components >= 4) {
                (false, false) => 4,
                (false, true) => 7,
                (true, false) => 10,
                (true, true) => 13,
            }
        }
        Some(ImageFormat::WebP) => inspect_webp_header(bytes).bpp,
        Some(ImageFormat::Tiff) => {
            let t = inspect_tiff_ifd0(bytes, true).unwrap_or_default();
            let src_bpp = t
                .bits_per_sample
                .max(8)
                .div_ceil(8)
                .saturating_mul(t.samples_per_pixel.max(3));
            src_bpp.saturating_mul(2).saturating_add(3).max(10)
        }
        Some(ImageFormat::Bmp | ImageFormat::Gif | ImageFormat::Ico) => 6,
        _ => 12,
    } + orient_extra_bpp;
    let (out_w, out_h) = if swaps_axes {
        (height, width)
    } else {
        (width, height)
    };
    Ok((out_w, out_h, bpp))
}

/// Inspect EXIF-oriented image dimensions without allocating a pixel buffer (including bad-CRC PNGs).
pub fn peek_image_dimensions(bytes: &[u8]) -> Result<(usize, usize)> {
    let (w, h, _) = peek_image_decode_info(bytes, AlphaPolicy::CompositeGrey128)?;
    Ok((w, h))
}

/// Decode an encoded image (JPEG, PNG, WebP, GIF, BMP, TIFF, ICO) into EXIF-oriented RGB8 with
/// mid-grey `(128, 128, 128)` alpha compositing (the canonical policy for SigLIP2 and EmbeddingGemma 2).
pub fn decode_image(bytes: &[u8], max_pixels: usize) -> Result<RgbImage> {
    Ok(decode_image_with_policy(bytes, max_pixels, AlphaPolicy::CompositeGrey128)?.image)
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
    // Matches `image` crate `<u8 as FromPrimitive>::from_u16` (`(v * 255 + 32767) / 65535`).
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
    // Match Pillow/libtiff unpremultiply (`(c * 255) / a`) followed by straight-alpha composite.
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
        // Strict `image` crate silently drops ancillary `tRNS` chunks with bad CRCs (`RI-06`);
        // route directly to `decode_png_lenient` so `tRNS` transparency is applied like Pillow.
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

    // Pre-decode compressed stream plausibility bounds (`RI-09`, `RI-12`) so forged 69-byte PNGs,
    // 270-byte uncompressed TIFFs, or 4 KB 400-Mpx JPEGs never trigger multi-GB infallible
    // decoder allocations, and truncated JPEGs missing EOI fall back cleanly to Pillow.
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
    // Bound decoder working memory strictly by declared pixels (`IO-06`, `RI-01`):
    // - GIF keeps a tight `6 B/px + 4 MiB` ceiling so small-canvas GIFs cannot smuggle huge frames.
    // - TIFF scales with source `BitsPerSample * SamplesPerPixel` (`3 * src_bpp + 8`, at least 24 B/px)
    //   so single-strip RGB16 (18 B/px), RGBA16 (24 B/px), and RGBF32/RGBAF32 (36-48 B/px) TIFFs succeed.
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
    // Expand <8-bit, palette, and tRNS color-key transparency at native bit depth (preserving full
    // 16-bit samples so 16-bit tRNS matches exact u16 keys and 16->8 quantization uses rounded /257).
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
    // RFC 1951 deflate theoretical maximum expansion is 1032:1, and 1-bit indexed/grayscale PNG
    // expanded to 32-bit RGBA8 adds at most 32x. Reject bit-flipped IHDR sizes that cannot possibly
    // be backed by the compressed byte stream before reserving memory.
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

/// Downscale a decoded `RgbImage` immediately to EmbeddingGemma 2's target `u8` resolution
/// (`<= 1.85 MiB` at budget 280, `<= 7.38 MiB` at budget 1120) so full-resolution pixels can drop.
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

#[cfg(test)]
mod tests {
    use super::*;

    fn png_chunk(chunk_type: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut crc_input = Vec::with_capacity(4 + data.len());
        crc_input.extend_from_slice(chunk_type);
        crc_input.extend_from_slice(data);
        let mut crc = 0xFFFF_FFFFu32;
        for &b in &crc_input {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = if (crc & 1) != 0 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        crc = !crc;
        let mut out = Vec::with_capacity(12 + data.len());
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(chunk_type);
        out.extend_from_slice(data);
        out.extend_from_slice(&crc.to_be_bytes());
        out
    }

    fn zlib_store(raw: &[u8]) -> Vec<u8> {
        assert!(raw.len() <= 65535);
        let len = raw.len() as u16;
        let nlen = !len;
        let mut s1 = 1u32;
        let mut s2 = 0u32;
        for &b in raw {
            s1 = (s1 + u32::from(b)) % 65521;
            s2 = (s2 + s1) % 65521;
        }
        let adler = (s2 << 16) | s1;
        let mut out = vec![0x78, 0x01, 0x01];
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&nlen.to_le_bytes());
        out.extend_from_slice(raw);
        out.extend_from_slice(&adler.to_be_bytes());
        out
    }

    fn make_manual_tiff(w: u16, h: u16, orient: u16, pixels: &[u8]) -> Vec<u8> {
        let n_entries = 10u16;
        let ifd_size = 2 + usize::from(n_entries) * 12 + 4;
        let bps_off = (8 + ifd_size) as u32;
        let data_off = bps_off + 6;
        let entries: [(u16, u16, u32, u32); 10] = [
            (256, 3, 1, u32::from(w)),
            (257, 3, 1, u32::from(h)),
            (258, 3, 3, bps_off),
            (259, 3, 1, 1),
            (262, 3, 1, 2),
            (273, 4, 1, data_off),
            (274, 3, 1, u32::from(orient)),
            (277, 3, 1, 3),
            (278, 3, 1, u32::from(h)),
            (279, 4, 1, pixels.len() as u32),
        ];
        let mut buf = Vec::new();
        buf.extend_from_slice(b"II\x2a\x00");
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&n_entries.to_le_bytes());
        for (tag, typ, cnt, val) in entries {
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&typ.to_le_bytes());
            buf.extend_from_slice(&cnt.to_le_bytes());
            if typ == 3 && cnt == 1 {
                buf.extend_from_slice(&(val as u16).to_le_bytes());
                buf.extend_from_slice(&0u16.to_le_bytes());
            } else {
                buf.extend_from_slice(&val.to_le_bytes());
            }
        }
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&8u16.to_le_bytes());
        buf.extend_from_slice(&8u16.to_le_bytes());
        buf.extend_from_slice(&8u16.to_le_bytes());
        buf.extend_from_slice(pixels);
        buf
    }

    #[test]
    fn tiff_orientation_6_rotates_and_swaps_axes() {
        let mut px = vec![0u8; 6 * 4 * 3];
        px[5 * 3..6 * 3].copy_from_slice(&[255, 10, 20]);
        let tiff = make_manual_tiff(6, 4, 6, &px);
        assert_eq!(peek_image_dimensions(&tiff).unwrap(), (4, 6));
        let dec = decode_image(&tiff, BATCH_MAX_IMAGE_PIXELS).unwrap();
        assert_eq!((dec.width, dec.height), (4, 6));
        let dst = (5 * 4 + 3) * 3;
        assert_eq!(&dec.rgb[dst..dst + 3], &[255, 10, 20]);
    }

    #[test]
    fn png_16bit_trns_and_lenient_crc_match_exact_rounding_and_alpha() {
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&2u32.to_be_bytes());
        ihdr.extend_from_slice(&1u32.to_be_bytes());
        ihdr.extend_from_slice(&[16, 0, 0, 0, 0]);
        let trns = 0x1234u16.to_be_bytes();
        let mut scan = vec![0u8];
        scan.extend_from_slice(&0x1234u16.to_be_bytes());
        scan.extend_from_slice(&0x8000u16.to_be_bytes());
        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        png.extend_from_slice(&png_chunk(b"IHDR", &ihdr));
        png.extend_from_slice(&png_chunk(b"tRNS", &trns));
        png.extend_from_slice(&png_chunk(b"IDAT", &zlib_store(&scan)));
        png.extend_from_slice(&png_chunk(b"IEND", b""));

        let std_grey =
            decode_image_with_policy(&png, BATCH_MAX_IMAGE_PIXELS, AlphaPolicy::CompositeGrey128)
                .unwrap();
        let std_white =
            decode_image_with_policy(&png, BATCH_MAX_IMAGE_PIXELS, AlphaPolicy::CompositeWhite255)
                .unwrap();

        let mut bad_crc_png = png.clone();
        // Flip a byte in IDAT's CRC to force the lenient PNG fallback.
        let idat_crc_pos = bad_crc_png.len() - 12 - 1;
        bad_crc_png[idat_crc_pos] ^= 0xFF;
        let len_grey = decode_image_with_policy(
            &bad_crc_png,
            BATCH_MAX_IMAGE_PIXELS,
            AlphaPolicy::CompositeGrey128,
        )
        .unwrap();
        let len_white = decode_image_with_policy(
            &bad_crc_png,
            BATCH_MAX_IMAGE_PIXELS,
            AlphaPolicy::CompositeWhite255,
        )
        .unwrap();

        let expected_g = ((0x8000u32 * 255 + 32767) / 65535) as u8;
        assert_eq!(
            std_grey.image.rgb,
            vec![128, 128, 128, expected_g, expected_g, expected_g]
        );
        assert_eq!(
            std_white.image.rgb,
            vec![255, 255, 255, expected_g, expected_g, expected_g]
        );
        assert_eq!(len_grey.image.rgb, std_grey.image.rgb);
        assert_eq!(len_white.image.rgb, std_white.image.rgb);
    }

    #[test]
    fn single_strip_rgba16_and_rgbf32_tiff_decode_and_associated_alpha_matches_pillow() {
        // Guards `RI-01` (single-strip RGBA16/RGBF32 `max_alloc`), `RI-10` (TIFF bpp estimate),
        // and `RI-11` (`ExtraSamples = 1` associated/premultiplied alpha).
        let (w, h) = (1200usize, 1000usize);
        let pixels = w * h;
        let raw_rgba16 = vec![0x40u8; pixels * 8];
        let n_entries = 11u16;
        let bps_off = (8 + 2 + usize::from(n_entries) * 12 + 4) as u32;
        let data_off = bps_off + 8;
        let entries: [(u16, u16, u32, u32); 11] = [
            (256, 4, 1, w as u32),
            (257, 4, 1, h as u32),
            (258, 3, 4, bps_off),
            (259, 3, 1, 1),
            (262, 3, 1, 2),
            (273, 4, 1, data_off),
            (277, 3, 1, 4),
            (278, 4, 1, h as u32),
            (279, 4, 1, raw_rgba16.len() as u32),
            (284, 3, 1, 1),
            (338, 3, 1, 2),
        ];
        let mut buf = Vec::with_capacity(data_off as usize + raw_rgba16.len());
        buf.extend_from_slice(b"II\x2a\x00");
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&n_entries.to_le_bytes());
        for (tag, typ, cnt, val) in entries {
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&typ.to_le_bytes());
            buf.extend_from_slice(&cnt.to_le_bytes());
            if typ == 3 && cnt == 1 {
                buf.extend_from_slice(&(val as u16).to_le_bytes());
                buf.extend_from_slice(&0u16.to_le_bytes());
            } else {
                buf.extend_from_slice(&val.to_le_bytes());
            }
        }
        buf.extend_from_slice(&0u32.to_le_bytes());
        for _ in 0..4 {
            buf.extend_from_slice(&16u16.to_le_bytes());
        }
        buf.extend_from_slice(&raw_rgba16);

        let (pw, ph, pbpp) = peek_image_decode_info(&buf, AlphaPolicy::CompositeGrey128).unwrap();
        assert_eq!((pw, ph), (w, h));
        assert!(
            pbpp >= 19,
            "expected >= 19 B/px for RGBA16 TIFF, got {pbpp}"
        );
        let dec = decode_image(&buf, BATCH_MAX_IMAGE_PIXELS).unwrap();
        assert_eq!((dec.width, dec.height), (w, h));

        // 2x1 8-bit associated-alpha (`ExtraSamples = 1`) TIFF: premul `(50, 25, 0, 128)` -> `(113, 88, 64)` over 128.
        let assoc_px = [50u8, 25, 0, 128, 0, 0, 0, 0];
        let assoc_entries: [(u16, u16, u32, u32); 11] = [
            (256, 3, 1, 2),
            (257, 3, 1, 1),
            (258, 3, 4, bps_off),
            (259, 3, 1, 1),
            (262, 3, 1, 2),
            (273, 4, 1, data_off),
            (277, 3, 1, 4),
            (278, 3, 1, 1),
            (279, 4, 1, assoc_px.len() as u32),
            (284, 3, 1, 1),
            (338, 3, 1, 1),
        ];
        let mut abuf = Vec::new();
        abuf.extend_from_slice(b"II\x2a\x00");
        abuf.extend_from_slice(&8u32.to_le_bytes());
        abuf.extend_from_slice(&n_entries.to_le_bytes());
        for (tag, typ, cnt, val) in assoc_entries {
            abuf.extend_from_slice(&tag.to_le_bytes());
            abuf.extend_from_slice(&typ.to_le_bytes());
            abuf.extend_from_slice(&cnt.to_le_bytes());
            if typ == 3 && cnt == 1 {
                abuf.extend_from_slice(&(val as u16).to_le_bytes());
                abuf.extend_from_slice(&0u16.to_le_bytes());
            } else {
                abuf.extend_from_slice(&val.to_le_bytes());
            }
        }
        abuf.extend_from_slice(&0u32.to_le_bytes());
        for _ in 0..4 {
            abuf.extend_from_slice(&8u16.to_le_bytes());
        }
        abuf.extend_from_slice(&assoc_px);
        let adec = decode_image(&abuf, BATCH_MAX_IMAGE_PIXELS).unwrap();
        assert_eq!(adec.rgb, vec![113, 88, 64, 128, 128, 128]);
    }

    #[test]
    fn hostile_claimed_dimensions_and_bad_trns_crc_are_handled_safely() {
        // 1) Forged tiny uncompressed TIFF claiming 20000x20000 RGBA16 (`RI-09`): rejected pre-alloc.
        let fake_tiff = make_manual_tiff(20_000, 20_000, 1, &[0u8; 32]);
        assert!(decode_image(&fake_tiff, BATCH_MAX_IMAGE_PIXELS).is_err());

        // 2) Bad-CRC `tRNS` chunk on 8-bit RGB PNG (`RI-06`): routed to lenient decoder so key applies.
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&2u32.to_be_bytes());
        ihdr.extend_from_slice(&1u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        let trns = [0u8, 10, 0, 20, 0, 30];
        let mut bad_trns_chunk = png_chunk(b"tRNS", &trns);
        let last = bad_trns_chunk.len() - 1;
        bad_trns_chunk[last] ^= 0xFF;
        let scan = [0u8, 10, 20, 30, 100, 150, 200];
        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        png.extend_from_slice(&png_chunk(b"IHDR", &ihdr));
        png.extend_from_slice(&bad_trns_chunk);
        png.extend_from_slice(&png_chunk(b"IDAT", &zlib_store(&scan)));
        png.extend_from_slice(&png_chunk(b"IEND", b""));
        let dec = decode_image(&png, BATCH_MAX_IMAGE_PIXELS).unwrap();
        assert_eq!(dec.rgb, vec![128, 128, 128, 100, 150, 200]);
    }
}
