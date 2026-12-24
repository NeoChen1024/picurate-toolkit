//! Zero-allocation binary container header inspection, EXIF orientation extraction, and
//! transient decode footprint estimation across JPEG, PNG, WebP, TIFF, GIF, BMP, and ICO.

use super::{AlphaPolicy, panic_payload_message};
use crate::error::{Error, Result};
use image::{ImageFormat, ImageReader};
use std::io::Cursor;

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
pub(super) struct TiffHeaderInfo {
    pub(super) orientation: u8,
    pub(super) bits_per_sample: usize,
    pub(super) samples_per_pixel: usize,
    pub(super) compression: u16,
    pub(super) associated_alpha: bool,
    pub(super) sample_format: u16,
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

pub(super) fn inspect_tiff_ifd0(tiff: &[u8], allow_long_orient: bool) -> Option<TiffHeaderInfo> {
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
pub(super) struct JpegHeaderInfo {
    pub(super) orientation: u8,
    pub(super) is_progressive: bool,
    pub(super) components: u8,
    pub(super) has_sos: bool,
    pub(super) has_eoi_after_sos: bool,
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

pub(super) fn inspect_jpeg_header(bytes: &[u8]) -> JpegHeaderInfo {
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
            // Inspect only the first Exif APP1 segment, matching Exif 2.32 and Pillow.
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
pub(super) struct PngHeaderInfo {
    pub(super) orientation: u8,
    pub(super) has_bad_trns_crc: bool,
}

pub(super) fn inspect_png_chunks(bytes: &[u8]) -> PngHeaderInfo {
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
            // Use the last valid-CRC `eXIf` chunk, matching Pillow's `PngImagePlugin`.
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
                (16, 6, _) => 11,
                (16, 2, _) => 11,
                (16, 4, _) => 7,
                (16, _, _) => 7,
                (_, 6, _) => 5,
                (_, 2, _) => 6,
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
    // Derive container transient bytes/pixel from cheap header fields:
    // - Baseline YCbCr JPEG uses ~3 B/px (`4 B/px`), progressive 4:4:4 ~9 B/px (`10 B/px`),
    //   progressive 4-component CMYK ~11.3 B/px (`13 B/px`).
    // - Opaque/lossless WebP uses ~4 B/px (`6 B/px`), lossy alpha 11 B/px, animated alpha 13 B/px.
    // - TIFF scales with IFD0 `BitsPerSample * SamplesPerPixel` (`2 * src_bpp + 3`).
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
