//! Unit tests for container header inspection, EXIF orientation sources, 16-bit/tRNS/CRC PNG
//! decoding, associated-alpha/16-bit TIFF decoding, and the stream capacity checks.

use super::*;
use image::ExtendedColorType;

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
    // Samples: the `tRNS` key, then two values that rounding and truncation map differently.
    // `(0x00FF * 255 + 32767) / 65535 = 1` and `(0x01FF * 255 + 32767) / 65535 = 2`, while the
    // high byte alone gives 0 and 1.
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&3u32.to_be_bytes());
    ihdr.extend_from_slice(&1u32.to_be_bytes());
    ihdr.extend_from_slice(&[16, 0, 0, 0, 0]);
    let trns = 0x1234u16.to_be_bytes();
    let mut scan = vec![0u8];
    scan.extend_from_slice(&0x1234u16.to_be_bytes());
    scan.extend_from_slice(&0x00FFu16.to_be_bytes());
    scan.extend_from_slice(&0x01FFu16.to_be_bytes());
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

    assert_eq!(std_grey.image.rgb, vec![128, 128, 128, 1, 1, 1, 2, 2, 2]);
    assert_eq!(std_white.image.rgb, vec![255, 255, 255, 1, 1, 1, 2, 2, 2]);
    assert_eq!(len_grey.image.rgb, std_grey.image.rgb);
    assert_eq!(len_white.image.rgb, std_white.image.rgb);
}

#[test]
fn single_strip_rgba16_and_rgbf32_tiff_decode_and_associated_alpha_matches_pillow() {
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

fn tiff_with_ifd(entries: &[(u16, u16, u32, u32)], data: &[u8]) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"II\x2a\x00");
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    for &(tag, typ, cnt, val) in entries {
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
    buf.extend_from_slice(data);
    buf
}

/// Offset of the data that `tiff_with_ifd` appends after an IFD of `n_entries` entries.
fn tiff_data_offset(n_entries: usize) -> u32 {
    (8 + 2 + n_entries * 12 + 4) as u32
}

fn png_with_ihdr(width: u32, height: u32, depth_and_color: [u8; 2], idat: &[u8]) -> Vec<u8> {
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[depth_and_color[0], depth_and_color[1], 0, 0, 0]);
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    png.extend_from_slice(&png_chunk(b"IHDR", &ihdr));
    png.extend_from_slice(&png_chunk(b"IDAT", idat));
    png.extend_from_slice(&png_chunk(b"IEND", b""));
    png
}

fn decode_error(bytes: &[u8]) -> String {
    decode_image(bytes, BATCH_MAX_IMAGE_PIXELS)
        .expect_err("the header claim must be rejected")
        .to_string()
}

#[test]
fn header_claims_beyond_stream_capacity_are_rejected_by_the_header_checks() {
    // Each file fails in its decoder too, after the buffers exist. The message shows that the
    // header check refused it first.
    let raw_tiff = make_manual_tiff(20_000, 20_000, 1, &[0u8; 32]);
    assert!(decode_error(&raw_tiff).contains("uncompressed TIFF claims"));

    // 44 KiB of deflate data cannot inflate to 22000x22000 RGBA16 (3.9 GB).
    let filler = zlib_store(&[0u8; 44_000]);
    let n = 9;
    let deflate_tiff = tiff_with_ifd(
        &[
            (256, 4, 1, 22_000),
            (257, 4, 1, 22_000),
            (258, 3, 1, 16),
            (259, 3, 1, 8),
            (262, 3, 1, 2),
            (273, 4, 1, tiff_data_offset(n)),
            (277, 3, 1, 4),
            (278, 4, 1, 22_000),
            (279, 4, 1, filler.len() as u32),
        ],
        &filler,
    );
    assert!(decode_error(&deflate_tiff).contains("exceeding compressed stream capacity"));

    // The decoder reads `BitsPerSample` in any unsigned type. As `LONG`, the 16 bits must still
    // count: a strip of 300 kB could hold this picture only at one bit per sample.
    let long_filler = vec![0u8; 300_000];
    let long_bits_tiff = tiff_with_ifd(
        &[
            (256, 4, 1, 22_000),
            (257, 4, 1, 22_000),
            (258, 4, 1, 16),
            (259, 3, 1, 8),
            (262, 3, 1, 2),
            (273, 4, 1, tiff_data_offset(n)),
            (277, 3, 1, 4),
            (278, 4, 1, 22_000),
            (279, 4, 1, long_filler.len() as u32),
        ],
        &long_filler,
    );
    assert!(decode_error(&long_bits_tiff).contains("exceeding compressed stream capacity"));

    let png = png_with_ihdr(22_000, 22_000, [16, 6], &filler);
    assert!(decode_error(&png).contains("PNG header claims 22000x22000"));

    let mut jpeg = Vec::new();
    image::codecs::jpeg::JpegEncoder::new(&mut jpeg)
        .encode(&[90u8; 16 * 16 * 3], 16, 16, ExtendedColorType::Rgb8)
        .unwrap();
    let sof = jpeg.windows(2).position(|w| w == [0xFF, 0xC0]).unwrap();
    jpeg[sof + 5..sof + 9].copy_from_slice(&[0x4E, 0x20, 0x4E, 0x20]);
    assert!(decode_error(&jpeg).contains("JPEG header claims 20000x20000"));

    // Logical screen and image descriptor of 20000x20000 with one byte of LZW data.
    let mut gif = b"GIF89a".to_vec();
    gif.extend_from_slice(&[0x20, 0x4E, 0x20, 0x4E, 0x80, 0, 0]);
    gif.extend_from_slice(&[0, 0, 0, 255, 255, 255]);
    gif.extend_from_slice(&[0x2C, 0, 0, 0, 0, 0x20, 0x4E, 0x20, 0x4E, 0]);
    gif.extend_from_slice(&[2, 1, 0x44, 0, 0x3B]);
    assert!(decode_error(&gif).contains("GIF frame claims 20000x20000"));
}

#[test]
fn valid_files_with_a_high_compression_ratio_decode() {
    // Bilevel TIFF without `BitsPerSample` and `SamplesPerPixel`: one bit for each pixel.
    let (w, h) = (64u32, 64u32);
    let mut bits = vec![0u8; (w * h / 8) as usize];
    bits[0] = 0xF0;
    let n = 7;
    let bilevel = tiff_with_ifd(
        &[
            (256, 3, 1, w),
            (257, 3, 1, h),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 1, tiff_data_offset(n)),
            (278, 3, 1, h),
            (279, 4, 1, bits.len() as u32),
        ],
        &bits,
    );
    let dec = decode_image(&bilevel, BATCH_MAX_IMAGE_PIXELS).unwrap();
    assert_eq!((dec.width, dec.height), (64, 64));
    assert_eq!(
        &dec.rgb[..3 * 5],
        &[
            255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0
        ]
    );

    // Blank CCITT Group 4 page: every row repeats the white reference row, one bit for each.
    let (w, h) = (4000u32, 3000u32);
    let mut g4 = vec![0xFFu8; (h / 8) as usize];
    g4.extend_from_slice(&[0x00, 0x10, 0x01]);
    let n = 8;
    let blank_page = tiff_with_ifd(
        &[
            (256, 3, 1, w),
            (257, 3, 1, h),
            (258, 3, 1, 1),
            (259, 3, 1, 4),
            (262, 3, 1, 0),
            (273, 4, 1, tiff_data_offset(n)),
            (278, 3, 1, h),
            (279, 4, 1, g4.len() as u32),
        ],
        &g4,
    );
    let dec = decode_image(&blank_page, BATCH_MAX_IMAGE_PIXELS).unwrap();
    assert_eq!((dec.width, dec.height), (4000, 3000));
    assert!(dec.rgb.iter().all(|&v| v == 255));

    // GIF whose first frame is one column narrower than the logical screen: the decoder needs
    // the canvas and a frame buffer of nearly the same size.
    let (fw, fh) = (2000u32, 1100u32);
    let mut gif = Vec::new();
    image::codecs::gif::GifEncoder::new(&mut gif)
        .encode(
            &[10u8, 200, 30, 255].repeat((fw * fh) as usize),
            fw,
            fh,
            ExtendedColorType::Rgba8,
        )
        .unwrap();
    gif[6..8].copy_from_slice(&(fw as u16 + 1).to_le_bytes());
    let dec = decode_image(&gif, BATCH_MAX_IMAGE_PIXELS).unwrap();
    assert_eq!((dec.width, dec.height), (2001, 1100));
    assert_eq!(&dec.rgb[..3], &[10, 200, 30]);
    assert_eq!(&dec.rgb[2000 * 3..2001 * 3], &[128, 128, 128]);
}

/// TIFF structure of an EXIF blob with one Orientation entry.
fn exif_tiff(field_type: u16, count: u32, orientation: u8) -> Vec<u8> {
    let mut tiff = b"II\x2a\x00".to_vec();
    tiff.extend_from_slice(&8u32.to_le_bytes());
    tiff.extend_from_slice(&1u16.to_le_bytes());
    tiff.extend_from_slice(&0x0112u16.to_le_bytes());
    tiff.extend_from_slice(&field_type.to_le_bytes());
    tiff.extend_from_slice(&count.to_le_bytes());
    // A SHORT pair and a LONG both start with the orientation in the low bytes.
    tiff.extend_from_slice(&[orientation, 0, if count > 1 { orientation } else { 0 }, 0]);
    tiff.extend_from_slice(&0u32.to_le_bytes());
    tiff
}

fn png_with_exif_chunks(chunks: &[Vec<u8>]) -> Vec<u8> {
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    png.extend_from_slice(&png_chunk(
        b"IHDR",
        &[0, 0, 0, 1, 0, 0, 0, 1, 8, 0, 0, 0, 0],
    ));
    for chunk in chunks {
        png.extend_from_slice(chunk);
    }
    png.extend_from_slice(&png_chunk(b"IDAT", &zlib_store(&[0, 7])));
    png.extend_from_slice(&png_chunk(b"IEND", b""));
    png
}

fn jpeg_with_app1_segments(payloads: &[Vec<u8>]) -> Vec<u8> {
    let mut jpeg = vec![0xFF, 0xD8];
    for payload in payloads {
        jpeg.extend_from_slice(&[0xFF, 0xE1]);
        jpeg.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
        jpeg.extend_from_slice(payload);
    }
    jpeg.extend_from_slice(&[0xFF, 0xD9]);
    jpeg
}

/// RIFF container with the given chunks. The orientation scan does not decode the image data.
fn webp_with_chunks(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let mut body = b"WEBP".to_vec();
    for (chunk_type, data) in chunks {
        body.extend_from_slice(*chunk_type);
        body.extend_from_slice(&(data.len() as u32).to_le_bytes());
        body.extend_from_slice(data);
        if data.len() % 2 == 1 {
            body.push(0);
        }
    }
    let mut webp = b"RIFF".to_vec();
    webp.extend_from_slice(&(body.len() as u32).to_le_bytes());
    webp.extend_from_slice(&body);
    webp
}

#[test]
fn orientation_comes_from_the_documented_exif_source_only() {
    let short = |o| exif_tiff(3, 1, o);
    let exif_chunk = |tiff: &[u8]| png_chunk(b"eXIf", tiff);
    let app1 = |tiff: &[u8]| [b"Exif\0\0".as_slice(), tiff].concat();

    // PNG: the last `eXIf` chunk with a valid CRC.
    let two = png_with_exif_chunks(&[exif_chunk(&short(6)), exif_chunk(&short(3))]);
    assert_eq!(extract_exif_orientation(&two), 3);
    let mut bad_crc = exif_chunk(&short(3));
    *bad_crc.last_mut().unwrap() ^= 0xFF;
    let valid_then_bad = png_with_exif_chunks(&[exif_chunk(&short(6)), bad_crc]);
    assert_eq!(extract_exif_orientation(&valid_then_bad), 6);

    // JPEG: the first `Exif` APP1 segment; other APP1 segments do not count.
    let xmp = b"http://ns.adobe.com/xap/1.0/\0<x/>".to_vec();
    let two = jpeg_with_app1_segments(&[xmp, app1(&short(3)), app1(&short(6))]);
    assert_eq!(extract_exif_orientation(&two), 3);

    // An EXIF blob needs a SHORT with count 1. A TIFF file also accepts a LONG.
    for blob in [exif_tiff(4, 1, 6), exif_tiff(3, 2, 6), exif_tiff(1, 1, 6)] {
        let png = png_with_exif_chunks(&[exif_chunk(&blob)]);
        assert_eq!(extract_exif_orientation(&png), 1);
        let jpeg = jpeg_with_app1_segments(&[app1(&blob)]);
        assert_eq!(extract_exif_orientation(&jpeg), 1);
    }
    assert_eq!(extract_exif_orientation(&exif_tiff(4, 1, 6)), 6);
    assert_eq!(extract_exif_orientation(&exif_tiff(3, 2, 6)), 1);

    // WebP: the first readable `EXIF` chunk, unless a `VP8X` header clears the EXIF flag.
    let (six, three) = (short(6), short(3));
    let with_flag = [0x08u8, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let without_flag = [0u8; 10];
    let image: (&[u8; 4], &[u8]) = (b"VP8L", &[0x2F, 0, 0, 0, 0]);
    let webp_orientation =
        |chunks: &[(&[u8; 4], &[u8])]| extract_exif_orientation(&webp_with_chunks(chunks));
    assert_eq!(
        webp_orientation(&[(b"VP8X", &with_flag), image, (b"EXIF", &six)]),
        6
    );
    assert_eq!(
        webp_orientation(&[(b"VP8X", &without_flag), image, (b"EXIF", &six)]),
        1
    );
    assert_eq!(webp_orientation(&[image, (b"EXIF", &six)]), 6);
    assert_eq!(
        webp_orientation(&[
            (b"VP8X", &with_flag),
            image,
            (b"EXIF", &three),
            (b"EXIF", &six)
        ]),
        3
    );
    assert_eq!(
        webp_orientation(&[
            (b"VP8X", &with_flag),
            image,
            (b"EXIF", b"not a TIFF header"),
            (b"EXIF", &six)
        ]),
        6
    );
    assert_eq!(
        extract_exif_orientation(&png_with_exif_chunks(&[exif_chunk(&short(6))])),
        6
    );
}

#[test]
fn bad_trns_crc_still_applies_the_transparent_colour() {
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
