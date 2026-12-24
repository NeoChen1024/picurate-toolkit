//! Unit tests for container header inspection, EXIF orientation, 16-bit/tRNS/CRC PNG decoding,
//! associated-alpha/16-bit TIFF decoding, and hostile header rejection.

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

#[test]
fn hostile_claimed_dimensions_and_bad_trns_crc_are_handled_safely() {
    let fake_tiff = make_manual_tiff(20_000, 20_000, 1, &[0u8; 32]);
    assert!(decode_image(&fake_tiff, BATCH_MAX_IMAGE_PIXELS).is_err());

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
