//! Image header inspection, canonical EXIF-oriented RGB8 decoding, AVX2/FP32 resizing,
//! and official model preprocessing (EmbeddingGemma 2, SigLIP2 NaFlex, PixAI Tagger).

mod decode;
mod headers;
mod preprocess;
mod resize;

#[cfg(test)]
mod tests;

pub use decode::{decode_image, decode_image_with_policy};
pub use headers::{extract_exif_orientation, peek_image_decode_info, peek_image_dimensions};
pub use preprocess::{
    GemmaPreprocessedImage, SiglipCompactU8, SiglipPreprocessedImage, downscale_gemma_image,
    downscale_siglip_image, gemma_aspect_ratio_preserving_size, patchify_gemma_downscaled,
    patchify_siglip_downscaled, preprocess_gemma_image, preprocess_siglip_image,
    preprocess_siglip_u8_compact, preprocess_tagger_u8_chw, siglip_image_size_for_seq,
};
pub use resize::{resize_f32_bilinear_aa_hwc, resize_u8_rgb_box};

use crate::error::{Error, Result};

pub const GEMMA_PATCH: usize = 16;
pub const GEMMA_POOLING: usize = 3;
pub const GEMMA_SOFT_TOKEN_BUDGETS: [usize; 5] = [70, 140, 280, 560, 1120];
pub const SIGLIP_PATCH: usize = 16;
pub const DEFAULT_SIGLIP_SEQ_LEN: usize = 1024;
/// Upper bound on pixels decoded in Rust for local batch tools; larger files return an error so
/// Python callers fall back to Pillow or skip cleanly instead of hitting an OOM process abort.
pub const BATCH_MAX_IMAGE_PIXELS: usize = 512_000_000;

pub(super) fn panic_payload_message(payload: Box<dyn std::any::Any + Send>) -> String {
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
