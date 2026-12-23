//! Native CPU inference engine for EmbeddingGemma 2 and SigLIP2 NaFlex.
//!
//! Model forwards are hand-written compositions of shared SIMD kernels; there is no graph runtime.

#[cfg(target_env = "musl")]
#[global_allocator]
static GLOBAL_ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

mod arena;
pub mod audio;
pub mod batch_io;
#[cfg(feature = "cli")]
pub mod bench;
pub mod distance;
pub mod embeddinggemma2;
pub mod embeddinggemma2_audio;
pub mod embeddinggemma2_model;
pub mod embeddinggemma2_vision;
pub mod engine;
pub mod error;
pub mod image;
pub mod memory;
pub mod model_dir;
pub mod ops;
pub mod pixel_check;
pub mod profile;
#[cfg(feature = "python")]
mod python;
pub mod runtime;
#[cfg(feature = "cli")]
pub mod server;
pub mod siglip2;
pub mod siglip2_image;
pub mod simd;
pub mod tagger;
pub mod tagger_caption;
pub mod tokenizer;

pub use audio::{
    AudioDecodeError, AudioFrontendConfig, DEFAULT_MAX_AUDIO_SECONDS, GEMMA_AUDIO_SAMPLE_RATE,
    GemmaPreprocessedAudio, decode_audio_mono_16k, decode_audio_mono_16k_owned,
    extract_gemma_log_mel, preprocess_gemma_audio, preprocess_gemma_audio_owned,
};
#[cfg(feature = "cli")]
pub use bench::{BenchBacking, BenchConfig, BenchOutputFormat, BenchWorkloadChoice, run_bench};
pub use embeddinggemma2::{EmbeddingGemma2TextConfig, EmbeddingGemma2TextModel};
pub use embeddinggemma2_audio::{EmbeddingGemma2AudioConfig, EmbeddingGemma2AudioModel};
pub use embeddinggemma2_model::EmbeddingGemma2Model;
pub use embeddinggemma2_vision::{EmbeddingGemma2VisionConfig, EmbeddingGemma2VisionModel};
pub use engine::{
    EncodedBatch, InputPart, InputSample, TraceFn, encode_gemma_samples, encode_siglip_samples,
};
pub use error::{Error, Result};
pub use image::{
    AlphaPolicy, DecodedRgbImage, GemmaPreprocessedImage, RgbImage, SiglipCompactU8,
    SiglipPreprocessedImage, decode_image, decode_image_with_policy, downscale_gemma_image,
    downscale_siglip_image, patchify_gemma_downscaled, patchify_siglip_downscaled,
    peek_image_dimensions, preprocess_gemma_image, preprocess_siglip_image,
    preprocess_siglip_u8_compact, preprocess_tagger_u8_chw, resize_f32_bilinear_aa_hwc,
    resize_u8_rgb_box,
};
pub use model_dir::{Int8LinearWeight, LinearWeight, ModelDir, ModelMetadata};
#[cfg(feature = "cli")]
pub use server::{LogFormat, LogLevel, LogTimestamps, ServerConfig, serve};
pub use siglip2::{Siglip2TextConfig, Siglip2TextModel};
pub use siglip2_image::{Siglip2Model, Siglip2VisionConfig, Siglip2VisionModel};
pub use simd::{ActiveIsa, IsaChoice, active_isa, init_isa};
pub use tagger::{PixaiTaggerConfig, PixaiTaggerModel, patchify_tagger_u8_chw};
pub use tokenizer::{
    EmbeddingGemma2Tokenizer, GemmaTokenBatch, PackedGemmaTokenBatch, Siglip2Tokenizer,
};

pub const ENGINE_NAME: &str = "picurate-cpu";
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
