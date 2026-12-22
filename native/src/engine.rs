//! High-level text/image encoding for the two full models.

use crate::blob::Blob;
use crate::embeddinggemma2_model::EmbeddingGemma2Model;
use crate::error::{Error, Result};
use crate::image::{
    GEMMA_POOLING, GEMMA_SOFT_TOKEN_BUDGETS, decode_image, preprocess_gemma_image,
    preprocess_siglip_image,
};
use crate::siglip2::Siglip2TextModel;
use crate::siglip2_image::Siglip2VisionModel;
use crate::tokenizer::{EmbeddingGemma2Tokenizer, Siglip2Tokenizer};
use rayon::prelude::*;

pub const MAX_IMAGE_PIXELS: usize = 64_000_000;

#[derive(Debug, Clone)]
pub enum InputPart {
    Text(String),
    Image(Vec<u8>),
}

#[derive(Debug, Clone, Default)]
pub struct InputSample {
    pub parts: Vec<InputPart>,
}

impl InputSample {
    pub fn text(text: impl Into<String>) -> Self {
        Self {
            parts: vec![InputPart::Text(text.into())],
        }
    }

    pub fn has_image(&self) -> bool {
        self.parts
            .iter()
            .any(|part| matches!(part, InputPart::Image(_)))
    }
}

pub type TraceFn<'a> = &'a mut dyn FnMut(&str, &[f32], &[usize]) -> Result<()>;

#[derive(Debug)]
pub struct EncodedBatch {
    pub vectors: Vec<f32>,
    pub count: usize,
    pub dimensions: usize,
    pub token_count: usize,
}

fn call_trace(
    trace: &mut Option<TraceFn<'_>>,
    name: &str,
    values: &[f32],
    shape: &[usize],
) -> Result<()> {
    if let Some(callback) = trace.as_deref_mut() {
        callback(name, values, shape)?;
    }
    Ok(())
}

/// Encode text and/or interleaved image samples with full EmbeddingGemma 2. `prompt` is prepended to every sample
/// (matching the text tower's task prompt behavior). `max_soft_tokens` is one of 70/140/280/560/1120.
pub fn encode_gemma_samples(
    blob: &Blob,
    tokenizer: &EmbeddingGemma2Tokenizer,
    samples: &[InputSample],
    prompt: Option<&str>,
    max_soft_tokens: usize,
    mut trace: Option<TraceFn<'_>>,
) -> Result<EncodedBatch> {
    if samples.is_empty() {
        return Err(Error::new("input batch is empty"));
    }
    if !GEMMA_SOFT_TOKEN_BUDGETS.contains(&max_soft_tokens) {
        return Err(Error::new(format!(
            "max_soft_tokens must be one of {GEMMA_SOFT_TOKEN_BUDGETS:?}, got {max_soft_tokens}"
        )));
    }
    if trace.is_some() && samples.len() != 1 {
        return Err(Error::new(
            "trace output requires a single input sample in the encode batch",
        ));
    }

    struct SamplePlan {
        raw_tokens: Vec<u32>,
        image_indices: Vec<usize>,
    }
    let mut plans = Vec::with_capacity(samples.len());
    let mut images = Vec::new();
    for (sample_index, sample) in samples.iter().enumerate() {
        if sample.parts.is_empty() {
            return Err(Error::new(format!(
                "sample {sample_index} has no content parts"
            )));
        }
        let only_images = sample
            .parts
            .iter()
            .all(|part| matches!(part, InputPart::Image(_)));
        let mut text = String::new();
        let mut image_indices = Vec::new();
        for (part_index, part) in sample.parts.iter().enumerate() {
            match part {
                InputPart::Text(segment) => text.push_str(segment),
                InputPart::Image(bytes) => {
                    if only_images && part_index > 0 {
                        text.push(' ');
                    }
                    image_indices.push(images.len());
                    images.push(bytes.clone());
                    text.push_str("<|image|>");
                }
            }
        }
        if let Some(prompt) = prompt {
            text = format!("{prompt}{text}");
        }
        let raw_tokens = tokenizer.encode_text_ids(&text)?;
        let placeholder_count = raw_tokens
            .iter()
            .filter(|&&token| token == tokenizer.image_token_id())
            .count();
        if placeholder_count != image_indices.len() {
            return Err(Error::new(format!(
                "sample {sample_index}: found {placeholder_count} `<|image|>` token(s) but {} image part(s) were supplied",
                image_indices.len()
            )));
        }
        plans.push(SamplePlan {
            raw_tokens,
            image_indices,
        });
    }

    let preprocess_one = |image_index: usize, bytes: &[u8]| -> Result<_> {
        let image = decode_image(bytes, MAX_IMAGE_PIXELS)
            .map_err(|error| Error::new(format!("image {image_index} decode failed: {error}")))?;
        preprocess_gemma_image(&image, max_soft_tokens).map_err(|error| {
            Error::new(format!("image {image_index} preprocessing failed: {error}"))
        })
    };
    let preprocessed: Vec<_> = if images.len() > 1 && crate::runtime::threads() > 1 {
        let results = crate::runtime::install(|| {
            images
                .par_iter()
                .enumerate()
                .map(|(image_index, bytes)| preprocess_one(image_index, bytes))
                .collect::<Vec<_>>()
        });
        results.into_iter().collect::<Result<Vec<_>>>()?
    } else {
        images
            .iter()
            .enumerate()
            .map(|(image_index, bytes)| preprocess_one(image_index, bytes))
            .collect::<Result<Vec<_>>>()?
    };
    let max_patches = max_soft_tokens * GEMMA_POOLING * GEMMA_POOLING;
    let mut pixel_values = Vec::new();
    let mut position_ids = Vec::new();
    for image in &preprocessed {
        pixel_values.extend_from_slice(&image.pixel_values);
        position_ids.extend_from_slice(&image.position_ids);
    }
    let model = EmbeddingGemma2Model::from_blob(blob)?;
    let soft_tokens = if preprocessed.is_empty() {
        Vec::new()
    } else {
        model.vision.encode_with_trace(
            &pixel_values,
            &position_ids,
            preprocessed.len(),
            max_patches,
            |name, values, shape| call_trace(&mut trace, name, values, shape),
        )?
    };
    let text_hidden = model.text.config().hidden_size;
    if !soft_tokens.is_empty() && soft_tokens.len() % text_hidden != 0 {
        return Err(Error::new("vision soft token output width mismatch"));
    }

    let mut input_ids = Vec::new();
    let mut cu_seqlens = Vec::with_capacity(samples.len() + 1);
    cu_seqlens.push(0);
    for plan in &plans {
        let mut image_cursor = 0usize;
        for &token in &plan.raw_tokens {
            if token == tokenizer.image_token_id() {
                let image_index = plan.image_indices[image_cursor];
                image_cursor += 1;
                let num_soft = preprocessed[image_index].num_soft_tokens;
                input_ids.push(tokenizer.boi_id());
                input_ids.extend(std::iter::repeat_n(tokenizer.image_token_id(), num_soft));
                input_ids.push(tokenizer.eoi_id());
            } else {
                input_ids.push(token);
            }
        }
        cu_seqlens.push(input_ids.len());
    }
    let expected_soft_floats = input_ids
        .iter()
        .filter(|&&token| token == tokenizer.image_token_id())
        .count()
        * text_hidden;
    if expected_soft_floats != soft_tokens.len() {
        return Err(Error::new(format!(
            "vision produced {} soft-token values but the text sequence needs {expected_soft_floats}",
            soft_tokens.len()
        )));
    }

    let max_seq = cu_seqlens
        .windows(2)
        .map(|pair| pair[1] - pair[0])
        .max()
        .unwrap_or(0);
    if max_seq > model.text.config().max_length {
        return Err(Error::new(format!(
            "input has {max_seq} tokens; EmbeddingGemma 2 context limit is {}",
            model.text.config().max_length
        )));
    }

    let image_features = (!soft_tokens.is_empty()).then_some(soft_tokens.as_slice());
    let raw = if trace.is_some() {
        let seq_len = input_ids.len();
        let attention_mask = vec![1u8; seq_len];
        model.text.encode_ids_with_images_and_trace(
            &input_ids,
            &attention_mask,
            1,
            seq_len,
            image_features,
            |name, values, shape| call_trace(&mut trace, name, values, shape),
        )?
    } else {
        model
            .text
            .encode_packed_with_images(&input_ids, &cu_seqlens, image_features)?
    };
    let dimensions = model.text.config().embedding_dim;
    let count = samples.len();
    if raw.len() != count * dimensions {
        return Err(Error::new(format!(
            "EmbeddingGemma 2 returned {} floats, expected {count} x {dimensions}",
            raw.len()
        )));
    }
    Ok(EncodedBatch {
        vectors: raw,
        count,
        dimensions,
        token_count: input_ids.len(),
    })
}

/// Encode a batch of SigLIP2 text and image samples. A sample is either text-only (one or more text parts) or
/// exactly one image part; mixed or multi-image samples are rejected. Text and image items are returned in input
/// order.
pub fn encode_siglip_samples(
    blob: &Blob,
    tokenizer: &Siglip2Tokenizer,
    samples: &[InputSample],
    seq_len: usize,
    mut trace: Option<TraceFn<'_>>,
) -> Result<EncodedBatch> {
    if samples.is_empty() {
        return Err(Error::new("input batch is empty"));
    }
    enum Kind {
        Text(usize),
        Image(usize),
    }
    let mut kinds = Vec::with_capacity(samples.len());
    let mut texts = Vec::new();
    let mut images = Vec::new();
    for (sample_index, sample) in samples.iter().enumerate() {
        if sample.parts.is_empty() {
            return Err(Error::new(format!(
                "sample {sample_index} has no content parts"
            )));
        }
        let has_text = sample
            .parts
            .iter()
            .any(|part| matches!(part, InputPart::Text(_)));
        let has_image = sample
            .parts
            .iter()
            .any(|part| matches!(part, InputPart::Image(_)));
        if has_text && has_image {
            return Err(Error::new(format!(
                "SigLIP2 sample {sample_index} mixes text and image; an entry cannot be interleaved"
            )));
        }
        if has_image {
            let mut image_count = 0usize;
            let mut only_image = None;
            for part in &sample.parts {
                if let InputPart::Image(bytes) = part {
                    image_count += 1;
                    only_image = Some(bytes.clone());
                }
            }
            if image_count != 1 {
                return Err(Error::new(format!(
                    "SigLIP2 sample {sample_index} must contain exactly one image part"
                )));
            }
            let image_index = images.len();
            images.push(only_image.expect("checked image"));
            kinds.push(Kind::Image(image_index));
        } else {
            let mut text = String::new();
            for part in &sample.parts {
                if let InputPart::Text(segment) = part {
                    text.push_str(segment);
                }
            }
            let text_index = texts.len();
            texts.push(text);
            kinds.push(Kind::Text(text_index));
        }
    }
    let model_path = blob.metadata();
    if model_path.model != "siglip2" {
        return Err(Error::new(format!(
            "blob model {:?} is not a full siglip2 model",
            model_path.model
        )));
    }
    let text_model = Siglip2TextModel::from_blob(blob)?;
    let image_model = Siglip2VisionModel::from_blob(blob)?;
    let dimensions = text_model.config().projection_size;
    let mut text_vectors = Vec::new();
    let mut text_token_count = 0usize;
    if !texts.is_empty() {
        let token_ids = tokenizer.encode_batch(&texts)?;
        text_token_count = token_ids.iter().filter(|&&id| id != 0).count();
        text_vectors = text_model.encode_ids(&token_ids, texts.len())?;
    }
    let mut image_vectors = Vec::new();
    let mut image_token_count = 0usize;
    if !images.is_empty() {
        let preprocess_one = |image_index: usize, bytes: &[u8]| -> Result<_> {
            let image = decode_image(bytes, MAX_IMAGE_PIXELS).map_err(|error| {
                Error::new(format!("image {image_index} decode failed: {error}"))
            })?;
            preprocess_siglip_image(&image, seq_len).map_err(|error| {
                Error::new(format!("image {image_index} preprocessing failed: {error}"))
            })
        };
        let preprocessed: Vec<_> = if images.len() > 1 && crate::runtime::threads() > 1 {
            let results = crate::runtime::install(|| {
                images
                    .par_iter()
                    .enumerate()
                    .map(|(image_index, bytes)| preprocess_one(image_index, bytes))
                    .collect::<Vec<_>>()
            });
            results.into_iter().collect::<Result<Vec<_>>>()?
        } else {
            images
                .iter()
                .enumerate()
                .map(|(image_index, bytes)| preprocess_one(image_index, bytes))
                .collect::<Result<Vec<_>>>()?
        };
        let mut patches = Vec::with_capacity(images.len() * seq_len * 768);
        let mut coords = Vec::with_capacity(images.len() * seq_len * 2);
        let mut valid = Vec::with_capacity(images.len() * seq_len);
        for pre in preprocessed {
            image_token_count += pre.valid_patches;
            patches.extend_from_slice(&pre.patches);
            coords.extend_from_slice(&pre.patch_coord);
            valid.extend_from_slice(&pre.patch_valid);
        }
        image_vectors = image_model.encode_with_trace(
            &patches,
            &coords,
            &valid,
            images.len(),
            seq_len,
            |name, values, shape| call_trace(&mut trace, name, values, shape),
        )?;
    }
    let count = samples.len();
    let mut vectors = vec![0.0f32; count * dimensions];
    let mut text_cursor = 0usize;
    let mut image_cursor = 0usize;
    for (sample_index, kind) in kinds.iter().enumerate() {
        let source = match kind {
            Kind::Text(index) => {
                if *index != text_cursor {
                    return Err(Error::new("internal SigLIP2 text ordering mismatch"));
                }
                text_cursor += 1;
                &text_vectors[*index * dimensions..(*index + 1) * dimensions]
            }
            Kind::Image(index) => {
                if *index != image_cursor {
                    return Err(Error::new("internal SigLIP2 image ordering mismatch"));
                }
                image_cursor += 1;
                &image_vectors[*index * dimensions..(*index + 1) * dimensions]
            }
        };
        vectors[sample_index * dimensions..(sample_index + 1) * dimensions].copy_from_slice(source);
    }
    Ok(EncodedBatch {
        vectors,
        count,
        dimensions,
        token_count: text_token_count + image_token_count,
    })
}
