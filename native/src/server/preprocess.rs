//! Stage-1 media decoding, image downscaling, audio Log-Mel extraction, and token validation.

use super::AppState;
use super::budget::{IngressGuard, sleep_until_deadline};
use super::config::{BYTE_PERMIT_UNIT, ModelKind};
use super::error::{ApiError, map_engine_error, panic_payload_message};
use super::models::ModelSet;
use super::pipeline::{inspect_and_estimate_image_decode, run_bounded_decode_jobs};
use super::routes::embeddings::ParsedRequest;
use super::routes::tag::ParsedTagRequest;
use super::scheduler::TokenizedTextPayload;
use crate::audio::{
    AudioDecodeError, AudioFrontendConfig, GemmaPreprocessedAudio, preprocess_gemma_audio_owned,
};
use crate::engine::{InputPart, InputSample};
use crate::error::{Error, ErrorKind};
use crate::image::{
    AlphaPolicy, GEMMA_PATCH, GEMMA_POOLING, RgbImage, SIGLIP_PATCH, decode_image_with_policy,
    downscale_gemma_image, downscale_siglip_image, preprocess_tagger_u8_chw,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;
use tokio::sync::oneshot;

/// Tokenize and validate a text-only request before Stage-2 queueing:
/// checks context limits and rejects literal `<|image|>` / `<|audio|>` placeholders with HTTP 400.
pub(super) fn tokenize_and_validate_text_request(
    models: &ModelSet,
    model_kind: ModelKind,
    texts: Vec<String>,
    prompt: Option<&str>,
) -> std::result::Result<TokenizedTextPayload, ApiError> {
    match model_kind {
        ModelKind::EmbeddingGemma2 => {
            let Some(gemma) = &models.gemma else {
                return Err(ApiError::model_not_found(
                    model_kind.id(),
                    &models.loaded_model_ids(),
                ));
            };
            let max_length = gemma.text.config().max_length;
            let mut sample_ids = Vec::with_capacity(texts.len());
            for (idx, text) in texts.into_iter().enumerate() {
                let formatted = match prompt {
                    Some(prefix) => format!("{prefix}{text}"),
                    None => text,
                };
                let ids = gemma
                    .tokenizer
                    .encode_text_ids(&formatted)
                    .map_err(map_engine_error)?;
                if ids.is_empty() {
                    return Err(ApiError::bad_request(
                        format!("sample {idx} tokenized to an empty sequence"),
                        Some("input"),
                    ));
                }
                if ids.len() > max_length {
                    return Err(ApiError::bad_request(
                        format!(
                            "input has {} tokens; the EmbeddingGemma 2 context limit is {max_length}",
                            ids.len()
                        ),
                        Some("input"),
                    ));
                }
                if gemma.tokenizer.contains_media_placeholders(&ids) {
                    return Err(ApiError::bad_request(
                        format!(
                            "sample {idx} contains `<|image|>` or `<|audio|>` placeholder tokens without media content parts"
                        ),
                        Some("input"),
                    ));
                }
                sample_ids.push(ids);
            }
            Ok(TokenizedTextPayload::Gemma { sample_ids })
        }
        ModelKind::Siglip2 => {
            let Some(siglip) = &models.siglip else {
                return Err(ApiError::model_not_found(
                    model_kind.id(),
                    &models.loaded_model_ids(),
                ));
            };
            let token_ids = siglip
                .tokenizer
                .encode_batch(&texts)
                .map_err(map_engine_error)?;
            let context = siglip.tokenizer.context();
            let non_pad_counts = (0..texts.len())
                .map(|i| {
                    token_ids[i * context..(i + 1) * context]
                        .iter()
                        .filter(|&&id| id != 0)
                        .count()
                })
                .collect();
            Ok(TokenizedTextPayload::Siglip {
                token_ids,
                context,
                non_pad_counts,
            })
        }
        ModelKind::PixaiTagger => Err(ApiError::internal(
            "tagger requests do not support text tokenization",
        )),
    }
}

/// Validate and compute exact expanded token counts for every sample in a multimodal/mixed request
/// during Stage 1 without cloning media buffers.
fn validate_and_count_heavy_samples(
    models: &ModelSet,
    model_kind: ModelKind,
    samples: &[InputSample],
    prompt: Option<&str>,
    siglip_seq_len: usize,
) -> std::result::Result<Vec<usize>, ApiError> {
    match model_kind {
        ModelKind::EmbeddingGemma2 => {
            let Some(gemma) = &models.gemma else {
                return Err(ApiError::model_not_found(
                    model_kind.id(),
                    &models.loaded_model_ids(),
                ));
            };
            let max_length = gemma.text.config().max_length;
            let mut counts = Vec::with_capacity(samples.len());
            for (sample_index, sample) in samples.iter().enumerate() {
                if sample.parts.is_empty() {
                    return Err(ApiError::bad_request(
                        format!("sample {sample_index} has no content parts"),
                        Some("input"),
                    ));
                }
                let only_media = sample
                    .parts
                    .iter()
                    .all(|part| !matches!(part, InputPart::Text(_)));
                let mut text = String::new();
                let mut img_soft_counts = Vec::new();
                let mut aud_soft_counts = Vec::new();
                for (part_index, part) in sample.parts.iter().enumerate() {
                    match part {
                        InputPart::Text(segment) => text.push_str(segment),
                        InputPart::DownscaledImage(resized) => {
                            if only_media && part_index > 0 {
                                text.push(' ');
                            }
                            let valid_patches =
                                (resized.height / GEMMA_PATCH) * (resized.width / GEMMA_PATCH);
                            img_soft_counts.push(valid_patches / (GEMMA_POOLING * GEMMA_POOLING));
                            text.push_str("<|image|>");
                        }
                        InputPart::PreprocessedAudio(prep) => {
                            if only_media && part_index > 0 {
                                text.push(' ');
                            }
                            aud_soft_counts.push(prep.num_soft_tokens);
                            text.push_str("<|audio|>");
                        }
                        InputPart::Image(_) | InputPart::Audio { .. } => {
                            return Err(ApiError::internal(
                                "unpreprocessed media reached Stage-1 token validator",
                            ));
                        }
                    }
                }
                if let Some(prefix) = prompt {
                    text = format!("{prefix}{text}");
                }
                let raw_tokens = gemma
                    .tokenizer
                    .encode_text_ids(&text)
                    .map_err(map_engine_error)?;
                let img_placeholder_count = raw_tokens
                    .iter()
                    .filter(|&&t| t == gemma.tokenizer.image_token_id())
                    .count();
                if img_placeholder_count != img_soft_counts.len() {
                    return Err(ApiError::bad_request(
                        format!(
                            "sample {sample_index}: found {img_placeholder_count} `<|image|>` token(s) but {} image part(s) were supplied",
                            img_soft_counts.len()
                        ),
                        Some("input"),
                    ));
                }
                let aud_placeholder_count = raw_tokens
                    .iter()
                    .filter(|&&t| t == gemma.tokenizer.audio_token_id())
                    .count();
                if aud_placeholder_count != aud_soft_counts.len() {
                    return Err(ApiError::bad_request(
                        format!(
                            "sample {sample_index}: found {aud_placeholder_count} `<|audio|>` token(s) but {} audio part(s) were supplied",
                            aud_soft_counts.len()
                        ),
                        Some("input"),
                    ));
                }
                let extra_img_tokens: usize = img_soft_counts.iter().map(|&n| n + 1).sum();
                let extra_aud_tokens: usize = aud_soft_counts.iter().map(|&n| n + 1).sum();
                let expanded_len = raw_tokens
                    .len()
                    .saturating_add(extra_img_tokens)
                    .saturating_add(extra_aud_tokens);
                if expanded_len == 0 {
                    return Err(ApiError::bad_request(
                        format!("sample {sample_index} tokenized to an empty sequence"),
                        Some("input"),
                    ));
                }
                if expanded_len > max_length {
                    return Err(ApiError::bad_request(
                        format!(
                            "input has {expanded_len} tokens; EmbeddingGemma 2 context limit is {max_length}"
                        ),
                        Some("input"),
                    ));
                }
                counts.push(expanded_len);
            }
            Ok(counts)
        }
        ModelKind::Siglip2 => {
            let Some(siglip) = &models.siglip else {
                return Err(ApiError::model_not_found(
                    model_kind.id(),
                    &models.loaded_model_ids(),
                ));
            };
            let context = siglip.tokenizer.context();
            let mut counts = Vec::with_capacity(samples.len());
            for sample in samples {
                if sample
                    .parts
                    .iter()
                    .any(|p| matches!(p, InputPart::DownscaledImage(_) | InputPart::Image(_)))
                {
                    counts.push(siglip_seq_len);
                } else {
                    let mut joined = String::new();
                    for p in &sample.parts {
                        if let InputPart::Text(s) = p {
                            joined.push_str(s);
                        }
                    }
                    let _ = siglip
                        .tokenizer
                        .encode_batch(&[joined])
                        .map_err(map_engine_error)?;
                    counts.push(context);
                }
            }
            Ok(counts)
        }
        ModelKind::PixaiTagger => Err(ApiError::internal(
            "tagger requests do not use embeddings token validation",
        )),
    }
}

/// Stage 1 (`/v1/embeddings`): decode, downscale, and extract Log-Mel features across `decode_pool`
/// under `DecodeBudget`, then validate expanded context token counts before Stage-2 queueing.
pub(super) async fn decode_and_preprocess_embeddings_media(
    state: &Arc<AppState>,
    request: &mut ParsedRequest,
    mut ingress_guard: IngressGuard,
    abandoned_flag: &Arc<AtomicBool>,
    deadline: Option<Instant>,
) -> std::result::Result<(), ApiError> {
    let has_img = request.has_images();
    let has_aud = request.has_audios();
    if !has_img && !has_aud {
        drop(ingress_guard);
        return Ok(());
    }
    match request.model {
        ModelKind::EmbeddingGemma2
            if state.models.gemma.as_ref().is_none_or(|g| g.full.is_none()) =>
        {
            return Err(ApiError::bad_request(
                "multimodal image/audio inputs require a server loaded with a full embeddinggemma2 model",
                Some("input"),
            ));
        }
        ModelKind::Siglip2 if has_aud => {
            return Err(ApiError::bad_request(
                "SigLIP2 does not support audio inputs; use model \"embeddinggemma-2\"",
                Some("input"),
            ));
        }
        ModelKind::Siglip2
            if state
                .models
                .siglip
                .as_ref()
                .is_none_or(|s| s.full.is_none()) =>
        {
            return Err(ApiError::bad_request(
                "image inputs require a server loaded with a full siglip2 model",
                Some("input"),
            ));
        }
        _ => {}
    }

    let model_kind = request.model;
    let max_soft_tokens = request.max_soft_tokens;
    let siglip_seq_len = state.siglip_seq_len;
    let max_pixels = state.max_image_pixels;
    let max_audio_seconds = state.max_audio_seconds;
    let target_img_bytes = match model_kind {
        ModelKind::Siglip2 => siglip_seq_len * SIGLIP_PATCH * SIGLIP_PATCH * 3,
        ModelKind::EmbeddingGemma2 => {
            max_soft_tokens * GEMMA_POOLING * GEMMA_POOLING * GEMMA_PATCH * GEMMA_PATCH * 3
        }
        ModelKind::PixaiTagger => 0,
    };
    let audio_frontend = state
        .models
        .gemma
        .as_ref()
        .and_then(|g| g.full.as_ref())
        .map(|m| m.audio.config().frontend_config())
        .unwrap_or_else(AudioFrontendConfig::default);

    enum MediaJob {
        Image {
            sample_idx: usize,
            part_idx: usize,
            raw_bytes: Vec<u8>,
            item_ingress: Option<IngressGuard>,
            est_decode_bytes: usize,
        },
        Audio {
            sample_idx: usize,
            part_idx: usize,
            raw_bytes: Vec<u8>,
            item_ingress: Option<IngressGuard>,
            hint: Option<String>,
            est_decode_bytes: usize,
        },
    }

    enum DecodedMedia {
        Image {
            sample_idx: usize,
            part_idx: usize,
            downscaled: RgbImage,
        },
        Audio {
            sample_idx: usize,
            part_idx: usize,
            prep: GemmaPreprocessedAudio,
        },
    }

    let mut jobs = Vec::new();
    for (sample_idx, sample) in request.samples.iter_mut().enumerate() {
        for (part_idx, part) in sample.parts.iter_mut().enumerate() {
            match part {
                InputPart::Image(encoded_ref) => {
                    let label = format!("sample {sample_idx} image");
                    let est_decode_bytes = inspect_and_estimate_image_decode(
                        encoded_ref,
                        AlphaPolicy::CompositeGrey128,
                        target_img_bytes,
                        max_pixels,
                        &label,
                    )?;
                    let raw_bytes = std::mem::take(encoded_ref);
                    let item_ingress = ingress_guard.split_for_bytes(raw_bytes.len());
                    jobs.push(MediaJob::Image {
                        sample_idx,
                        part_idx,
                        raw_bytes,
                        item_ingress,
                        est_decode_bytes,
                    });
                }
                InputPart::Audio {
                    bytes: encoded_ref,
                    format_hint,
                } => {
                    let pcm_cap_bytes =
                        ((max_audio_seconds.max(1.0) as f64) * 48_000.0 * 8.0) as usize;
                    let est_decode_bytes = encoded_ref
                        .len()
                        .saturating_mul(8)
                        .max(pcm_cap_bytes)
                        .max(BYTE_PERMIT_UNIT);
                    if est_decode_bytes > state.decode_budget.max_bytes {
                        return Err(ApiError::payload_too_large(
                            format!(
                                "sample {sample_idx} transient audio decode footprint ({est_decode_bytes} bytes) exceeds decode buffer limit ({})",
                                state.decode_budget.max_bytes
                            ),
                            Some("input"),
                        ));
                    }
                    let raw_bytes = std::mem::take(encoded_ref);
                    let item_ingress = ingress_guard.split_for_bytes(raw_bytes.len());
                    jobs.push(MediaJob::Audio {
                        sample_idx,
                        part_idx,
                        raw_bytes,
                        item_ingress,
                        hint: format_hint.take(),
                        est_decode_bytes,
                    });
                }
                InputPart::Text(_)
                | InputPart::DownscaledImage(_)
                | InputPart::PreprocessedAudio(_) => {}
            }
        }
    }
    drop(ingress_guard);

    let decoded_items =
        run_bounded_decode_jobs(state, jobs, deadline, "media decode task", |job| {
            let st = state.clone();
            let ab = abandoned_flag.clone();
            async move {
                match job {
                    MediaJob::Image {
                        sample_idx,
                        part_idx,
                        raw_bytes,
                        item_ingress,
                        est_decode_bytes,
                    } => {
                        let label = format!("sample {sample_idx} image");
                        let guard = st
                            .decode_budget
                            .acquire(&st.metrics, &st.drain, est_decode_bytes, &label, deadline)
                            .await?;
                        if ab.load(Ordering::Acquire) {
                            return Err(ApiError::gateway_timeout("request cancelled"));
                        }
                        let (tx, rx) = oneshot::channel();
                        st.decode_pool.spawn(move || {
                            let _guard = guard;
                            let mut item_ingress = item_ingress;
                            if ab.load(Ordering::Acquire) {
                                drop(raw_bytes);
                                drop(item_ingress.take());
                                return;
                            }
                            let outcome =
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    let dec = decode_image_with_policy(
                                        &raw_bytes,
                                        max_pixels,
                                        AlphaPolicy::CompositeGrey128,
                                    )?;
                                    drop(raw_bytes);
                                    drop(item_ingress.take());
                                    if ab.load(Ordering::Acquire) {
                                        return Err(Error::cancelled("decode cancelled"));
                                    }
                                    match model_kind {
                                        ModelKind::EmbeddingGemma2 => {
                                            downscale_gemma_image(&dec.image, max_soft_tokens)
                                        }
                                        ModelKind::Siglip2 => {
                                            downscale_siglip_image(&dec.image, siglip_seq_len)
                                        }
                                        ModelKind::PixaiTagger => unreachable!(),
                                    }
                                }));
                            let res = match outcome {
                                Ok(Ok(img)) => Ok(img),
                                Ok(Err(err)) => Err(match err.kind() {
                                    ErrorKind::TooLarge => ApiError::payload_too_large(
                                        format!(
                                            "sample {sample_idx} image decode/downscale failed: {err}"
                                        ),
                                        Some("input"),
                                    ),
                                    ErrorKind::Cancelled => {
                                        ApiError::gateway_timeout("request timed out")
                                    }
                                    _ => ApiError::bad_request(
                                        format!(
                                            "sample {sample_idx} image decode/downscale failed: {err}"
                                        ),
                                        Some("input"),
                                    ),
                                }),
                                Err(payload) => Err(ApiError::bad_request(
                                    format!(
                                        "sample {sample_idx} image decoder panicked: {}",
                                        panic_payload_message(payload)
                                    ),
                                    Some("input"),
                                )),
                            };
                            let _ = tx.send(res);
                        });
                        let downscaled = rx
                            .await
                            .map_err(|_| ApiError::gateway_timeout("image decode cancelled"))??;
                        st.metrics.images_downscaled.fetch_add(1, Ordering::Relaxed);
                        Ok(DecodedMedia::Image {
                            sample_idx,
                            part_idx,
                            downscaled,
                        })
                    }
                    MediaJob::Audio {
                        sample_idx,
                        part_idx,
                        raw_bytes,
                        item_ingress,
                        hint,
                        est_decode_bytes,
                    } => {
                        let label = format!("sample {sample_idx} audio");
                        let guard = st
                            .decode_budget
                            .acquire(&st.metrics, &st.drain, est_decode_bytes, &label, deadline)
                            .await?;
                        if ab.load(Ordering::Acquire) {
                            return Err(ApiError::gateway_timeout("request cancelled"));
                        }
                        let fe_cfg = audio_frontend;
                        let (tx, rx) = oneshot::channel();
                        st.decode_pool.spawn(move || {
                            let _guard = guard;
                            let mut item_ingress = item_ingress;
                            if ab.load(Ordering::Acquire) {
                                drop(raw_bytes);
                                drop(item_ingress.take());
                                return;
                            }
                            let outcome =
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    let prep = preprocess_gemma_audio_owned(
                                        raw_bytes,
                                        hint.as_deref(),
                                        max_audio_seconds,
                                        true,
                                        &fe_cfg,
                                    );
                                    drop(item_ingress.take());
                                    prep
                                }));
                            let res = match outcome {
                                Ok(Ok(prep)) => Ok(prep),
                                Ok(Err(AudioDecodeError::TooLong {
                                    seconds,
                                    max_seconds,
                                })) => Err(ApiError::payload_too_large(
                                    format!(
                                        "sample {sample_idx} audio duration ({seconds:.2}s) exceeds server limit ({max_seconds:.2}s)"
                                    ),
                                    Some("input"),
                                )),
                                Ok(Err(AudioDecodeError::Invalid(msg))) => Err(ApiError::bad_request(
                                    format!("sample {sample_idx} audio decode failed: {msg}"),
                                    Some("input"),
                                )),
                                Err(payload) => Err(ApiError::bad_request(
                                    format!(
                                        "sample {sample_idx} audio decoder panicked: {}",
                                        panic_payload_message(payload)
                                    ),
                                    Some("input"),
                                )),
                            };
                            let _ = tx.send(res);
                        });
                        let prep = rx
                            .await
                            .map_err(|_| ApiError::gateway_timeout("audio decode cancelled"))??;
                        st.metrics
                            .audios_preprocessed
                            .fetch_add(1, Ordering::Relaxed);
                        Ok(DecodedMedia::Audio {
                            sample_idx,
                            part_idx,
                            prep,
                        })
                    }
                }
            }
        })
        .await?;

    for item in decoded_items {
        match item {
            DecodedMedia::Image {
                sample_idx,
                part_idx,
                downscaled,
            } => {
                request.samples[sample_idx].parts[part_idx] =
                    InputPart::DownscaledImage(downscaled);
            }
            DecodedMedia::Audio {
                sample_idx,
                part_idx,
                prep,
            } => {
                request.samples[sample_idx].parts[part_idx] = InputPart::PreprocessedAudio(prep);
            }
        }
    }

    let models_cl = state.models.clone();
    let prompt_cl = request.prompt.clone();
    let samples_taken = std::mem::take(&mut request.samples);
    let tok_fut = tokio::task::spawn_blocking(move || {
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            validate_and_count_heavy_samples(
                &models_cl,
                model_kind,
                &samples_taken,
                prompt_cl.as_deref(),
                siglip_seq_len,
            )
        }));
        let res = match outcome {
            Ok(r) => r,
            Err(payload) => Err(ApiError::internal(format!(
                "tokenizer worker panicked: {}",
                panic_payload_message(payload)
            ))),
        };
        (samples_taken, res)
    });

    let (restored_samples, counts_res) = tokio::select! {
        _ = state.drain.wait_for_cut() => return Err(ApiError::drain_timeout()),
        _ = sleep_until_deadline(deadline) => return Err(ApiError::gateway_timeout("request timed out")),
        joined = tok_fut => {
            joined.map_err(|e| ApiError::internal(format!("tokenizer task failed: {e}")))?
        }
    };
    request.samples = restored_samples;
    request.sample_token_counts = counts_res?;
    Ok(())
}

/// Stage 1 (`/v1/tag`): decode and white-composite all images across `decode_pool` under `DecodeBudget`.
pub(super) async fn decode_and_preprocess_tag_request(
    state: &Arc<AppState>,
    request: &mut ParsedTagRequest,
    img_size: usize,
    mut ingress_guard: IngressGuard,
    abandoned_flag: &Arc<AtomicBool>,
    deadline: Option<Instant>,
) -> std::result::Result<(), ApiError> {
    let max_pixels = state.max_image_pixels;
    let target_out_bytes = 3 * img_size * img_size;
    let mut jobs = Vec::with_capacity(request.items.len());
    for (idx, item) in request.items.iter_mut().enumerate() {
        let label = format!("image {idx}");
        let est_decode_bytes = inspect_and_estimate_image_decode(
            &item.encoded,
            AlphaPolicy::CompositeWhite255,
            target_out_bytes,
            max_pixels,
            &label,
        )?;
        let encoded = std::mem::take(&mut item.encoded);
        let item_ingress = ingress_guard.split_for_bytes(encoded.len());
        jobs.push((idx, encoded, item_ingress, est_decode_bytes));
    }
    drop(ingress_guard);

    let results = run_bounded_decode_jobs(
        state,
        jobs,
        deadline,
        "tagger decode task",
        |(idx, encoded, item_ingress, est_decode_bytes)| {
            let st = state.clone();
            let ab = abandoned_flag.clone();
            async move {
                let label = format!("image {idx}");
                let dec_guard = st
                    .decode_budget
                    .acquire(&st.metrics, &st.drain, est_decode_bytes, &label, deadline)
                    .await?;
                if ab.load(Ordering::Acquire) {
                    return Err(ApiError::gateway_timeout("request cancelled"));
                }
                let (tx, rx) = oneshot::channel();
                st.decode_pool.spawn(move || {
                    let _dec_guard = dec_guard;
                    let mut item_ingress = item_ingress;
                    if ab.load(Ordering::Acquire) {
                        drop(encoded);
                        drop(item_ingress.take());
                        return;
                    }
                    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let dec = decode_image_with_policy(
                            &encoded,
                            max_pixels,
                            AlphaPolicy::CompositeWhite255,
                        )?;
                        drop(encoded);
                        drop(item_ingress.take());
                        if ab.load(Ordering::Acquire) {
                            return Err(Error::cancelled("decode cancelled"));
                        }
                        let chw = preprocess_tagger_u8_chw(&dec.image, img_size)?;
                        Ok((dec.image.width, dec.image.height, dec.format, chw))
                    }));
                    let res = match outcome {
                        Ok(Ok(tuple)) => Ok(tuple),
                        Ok(Err(err)) => Err(match err.kind() {
                            ErrorKind::TooLarge => ApiError::payload_too_large(
                                format!("image {idx} decode failed: {err}"),
                                Some("input"),
                            ),
                            ErrorKind::Cancelled => ApiError::gateway_timeout("request timed out"),
                            _ => ApiError::bad_request(
                                format!("image {idx} decode failed: {err}"),
                                Some("input"),
                            ),
                        }),
                        Err(payload) => Err(ApiError::bad_request(
                            format!(
                                "image {idx} decoder panicked: {}",
                                panic_payload_message(payload)
                            ),
                            Some("input"),
                        )),
                    };
                    let _ = tx.send(res);
                });
                let (orig_w, orig_h, fmt, chw) = rx
                    .await
                    .map_err(|_| ApiError::gateway_timeout("decode worker cancelled"))??;
                st.metrics.images_downscaled.fetch_add(1, Ordering::Relaxed);
                Ok((idx, orig_w, orig_h, fmt, chw))
            }
        },
    )
    .await?;

    for (idx, orig_w, orig_h, fmt, chw) in results {
        let item = &mut request.items[idx];
        item.width = orig_w;
        item.height = orig_h;
        item.format = fmt;
        item.chw_u8 = Some(chw);
    }
    Ok(())
}
