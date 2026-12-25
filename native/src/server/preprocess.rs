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

/// A blocking tokenizer job takes whole samples until their text bytes add up to this size. A
/// small request is one job. A large text is a job of its own, so that requests take turns at the
/// tokenizer permits and a request that is gone stops after its current job.
const TOKENIZE_JOB_BYTES: usize = 64 * 1024;

/// Run one tokenizer job on the blocking pool. At most `--decode-threads` such jobs run at the
/// same time. The wait for a permit and the wait for the job both end at the deadline and at a
/// drain cut; the job itself then still runs to its end and holds its permit until then.
async fn run_tokenizer_job<R, F>(
    state: &Arc<AppState>,
    deadline: Option<Instant>,
    job: F,
) -> std::result::Result<R, ApiError>
where
    R: Send + 'static,
    F: FnOnce() -> std::result::Result<R, ApiError> + Send + 'static,
{
    let permit = tokio::select! {
        _ = state.drain.wait_for_cut() => return Err(ApiError::drain_timeout()),
        _ = sleep_until_deadline(deadline) => return Err(ApiError::gateway_timeout("request timed out")),
        permit = state.tokenizer_permits.clone().acquire_owned() => {
            permit.map_err(|_| ApiError::drain_timeout())?
        }
    };
    let task = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(job)) {
            Ok(result) => result,
            Err(payload) => Err(ApiError::internal(format!(
                "tokenizer worker panicked: {}",
                panic_payload_message(payload)
            ))),
        }
    });
    tokio::select! {
        _ = state.drain.wait_for_cut() => Err(ApiError::drain_timeout()),
        _ = sleep_until_deadline(deadline) => Err(ApiError::gateway_timeout("request timed out")),
        joined = task => {
            joined.map_err(|e| ApiError::internal(format!("tokenizer worker failed: {e}")))?
        }
    }
}

/// Tokenize and validate consecutive texts of a text-only request. `first_index` is the sample
/// index of the first text.
fn tokenize_text_job(
    models: &ModelSet,
    model_kind: ModelKind,
    texts: Vec<String>,
    prompt: Option<&str>,
    first_index: usize,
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
            for (offset, text) in texts.into_iter().enumerate() {
                let idx = first_index + offset;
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

/// Stage 1 of a text-only request: tokenize and validate every text before Stage-2 queueing.
/// Checks context limits and rejects literal `<|image|>` / `<|audio|>` placeholders with HTTP 400.
///
/// `ingress_guard` covers the text bytes until the last job of the request has ended or the
/// request stops waiting.
pub(super) async fn tokenize_text_request(
    state: &Arc<AppState>,
    model_kind: ModelKind,
    texts: Vec<String>,
    prompt: Option<String>,
    ingress_guard: IngressGuard,
    deadline: Option<Instant>,
) -> std::result::Result<TokenizedTextPayload, ApiError> {
    let _ingress_guard = ingress_guard;
    let prompt: Option<Arc<str>> = prompt.map(Arc::from);
    let mut payload: Option<TokenizedTextPayload> = None;
    let mut first_index = 0usize;
    let mut texts = texts.into_iter().peekable();
    while texts.peek().is_some() {
        let mut job_texts = Vec::new();
        let mut job_bytes = 0usize;
        while let Some(text) = texts.next_if(|text| {
            job_texts.is_empty() || job_bytes.saturating_add(text.len()) <= TOKENIZE_JOB_BYTES
        }) {
            job_bytes = job_bytes.saturating_add(text.len());
            job_texts.push(text);
        }
        let job_len = job_texts.len();
        let models = state.models.clone();
        let job_prompt = prompt.clone();
        let part = run_tokenizer_job(state, deadline, move || {
            tokenize_text_job(
                &models,
                model_kind,
                job_texts,
                job_prompt.as_deref(),
                first_index,
            )
        })
        .await?;
        first_index += job_len;
        match (&mut payload, part) {
            (None, part) => payload = Some(part),
            (
                Some(TokenizedTextPayload::Gemma { sample_ids }),
                TokenizedTextPayload::Gemma { sample_ids: more },
            ) => sample_ids.extend(more),
            (
                Some(TokenizedTextPayload::Siglip {
                    token_ids,
                    non_pad_counts,
                    ..
                }),
                TokenizedTextPayload::Siglip {
                    token_ids: more_ids,
                    non_pad_counts: more_counts,
                    ..
                },
            ) => {
                token_ids.extend(more_ids);
                non_pad_counts.extend(more_counts);
            }
            _ => return Err(ApiError::internal("mismatched tokenized payload kind")),
        }
    }
    payload.ok_or_else(|| ApiError::internal("text request has no samples"))
}

/// Validate one sample of a multimodal/mixed request and compute its exact expanded token count
/// during Stage 1 without cloning media buffers.
fn count_heavy_sample_tokens(
    models: &ModelSet,
    model_kind: ModelKind,
    sample: &InputSample,
    sample_index: usize,
    prompt: Option<&str>,
    siglip_seq_len: usize,
) -> std::result::Result<usize, ApiError> {
    match model_kind {
        ModelKind::EmbeddingGemma2 => {
            let Some(gemma) = &models.gemma else {
                return Err(ApiError::model_not_found(
                    model_kind.id(),
                    &models.loaded_model_ids(),
                ));
            };
            let max_length = gemma.text.config().max_length;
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
            Ok(expanded_len)
        }
        ModelKind::Siglip2 => {
            let Some(siglip) = &models.siglip else {
                return Err(ApiError::model_not_found(
                    model_kind.id(),
                    &models.loaded_model_ids(),
                ));
            };
            if sample
                .parts
                .iter()
                .any(|p| matches!(p, InputPart::DownscaledImage(_) | InputPart::Image(_)))
            {
                return Ok(siglip_seq_len);
            }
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
            Ok(siglip.tokenizer.context())
        }
        ModelKind::PixaiTagger => Err(ApiError::internal(
            "tagger requests do not use embeddings token validation",
        )),
    }
}

fn sample_text_bytes(sample: &InputSample) -> usize {
    sample
        .parts
        .iter()
        .map(|part| match part {
            InputPart::Text(text) => text.len(),
            _ => 0,
        })
        .sum()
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
    // The texts stay in memory until the request is queued, so their bytes stay charged until
    // the token validation below has ended.
    let _text_ingress = ingress_guard.split_for_bytes(request.text_bytes());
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

    // The tokenizer jobs share the samples and never copy the media buffers. A job drops its
    // reference before its result arrives, so the samples are unshared again after the last job.
    let samples = Arc::new(std::mem::take(&mut request.samples));
    let prompt: Option<Arc<str>> = request.prompt.as_deref().map(Arc::from);
    let mut counts = Vec::with_capacity(samples.len());
    let mut start = 0usize;
    while start < samples.len() {
        let mut end = start + 1;
        let mut job_bytes = sample_text_bytes(&samples[start]);
        while end < samples.len() {
            job_bytes = job_bytes.saturating_add(sample_text_bytes(&samples[end]));
            if job_bytes > TOKENIZE_JOB_BYTES {
                break;
            }
            end += 1;
        }
        let models = state.models.clone();
        let job_samples = samples.clone();
        let job_prompt = prompt.clone();
        let part = run_tokenizer_job(state, deadline, move || {
            (start..end)
                .map(|index| {
                    count_heavy_sample_tokens(
                        &models,
                        model_kind,
                        &job_samples[index],
                        index,
                        job_prompt.as_deref(),
                        siglip_seq_len,
                    )
                })
                .collect::<std::result::Result<Vec<usize>, ApiError>>()
        })
        .await?;
        counts.extend(part);
        start = end;
    }
    request.samples = Arc::try_unwrap(samples)
        .map_err(|_| ApiError::internal("tokenizer job kept the request samples"))?;
    request.sample_token_counts = counts;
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
