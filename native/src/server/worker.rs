//! Stage-3 inference execution: unified text micro-batch and `SteppableJob` worker loop.

use super::AppState;
use super::budget::ActiveComputeGuard;
use super::config::{MAX_TEXT_SUBBATCH_TOKENS, ModelKind};
use super::error::{ApiError, map_engine_error, panic_payload_message};
use super::metrics::ComputedTiming;
use super::models::{LoadedGemma, ModelSet};
use super::routes::embeddings::ComputedEmbeddings;
use super::routes::tag::ComputedTags;
use super::scheduler::{
    HeavyEmbeddingsState, HeavyPayload, HeavyTagState, LargeGemmaSampleState, LiveJob,
    PendingTextRequest, SharedWorkQueue, SteppableJob, TokenizedTextPayload, WorkItem, check_live,
};
use crate::engine::{InputPart, InputSample, encode_gemma_samples, encode_siglip_samples};
use crate::image::{GEMMA_PATCH, GEMMA_POOLING, patchify_gemma_downscaled};
use crate::ops::{l2_normalize_prefix_rows, l2_normalize_rows};
use crate::runtime::WorkerGroup;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use tracing::error;

#[inline]
pub(super) fn heavy_media_chunk_cap(
    model: ModelKind,
    max_soft_tokens: usize,
    siglip_seq_len: usize,
    max_batch_size: usize,
) -> usize {
    match model {
        ModelKind::EmbeddingGemma2 => {
            if max_soft_tokens >= 560 {
                1
            } else if max_soft_tokens >= 280 {
                max_batch_size.clamp(1, 2)
            } else {
                max_batch_size.clamp(1, 4)
            }
        }
        ModelKind::Siglip2 => {
            if siglip_seq_len > 512 {
                max_batch_size.clamp(1, 2)
            } else {
                max_batch_size.clamp(1, 4)
            }
        }
        ModelKind::PixaiTagger => max_batch_size.clamp(1, 2),
    }
}

fn slice_or_normalize_gemma_rows(
    rows: &[f32],
    full_dim: usize,
    out_dim: usize,
    normalize: bool,
) -> Vec<f32> {
    if normalize {
        return l2_normalize_prefix_rows(rows, full_dim, out_dim);
    }
    if out_dim == full_dim {
        return rows.to_vec();
    }
    let mut out = Vec::with_capacity((rows.len() / full_dim) * out_dim);
    for row in rows.chunks_exact(full_dim) {
        out.extend_from_slice(&row[..out_dim]);
    }
    out
}

#[derive(Clone)]
struct TextSubbatchSlice {
    req_idx: usize,
    start: usize,
    end: usize,
}

fn compute_tokenized_text_subbatch(
    models: &ModelSet,
    model_kind: ModelKind,
    batch: &[PendingTextRequest],
    slices: &[TextSubbatchSlice],
) -> std::result::Result<Vec<(Vec<f32>, usize)>, ApiError> {
    if slices.is_empty() {
        return Ok(Vec::new());
    }
    match model_kind {
        ModelKind::EmbeddingGemma2 => {
            let Some(gemma) = &models.gemma else {
                return Err(ApiError::model_not_found(
                    model_kind.id(),
                    &models.loaded_model_ids(),
                ));
            };
            let mut input_ids = Vec::new();
            let mut cu_seqlens = vec![0usize];
            let mut span_rows = Vec::with_capacity(slices.len());
            let mut total_rows = 0usize;
            for sl in slices {
                let req = &batch[sl.req_idx];
                let TokenizedTextPayload::Gemma { sample_ids } = &req.payload else {
                    return Err(ApiError::internal("mismatched tokenized payload kind"));
                };
                let start_row = total_rows;
                let mut tok_sum = 0usize;
                for ids in &sample_ids[sl.start..sl.end] {
                    tok_sum += ids.len();
                    input_ids.extend_from_slice(ids);
                    cu_seqlens.push(input_ids.len());
                    total_rows += 1;
                }
                span_rows.push((start_row, sl.end - sl.start, tok_sum));
            }
            let raw = gemma
                .text
                .encode_packed(&input_ids, &cu_seqlens)
                .map_err(map_engine_error)?;
            let full_dim = gemma.text.config().embedding_dim;
            let mut out = Vec::with_capacity(slices.len());
            for (sl, &(row0, count, tok_sum)) in slices.iter().zip(&span_rows) {
                let req = &batch[sl.req_idx];
                let rows = &raw[row0 * full_dim..(row0 + count) * full_dim];
                let vecs =
                    slice_or_normalize_gemma_rows(rows, full_dim, req.dimensions, req.normalize);
                out.push((vecs, tok_sum));
            }
            Ok(out)
        }
        ModelKind::Siglip2 => {
            let Some(siglip) = &models.siglip else {
                return Err(ApiError::model_not_found(
                    model_kind.id(),
                    &models.loaded_model_ids(),
                ));
            };
            let context = siglip.tokenizer.context();
            let mut flat_ids = Vec::new();
            let mut span_rows = Vec::with_capacity(slices.len());
            let mut total_rows = 0usize;
            for sl in slices {
                let req = &batch[sl.req_idx];
                let TokenizedTextPayload::Siglip {
                    token_ids,
                    non_pad_counts,
                    ..
                } = &req.payload
                else {
                    return Err(ApiError::internal("mismatched tokenized payload kind"));
                };
                let count = sl.end - sl.start;
                flat_ids.extend_from_slice(&token_ids[sl.start * context..sl.end * context]);
                let tok_sum: usize = non_pad_counts[sl.start..sl.end].iter().sum();
                span_rows.push((total_rows, count, tok_sum));
                total_rows += count;
            }
            let dimensions = siglip.text.config().projection_size;
            let raw = siglip
                .text
                .encode_ids(&flat_ids, total_rows)
                .map_err(map_engine_error)?;
            let mut out = Vec::with_capacity(slices.len());
            for (sl, &(row0, count, tok_sum)) in slices.iter().zip(&span_rows) {
                let req = &batch[sl.req_idx];
                let mut vecs = raw[row0 * dimensions..(row0 + count) * dimensions].to_vec();
                if req.normalize {
                    l2_normalize_rows(&mut vecs, dimensions);
                }
                out.push((vecs, tok_sum));
            }
            Ok(out)
        }
        ModelKind::PixaiTagger => Err(ApiError::internal(
            "tagger requests do not support text batching",
        )),
    }
}

fn plan_gemma_multimodal_sample(
    gemma: &LoadedGemma,
    sample_index: usize,
    sample: &InputSample,
    prompt: Option<&str>,
) -> std::result::Result<LargeGemmaSampleState, ApiError> {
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
    let mut downscaled_images = Vec::new();
    let mut preprocessed_audios = Vec::new();
    for (part_index, part) in sample.parts.iter().enumerate() {
        match part {
            InputPart::Text(segment) => text.push_str(segment),
            InputPart::DownscaledImage(resized) => {
                if only_media && part_index > 0 {
                    text.push(' ');
                }
                downscaled_images.push(resized.clone());
                text.push_str("<|image|>");
            }
            InputPart::PreprocessedAudio(prep) => {
                if only_media && part_index > 0 {
                    text.push(' ');
                }
                preprocessed_audios.push(prep.clone());
                text.push_str("<|audio|>");
            }
            InputPart::Image(_) | InputPart::Audio { .. } => {
                return Err(ApiError::internal(
                    "unpreprocessed media reached Stage-3 worker",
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
    if img_placeholder_count != downscaled_images.len() {
        return Err(ApiError::bad_request(
            format!(
                "sample {sample_index}: found {img_placeholder_count} `<|image|>` token(s) but {} image part(s) were supplied",
                downscaled_images.len()
            ),
            Some("input"),
        ));
    }
    let aud_placeholder_count = raw_tokens
        .iter()
        .filter(|&&t| t == gemma.tokenizer.audio_token_id())
        .count();
    if aud_placeholder_count != preprocessed_audios.len() {
        return Err(ApiError::bad_request(
            format!(
                "sample {sample_index}: found {aud_placeholder_count} `<|audio|>` token(s) but {} audio part(s) were supplied",
                preprocessed_audios.len()
            ),
            Some("input"),
        ));
    }

    let mut input_ids = Vec::new();
    let mut img_cursor = 0usize;
    let mut aud_cursor = 0usize;
    for &tok in &raw_tokens {
        if tok == gemma.tokenizer.image_token_id() {
            let img = &downscaled_images[img_cursor];
            img_cursor += 1;
            let valid_patches = (img.height / GEMMA_PATCH) * (img.width / GEMMA_PATCH);
            let num_soft = valid_patches / (GEMMA_POOLING * GEMMA_POOLING);
            input_ids.push(gemma.tokenizer.boi_id());
            input_ids.extend(std::iter::repeat_n(
                gemma.tokenizer.image_token_id(),
                num_soft,
            ));
            input_ids.push(gemma.tokenizer.eoi_id());
        } else if tok == gemma.tokenizer.audio_token_id() {
            let aud = &preprocessed_audios[aud_cursor];
            aud_cursor += 1;
            input_ids.push(gemma.tokenizer.boa_id());
            input_ids.extend(std::iter::repeat_n(
                gemma.tokenizer.audio_token_id(),
                aud.num_soft_tokens,
            ));
            input_ids.push(gemma.tokenizer.eoa_id());
        } else {
            input_ids.push(tok);
        }
    }

    let max_length = gemma.text.config().max_length;
    if input_ids.is_empty() {
        return Err(ApiError::bad_request(
            format!("sample {sample_index} tokenized to an empty sequence"),
            Some("input"),
        ));
    }
    if input_ids.len() > max_length {
        return Err(ApiError::bad_request(
            format!(
                "input has {} tokens; EmbeddingGemma 2 context limit is {max_length}",
                input_ids.len()
            ),
            Some("input"),
        ));
    }

    Ok(LargeGemmaSampleState {
        input_ids,
        downscaled_images,
        next_image: 0,
        vision_soft_tokens: Vec::new(),
        preprocessed_audios,
        next_audio: 0,
        audio_soft_tokens: Vec::new(),
    })
}

fn compute_heavy_subbatch(
    models: &ModelSet,
    model: ModelKind,
    samples: &[InputSample],
    prompt: Option<&str>,
    max_soft_tokens: usize,
    dimensions: usize,
    normalize: bool,
) -> std::result::Result<(Vec<f32>, usize), ApiError> {
    match model {
        ModelKind::EmbeddingGemma2 => {
            let Some(gemma) = &models.gemma else {
                return Err(ApiError::model_not_found(
                    model.id(),
                    &models.loaded_model_ids(),
                ));
            };
            let Some(full) = &gemma.full else {
                return Err(ApiError::bad_request(
                    "multimodal image/audio inputs require a server loaded with a full embeddinggemma2 model",
                    Some("input"),
                ));
            };
            let encoded = encode_gemma_samples(
                full,
                &gemma.tokenizer,
                samples,
                prompt,
                max_soft_tokens,
                None,
            )
            .map_err(map_engine_error)?;
            let vectors = slice_or_normalize_gemma_rows(
                &encoded.vectors,
                full.text.config().embedding_dim,
                dimensions,
                normalize,
            );
            Ok((vectors, encoded.token_count))
        }
        ModelKind::Siglip2 => {
            let Some(siglip) = &models.siglip else {
                return Err(ApiError::model_not_found(
                    model.id(),
                    &models.loaded_model_ids(),
                ));
            };
            let Some(full) = &siglip.full else {
                return Err(ApiError::bad_request(
                    "image inputs require a server loaded with a full siglip2 model",
                    Some("input"),
                ));
            };
            let mut encoded = encode_siglip_samples(
                full,
                &siglip.tokenizer,
                samples,
                models.siglip_seq_len,
                None,
            )
            .map_err(map_engine_error)?;
            if normalize {
                l2_normalize_rows(&mut encoded.vectors, dimensions);
            }
            Ok((encoded.vectors, encoded.token_count))
        }
        ModelKind::PixaiTagger => Err(ApiError::internal(
            "tagger requests must execute on the tagger worker path",
        )),
    }
}

/// Execute one cost-bounded step of an embeddings heavy job (either one media-stepper chunk
/// for a multi-part Gemma sample, or one cost-weighted multi-sample sub-batch).
/// Returns `Ok(true)` if the job is complete and ready to deliver, or `Ok(false)` to yield/requeue.
fn step_heavy_embeddings(
    models: &ModelSet,
    job: &mut HeavyEmbeddingsState,
    max_batch_size: usize,
) -> std::result::Result<bool, ApiError> {
    let chunk_media_cap = heavy_media_chunk_cap(
        job.request.model,
        job.request.max_soft_tokens,
        models.siglip_seq_len,
        max_batch_size,
    );
    let cur_idx = job.next_idx;
    let sample_media_parts = job.request.samples[cur_idx]
        .parts
        .iter()
        .filter(|p| !matches!(p, InputPart::Text(_)))
        .count();
    let use_large_sample_stepper = job.large_sample.is_some()
        || (job.request.model == ModelKind::EmbeddingGemma2
            && sample_media_parts > chunk_media_cap);

    if use_large_sample_stepper {
        let Some(gemma) = &models.gemma else {
            return Err(ApiError::model_not_found(
                ModelKind::EmbeddingGemma2.id(),
                &models.loaded_model_ids(),
            ));
        };
        let Some(full) = &gemma.full else {
            return Err(ApiError::bad_request(
                "multimodal image/audio inputs require a server loaded with a full embeddinggemma2 model",
                Some("input"),
            ));
        };
        let mut ls = match job.large_sample.take() {
            Some(ls) => ls,
            None => Box::new(plan_gemma_multimodal_sample(
                gemma,
                cur_idx,
                &job.request.samples[cur_idx],
                job.request.prompt.as_deref(),
            )?),
        };
        if ls.next_image < ls.downscaled_images.len() {
            let max_soft_tokens = job.request.max_soft_tokens;
            let end_img = (ls.next_image + chunk_media_cap).min(ls.downscaled_images.len());
            let count = end_img - ls.next_image;
            let max_patches = max_soft_tokens * GEMMA_POOLING * GEMMA_POOLING;
            let mut pixel_values = Vec::new();
            let mut position_ids = Vec::new();
            for img in &ls.downscaled_images[ls.next_image..end_img] {
                let prep =
                    patchify_gemma_downscaled(img, max_soft_tokens).map_err(map_engine_error)?;
                pixel_values.extend_from_slice(&prep.pixel_values);
                position_ids.extend_from_slice(&prep.position_ids);
            }
            let soft = full
                .vision
                .encode_with_trace(
                    &pixel_values,
                    &position_ids,
                    count,
                    max_patches,
                    |_, _, _| Ok(()),
                )
                .map_err(map_engine_error)?;
            ls.vision_soft_tokens.extend_from_slice(&soft);
            ls.next_image = end_img;
            job.large_sample = Some(ls);
            return Ok(false);
        }
        if ls.next_audio < ls.preprocessed_audios.len() {
            let aud_cap = max_batch_size.clamp(1, 2);
            let end_aud = (ls.next_audio + aud_cap).min(ls.preprocessed_audios.len());
            let soft = full
                .audio
                .encode_clips_with_trace(
                    &ls.preprocessed_audios[ls.next_audio..end_aud],
                    |_, _, _| Ok(()),
                )
                .map_err(map_engine_error)?;
            ls.audio_soft_tokens.extend_from_slice(&soft);
            ls.next_audio = end_aud;
            job.large_sample = Some(ls);
            return Ok(false);
        }

        let cu_seqlens = [0usize, ls.input_ids.len()];
        let img_feats =
            (!ls.vision_soft_tokens.is_empty()).then_some(ls.vision_soft_tokens.as_slice());
        let aud_feats =
            (!ls.audio_soft_tokens.is_empty()).then_some(ls.audio_soft_tokens.as_slice());
        let raw = full
            .text
            .encode_packed_with_multimodal(&ls.input_ids, &cu_seqlens, img_feats, aud_feats)
            .map_err(map_engine_error)?;
        let vec = slice_or_normalize_gemma_rows(
            &raw,
            full.text.config().embedding_dim,
            job.request.dimensions,
            job.request.normalize,
        );
        job.all_vectors.extend_from_slice(&vec);
        job.total_tokens += ls.input_ids.len();
        job.next_idx += 1;
        return Ok(job.next_idx >= job.request.samples.len());
    }

    // Cost-bounded multi-sample heavy sub-batch: bounded by sample count, media cost cap, and expanded tokens.
    let chunk_sample_cap = max_batch_size.clamp(1, 4);
    let total_samples = job.request.samples.len();
    let mut end_idx = cur_idx;
    let mut chunk_media = 0usize;
    let mut chunk_tokens = 0usize;
    while end_idx < total_samples && (end_idx - cur_idx) < chunk_sample_cap {
        let media_parts = job.request.samples[end_idx]
            .parts
            .iter()
            .filter(|p| !matches!(p, InputPart::Text(_)))
            .count();
        let tok_cost = job
            .request
            .sample_token_counts
            .get(end_idx)
            .copied()
            .unwrap_or(256);
        if end_idx > cur_idx
            && ((chunk_media + media_parts > chunk_media_cap
                && (chunk_media > 0 || media_parts > 0))
                || chunk_tokens + tok_cost > MAX_TEXT_SUBBATCH_TOKENS)
        {
            break;
        }
        chunk_media += media_parts;
        chunk_tokens += tok_cost;
        end_idx += 1;
    }

    let (vecs, toks) = compute_heavy_subbatch(
        models,
        job.request.model,
        &job.request.samples[cur_idx..end_idx],
        job.request.prompt.as_deref(),
        job.request.max_soft_tokens,
        job.request.dimensions,
        job.request.normalize,
    )?;
    job.all_vectors.extend_from_slice(&vecs);
    job.total_tokens += toks;
    job.next_idx = end_idx;
    Ok(job.next_idx >= total_samples)
}

/// Execute one cost-bounded sub-batch of a tagger job (`<= 2` images per turn).
fn step_heavy_tag(
    models: &ModelSet,
    job: &mut HeavyTagState,
    max_batch_size: usize,
) -> std::result::Result<bool, ApiError> {
    let Some(tagger) = &models.tagger else {
        return Err(ApiError::model_not_found(
            "pixai-tagger-v1.0",
            &models.loaded_model_ids(),
        ));
    };
    let img_size = tagger.model.config().img_size;
    let plane_bytes = 3 * img_size * img_size;
    let chunk_cap = max_batch_size.clamp(1, 2);

    let total_samples = job.request.items.len();
    let cur_idx = job.next_idx;
    let end_idx = (cur_idx + chunk_cap).min(total_samples);
    let count = end_idx - cur_idx;
    let mut flat_chw = Vec::with_capacity(count * plane_bytes);
    for it in &mut job.request.items[cur_idx..end_idx] {
        if let Some(chw) = it.chw_u8.take() {
            flat_chw.extend_from_slice(&chw);
        }
    }
    let probs = tagger
        .model
        .encode_u8_chw_probs(&flat_chw, count)
        .map_err(map_engine_error)?;
    job.all_probs.extend_from_slice(&probs);
    job.next_idx = end_idx;
    Ok(job.next_idx >= total_samples)
}

fn deliver_steppable_result(models: &ModelSet, job: SteppableJob, wg_id: usize) {
    let q_us = job.meta.first_queue_micros.unwrap_or(0);
    let comp_us = job.meta.compute_micros;
    match job.payload {
        HeavyPayload::Embeddings(e) => {
            let total_samples = e.request.samples.len();
            let _ = e.response.send(Ok(ComputedEmbeddings {
                model_id: e.request.model.id(),
                vectors: e.all_vectors,
                count: total_samples,
                dimensions: e.request.dimensions,
                encoding_format: e.request.encoding_format,
                timing: ComputedTiming {
                    prompt_tokens: e.total_tokens,
                    worker_group: wg_id,
                    batch_samples: total_samples,
                    queue_micros: q_us,
                    compute_micros: comp_us,
                },
            }));
        }
        HeavyPayload::Tag(t) => {
            let Some(tagger) = &models.tagger else {
                let _ = t
                    .response
                    .send(Err(ApiError::internal("tagger model not loaded")));
                return;
            };
            let total_samples = t.request.items.len();
            let num_classes = tagger.model.config().num_classes;
            let num_patches = tagger.model.config().num_patches();
            let _ = t.response.send(Ok(ComputedTags {
                precision: tagger.effective_precision().to_owned(),
                items: t.item_meta,
                probs: t.all_probs,
                num_classes,
                score_floor: t.request.score_floor,
                encoding_format: t.request.encoding_format,
                caption_options: t.request.caption_options,
                include_scored: t.request.include_scored,
                timing: ComputedTiming {
                    prompt_tokens: total_samples * num_patches,
                    worker_group: wg_id,
                    batch_samples: total_samples,
                    queue_micros: q_us,
                    compute_micros: comp_us,
                },
            }));
        }
    }
}

async fn execute_text_turn(
    state: &Arc<AppState>,
    group: &Arc<WorkerGroup>,
    models: &Arc<ModelSet>,
    work_queue: &Arc<SharedWorkQueue>,
    model_kind: ModelKind,
    first: PendingTextRequest,
    max_batch_size: usize,
    window: Duration,
) {
    let Some(first) = check_live(first) else {
        return;
    };
    let wg_id = group.id();
    let can_coalesce = first.is_single_coalesceable_batch(max_batch_size) && max_batch_size > 1;
    let mut batch = vec![first];
    if can_coalesce {
        let mut samples = batch[0].remaining_samples();
        let mut tokens = batch[0].payload.total_tokens();
        if !window.is_zero() {
            let coal_deadline = tokio::time::Instant::now() + window;
            while samples < max_batch_size && tokens < MAX_TEXT_SUBBATCH_TOKENS {
                let coal_notified = work_queue.text_coal_notify.notified();
                tokio::pin!(coal_notified);
                coal_notified.as_mut().enable();

                if work_queue.drain_coalesce_text(
                    model_kind,
                    max_batch_size,
                    &mut samples,
                    &mut tokens,
                    &mut batch,
                ) {
                    break;
                }
                let remaining =
                    coal_deadline.saturating_duration_since(tokio::time::Instant::now());
                if remaining.is_zero() {
                    break;
                }
                if tokio::time::timeout(remaining, coal_notified)
                    .await
                    .is_err()
                {
                    let _ = work_queue.drain_coalesce_text(
                        model_kind,
                        max_batch_size,
                        &mut samples,
                        &mut tokens,
                        &mut batch,
                    );
                    break;
                }
            }
        } else {
            let _ = work_queue.drain_coalesce_text(
                model_kind,
                max_batch_size,
                &mut samples,
                &mut tokens,
                &mut batch,
            );
        }
    }

    let mut slices = Vec::with_capacity(batch.len());
    let mut sub_samples = 0usize;
    let mut sub_tokens = 0usize;
    if batch.len() == 1 {
        let req = &batch[0];
        let total_n = req.payload.sample_count();
        let start = req.next_idx;
        let mut end = start;
        while end < total_n && sub_samples < max_batch_size {
            let t = req.payload.sample_tokens(end);
            if sub_samples > 0 && sub_tokens + t > MAX_TEXT_SUBBATCH_TOKENS {
                break;
            }
            sub_samples += 1;
            sub_tokens += t;
            end += 1;
        }
        slices.push(TextSubbatchSlice {
            req_idx: 0,
            start,
            end,
        });
    } else {
        for (idx, req) in batch.iter().enumerate() {
            let n = req.payload.sample_count();
            sub_samples += n;
            slices.push(TextSubbatchSlice {
                req_idx: idx,
                start: 0,
                end: n,
            });
        }
    }

    let compute_started = Instant::now();
    for req in &mut batch {
        req.meta.record_first_queue(compute_started);
    }

    let _compute_guard = ActiveComputeGuard::enter(state.metrics.clone(), state.drain.clone());
    let wg = group.clone();
    let worker_models = models.clone();
    let slices_cl = slices.clone();
    // A batch of one request stops when that request is abandoned. A batch of several requests
    // has its own flag, which `wait_for_text_batch` sets when the last member is abandoned.
    let (abort_flag, member_flags) = if batch.len() == 1 {
        (batch[0].meta.abandoned_flag.clone(), Vec::new())
    } else {
        let members = batch
            .iter()
            .map(|req| req.meta.abandoned_flag.clone())
            .collect();
        (Arc::new(AtomicBool::new(false)), members)
    };
    let batch_abort = abort_flag.clone();
    let task = tokio::task::spawn_blocking(move || {
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            wg.install_cancellable(abort_flag, || {
                compute_tokenized_text_subbatch(&worker_models, model_kind, &batch, &slices_cl)
            })
        }));
        let res = match outcome {
            Ok(r) => r,
            Err(payload) => {
                let msg = panic_payload_message(payload);
                let ids: Vec<&str> = batch.iter().map(|r| r.meta.req_id.as_str()).collect();
                error!(
                    event = "worker_panic",
                    wg = wg_id,
                    kind = "text",
                    reqs = %ids.join(","),
                    panic = ?msg,
                );
                Err(ApiError::internal(format!(
                    "inference worker panicked: {msg}"
                )))
            }
        };
        (batch, res)
    });
    let (returned_batch, step_res) =
        wait_for_text_batch(work_queue, task, &member_flags, &batch_abort)
            .await
            .unwrap_or_else(|join_err| {
                (
                    Vec::new(),
                    Err(ApiError::internal(format!(
                        "inference worker failed: {join_err}"
                    ))),
                )
            });
    let elapsed_us = u64::try_from(compute_started.elapsed().as_micros()).unwrap_or(u64::MAX);

    match step_res {
        Ok(chunk_outs) => {
            for ((mut req, sl), (vecs, toks)) in
                returned_batch.into_iter().zip(slices).zip(chunk_outs)
            {
                req.vectors.extend_from_slice(&vecs);
                req.prompt_tokens += toks;
                req.meta.add_compute(elapsed_us);
                req.next_idx = sl.end;
                req.last_batch_samples = req.last_batch_samples.max(sub_samples);

                if req.next_idx < req.payload.sample_count() {
                    if let Some(live) = check_live(req) {
                        work_queue.requeue_text_back(live);
                    }
                } else {
                    let total_count = req.payload.sample_count();
                    let q_us = req.meta.first_queue_micros.unwrap_or(0);
                    let comp_us = req.meta.compute_micros;
                    let _ = req.response.send(Ok(ComputedEmbeddings {
                        model_id: req.model.id(),
                        vectors: req.vectors,
                        count: total_count,
                        dimensions: req.dimensions,
                        encoding_format: req.encoding_format,
                        timing: ComputedTiming {
                            prompt_tokens: req.prompt_tokens,
                            worker_group: wg_id,
                            batch_samples: req.last_batch_samples.max(total_count),
                            queue_micros: q_us,
                            compute_micros: comp_us,
                        },
                    }));
                }
            }
        }
        Err(err) => {
            for req in returned_batch {
                req.send_error(err.clone());
            }
        }
    }
}

/// Wait for the blocking task of a text batch. If the batch has several requests, set
/// `batch_abort` when every one of them is abandoned, so that the batch stops between two
/// transformer layers as a batch of one request does. `member_flags` is empty for one request.
async fn wait_for_text_batch<T>(
    work_queue: &SharedWorkQueue,
    task: tokio::task::JoinHandle<T>,
    member_flags: &[Arc<AtomicBool>],
    batch_abort: &AtomicBool,
) -> std::result::Result<T, tokio::task::JoinError> {
    if member_flags.is_empty() {
        return task.await;
    }
    tokio::pin!(task);
    loop {
        // Register before the flags are read: a request sets its flag and then notifies.
        let notified = work_queue.abandon_notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if member_flags.iter().all(|flag| flag.load(Ordering::Acquire)) {
            batch_abort.store(true, Ordering::Release);
            return task.await;
        }
        tokio::select! {
            joined = &mut task => return joined,
            _ = notified => {}
        }
    }
}

/// Unified Stage-3 executor for every `SteppableJob` (EmbeddingGemma multimodal, SigLIP2 images, PixAI tagger).
async fn execute_steppable_turn(
    state: &Arc<AppState>,
    group: &Arc<WorkerGroup>,
    models: &Arc<ModelSet>,
    work_queue: &Arc<SharedWorkQueue>,
    job: SteppableJob,
    max_batch_size: usize,
) {
    let Some(mut job) = check_live(job) else {
        return;
    };
    let wg_id = group.id();
    let compute_started = Instant::now();
    job.meta.record_first_queue(compute_started);

    let _compute_guard = ActiveComputeGuard::enter(state.metrics.clone(), state.drain.clone());
    let wg = group.clone();
    let worker_models = models.clone();
    let ab_flag = job.meta.abandoned_flag.clone();
    let req_id_cl = job.meta.req_id.clone();
    let kind_label = match &job.payload {
        HeavyPayload::Embeddings(_) => "heavy",
        HeavyPayload::Tag(_) => "tagger",
    };

    let joined = tokio::task::spawn_blocking(move || {
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            wg.install_cancellable(ab_flag, || match &mut job.payload {
                HeavyPayload::Embeddings(emb) => {
                    step_heavy_embeddings(&worker_models, emb, max_batch_size)
                }
                HeavyPayload::Tag(tag) => step_heavy_tag(&worker_models, tag, max_batch_size),
            })
        }));
        match outcome {
            Ok(res) => (job, res),
            Err(payload) => {
                let msg = panic_payload_message(payload);
                error!(
                    event = "worker_panic",
                    wg = wg_id,
                    kind = kind_label,
                    req = %req_id_cl,
                    panic = ?msg,
                );
                // The closure above only borrowed the job, so the job is still here and its
                // client can get the reason. A panic can leave the job state half updated, so
                // the job ends with this error and never runs again.
                let worker = match &job.payload {
                    HeavyPayload::Embeddings(_) => "inference worker",
                    HeavyPayload::Tag(_) => "tagger worker",
                };
                let error = ApiError::internal(format!("{worker} panicked: {msg}"));
                (job, Err(error))
            }
        }
    })
    .await;

    let elapsed_us = u64::try_from(compute_started.elapsed().as_micros()).unwrap_or(u64::MAX);

    match joined {
        Ok((mut job, Ok(done))) => {
            job.meta.add_compute(elapsed_us);
            if done {
                deliver_steppable_result(models, job, wg_id);
            } else if let Some(live) = check_live(job) {
                work_queue.requeue_steppable_back(live);
            }
        }
        Ok((job, Err(api_err))) => {
            job.send_error(api_err);
        }
        Err(join_err) => {
            error!(
                event = "worker_join_error",
                wg = wg_id,
                kind = kind_label,
                err = %join_err,
            );
        }
    }
}

/// Stage 3: Execute exactly one cost-bounded sub-batch per scheduler turn on one `WorkerGroup`.
async fn group_worker_loop(
    state: Arc<AppState>,
    group: Arc<WorkerGroup>,
    models: Arc<ModelSet>,
    work_queue: Arc<SharedWorkQueue>,
    max_batch_size: usize,
    batch_window_ms: u64,
) {
    let window = Duration::from_millis(batch_window_ms);

    loop {
        let item = loop {
            let notified = work_queue.work_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();

            let (picked, closed) = work_queue.try_pop();
            if let Some(w) = picked {
                break w;
            }
            if closed {
                return;
            }
            notified.await;
        };

        match item {
            WorkItem::Text(model_kind, first) => {
                execute_text_turn(
                    &state,
                    &group,
                    &models,
                    &work_queue,
                    model_kind,
                    first,
                    max_batch_size,
                    window,
                )
                .await;
            }
            WorkItem::Steppable(job) => {
                execute_steppable_turn(&state, &group, &models, &work_queue, job, max_batch_size)
                    .await;
            }
        }
    }
}

/// Spawn and supervise one worker loop per `WorkerGroup`, restarting on unexpected loop panics.
pub(super) fn spawn_supervised_workers(
    state: &Arc<AppState>,
    groups: &[Arc<WorkerGroup>],
    numa_models: &BTreeMap<u32, Arc<ModelSet>>,
    max_batch_size: usize,
    batch_window_ms: u64,
) {
    for group in groups {
        let replica = numa_models[&group.numa_node()].clone();
        let st = state.clone();
        let grp = group.clone();
        let wq = state.work_queue.clone();
        tokio::spawn(async move {
            let wg_id = grp.id();
            loop {
                let handle = tokio::spawn(group_worker_loop(
                    st.clone(),
                    grp.clone(),
                    replica.clone(),
                    wq.clone(),
                    max_batch_size,
                    batch_window_ms,
                ));
                match handle.await {
                    Ok(()) => {
                        st.live_worker_groups.fetch_sub(1, Ordering::AcqRel);
                        break;
                    }
                    Err(join_err) => {
                        if wq.is_closed() {
                            st.live_worker_groups.fetch_sub(1, Ordering::AcqRel);
                            break;
                        }
                        error!(
                            event = "worker_loop_crashed",
                            wg = wg_id,
                            err = %join_err,
                            "worker group loop task panicked unexpectedly; restarting worker loop"
                        );
                        tokio::time::sleep(Duration::from_millis(10)).await;
                    }
                }
            }
        });
    }
}
