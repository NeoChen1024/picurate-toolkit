//! `POST /v1/embeddings`: typed OpenAI-compatible DTOs, validation, Stage-1 media prep, and response serialization.

use super::super::AppState;
use super::super::budget::sleep_until_deadline;
use super::super::config::{BYTE_PERMIT_UNIT, EncodingFormat, ModelKind, RequestKind, Task};
use super::super::error::{
    ApiError, encode_base64, panic_payload_message, parse_base64_or_data_url, parse_data_url,
    sanitize_for_message,
};
use super::super::metrics::ComputedTiming;
use super::super::models::ModelSet;
use super::super::pipeline::{AdmittedRequestBody, admit_and_read_body, await_worker_response};
use super::super::preprocess::{
    decode_and_preprocess_embeddings_media, tokenize_and_validate_text_request,
};
use super::super::scheduler::{
    HeavyEmbeddingsState, HeavyPayload, HeavyQueueSlot, JobMeta, PendingTextRequest, SteppableJob,
};
use crate::engine::{InputPart, InputSample};
use crate::image::{GEMMA_PATCH, GEMMA_POOLING, GEMMA_SOFT_TOKEN_BUDGETS, SIGLIP_PATCH};
use axum::Json;
use axum::extract::{Request, State};
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::oneshot;

// --- Strongly typed wire DTOs (`2A`) ---

#[derive(Deserialize)]
#[serde(untagged)]
enum UrlOrObjDto {
    Url(String),
    Obj {
        url: String,
        #[serde(default)]
        format: Option<String>,
    },
}

#[derive(Deserialize)]
struct InputAudioDto {
    data: String,
    #[serde(default)]
    format: Option<String>,
}

#[derive(Deserialize)]
struct ContentPartDto {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    image_url: Option<UrlOrObjDto>,
    #[serde(default)]
    input_audio: Option<InputAudioDto>,
    #[serde(default)]
    audio_url: Option<UrlOrObjDto>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawInputArrayItemDto {
    Text(String),
    Parts(Vec<ContentPartDto>),
    Part(ContentPartDto),
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawInputDto {
    Text(String),
    Array(Vec<RawInputArrayItemDto>),
    Part(ContentPartDto),
}

#[derive(Deserialize)]
pub(in super::super) struct EmbeddingsRequestDto {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    input: Option<RawInputDto>,
    #[serde(default)]
    max_soft_tokens: Option<u64>,
    #[serde(default)]
    dimensions: Option<u64>,
    #[serde(default)]
    encoding_format: Option<String>,
    #[serde(default)]
    normalize: Option<bool>,
    #[serde(default)]
    task: Option<String>,
    #[serde(default)]
    title: Option<String>,
}

// --- Validated domain structs ---

pub(in super::super) struct ParsedRequest {
    pub(in super::super) model: ModelKind,
    pub(in super::super) samples: Vec<InputSample>,
    pub(in super::super) sample_token_counts: Vec<usize>,
    pub(in super::super) dimensions: usize,
    pub(in super::super) encoding_format: EncodingFormat,
    pub(in super::super) normalize: bool,
    pub(in super::super) prompt: Option<String>,
    pub(in super::super) max_soft_tokens: usize,
}

impl ParsedRequest {
    pub(in super::super) fn has_images(&self) -> bool {
        self.samples.iter().any(InputSample::has_image)
    }

    pub(in super::super) fn has_audios(&self) -> bool {
        self.samples.iter().any(InputSample::has_audio)
    }

    fn has_text(&self) -> bool {
        self.samples
            .iter()
            .flat_map(|s| &s.parts)
            .any(|p| matches!(p, InputPart::Text(_)))
    }

    fn kind(&self) -> RequestKind {
        let img = self.has_images();
        let aud = self.has_audios();
        let txt = self.has_text();
        match (txt, img, aud) {
            (_, true, true) => RequestKind::Multimodal,
            (true, true, false) | (true, false, true) => RequestKind::Multimodal,
            (false, true, false) => RequestKind::Image,
            (false, false, true) => RequestKind::Audio,
            _ => RequestKind::Text,
        }
    }

    fn image_count(&self) -> usize {
        self.samples
            .iter()
            .flat_map(|s| &s.parts)
            .filter(|p| matches!(p, InputPart::Image(_) | InputPart::DownscaledImage(_)))
            .count()
    }

    fn audio_count(&self) -> usize {
        self.samples
            .iter()
            .flat_map(|s| &s.parts)
            .filter(|p| matches!(p, InputPart::Audio { .. } | InputPart::PreprocessedAudio(_)))
            .count()
    }

    fn text_bytes(&self) -> usize {
        self.samples
            .iter()
            .flat_map(|s| &s.parts)
            .map(|p| match p {
                InputPart::Text(t) => t.len() + 64,
                _ => 64,
            })
            .sum()
    }
}

pub(in super::super) struct ComputedEmbeddings {
    pub(in super::super) model_id: &'static str,
    pub(in super::super) vectors: Vec<f32>,
    pub(in super::super) count: usize,
    pub(in super::super) dimensions: usize,
    pub(in super::super) encoding_format: EncodingFormat,
    pub(in super::super) timing: ComputedTiming,
}

fn convert_content_part(dto: ContentPartDto) -> std::result::Result<InputPart, ApiError> {
    match dto.kind.as_str() {
        "text" => {
            let text = dto.text.ok_or_else(|| {
                ApiError::bad_request("text content part is missing `text`", Some("input"))
            })?;
            Ok(InputPart::Text(text))
        }
        "image_url" => {
            let url = match dto.image_url {
                Some(UrlOrObjDto::Url(u)) | Some(UrlOrObjDto::Obj { url: u, .. }) => u,
                None => {
                    return Err(ApiError::bad_request(
                        "image_url content part is missing `image_url`",
                        Some("input"),
                    ));
                }
            };
            Ok(InputPart::Image(parse_data_url(&url)?))
        }
        "input_audio" => {
            let ia = dto.input_audio.ok_or_else(|| {
                ApiError::bad_request(
                    "input_audio content part requires an `input_audio` object",
                    Some("input"),
                )
            })?;
            let (bytes, mime_hint) = parse_base64_or_data_url(&ia.data, "audio")?;
            Ok(InputPart::Audio {
                bytes,
                format_hint: ia.format.or(mime_hint),
            })
        }
        "audio_url" => {
            let (url, explicit_fmt) = match dto.audio_url {
                Some(UrlOrObjDto::Url(u)) => (u, None),
                Some(UrlOrObjDto::Obj { url, format }) => (url, format),
                None => {
                    return Err(ApiError::bad_request(
                        "audio_url content part is missing `audio_url`",
                        Some("input"),
                    ));
                }
            };
            let (bytes, mime_hint) = parse_base64_or_data_url(&url, "audio")?;
            Ok(InputPart::Audio {
                bytes,
                format_hint: explicit_fmt.or(mime_hint),
            })
        }
        other => Err(ApiError::bad_request(
            format!(
                "unsupported content part type {:?}; use \"text\", \"image_url\", \"input_audio\", or \"audio_url\"",
                sanitize_for_message(other, 64)
            ),
            Some("input"),
        )),
    }
}

fn convert_parts_sample(items: Vec<ContentPartDto>) -> std::result::Result<InputSample, ApiError> {
    if items.is_empty() {
        return Err(ApiError::bad_request(
            "content-part array must not be empty",
            Some("input"),
        ));
    }
    let mut parts = Vec::with_capacity(items.len());
    for item in items {
        parts.push(convert_content_part(item)?);
    }
    Ok(InputSample { parts })
}

fn convert_input(
    raw: Option<RawInputDto>,
    model: ModelKind,
    max_samples: usize,
) -> std::result::Result<Vec<InputSample>, ApiError> {
    let Some(raw) = raw else {
        return Err(ApiError::bad_request("`input` is required", Some("input")));
    };
    let samples = match raw {
        RawInputDto::Text(text) => vec![InputSample::text(text)],
        RawInputDto::Part(part) => vec![convert_parts_sample(vec![part])?],
        RawInputDto::Array(items) => {
            if items.is_empty() {
                return Err(ApiError::bad_request(
                    "`input` must not be an empty array",
                    Some("input"),
                ));
            }
            let all_strings = items
                .iter()
                .all(|i| matches!(i, RawInputArrayItemDto::Text(_)));
            let all_parts = items
                .iter()
                .all(|i| matches!(i, RawInputArrayItemDto::Part(_)));
            let all_samples = items.iter().all(|i| {
                matches!(
                    i,
                    RawInputArrayItemDto::Text(_) | RawInputArrayItemDto::Parts(_)
                )
            });

            if all_strings {
                if items.len() > max_samples {
                    return Err(ApiError::bad_request(
                        format!(
                            "`input` contains {} samples, exceeding server limit {max_samples}",
                            items.len()
                        ),
                        Some("input"),
                    ));
                }
                items
                    .into_iter()
                    .map(|item| match item {
                        RawInputArrayItemDto::Text(t) => InputSample::text(t),
                        _ => unreachable!(),
                    })
                    .collect()
            } else if all_parts {
                let parts: Vec<ContentPartDto> = items
                    .into_iter()
                    .map(|item| match item {
                        RawInputArrayItemDto::Part(p) => p,
                        _ => unreachable!(),
                    })
                    .collect();
                vec![convert_parts_sample(parts)?]
            } else if all_samples {
                if items.len() > max_samples {
                    return Err(ApiError::bad_request(
                        format!(
                            "`input` contains {} samples, exceeding server limit {max_samples}",
                            items.len()
                        ),
                        Some("input"),
                    ));
                }
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    match item {
                        RawInputArrayItemDto::Text(t) => out.push(InputSample::text(t)),
                        RawInputArrayItemDto::Parts(parts) => {
                            out.push(convert_parts_sample(parts)?);
                        }
                        RawInputArrayItemDto::Part(_) => unreachable!(),
                    }
                }
                out
            } else {
                return Err(ApiError::bad_request(
                    match model {
                        ModelKind::EmbeddingGemma2 => {
                            "`input` must be a string, a content-part object/array, or an array of strings/content-part arrays"
                        }
                        ModelKind::Siglip2 => {
                            "`input` must be a string, an image content-part object/array, or an array of strings/content-part arrays"
                        }
                        ModelKind::PixaiTagger => unreachable!(),
                    },
                    Some("input"),
                ));
            }
        }
    };
    if samples.len() > max_samples {
        return Err(ApiError::bad_request(
            format!(
                "`input` contains {} samples, exceeding server limit {max_samples}",
                samples.len()
            ),
            Some("input"),
        ));
    }
    let media_parts: usize = samples
        .iter()
        .flat_map(|s| &s.parts)
        .filter(|p| !matches!(p, InputPart::Text(_)))
        .count();
    if media_parts > max_samples {
        return Err(ApiError::bad_request(
            format!(
                "`input` contains {media_parts} media parts, exceeding server limit {max_samples}"
            ),
            Some("input"),
        ));
    }
    Ok(samples)
}

fn validate_siglip_samples(samples: &[InputSample]) -> std::result::Result<(), ApiError> {
    for (index, sample) in samples.iter().enumerate() {
        if sample.parts.is_empty() {
            return Err(ApiError::bad_request(
                format!("input entry {index} has no content"),
                Some("input"),
            ));
        }
        let mut text_count = 0usize;
        let mut image_count = 0usize;
        for part in &sample.parts {
            match part {
                InputPart::Text(_) => text_count += 1,
                InputPart::Image(_) | InputPart::DownscaledImage(_) => image_count += 1,
                InputPart::Audio { .. } | InputPart::PreprocessedAudio(_) => {
                    return Err(ApiError::bad_request(
                        format!(
                            "SigLIP2 input entry {index} contains audio; SigLIP2 supports only text or single-image inputs"
                        ),
                        Some("input"),
                    ));
                }
            }
        }
        if text_count > 0 && image_count > 0 {
            return Err(ApiError::bad_request(
                format!(
                    "SigLIP2 input entry {index} mixes text and image; an entry cannot be interleaved"
                ),
                Some("input"),
            ));
        }
        if image_count > 1 {
            return Err(ApiError::bad_request(
                format!(
                    "SigLIP2 input entry {index} has multiple images; each entry takes a single image"
                ),
                Some("input"),
            ));
        }
    }
    Ok(())
}

pub(in super::super) fn parse_embeddings_request(
    dto: EmbeddingsRequestDto,
    models: &ModelSet,
    max_samples: usize,
) -> std::result::Result<ParsedRequest, ApiError> {
    let loaded_models = models.loaded_embedding_model_ids();
    let model_name = match dto.model.as_deref() {
        Some(name) if !name.is_empty() => name,
        _ => return Err(ApiError::bad_request("`model` is required", Some("model"))),
    };
    let model = match ModelKind::from_id(model_name) {
        Some(ModelKind::PixaiTagger) => {
            return Err(ApiError::bad_request(
                "model `pixai-tagger-v1.0` is an image tagger; use POST /v1/tag",
                Some("model"),
            ));
        }
        Some(kind) if loaded_models.contains(&kind.id()) => kind,
        _ => return Err(ApiError::model_not_found(model_name, &loaded_models)),
    };

    let samples = convert_input(dto.input, model, max_samples)?;
    if model == ModelKind::Siglip2 {
        validate_siglip_samples(&samples)?;
    }

    let max_soft_tokens = match dto.max_soft_tokens {
        None => 280usize,
        Some(number) => {
            if model != ModelKind::EmbeddingGemma2 {
                return Err(ApiError::bad_request(
                    "`max_soft_tokens` is not supported for SigLIP2; its patch budget is fixed per deployment",
                    Some("max_soft_tokens"),
                ));
            }
            if number == 0 {
                return Err(ApiError::bad_request(
                    "`max_soft_tokens` must be a positive integer",
                    Some("max_soft_tokens"),
                ));
            }
            let tokens = usize::try_from(number).map_err(|_| {
                ApiError::bad_request("`max_soft_tokens` is out of range", Some("max_soft_tokens"))
            })?;
            if !GEMMA_SOFT_TOKEN_BUDGETS.contains(&tokens) {
                return Err(ApiError::bad_request(
                    format!(
                        "`max_soft_tokens` {tokens} is not supported; use one of {GEMMA_SOFT_TOKEN_BUDGETS:?}"
                    ),
                    Some("max_soft_tokens"),
                ));
            }
            tokens
        }
    };

    let dimensions = match dto.dimensions {
        None => model.default_dimensions(),
        Some(number) => {
            if number == 0 {
                return Err(ApiError::bad_request(
                    "`dimensions` must be a positive integer",
                    Some("dimensions"),
                ));
            }
            let dimensions = usize::try_from(number).map_err(|_| {
                ApiError::bad_request("`dimensions` is out of range", Some("dimensions"))
            })?;
            if !model.allows_dimensions(dimensions) {
                return Err(ApiError::bad_request(
                    format!(
                        "`dimensions` {dimensions} is not supported for model `{}`",
                        model.id()
                    ),
                    Some("dimensions"),
                ));
            }
            dimensions
        }
    };

    let encoding_format = match dto.encoding_format.as_deref() {
        None => EncodingFormat::Float,
        Some("float") => EncodingFormat::Float,
        Some("base64") => EncodingFormat::Base64,
        Some(other) => {
            return Err(ApiError::bad_request(
                format!(
                    "unsupported `encoding_format` {:?}; use \"float\" or \"base64\"",
                    sanitize_for_message(other, 64)
                ),
                Some("encoding_format"),
            ));
        }
    };

    let normalize = dto.normalize.unwrap_or(true);
    let task = match dto.task.as_deref() {
        None => None,
        Some(raw) => Some(Task::parse(raw).ok_or_else(|| {
            ApiError::bad_request(
                format!("unsupported `task` {:?}", sanitize_for_message(raw, 64)),
                Some("task"),
            )
        })?),
    };
    let title = dto.title;

    if model != ModelKind::EmbeddingGemma2 {
        if task.is_some() {
            return Err(ApiError::bad_request(
                "`task` is not supported for SigLIP2 (its text tower has no task prompts)",
                Some("task"),
            ));
        }
        if title.is_some() {
            return Err(ApiError::bad_request(
                "`title` is not supported for SigLIP2",
                Some("title"),
            ));
        }
    } else if title.is_some() && task != Some(Task::Document) {
        return Err(ApiError::bad_request(
            "`title` is only valid with task=\"document\"",
            Some("title"),
        ));
    }

    let prompt = task.map(|t| t.prompt(title.as_deref()));

    // Fast byte-bound pre-check on EmbeddingGemma 2 text before tokenization.
    if model == ModelKind::EmbeddingGemma2
        && let Some(gemma) = &models.gemma
    {
        let max_length = gemma.text.config().max_length;
        let max_text_bytes = gemma.tokenizer.max_input_bytes_for_tokens(max_length);
        let prompt_bytes = prompt.as_ref().map_or(0, String::len);
        for (idx, sample) in samples.iter().enumerate() {
            let mut text_bytes = prompt_bytes;
            let mut min_media_tokens = 0usize;
            for part in &sample.parts {
                match part {
                    InputPart::Text(s) => text_bytes = text_bytes.saturating_add(s.len()),
                    InputPart::Image(_)
                    | InputPart::DownscaledImage(_)
                    | InputPart::Audio { .. }
                    | InputPart::PreprocessedAudio(_) => {
                        min_media_tokens = min_media_tokens.saturating_add(3);
                    }
                }
            }
            if text_bytes > max_text_bytes {
                return Err(ApiError::bad_request(
                    format!(
                        "sample {idx} text ({text_bytes} bytes) exceeds the EmbeddingGemma 2 context limit of {max_length} tokens"
                    ),
                    Some("input"),
                ));
            }
            if min_media_tokens > max_length {
                return Err(ApiError::bad_request(
                    format!(
                        "sample {idx} media token minimum ({min_media_tokens}) exceeds EmbeddingGemma 2 context limit {max_length}"
                    ),
                    Some("input"),
                ));
            }
        }
    }

    Ok(ParsedRequest {
        model,
        samples,
        sample_token_counts: Vec::new(),
        dimensions,
        encoding_format,
        normalize,
        prompt,
        max_soft_tokens,
    })
}

fn text_only_strings(samples: &[InputSample]) -> Option<Vec<String>> {
    let mut texts = Vec::with_capacity(samples.len());
    for sample in samples {
        if sample.parts.is_empty()
            || sample
                .parts
                .iter()
                .any(|p| !matches!(p, InputPart::Text(_)))
        {
            return None;
        }
        if sample.parts.len() == 1 {
            let InputPart::Text(t) = &sample.parts[0] else {
                unreachable!()
            };
            texts.push(t.clone());
        } else {
            let mut joined = String::new();
            for p in &sample.parts {
                if let InputPart::Text(seg) = p {
                    joined.push_str(seg);
                }
            }
            texts.push(joined);
        }
    }
    Some(texts)
}

fn estimate_post_downscale_bytes(
    req: &ParsedRequest,
    siglip_seq_len: usize,
    max_audio_seconds: f32,
) -> usize {
    let per_image_max = match req.model {
        ModelKind::Siglip2 => siglip_seq_len * SIGLIP_PATCH * SIGLIP_PATCH * 3,
        ModelKind::EmbeddingGemma2 => {
            req.max_soft_tokens * GEMMA_POOLING * GEMMA_POOLING * GEMMA_PATCH * GEMMA_PATCH * 3
        }
        ModelKind::PixaiTagger => 0,
    };
    let max_mel_frames =
        ((max_audio_seconds.max(0.1) as f64 * 16_000.0) / 160.0).ceil() as usize + 2;
    let per_audio_max = max_mel_frames * 128 * std::mem::size_of::<f32>() + max_mel_frames + 64;
    req.text_bytes()
        .saturating_add(req.image_count().saturating_mul(per_image_max))
        .saturating_add(req.audio_count().saturating_mul(per_audio_max))
        .max(BYTE_PERMIT_UNIT)
}

fn embeddings_response(computed: &ComputedEmbeddings) -> Response {
    let mut data = Vec::with_capacity(computed.count);
    for index in 0..computed.count {
        let start = index * computed.dimensions;
        let embedding = &computed.vectors[start..start + computed.dimensions];
        let value = match computed.encoding_format {
            EncodingFormat::Float => match serde_json::to_value(embedding) {
                Ok(v) => v,
                Err(_) => {
                    return ApiError::internal("failed to serialize embedding").into_response();
                }
            },
            EncodingFormat::Base64 => Value::String(encode_base64(embedding)),
        };
        data.push(json!({
            "object": "embedding",
            "index": index,
            "embedding": value,
        }));
    }
    Json(json!({
        "object": "list",
        "data": data,
        "model": computed.model_id,
        "usage": {
            "prompt_tokens": computed.timing.prompt_tokens,
            "total_tokens": computed.timing.prompt_tokens,
        },
    }))
    .into_response()
}

pub(super) async fn embeddings(State(state): State<Arc<AppState>>, request: Request) -> Response {
    let admitted = match admit_and_read_body(&state, request).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let dto: EmbeddingsRequestDto = match admitted.deserialize_json() {
        Ok(d) => d,
        Err(err) => return admitted.audit.finish_counted_error(err),
    };
    let AdmittedRequestBody {
        mut audit,
        _in_flight,
        deadline,
        ingress_guard,
        raw_body,
    } = admitted;
    drop(raw_body);

    let mut parsed =
        match parse_embeddings_request(dto, &state.models, state.max_samples_per_request) {
            Ok(r) => r,
            Err(error) => return audit.finish_counted_error(error),
        };
    audit.set_meta(
        parsed.model,
        parsed.kind(),
        parsed.samples.len(),
        parsed.image_count(),
        parsed.audio_count(),
    );

    if let Some(texts) = text_only_strings(&parsed.samples) {
        drop(ingress_guard);
        let decode_started = Instant::now();
        let models_cl = state.models.clone();
        let model_kind = parsed.model;
        let prompt_cl = parsed.prompt.clone();
        let tok_fut = tokio::task::spawn_blocking(move || {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                tokenize_and_validate_text_request(
                    &models_cl,
                    model_kind,
                    texts,
                    prompt_cl.as_deref(),
                )
            }));
            match outcome {
                Ok(r) => r,
                Err(payload) => Err(ApiError::internal(format!(
                    "tokenizer worker panicked: {}",
                    panic_payload_message(payload)
                ))),
            }
        });
        let tok_res = tokio::select! {
            _ = state.drain.wait_for_cut() => {
                audit.decode_ms = decode_started.elapsed().as_secs_f64() * 1000.0;
                return audit.finish_counted_error(ApiError::drain_timeout());
            }
            _ = sleep_until_deadline(deadline) => {
                audit.decode_ms = decode_started.elapsed().as_secs_f64() * 1000.0;
                return audit.finish_counted_error(ApiError::gateway_timeout("request timed out"));
            }
            joined = tok_fut => joined,
        };
        audit.decode_ms = decode_started.elapsed().as_secs_f64() * 1000.0;
        let payload = match tok_res {
            Ok(Ok(p)) => p,
            Ok(Err(err)) => return audit.finish_counted_error(err),
            Err(join_err) => {
                return audit.finish_counted_error(ApiError::internal(format!(
                    "tokenizer worker failed: {join_err}"
                )));
            }
        };

        let est_queued_bytes = payload.byte_footprint().max(BYTE_PERMIT_UNIT);
        let ticket = match state
            .queue_budget
            .acquire(&state.metrics, &state.drain, est_queued_bytes, deadline)
            .await
        {
            Ok(t) => t,
            Err(error) => return audit.finish_counted_error(error),
        };

        let sample_count = payload.sample_count();
        let (response_tx, response_rx) = oneshot::channel();
        let meta = JobMeta::new(
            audit.req_id.clone(),
            deadline,
            audit.abandoned_flag.clone(),
            ticket,
        );
        if !state.work_queue.enqueue_text(PendingTextRequest {
            meta,
            model: parsed.model,
            payload,
            dimensions: parsed.dimensions,
            encoding_format: parsed.encoding_format,
            normalize: parsed.normalize,
            next_idx: 0,
            vectors: Vec::with_capacity(sample_count * parsed.dimensions),
            prompt_tokens: 0,
            last_batch_samples: 0,
            response: response_tx,
        }) {
            return audit.finish_counted_error(ApiError::drain_timeout());
        }

        return match await_worker_response(audit, deadline, response_rx, "inference worker").await {
            Ok((audit, computed)) => {
                let timing = computed.timing;
                let resp = embeddings_response(&computed);
                audit.finish_ok_response(resp, timing)
            }
            Err(resp) => resp,
        };
    }

    let decode_started = Instant::now();
    let abandoned_cl = audit.abandoned_flag.clone();
    if let Err(error) = decode_and_preprocess_embeddings_media(
        &state,
        &mut parsed,
        ingress_guard,
        &abandoned_cl,
        deadline,
    )
    .await
    {
        audit.decode_ms = decode_started.elapsed().as_secs_f64() * 1000.0;
        return audit.finish_counted_error(error);
    }
    audit.decode_ms = decode_started.elapsed().as_secs_f64() * 1000.0;

    let est_queued_bytes =
        estimate_post_downscale_bytes(&parsed, state.siglip_seq_len, state.max_audio_seconds);
    let ticket = match state
        .queue_budget
        .acquire(&state.metrics, &state.drain, est_queued_bytes, deadline)
        .await
    {
        Ok(t) => t,
        Err(error) => return audit.finish_counted_error(error),
    };

    let total_samples = parsed.samples.len();
    let dims = parsed.dimensions;
    let slot = HeavyQueueSlot::from_embedding_model(parsed.model);
    let (response_tx, response_rx) = oneshot::channel();
    let meta = JobMeta::new(
        audit.req_id.clone(),
        deadline,
        audit.abandoned_flag.clone(),
        ticket,
    );
    let job = SteppableJob {
        meta,
        slot,
        payload: HeavyPayload::Embeddings(HeavyEmbeddingsState {
            request: parsed,
            next_idx: 0,
            large_sample: None,
            all_vectors: Vec::with_capacity(total_samples * dims),
            total_tokens: 0,
            response: response_tx,
        }),
    };
    if !state.work_queue.enqueue_steppable(job) {
        return audit.finish_counted_error(ApiError::drain_timeout());
    }

    match await_worker_response(audit, deadline, response_rx, "inference worker").await {
        Ok((audit, computed)) => {
            let timing = computed.timing;
            let resp = embeddings_response(&computed);
            audit.finish_ok_response(resp, timing)
        }
        Err(resp) => resp,
    }
}
