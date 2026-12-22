use crate::ENGINE_NAME;
use crate::blob::Blob;
use crate::embeddinggemma2::{EmbeddingGemma2TextConfig, EmbeddingGemma2TextModel};
use crate::embeddinggemma2_model::EmbeddingGemma2Model;
use crate::engine::{InputPart, InputSample, encode_gemma_samples, encode_siglip_samples};
use crate::error::{Error, Result};
use crate::image::GEMMA_SOFT_TOKEN_BUDGETS;
use crate::ops::{l2_normalize_prefix_rows, l2_normalize_rows};
use crate::siglip2::{Siglip2TextConfig, Siglip2TextModel};
use crate::siglip2_image::Siglip2Model;
use crate::tokenizer::{EmbeddingGemma2Tokenizer, Siglip2Tokenizer};
use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine as _;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::Arc;
use tokio::net::TcpListener;

const GEMMA_DIMENSIONS: [usize; 4] = [128, 256, 512, 768];
const SIGLIP_DIMENSIONS: [usize; 1] = [1152];
const SIGLIP_DATABASE_MODEL_ID: &str = "naflexvit_so400m_patch16_siglip.v2_webli";
const TASK_NAMES: [&str; 8] = [
    "query",
    "document",
    "question answering",
    "fact checking",
    "code retrieval",
    "classification",
    "clustering",
    "sentence similarity",
];

pub struct ServerConfig {
    pub embeddinggemma_blob: PathBuf,
    pub siglip2_blob: PathBuf,
    pub host: String,
    pub port: u16,
    pub siglip_seq_len: usize,
    pub threads: usize,
}

struct ModelSet {
    embeddinggemma_blob: Blob,
    embeddinggemma_tokenizer: EmbeddingGemma2Tokenizer,
    embeddinggemma_config: EmbeddingGemma2TextConfig,
    embeddinggemma_full: bool,
    siglip2_blob: Blob,
    siglip2_tokenizer: Siglip2Tokenizer,
    siglip2_full: bool,
    siglip_seq_len: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModelKind {
    EmbeddingGemma2,
    Siglip2,
}

impl ModelKind {
    fn id(self) -> &'static str {
        match self {
            Self::EmbeddingGemma2 => "embeddinggemma-2",
            Self::Siglip2 => "siglip2-so400m-patch16-naflex",
        }
    }

    fn from_id(id: &str) -> Option<Self> {
        match id {
            "embeddinggemma-2" => Some(Self::EmbeddingGemma2),
            "siglip2-so400m-patch16-naflex" => Some(Self::Siglip2),
            _ => None,
        }
    }

    fn default_dimensions(self) -> usize {
        match self {
            Self::EmbeddingGemma2 => 768,
            Self::Siglip2 => 1152,
        }
    }

    fn allows_dimensions(self, dimensions: usize) -> bool {
        match self {
            Self::EmbeddingGemma2 => GEMMA_DIMENSIONS.contains(&dimensions),
            Self::Siglip2 => SIGLIP_DIMENSIONS.contains(&dimensions),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Task {
    Query,
    Document,
    QuestionAnswering,
    FactChecking,
    CodeRetrieval,
    Classification,
    Clustering,
    SentenceSimilarity,
}

impl Task {
    fn parse(raw: &str) -> Option<Self> {
        let normalized = raw
            .trim()
            .to_lowercase()
            .replace('_', " ")
            .replace('-', " ");
        let normalized = normalized.split_whitespace().collect::<Vec<_>>().join(" ");
        match normalized.as_str() {
            "query" | "search query" => Some(Self::Query),
            "document" => Some(Self::Document),
            "question answering" => Some(Self::QuestionAnswering),
            "fact checking" => Some(Self::FactChecking),
            "code retrieval" => Some(Self::CodeRetrieval),
            "classification" => Some(Self::Classification),
            "clustering" => Some(Self::Clustering),
            "sentence similarity" => Some(Self::SentenceSimilarity),
            _ => None,
        }
    }

    fn prompt(self, title: Option<&str>) -> String {
        match self {
            Self::Query => "task: search result | query: ".to_owned(),
            Self::Document => format!("title: {} | text: ", title.unwrap_or("none")),
            Self::QuestionAnswering => "task: question answering | query: ".to_owned(),
            Self::FactChecking => "task: fact checking | query: ".to_owned(),
            Self::CodeRetrieval => "task: code retrieval | query: ".to_owned(),
            Self::Classification => "task: classification | query: ".to_owned(),
            Self::Clustering => "task: clustering | query: ".to_owned(),
            Self::SentenceSimilarity => "task: sentence similarity | query: ".to_owned(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum EncodingFormat {
    Float,
    Base64,
}

struct ParsedRequest {
    model: ModelKind,
    samples: Vec<InputSample>,
    dimensions: usize,
    encoding_format: EncodingFormat,
    prompt: Option<String>,
    max_soft_tokens: usize,
}

struct ComputedEmbeddings {
    model_id: &'static str,
    vectors: Vec<f32>,
    count: usize,
    dimensions: usize,
    prompt_tokens: usize,
    encoding_format: EncodingFormat,
}

struct ApiError {
    status: StatusCode,
    message: String,
    param: Option<String>,
    code: Option<String>,
    error_type: &'static str,
}

impl ApiError {
    fn bad_request(message: impl Into<String>, param: Option<&str>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
            param: param.map(str::to_owned),
            code: None,
            error_type: "invalid_request_error",
        }
    }

    fn model_not_found(model: &str) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            message: format!("The model `{model}` does not exist"),
            param: Some("model".to_owned()),
            code: Some("model_not_found".to_owned()),
            error_type: "invalid_request_error",
        }
    }

    fn not_found() -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            message: "route not found".to_owned(),
            param: None,
            code: Some("not_found".to_owned()),
            error_type: "invalid_request_error",
        }
    }

    fn internal(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: message.into(),
            param: None,
            code: Some("internal_error".to_owned()),
            error_type: "server_error",
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = json!({
            "error": {
                "message": self.message,
                "type": self.error_type,
                "param": self.param,
                "code": self.code,
            }
        });
        (self.status, Json(body)).into_response()
    }
}

fn parse_data_url(url: &str) -> std::result::Result<Vec<u8>, ApiError> {
    if url.len() > 96 * 1024 * 1024 {
        return Err(ApiError::bad_request(
            "image data URL is too large",
            Some("input"),
        ));
    }
    let payload = if let Some(rest) = url.strip_prefix("data:") {
        let comma = rest.find(',').ok_or_else(|| {
            ApiError::bad_request("image data URL is missing a comma separator", Some("input"))
        })?;
        let meta = rest[..comma].to_ascii_lowercase();
        if !meta.contains(";base64") {
            return Err(ApiError::bad_request(
                "image data URL must be base64 encoded",
                Some("input"),
            ));
        }
        &rest[comma + 1..]
    } else {
        url
    };
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(payload.trim())
        .map_err(|error| {
            ApiError::bad_request(format!("invalid base64 image data: {error}"), Some("input"))
        })?;
    if bytes.is_empty() {
        return Err(ApiError::bad_request("image data is empty", Some("input")));
    }
    Ok(bytes)
}

fn parse_content_part(value: &Value) -> std::result::Result<InputPart, ApiError> {
    let object = value.as_object().ok_or_else(|| {
        ApiError::bad_request("content parts must be JSON objects", Some("input"))
    })?;
    let kind = object.get("type").and_then(Value::as_str).ok_or_else(|| {
        ApiError::bad_request("content part is missing string `type`", Some("input"))
    })?;
    match kind {
        "text" => {
            let text = object.get("text").and_then(Value::as_str).ok_or_else(|| {
                ApiError::bad_request("text content part is missing `text`", Some("input"))
            })?;
            Ok(InputPart::Text(text.to_owned()))
        }
        "image_url" => {
            let image_url = object.get("image_url").ok_or_else(|| {
                ApiError::bad_request(
                    "image_url content part is missing `image_url`",
                    Some("input"),
                )
            })?;
            let url = match image_url {
                Value::String(url) => url.as_str(),
                Value::Object(map) => map.get("url").and_then(Value::as_str).ok_or_else(|| {
                    ApiError::bad_request("image_url object is missing string `url`", Some("input"))
                })?,
                _ => {
                    return Err(ApiError::bad_request(
                        "`image_url` must be a string or an object with `url`",
                        Some("input"),
                    ));
                }
            };
            Ok(InputPart::Image(parse_data_url(url)?))
        }
        other => Err(ApiError::bad_request(
            format!("unsupported content part type {other:?}; use \"text\" or \"image_url\""),
            Some("input"),
        )),
    }
}

fn parse_parts_sample(items: &[Value]) -> std::result::Result<InputSample, ApiError> {
    if items.is_empty() {
        return Err(ApiError::bad_request(
            "content-part array must not be empty",
            Some("input"),
        ));
    }
    let mut parts = Vec::with_capacity(items.len());
    for item in items {
        parts.push(parse_content_part(item)?);
    }
    Ok(InputSample { parts })
}

fn parse_input(
    value: Option<&Value>,
    model: ModelKind,
) -> std::result::Result<Vec<InputSample>, ApiError> {
    let Some(value) = value else {
        return Err(ApiError::bad_request("`input` is required", Some("input")));
    };
    match value {
        Value::String(text) => Ok(vec![InputSample::text(text.clone())]),
        Value::Object(_) => Ok(vec![parse_parts_sample(std::slice::from_ref(value))?]),
        Value::Array(items) => {
            if items.is_empty() {
                return Err(ApiError::bad_request(
                    "`input` must not be an empty array",
                    Some("input"),
                ));
            }
            if items.iter().all(Value::is_string) {
                return Ok(items
                    .iter()
                    .map(|item| InputSample::text(item.as_str().unwrap_or_default()))
                    .collect());
            }
            if items.iter().all(Value::is_object) {
                // A flat array of content parts is one multimodal sample (the natural representation of an
                // interleaved sequence, e.g. [{"type":"text",...},{"type":"image_url",...}]).
                return Ok(vec![parse_parts_sample(items)?]);
            }
            if items.iter().all(|item| item.is_string() || item.is_array()) {
                let mut samples = Vec::with_capacity(items.len());
                for item in items {
                    match item {
                        Value::String(text) => samples.push(InputSample::text(text.clone())),
                        Value::Array(parts) => samples.push(parse_parts_sample(parts)?),
                        _ => unreachable!(),
                    }
                }
                return Ok(samples);
            }
            Err(ApiError::bad_request(
                match model {
                    ModelKind::EmbeddingGemma2 => {
                        "`input` must be a string, a content-part object/array, or an array of strings/content-part arrays"
                    }
                    ModelKind::Siglip2 => {
                        "`input` must be a string, an image content-part object/array, or an array of strings/content-part arrays"
                    }
                },
                Some("input"),
            ))
        }
        _ => Err(ApiError::bad_request(
            "`input` must be a string or an array of inputs",
            Some("input"),
        )),
    }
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
                InputPart::Image(_) => image_count += 1,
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
        if text_count == 0 && image_count == 0 {
            return Err(ApiError::bad_request(
                format!("SigLIP2 input entry {index} has no content"),
                Some("input"),
            ));
        }
    }
    Ok(())
}

fn parse_embeddings_request(value: Value) -> std::result::Result<ParsedRequest, ApiError> {
    let object = value
        .as_object()
        .ok_or_else(|| ApiError::bad_request("request body must be a JSON object", None))?;
    let model_name = match object.get("model") {
        Some(Value::String(name)) if !name.is_empty() => name.as_str(),
        Some(Value::Null) | None => {
            return Err(ApiError::bad_request("`model` is required", Some("model")));
        }
        Some(_) => {
            return Err(ApiError::bad_request(
                "`model` must be a string",
                Some("model"),
            ));
        }
    };
    let model =
        ModelKind::from_id(model_name).ok_or_else(|| ApiError::model_not_found(model_name))?;
    let samples = parse_input(object.get("input"), model)?;
    if model == ModelKind::Siglip2 {
        validate_siglip_samples(&samples)?;
    }
    let max_soft_tokens = match object.get("max_soft_tokens") {
        None | Some(Value::Null) => 280usize,
        Some(value) => {
            if model != ModelKind::EmbeddingGemma2 {
                return Err(ApiError::bad_request(
                    "`max_soft_tokens` is not supported for SigLIP2; its patch budget is fixed per deployment",
                    Some("max_soft_tokens"),
                ));
            }
            let Some(number) = value.as_u64().filter(|&n| n > 0) else {
                return Err(ApiError::bad_request(
                    "`max_soft_tokens` must be a positive integer",
                    Some("max_soft_tokens"),
                ));
            };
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

    let dimensions = match object.get("dimensions") {
        None | Some(Value::Null) => model.default_dimensions(),
        Some(value) => {
            let Some(number) = value.as_u64().filter(|&n| n > 0) else {
                return Err(ApiError::bad_request(
                    "`dimensions` must be a positive integer",
                    Some("dimensions"),
                ));
            };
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

    let encoding_format = match object.get("encoding_format") {
        None | Some(Value::Null) => EncodingFormat::Float,
        Some(Value::String(format)) => match format.as_str() {
            "float" => EncodingFormat::Float,
            "base64" => EncodingFormat::Base64,
            other => {
                return Err(ApiError::bad_request(
                    format!("unsupported `encoding_format` {other:?}; use \"float\" or \"base64\""),
                    Some("encoding_format"),
                ));
            }
        },
        Some(_) => {
            return Err(ApiError::bad_request(
                "`encoding_format` must be a string",
                Some("encoding_format"),
            ));
        }
    };

    let task = match object.get("task") {
        None | Some(Value::Null) => None,
        Some(Value::String(raw)) => Some(Task::parse(raw).ok_or_else(|| {
            ApiError::bad_request(format!("unsupported `task` {raw:?}"), Some("task"))
        })?),
        Some(_) => {
            return Err(ApiError::bad_request(
                "`task` must be a string",
                Some("task"),
            ));
        }
    };
    let title = match object.get("title") {
        None | Some(Value::Null) => None,
        Some(Value::String(title)) => Some(title.clone()),
        Some(_) => {
            return Err(ApiError::bad_request(
                "`title` must be a string",
                Some("title"),
            ));
        }
    };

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

    let prompt = task.map(|task| task.prompt(title.as_deref()));
    Ok(ParsedRequest {
        model,
        samples,
        dimensions,
        encoding_format,
        prompt,
        max_soft_tokens,
    })
}

fn text_only_strings(samples: &[InputSample]) -> Option<Vec<String>> {
    let mut texts = Vec::with_capacity(samples.len());
    for sample in samples {
        if sample.parts.len() != 1 {
            return None;
        }
        match &sample.parts[0] {
            InputPart::Text(text) => texts.push(text.clone()),
            InputPart::Image(_) => return None,
        }
    }
    Some(texts)
}

fn map_engine_error(error: Error) -> ApiError {
    let message = error.to_string();
    let is_input_error = message.contains("decode")
        || message.contains("preprocessing")
        || message.contains("context limit")
        || message.contains("placeholder")
        || message.contains("image")
        || message.contains("SigLIP2")
        || message.contains("sample ")
        || message.contains("input ")
        || message.contains("must ")
        || message.contains("exactly")
        || message.contains("mixes")
        || message.contains("batch");
    if is_input_error {
        ApiError::bad_request(message, Some("input"))
    } else {
        ApiError::internal(message)
    }
}

fn compute_embeddings(
    models: &ModelSet,
    request: ParsedRequest,
) -> std::result::Result<ComputedEmbeddings, ApiError> {
    match request.model {
        ModelKind::EmbeddingGemma2 => {
            if let Some(texts) = text_only_strings(&request.samples) {
                let formatted: Vec<String> = match &request.prompt {
                    Some(prefix) => texts.iter().map(|text| format!("{prefix}{text}")).collect(),
                    None => texts,
                };
                let batch = models
                    .embeddinggemma_tokenizer
                    .encode_batch_packed(&formatted)
                    .map_err(|error| ApiError::internal(format!("tokenization failed: {error}")))?;
                if batch.max_seq_len > models.embeddinggemma_config.max_length {
                    return Err(ApiError::bad_request(
                        format!(
                            "input has {} tokens; the EmbeddingGemma 2 context limit is {}",
                            batch.max_seq_len, models.embeddinggemma_config.max_length
                        ),
                        Some("input"),
                    ));
                }
                let model = EmbeddingGemma2TextModel::from_blob(&models.embeddinggemma_blob)
                    .map_err(|error| {
                        ApiError::internal(format!("load EmbeddingGemma 2: {error}"))
                    })?;
                let raw = model
                    .encode_packed(&batch.input_ids, &batch.cu_seqlens)
                    .map_err(|error| {
                        ApiError::internal(format!("EmbeddingGemma 2 inference: {error}"))
                    })?;
                let vectors = l2_normalize_prefix_rows(
                    &raw,
                    model.config().embedding_dim,
                    request.dimensions,
                );
                return Ok(ComputedEmbeddings {
                    model_id: request.model.id(),
                    vectors,
                    count: batch.batch,
                    dimensions: request.dimensions,
                    prompt_tokens: batch.token_count,
                    encoding_format: request.encoding_format,
                });
            }
            if !models.embeddinggemma_full {
                return Err(ApiError::bad_request(
                    "image inputs require a server loaded with a full embeddinggemma2 blob",
                    Some("input"),
                ));
            }
            let encoded = encode_gemma_samples(
                &models.embeddinggemma_blob,
                &models.embeddinggemma_tokenizer,
                &request.samples,
                request.prompt.as_deref(),
                request.max_soft_tokens,
                None,
            )
            .map_err(map_engine_error)?;
            let vectors = l2_normalize_prefix_rows(
                &encoded.vectors,
                models.embeddinggemma_config.embedding_dim,
                request.dimensions,
            );
            Ok(ComputedEmbeddings {
                model_id: request.model.id(),
                vectors,
                count: encoded.count,
                dimensions: request.dimensions,
                prompt_tokens: encoded.token_count,
                encoding_format: request.encoding_format,
            })
        }
        ModelKind::Siglip2 => {
            if let Some(texts) = text_only_strings(&request.samples) {
                let token_ids = models
                    .siglip2_tokenizer
                    .encode_batch(&texts)
                    .map_err(|error| ApiError::internal(format!("tokenization failed: {error}")))?;
                let prompt_tokens = token_ids.iter().filter(|&&id| id != 0).count();
                let model = Siglip2TextModel::from_blob(&models.siglip2_blob)
                    .map_err(|error| ApiError::internal(format!("load SigLIP2: {error}")))?;
                let mut raw = model
                    .encode_ids(&token_ids, texts.len())
                    .map_err(|error| ApiError::internal(format!("SigLIP2 inference: {error}")))?;
                l2_normalize_rows(&mut raw, request.dimensions);
                return Ok(ComputedEmbeddings {
                    model_id: request.model.id(),
                    vectors: raw,
                    count: texts.len(),
                    dimensions: request.dimensions,
                    prompt_tokens,
                    encoding_format: request.encoding_format,
                });
            }
            if !models.siglip2_full {
                return Err(ApiError::bad_request(
                    "image inputs require a server loaded with a full siglip2 blob",
                    Some("input"),
                ));
            }
            let mut encoded = encode_siglip_samples(
                &models.siglip2_blob,
                &models.siglip2_tokenizer,
                &request.samples,
                models.siglip_seq_len,
                None,
            )
            .map_err(map_engine_error)?;
            l2_normalize_rows(&mut encoded.vectors, request.dimensions);
            Ok(ComputedEmbeddings {
                model_id: request.model.id(),
                vectors: encoded.vectors,
                count: encoded.count,
                dimensions: request.dimensions,
                prompt_tokens: encoded.token_count,
                encoding_format: request.encoding_format,
            })
        }
    }
}

fn encode_base64(values: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

fn embeddings_response(computed: ComputedEmbeddings) -> Response {
    let mut data = Vec::with_capacity(computed.count);
    for index in 0..computed.count {
        let start = index * computed.dimensions;
        let embedding = &computed.vectors[start..start + computed.dimensions];
        let value = match computed.encoding_format {
            EncodingFormat::Float => match serde_json::to_value(embedding) {
                Ok(value) => value,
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
            "prompt_tokens": computed.prompt_tokens,
            "total_tokens": computed.prompt_tokens,
        },
    }))
    .into_response()
}

async fn embeddings(State(models): State<Arc<ModelSet>>, body: Bytes) -> Response {
    let value: Value = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(error) => {
            return ApiError::bad_request(format!("invalid JSON body: {error}"), None)
                .into_response();
        }
    };
    let request = match parse_embeddings_request(value) {
        Ok(request) => request,
        Err(error) => return error.into_response(),
    };
    match tokio::task::spawn_blocking(move || compute_embeddings(&models, request)).await {
        Ok(Ok(computed)) => embeddings_response(computed),
        Ok(Err(error)) => error.into_response(),
        Err(error) => {
            ApiError::internal(format!("inference worker failed: {error}")).into_response()
        }
    }
}

async fn health() -> Json<Value> {
    Json(json!({
        "status": "ok",
        "models": ["embeddinggemma-2", "siglip2-so400m-patch16-naflex"],
        "threads": crate::runtime::threads(),
    }))
}

async fn model_list(State(models): State<Arc<ModelSet>>) -> Json<Value> {
    let gemma_meta = models.embeddinggemma_blob.metadata();
    let siglip_meta = models.siglip2_blob.metadata();
    let logit_scale = siglip_meta
        .extra
        .get("logit_scale")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let logit_bias = siglip_meta
        .extra
        .get("logit_bias")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let data = vec![
        json!({
            "id": "embeddinggemma-2",
            "object": "model",
            "created": 0,
            "owned_by": "picurate",
            "repo": gemma_meta.repo.as_deref(),
            "revision": gemma_meta.revision.as_deref(),
            "database_model_id": Value::Null,
            "dimensions": GEMMA_DIMENSIONS,
            "default_dimensions": 768,
            "context_length": models.embeddinggemma_config.max_length,
            "image_supported": models.embeddinggemma_full,
            "tasks": TASK_NAMES,
        }),
        json!({
            "id": "siglip2-so400m-patch16-naflex",
            "object": "model",
            "created": 0,
            "owned_by": "picurate",
            "repo": siglip_meta.repo.as_deref(),
            "revision": siglip_meta.revision.as_deref(),
            "database_model_id": SIGLIP_DATABASE_MODEL_ID,
            "dimensions": SIGLIP_DIMENSIONS,
            "default_dimensions": 1152,
            "patch_budget": models.siglip_seq_len,
            "image_supported": models.siglip2_full,
            "logit_scale": logit_scale,
            "logit_bias": logit_bias,
        }),
    ];
    Json(json!({ "object": "list", "data": data }))
}

async fn not_found() -> ApiError {
    ApiError::not_found()
}

fn load_models(config: &ServerConfig) -> Result<ModelSet> {
    if config.siglip_seq_len == 0 {
        return Err(Error::new("SigLIP2 patch budget must be positive"));
    }
    let embeddinggemma_blob = Blob::load_ram(&config.embeddinggemma_blob)?;
    let embeddinggemma_full = match embeddinggemma_blob.metadata().model.as_str() {
        "embeddinggemma2_text" => false,
        "embeddinggemma2" => true,
        other => {
            return Err(Error::new(format!(
                "{} is not an EmbeddingGemma 2 text/full blob (model {other:?})",
                config.embeddinggemma_blob.display()
            )));
        }
    };
    let embeddinggemma_config_value = if embeddinggemma_full {
        embeddinggemma_blob
            .metadata()
            .config
            .get("text")
            .cloned()
            .ok_or_else(|| Error::new("EmbeddingGemma2 full config is missing `text`"))?
    } else {
        embeddinggemma_blob.metadata().config.clone()
    };
    let embeddinggemma_config: EmbeddingGemma2TextConfig =
        serde_json::from_value(embeddinggemma_config_value)?;
    let _ = EmbeddingGemma2TextModel::from_blob(&embeddinggemma_blob)?;
    if embeddinggemma_full {
        let _ = EmbeddingGemma2Model::from_blob(&embeddinggemma_blob)?;
    }
    let embeddinggemma_tokenizer = EmbeddingGemma2Tokenizer::from_blob(&embeddinggemma_blob)?;

    let siglip2_blob = Blob::load_ram(&config.siglip2_blob)?;
    let siglip2_full = match siglip2_blob.metadata().model.as_str() {
        "siglip2_text" => false,
        "siglip2" => true,
        other => {
            return Err(Error::new(format!(
                "{} is not a SigLIP2 text/full blob (model {other:?})",
                config.siglip2_blob.display()
            )));
        }
    };
    let siglip2_config_value = if siglip2_full {
        siglip2_blob
            .metadata()
            .config
            .get("text")
            .cloned()
            .ok_or_else(|| Error::new("SigLIP2 full config is missing `text`"))?
    } else {
        siglip2_blob.metadata().config.clone()
    };
    let siglip2_config: Siglip2TextConfig = serde_json::from_value(siglip2_config_value)?;
    let _ = Siglip2TextModel::from_blob(&siglip2_blob)?;
    if siglip2_full {
        let _ = Siglip2Model::from_blob(&siglip2_blob)?;
    }
    let siglip2_tokenizer =
        Siglip2Tokenizer::from_blob(&siglip2_blob, siglip2_config.max_position_embeddings)?;

    Ok(ModelSet {
        embeddinggemma_blob,
        embeddinggemma_tokenizer,
        embeddinggemma_config,
        embeddinggemma_full,
        siglip2_blob,
        siglip2_tokenizer,
        siglip2_full,
        siglip_seq_len: config.siglip_seq_len,
    })
}

pub fn serve(config: ServerConfig) -> Result<()> {
    crate::runtime::init(config.threads)?;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|error| Error::new(format!("build tokio runtime: {error}")))?;
    runtime.block_on(serve_async(config))
}

async fn serve_async(config: ServerConfig) -> Result<()> {
    let models = Arc::new(load_models(&config)?);
    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(model_list))
        .route("/v1/embeddings", post(embeddings))
        .fallback(not_found)
        .with_state(models);
    let address = format!("{}:{}", config.host, config.port);
    let listener = TcpListener::bind(&address).await?;
    eprintln!("{ENGINE_NAME} listening on http://{address}");
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}
