//! `POST /v1/embeddings`: typed OpenAI-compatible DTOs, validation, Stage-1 media prep, and response serialization.

use super::super::AppState;
use super::super::body::{
    JsonVisit, Key, MediaField, MediaFieldSeed, ReadCtx, Scalar, Skip, read_body, skip_map,
    skip_seq, visit_json,
};
use super::super::config::{BYTE_PERMIT_UNIT, EncodingFormat, ModelKind, RequestKind, Task};
use super::super::error::{
    ApiError, encode_base64, parse_base64_or_data_url, parse_data_url, sanitize_for_message,
};
use super::super::metrics::ComputedTiming;
use super::super::models::ModelSet;
use super::super::pipeline::{AdmittedRequestBody, admit_and_read_body, await_worker_response};
use super::super::preprocess::{decode_and_preprocess_embeddings_media, tokenize_text_request};
use super::super::scheduler::{
    HeavyEmbeddingsState, HeavyPayload, HeavyQueueSlot, JobMeta, PendingTextRequest, SteppableJob,
};
use crate::engine::{InputPart, InputSample};
use crate::image::{GEMMA_PATCH, GEMMA_POOLING, GEMMA_SOFT_TOKEN_BUDGETS, SIGLIP_PATCH};
use axum::Json;
use axum::extract::{Request, State};
use axum::response::{IntoResponse, Response};
use serde::de::{self, DeserializeSeed, Deserializer, MapAccess, SeqAccess};
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::oneshot;

// --- Request body record ---
//
// The readers below record what the body contains. `parse_embeddings_request` validates the record.

/// The fields of one content-part object. A later duplicate key replaces the earlier value.
#[derive(Default)]
struct PartFields<'de> {
    kind: Option<Scalar<'de>>,
    text: Option<Scalar<'de>>,
    image_url: Option<MediaField<'de>>,
    input_audio: Option<MediaField<'de>>,
    audio_url: Option<MediaField<'de>>,
}

fn read_part_fields<'de, A: MapAccess<'de>>(mut map: A) -> Result<PartFields<'de>, A::Error> {
    let mut fields = PartFields::default();
    while let Some(Key(key)) = map.next_key()? {
        match key.as_ref() {
            "type" => fields.kind = Some(map.next_value()?),
            "text" => fields.text = Some(map.next_value()?),
            "image_url" => {
                fields.image_url =
                    Some(map.next_value_seed(MediaFieldSeed { payload_key: "url" })?);
            }
            "input_audio" => {
                fields.input_audio = Some(map.next_value_seed(MediaFieldSeed {
                    payload_key: "data",
                })?);
            }
            "audio_url" => {
                fields.audio_url =
                    Some(map.next_value_seed(MediaFieldSeed { payload_key: "url" })?);
            }
            _ => {
                map.next_value::<Skip>()?;
            }
        }
    }
    Ok(fields)
}

fn input_error(message: &str) -> ApiError {
    ApiError::bad_request(message, Some("input"))
}

fn optional_format(
    format: Option<Scalar<'_>>,
    message: &str,
) -> std::result::Result<Option<String>, ApiError> {
    match format {
        None | Some(Scalar::Null) => Ok(None),
        Some(Scalar::Str(s)) => Ok(Some(s.into_owned())),
        Some(_) => Err(input_error(message)),
    }
}

fn resolve_content_part(fields: PartFields<'_>) -> std::result::Result<InputPart, ApiError> {
    let kind = fields
        .kind
        .as_ref()
        .and_then(Scalar::as_str)
        .ok_or_else(|| input_error("content part is missing string `type`"))?;
    match kind {
        "text" => fields
            .text
            .and_then(Scalar::into_string)
            .map(InputPart::Text)
            .ok_or_else(|| input_error("text content part is missing `text`")),
        "image_url" => {
            let image_url = fields
                .image_url
                .ok_or_else(|| input_error("image_url content part is missing `image_url`"))?;
            let url = match &image_url {
                MediaField::Str(url) => url.as_ref(),
                MediaField::Object { payload, .. } => payload
                    .as_ref()
                    .and_then(Scalar::as_str)
                    .ok_or_else(|| input_error("image_url object is missing string `url`"))?,
                MediaField::Other => {
                    return Err(input_error(
                        "`image_url` must be a string or an object with `url`",
                    ));
                }
            };
            Ok(InputPart::Image(parse_data_url(url)?))
        }
        "input_audio" => {
            let Some(MediaField::Object { payload, format }) = fields.input_audio else {
                return Err(input_error(
                    "input_audio content part requires an `input_audio` object",
                ));
            };
            let data = payload
                .as_ref()
                .and_then(Scalar::as_str)
                .ok_or_else(|| input_error("`input_audio` object is missing string `data`"))?;
            let explicit_fmt = optional_format(format, "`input_audio.format` must be a string")?;
            let (bytes, mime_hint) = parse_base64_or_data_url(data, "audio")?;
            Ok(InputPart::Audio {
                bytes,
                format_hint: explicit_fmt.or(mime_hint),
            })
        }
        "audio_url" => {
            let audio_url = fields
                .audio_url
                .ok_or_else(|| input_error("audio_url content part is missing `audio_url`"))?;
            let (url, explicit_fmt) = match audio_url {
                MediaField::Str(url) => (url, None),
                MediaField::Object { payload, format } => {
                    let Some(Scalar::Str(url)) = payload else {
                        return Err(input_error("audio_url object is missing string `url`"));
                    };
                    let fmt = optional_format(format, "`audio_url.format` must be a string")?;
                    (url, fmt)
                }
                MediaField::Other => {
                    return Err(input_error(
                        "`audio_url` must be a string or an object with `url`",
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

/// One element of a content-part array: an object is resolved, any other value is an error.
struct PartSeed;

impl<'de> JsonVisit<'de> for PartSeed {
    type Out = std::result::Result<InputPart, ApiError>;

    fn scalar<E: de::Error>(self, _: Scalar<'de>) -> Result<Self::Out, E> {
        Ok(Err(input_error("content parts must be JSON objects")))
    }

    fn seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Out, A::Error> {
        skip_seq(seq)?;
        Ok(Err(input_error("content parts must be JSON objects")))
    }

    fn map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Out, A::Error> {
        read_part_fields(map).map(resolve_content_part)
    }
}

impl<'de> DeserializeSeed<'de> for PartSeed {
    type Value = std::result::Result<InputPart, ApiError>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        visit_json(deserializer, self)
    }
}

/// Read a content-part array into one sample. The parts after the first invalid part are dropped.
fn read_parts_sample<'de, A: SeqAccess<'de>>(
    mut seq: A,
    ctx: &ReadCtx<'_>,
) -> Result<std::result::Result<InputSample, ApiError>, A::Error> {
    let mut parts = Vec::new();
    while let Some(part) = seq.next_element_seed(PartSeed)? {
        match part {
            Ok(part) => {
                ctx.charge(size_of::<InputPart>())?;
                parts.push(part);
            }
            Err(error) => {
                skip_seq(seq)?;
                return Ok(Err(error));
            }
        }
    }
    if parts.is_empty() {
        return Ok(Err(input_error("content-part array must not be empty")));
    }
    Ok(Ok(InputSample { parts }))
}

/// The elements of an `input` array.
///
/// Three readings of the array are possible, and only the element types of the whole array decide
/// which one applies: strings only (one text sample each), objects only (the parts of one sample),
/// or strings and arrays (one sample each). The reader keeps the state of each reading that is
/// still possible and drops it when an element rules the reading out.
#[derive(Default)]
struct InputArray {
    len: usize,
    saw_string: bool,
    saw_array: bool,
    saw_object: bool,
    saw_other: bool,
    /// String and array elements in order. Only the first `max_samples` elements are stored: a
    /// longer array of samples is refused by its length alone.
    samples: Vec<InputSample>,
    sample_error: Option<ApiError>,
    /// Object elements in order.
    parts: Vec<InputPart>,
    part_error: Option<ApiError>,
}

impl InputArray {
    fn samples_possible(&self) -> bool {
        !self.saw_object && !self.saw_other
    }

    fn parts_possible(&self) -> bool {
        !self.saw_string && !self.saw_array && !self.saw_other
    }

    fn drop_ruled_out(&mut self) {
        if !self.samples_possible() {
            self.samples = Vec::new();
            self.sample_error = None;
        }
        if !self.parts_possible() {
            self.parts = Vec::new();
            self.part_error = None;
        }
    }
}

enum InputElement {
    Text(Option<String>),
    Sample(Option<std::result::Result<InputSample, ApiError>>),
    Part(Option<std::result::Result<InputPart, ApiError>>),
    Other,
}

struct InputElementSeed<'c, 'a> {
    ctx: &'c ReadCtx<'a>,
    keep_sample: bool,
    keep_part: bool,
}

impl<'de> JsonVisit<'de> for InputElementSeed<'_, '_> {
    type Out = InputElement;

    fn scalar<E: de::Error>(self, value: Scalar<'de>) -> Result<InputElement, E> {
        Ok(match value {
            Scalar::Str(text) => InputElement::Text(self.keep_sample.then(|| text.into_owned())),
            _ => InputElement::Other,
        })
    }

    fn seq<A: SeqAccess<'de>>(self, seq: A) -> Result<InputElement, A::Error> {
        if self.keep_sample {
            read_parts_sample(seq, self.ctx).map(|sample| InputElement::Sample(Some(sample)))
        } else {
            skip_seq(seq).map(|_| InputElement::Sample(None))
        }
    }

    fn map<A: MapAccess<'de>>(self, map: A) -> Result<InputElement, A::Error> {
        if self.keep_part {
            let part = read_part_fields(map).map(resolve_content_part)?;
            if part.is_ok() {
                self.ctx.charge(size_of::<InputPart>())?;
            }
            Ok(InputElement::Part(Some(part)))
        } else {
            skip_map(map).map(|()| InputElement::Part(None))
        }
    }
}

impl<'de> DeserializeSeed<'de> for InputElementSeed<'_, '_> {
    type Value = InputElement;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        visit_json(deserializer, self)
    }
}

/// The value of `input`, read without the model. `finish_input` turns it into samples.
enum InputRecord {
    Text(String),
    Part(std::result::Result<InputPart, ApiError>),
    Array(InputArray),
    Other,
}

struct InputSeed<'c, 'a>(&'c ReadCtx<'a>);

impl<'de> JsonVisit<'de> for InputSeed<'_, '_> {
    type Out = InputRecord;

    fn scalar<E: de::Error>(self, value: Scalar<'de>) -> Result<InputRecord, E> {
        Ok(match value {
            Scalar::Str(text) => InputRecord::Text(text.into_owned()),
            _ => InputRecord::Other,
        })
    }

    fn seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<InputRecord, A::Error> {
        let ctx = self.0;
        let mut array = InputArray::default();
        loop {
            let seed = InputElementSeed {
                ctx,
                keep_sample: array.samples_possible()
                    && array.sample_error.is_none()
                    && array.len < ctx.max_samples,
                keep_part: array.parts_possible() && array.part_error.is_none(),
            };
            let Some(element) = seq.next_element_seed(seed)? else {
                break;
            };
            array.len += 1;
            match element {
                InputElement::Text(text) => {
                    array.saw_string = true;
                    if let Some(text) = text {
                        array.samples.push(InputSample::text(text));
                    }
                }
                InputElement::Sample(sample) => {
                    array.saw_array = true;
                    match sample {
                        Some(Ok(sample)) => array.samples.push(sample),
                        Some(Err(error)) => array.sample_error = Some(error),
                        None => {}
                    }
                }
                InputElement::Part(part) => {
                    array.saw_object = true;
                    match part {
                        Some(Ok(part)) => array.parts.push(part),
                        Some(Err(error)) => array.part_error = Some(error),
                        None => {}
                    }
                }
                InputElement::Other => array.saw_other = true,
            }
            array.drop_ruled_out();
        }
        Ok(InputRecord::Array(array))
    }

    fn map<A: MapAccess<'de>>(self, map: A) -> Result<InputRecord, A::Error> {
        read_part_fields(map).map(|fields| InputRecord::Part(resolve_content_part(fields)))
    }
}

impl<'de> DeserializeSeed<'de> for InputSeed<'_, '_> {
    type Value = InputRecord;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        visit_json(deserializer, self)
    }
}

/// The top-level fields of a `/v1/embeddings` body. A later duplicate key replaces the earlier
/// value. Unknown keys are ignored.
#[derive(Default)]
pub(in super::super) struct EmbeddingsFields<'de> {
    model: Option<Scalar<'de>>,
    input: Option<InputRecord>,
    max_soft_tokens: Option<Scalar<'de>>,
    dimensions: Option<Scalar<'de>>,
    encoding_format: Option<Scalar<'de>>,
    normalize: Option<Scalar<'de>>,
    task: Option<Scalar<'de>>,
    title: Option<Scalar<'de>>,
}

/// A `/v1/embeddings` body: its fields if it is a JSON object.
pub(in super::super) struct EmbeddingsBody<'de>(Option<EmbeddingsFields<'de>>);

struct EmbeddingsBodySeed<'c, 'a>(&'c ReadCtx<'a>);

impl<'de> JsonVisit<'de> for EmbeddingsBodySeed<'_, '_> {
    type Out = EmbeddingsBody<'de>;

    fn scalar<E: de::Error>(self, _: Scalar<'de>) -> Result<EmbeddingsBody<'de>, E> {
        Ok(EmbeddingsBody(None))
    }

    fn seq<A: SeqAccess<'de>>(self, seq: A) -> Result<EmbeddingsBody<'de>, A::Error> {
        skip_seq(seq).map(|_| EmbeddingsBody(None))
    }

    fn map<A: MapAccess<'de>>(self, mut map: A) -> Result<EmbeddingsBody<'de>, A::Error> {
        let mut fields = EmbeddingsFields::default();
        while let Some(Key(key)) = map.next_key()? {
            match key.as_ref() {
                "model" => fields.model = Some(map.next_value()?),
                "input" => {
                    // Free the replaced value before the new one is read.
                    fields.input = None;
                    fields.input = Some(map.next_value_seed(InputSeed(self.0))?);
                }
                "max_soft_tokens" => fields.max_soft_tokens = Some(map.next_value()?),
                "dimensions" => fields.dimensions = Some(map.next_value()?),
                "encoding_format" => fields.encoding_format = Some(map.next_value()?),
                "normalize" => fields.normalize = Some(map.next_value()?),
                "task" => fields.task = Some(map.next_value()?),
                "title" => fields.title = Some(map.next_value()?),
                _ => {
                    map.next_value::<Skip>()?;
                }
            }
        }
        Ok(EmbeddingsBody(Some(fields)))
    }
}

impl<'de> DeserializeSeed<'de> for EmbeddingsBodySeed<'_, '_> {
    type Value = EmbeddingsBody<'de>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        visit_json(deserializer, self)
    }
}

pub(in super::super) fn read_embeddings_body<'de>(
    raw: &'de [u8],
    ctx: &ReadCtx<'_>,
) -> std::result::Result<EmbeddingsBody<'de>, ApiError> {
    read_body(raw, ctx, EmbeddingsBodySeed(ctx))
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

    pub(in super::super) fn text_bytes(&self) -> usize {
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

fn sample_limit_error(count: usize, max_samples: usize) -> ApiError {
    ApiError::bad_request(
        format!("`input` contains {count} samples, exceeding server limit {max_samples}"),
        Some("input"),
    )
}

fn finish_input(
    record: Option<InputRecord>,
    model: ModelKind,
    max_samples: usize,
) -> std::result::Result<Vec<InputSample>, ApiError> {
    let Some(record) = record else {
        return Err(ApiError::bad_request("`input` is required", Some("input")));
    };
    let samples = match record {
        InputRecord::Text(text) => vec![InputSample::text(text)],
        InputRecord::Part(part) => vec![InputSample { parts: vec![part?] }],
        InputRecord::Array(array) => {
            if array.len == 0 {
                return Err(ApiError::bad_request(
                    "`input` must not be an empty array",
                    Some("input"),
                ));
            }
            if array.parts_possible() {
                if let Some(error) = array.part_error {
                    return Err(error);
                }
                vec![InputSample { parts: array.parts }]
            } else if array.samples_possible() {
                if array.len > max_samples {
                    return Err(sample_limit_error(array.len, max_samples));
                }
                if let Some(error) = array.sample_error {
                    return Err(error);
                }
                array.samples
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
        InputRecord::Other => {
            return Err(ApiError::bad_request(
                "`input` must be a string or an array of inputs",
                Some("input"),
            ));
        }
    };
    if samples.len() > max_samples {
        return Err(sample_limit_error(samples.len(), max_samples));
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

/// The samples that the `input` of a body yields for `model`. The checks that need a loaded model
/// are left out.
#[cfg(test)]
pub(in super::super) fn input_samples_for_test(
    raw: &str,
    model: ModelKind,
    max_samples: usize,
) -> std::result::Result<Vec<InputSample>, ApiError> {
    let ctx = ReadCtx::unmetered(max_samples);
    let fields = read_embeddings_body(raw.as_bytes(), &ctx)?
        .0
        .expect("test body is a JSON object");
    finish_input(fields.input, model, max_samples)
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

fn must_be(field: &str, kind: &str) -> ApiError {
    ApiError::bad_request(format!("`{field}` must be {kind}"), Some(field))
}

/// An optional string field: absent and `null` are the same.
fn optional_string(
    value: Option<Scalar<'_>>,
    field: &str,
) -> std::result::Result<Option<String>, ApiError> {
    match value {
        None | Some(Scalar::Null) => Ok(None),
        Some(Scalar::Str(s)) => Ok(Some(s.into_owned())),
        Some(_) => Err(must_be(field, "a string")),
    }
}

pub(in super::super) fn parse_embeddings_request(
    body: EmbeddingsBody<'_>,
    models: &ModelSet,
    max_samples: usize,
) -> std::result::Result<ParsedRequest, ApiError> {
    let loaded_models = models.loaded_embedding_model_ids();
    let Some(fields) = body.0 else {
        return Err(ApiError::bad_request(
            "request body must be a JSON object",
            None,
        ));
    };
    let model_name = match &fields.model {
        Some(Scalar::Str(name)) if !name.is_empty() => name.as_ref(),
        Some(Scalar::Null) | None => {
            return Err(ApiError::bad_request("`model` is required", Some("model")));
        }
        Some(_) => return Err(must_be("model", "a string")),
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

    let samples = finish_input(fields.input, model, max_samples)?;
    if model == ModelKind::Siglip2 {
        validate_siglip_samples(&samples)?;
    }

    let max_soft_tokens = match fields.max_soft_tokens {
        None | Some(Scalar::Null) => 280usize,
        Some(value) => {
            if model != ModelKind::EmbeddingGemma2 {
                return Err(ApiError::bad_request(
                    "`max_soft_tokens` is not supported for SigLIP2; its patch budget is fixed per deployment",
                    Some("max_soft_tokens"),
                ));
            }
            let Some(number) = value.as_u64().filter(|&n| n > 0) else {
                return Err(must_be("max_soft_tokens", "a positive integer"));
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

    let dimensions = match fields.dimensions {
        None | Some(Scalar::Null) => model.default_dimensions(),
        Some(value) => {
            let Some(number) = value.as_u64().filter(|&n| n > 0) else {
                return Err(must_be("dimensions", "a positive integer"));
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

    let encoding_format =
        match optional_string(fields.encoding_format, "encoding_format")?.as_deref() {
            None | Some("float") => EncodingFormat::Float,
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

    let normalize = match fields.normalize {
        None | Some(Scalar::Null) => true,
        Some(Scalar::Bool(flag)) => flag,
        Some(_) => return Err(must_be("normalize", "a boolean")),
    };

    let task = match optional_string(fields.task, "task")? {
        None => None,
        Some(raw) => Some(Task::parse(&raw).ok_or_else(|| {
            ApiError::bad_request(
                format!("unsupported `task` {:?}", sanitize_for_message(&raw, 64)),
                Some("task"),
            )
        })?),
    };
    let title = optional_string(fields.title, "title")?;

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

/// Take the texts of a request whose samples have only text parts. The samples are consumed, so
/// that no second copy of the texts stays in memory while the request is tokenized and queued.
fn take_text_only_strings(samples: &mut Vec<InputSample>) -> Option<Vec<String>> {
    let text_only = samples.iter().all(|sample| {
        !sample.parts.is_empty()
            && sample
                .parts
                .iter()
                .all(|part| matches!(part, InputPart::Text(_)))
    });
    if !text_only {
        return None;
    }
    let texts = std::mem::take(samples)
        .into_iter()
        .map(|sample| {
            let mut segments = sample.parts.into_iter().map(|part| match part {
                InputPart::Text(text) => text,
                _ => unreachable!("checked above"),
            });
            let mut joined = segments.next().unwrap_or_default();
            for segment in segments {
                joined.push_str(&segment);
            }
            joined
        })
        .collect();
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
    let AdmittedRequestBody {
        mut audit,
        _in_flight,
        deadline,
        mut ingress_guard,
        raw_body,
    } = admitted;

    let parse_result = {
        let ctx = ReadCtx::new(
            state.max_samples_per_request,
            raw_body.len(),
            state.max_body_bytes,
            &state.ingress_budget,
            &mut ingress_guard,
        );
        read_embeddings_body(&raw_body, &ctx).and_then(|body| {
            parse_embeddings_request(body, &state.models, state.max_samples_per_request)
        })
    };
    drop(raw_body);
    let mut parsed = match parse_result {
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

    if let Some(texts) = take_text_only_strings(&mut parsed.samples) {
        let decode_started = Instant::now();
        let tokenized = tokenize_text_request(
            &state,
            parsed.model,
            texts,
            parsed.prompt.take(),
            ingress_guard,
            deadline,
        )
        .await;
        audit.decode_ms = decode_started.elapsed().as_secs_f64() * 1000.0;
        let payload = match tokenized {
            Ok(p) => p,
            Err(err) => return audit.finish_counted_error(err),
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
