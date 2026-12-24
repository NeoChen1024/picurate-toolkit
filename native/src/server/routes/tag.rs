//! `POST /v1/tag`: typed PixAI Tagger DTOs (`deny_unknown_fields`), caption option resolution,
//! Stage-1 white-composited decode, and response serialization.

use super::super::AppState;
use super::super::config::{BYTE_PERMIT_UNIT, ModelKind, RequestKind, TagEncodingFormat};
use super::super::error::{ApiError, encode_base64, parse_data_url, sanitize_for_message};
use super::super::metrics::ComputedTiming;
use super::super::models::LoadedTagger;
use super::super::pipeline::{AdmittedRequestBody, admit_and_read_body, await_worker_response};
use super::super::preprocess::decode_and_preprocess_tag_request;
use super::super::scheduler::{HeavyPayload, HeavyQueueSlot, HeavyTagState, JobMeta, SteppableJob};
use crate::tagger_caption::{
    CATEGORIES as TAGGER_CATEGORIES, CaptionOptions, CaptionStyle, MetaMode, ResolutionMode,
    normalize as normalize_tag, parse_replacements, render_caption, split_tag_list,
};
use axum::Json;
use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::oneshot;

// --- Strongly typed wire DTOs (`2A`) ---

#[derive(Deserialize)]
#[serde(untagged)]
enum StringOrListDto {
    Str(String),
    List(Vec<String>),
}

impl StringOrListDto {
    fn into_vec(self) -> Vec<String> {
        match self {
            Self::Str(s) => split_tag_list(&s),
            Self::List(arr) => arr
                .into_iter()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .collect(),
        }
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ReplacementParamDto {
    Str(String),
    Map(HashMap<String, String>),
}

#[derive(Deserialize)]
#[serde(untagged)]
enum TagImageUrlDto {
    Url(String),
    Obj { url: String },
}

#[derive(Deserialize)]
struct TagImageObjDto {
    #[serde(default)]
    image_url: Option<TagImageUrlDto>,
    #[serde(default)]
    url: Option<String>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum TagInputItemDto {
    Url(String),
    Obj(TagImageObjDto),
}

#[derive(Deserialize)]
#[serde(untagged)]
enum TagInputEntryDto {
    Wrapped(Vec<TagInputItemDto>),
    Item(TagInputItemDto),
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawTagInputDto {
    Array(Vec<TagInputEntryDto>),
    Single(TagInputItemDto),
}

/// Shared caption option fields accepted either flat at top-level or nested under `"caption"`.
/// Using one macro guarantees `CaptionFieldsDto` and `TagRequestDto` stay identical under `deny_unknown_fields`.
macro_rules! define_tag_dtos {
    (
        $( $field:ident : $ty:ty ),* $(,)?
    ) => {
        #[derive(Default, Deserialize)]
        #[serde(deny_unknown_fields)]
        pub(in super::super) struct CaptionFieldsDto {
            $( #[serde(default)] $field: Option<$ty>, )*
        }

        impl CaptionFieldsDto {
            fn any_set(&self) -> bool {
                false $( || self.$field.is_some() )*
            }
        }

        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        pub(in super::super) struct TagRequestDto {
            #[serde(default)]
            model: Option<String>,
            #[serde(default)]
            input: Option<RawTagInputDto>,
            #[serde(default)]
            images: Option<RawTagInputDto>,
            #[serde(default)]
            score_floor: Option<f64>,
            #[serde(default)]
            encoding_format: Option<String>,
            #[serde(default)]
            include_caption: Option<bool>,
            #[serde(default)]
            caption: Option<CaptionFieldsDto>,
            $( #[serde(default)] $field: Option<$ty>, )*
        }

        impl TagRequestDto {
            fn take_top_caption_fields(&mut self) -> CaptionFieldsDto {
                CaptionFieldsDto {
                    $( $field: self.$field.take(), )*
                }
            }
        }
    };
}

define_tag_dtos!(
    include_scored: bool,
    style: String,
    caption_separator: String,
    separator: String,
    threshold: f64,
    thresholds: HashMap<String, f64>,
    general_threshold: f64,
    character_threshold: f64,
    copyright_threshold: f64,
    meta_threshold: f64,
    artist_threshold: f64,
    no_artist: bool,
    override_artist_tag: StringOrListDto,
    override_artists: StringOrListDto,
    rating: bool,
    meta: String,
    resolution: String,
    prefix: StringOrListDto,
    always_first_tags: StringOrListDto,
    always_first: StringOrListDto,
    undesired_tags: StringOrListDto,
    undesired: StringOrListDto,
    tag_replacement: ReplacementParamDto,
    replacements: ReplacementParamDto,
);

// --- Validated domain structs ---

pub(in super::super) struct TagImageItem {
    pub(in super::super) encoded: Vec<u8>,
    pub(in super::super) chw_u8: Option<Vec<u8>>,
    pub(in super::super) width: usize,
    pub(in super::super) height: usize,
    pub(in super::super) format: &'static str,
}

pub(in super::super) struct ParsedTagRequest {
    pub(in super::super) items: Vec<TagImageItem>,
    pub(in super::super) score_floor: f32,
    pub(in super::super) encoding_format: TagEncodingFormat,
    pub(in super::super) caption_options: Option<CaptionOptions>,
    pub(in super::super) include_scored: bool,
}

pub(in super::super) struct ComputedTags {
    pub(in super::super) precision: String,
    pub(in super::super) items: Vec<(usize, usize, &'static str)>,
    pub(in super::super) probs: Vec<f32>,
    pub(in super::super) num_classes: usize,
    pub(in super::super) score_floor: f32,
    pub(in super::super) encoding_format: TagEncodingFormat,
    pub(in super::super) caption_options: Option<CaptionOptions>,
    pub(in super::super) include_scored: bool,
    pub(in super::super) timing: ComputedTiming,
}

fn convert_tag_item(item: TagInputItemDto) -> std::result::Result<Vec<u8>, ApiError> {
    match item {
        TagInputItemDto::Url(url) => parse_data_url(&url),
        TagInputItemDto::Obj(obj) => {
            if let Some(img_url) = obj.image_url {
                let u = match img_url {
                    TagImageUrlDto::Url(s) | TagImageUrlDto::Obj { url: s } => s,
                };
                parse_data_url(&u)
            } else if let Some(u) = obj.url {
                parse_data_url(&u)
            } else {
                Err(ApiError::bad_request(
                    "tagger input object must contain `image_url` or `url`",
                    Some("input"),
                ))
            }
        }
    }
}

fn check_finite(val: Option<f64>, key: &str) -> std::result::Result<Option<f64>, ApiError> {
    match val {
        None => Ok(None),
        Some(f) if f.is_finite() => Ok(Some(f)),
        Some(_) => Err(ApiError::bad_request(
            format!("`{key}` must be a finite number"),
            Some(key),
        )),
    }
}

fn merge_thresholds_map(
    src: Option<HashMap<String, f64>>,
    out: &mut HashMap<String, f64>,
) -> std::result::Result<(), ApiError> {
    let Some(map) = src else {
        return Ok(());
    };
    for (cat, val) in map {
        if !matches!(
            cat.as_str(),
            "general" | "character" | "copyright" | "artist" | "meta"
        ) {
            let safe_cat = sanitize_for_message(&cat, 64);
            return Err(ApiError::bad_request(
                format!(
                    "unknown threshold category `{safe_cat}`; expected general, character, copyright, artist, or meta"
                ),
                Some("thresholds"),
            ));
        }
        if !val.is_finite() {
            return Err(ApiError::bad_request(
                format!("`thresholds.{cat}` must be a finite number"),
                Some("thresholds"),
            ));
        }
        out.insert(cat, val);
    }
    Ok(())
}

fn resolve_caption_options(
    top: CaptionFieldsDto,
    nested: Option<CaptionFieldsDto>,
    include_caption_flag: Option<bool>,
    encoding_format: TagEncodingFormat,
) -> std::result::Result<(Option<CaptionOptions>, bool), ApiError> {
    let has_nested = nested.is_some();
    let any_caption_key = has_nested || include_caption_flag.is_some() || top.any_set();
    let mut n = nested.unwrap_or_default();

    let include_scored = top.include_scored.or(n.include_scored).unwrap_or(false);
    let wants_caption = encoding_format == TagEncodingFormat::Caption
        || include_scored
        || include_caption_flag.unwrap_or(any_caption_key);
    if !wants_caption {
        return Ok((None, false));
    }

    let style = match n.style.take().or(top.style) {
        None => CaptionStyle::Anima,
        Some(s) => {
            CaptionStyle::parse(&s).map_err(|msg| ApiError::bad_request(msg, Some("style")))?
        }
    };
    let separator = n
        .caption_separator
        .take()
        .or(top.caption_separator)
        .or_else(|| n.separator.take())
        .or(top.separator)
        .unwrap_or_else(|| ", ".to_owned());

    let mut thresholds = HashMap::new();
    merge_thresholds_map(top.thresholds, &mut thresholds)?;
    merge_thresholds_map(n.thresholds.take(), &mut thresholds)?;

    let global_th = check_finite(n.threshold.or(top.threshold), "threshold")?;
    for (cat, key, val) in [
        (
            "general",
            "general_threshold",
            n.general_threshold.or(top.general_threshold),
        ),
        (
            "character",
            "character_threshold",
            n.character_threshold.or(top.character_threshold),
        ),
        (
            "copyright",
            "copyright_threshold",
            n.copyright_threshold.or(top.copyright_threshold),
        ),
        (
            "meta",
            "meta_threshold",
            n.meta_threshold.or(top.meta_threshold),
        ),
    ] {
        if let Some(v) = check_finite(val, key)? {
            thresholds.insert(cat.to_owned(), v);
        } else if let Some(g) = global_th {
            thresholds.entry(cat.to_owned()).or_insert(g);
        }
    }
    let no_artist = n.no_artist.or(top.no_artist).unwrap_or(false);
    if no_artist {
        thresholds.insert("artist".to_owned(), 2.0);
    } else if let Some(v) = check_finite(
        n.artist_threshold.or(top.artist_threshold),
        "artist_threshold",
    )? {
        thresholds.insert("artist".to_owned(), v);
    }

    let rating = n.rating.or(top.rating).unwrap_or(true);
    let meta = match n.meta.take().or(top.meta) {
        None => MetaMode::Filtered,
        Some(s) => MetaMode::parse(&s).map_err(|msg| ApiError::bad_request(msg, Some("meta")))?,
    };
    let resolution = match n.resolution.take().or(top.resolution) {
        None => ResolutionMode::Size,
        Some(s) => ResolutionMode::parse(&s)
            .map_err(|msg| ApiError::bad_request(msg, Some("resolution")))?,
    };

    let prefix = n
        .prefix
        .take()
        .or(top.prefix)
        .map(StringOrListDto::into_vec)
        .unwrap_or_default();

    let always_first = n
        .always_first_tags
        .take()
        .or(top.always_first_tags)
        .or_else(|| n.always_first.take())
        .or(top.always_first)
        .map(StringOrListDto::into_vec)
        .unwrap_or_else(|| match style {
            CaptionStyle::Anima => Vec::new(),
            CaptionStyle::Sdxl => vec!["1girl".to_owned(), "1boy".to_owned()],
        });

    let override_artists = n
        .override_artist_tag
        .take()
        .or(top.override_artist_tag)
        .or_else(|| n.override_artists.take())
        .or(top.override_artists)
        .and_then(|v| {
            let parsed: Vec<String> = v
                .into_vec()
                .into_iter()
                .map(|a| normalize_tag(a.trim_start_matches('@')))
                .filter(|a| !a.is_empty())
                .collect();
            (!parsed.is_empty()).then_some(parsed)
        });

    let undesired: HashSet<String> = n
        .undesired_tags
        .take()
        .or(top.undesired_tags)
        .or_else(|| n.undesired.take())
        .or(top.undesired)
        .map(|v| {
            v.into_vec()
                .into_iter()
                .map(|t| normalize_tag(&t))
                .collect()
        })
        .unwrap_or_default();

    let (rep_key, rep_val) = if let Some(v) = n.tag_replacement.take().or(top.tag_replacement) {
        ("tag_replacement", Some(v))
    } else {
        ("replacements", n.replacements.take().or(top.replacements))
    };
    let replacements = match rep_val {
        None => HashMap::new(),
        Some(ReplacementParamDto::Str(s)) => {
            parse_replacements(&s).map_err(|msg| ApiError::bad_request(msg, Some(rep_key)))?
        }
        Some(ReplacementParamDto::Map(map)) => map
            .into_iter()
            .map(|(k, v)| (normalize_tag(&k), normalize_tag(&v)))
            .collect(),
    };

    Ok((
        Some(CaptionOptions {
            style,
            thresholds,
            rating,
            meta,
            resolution,
            prefix,
            always_first,
            override_artists,
            undesired,
            replacements,
            separator,
        }),
        include_scored,
    ))
}

pub(in super::super) fn parse_tag_request(
    mut dto: TagRequestDto,
    has_tagger: bool,
    loaded_models: &[&str],
    max_samples: usize,
) -> std::result::Result<ParsedTagRequest, ApiError> {
    let model_name = match dto.model.as_deref() {
        None => "pixai-tagger-v1.0",
        Some(name) if !name.is_empty() => name,
        Some(_) => {
            return Err(ApiError::bad_request(
                "`model` must be a non-empty string",
                Some("model"),
            ));
        }
    };
    if !has_tagger || model_name != "pixai-tagger-v1.0" {
        return Err(ApiError::model_not_found(model_name, loaded_models));
    }

    let score_floor = match dto.score_floor {
        None => 0.05f32,
        Some(f) if f.is_finite() && (0.0..=1.0).contains(&f) => f as f32,
        Some(_) => {
            return Err(ApiError::bad_request(
                "`score_floor` must be in [0.0, 1.0]",
                Some("score_floor"),
            ));
        }
    };

    let encoding_format = match dto.encoding_format.as_deref() {
        None | Some("sparse") => TagEncodingFormat::Sparse,
        Some("probs_base64") | Some("base64") => TagEncodingFormat::ProbsBase64,
        Some("caption") => TagEncodingFormat::Caption,
        Some(_) => {
            return Err(ApiError::bad_request(
                "`encoding_format` must be \"sparse\", \"probs_base64\", or \"caption\"",
                Some("encoding_format"),
            ));
        }
    };

    let top_caption = dto.take_top_caption_fields();
    let (caption_options, include_scored) = resolve_caption_options(
        top_caption,
        dto.caption,
        dto.include_caption,
        encoding_format,
    )?;

    let input = dto
        .input
        .or(dto.images)
        .ok_or_else(|| ApiError::bad_request("`input` is required", Some("input")))?;

    let mut items = Vec::new();
    match input {
        RawTagInputDto::Single(single) => {
            let bytes = convert_tag_item(single)?;
            items.push(TagImageItem {
                encoded: bytes,
                chw_u8: None,
                width: 0,
                height: 0,
                format: "UNKNOWN",
            });
        }
        RawTagInputDto::Array(entries) => {
            if entries.is_empty() {
                return Err(ApiError::bad_request(
                    "`input` must not be empty",
                    Some("input"),
                ));
            }
            if entries.len() > max_samples {
                return Err(ApiError::bad_request(
                    format!(
                        "`input` has {} items; server limit is {max_samples}",
                        entries.len()
                    ),
                    Some("input"),
                ));
            }
            items.reserve(entries.len());
            for entry in entries {
                let item = match entry {
                    TagInputEntryDto::Item(it) => it,
                    TagInputEntryDto::Wrapped(mut arr) if arr.len() == 1 => arr.pop().unwrap(),
                    TagInputEntryDto::Wrapped(_) => {
                        return Err(ApiError::bad_request(
                            "tagger `input` items must be base64/data-URL strings or image_url objects",
                            Some("input"),
                        ));
                    }
                };
                let bytes = convert_tag_item(item)?;
                items.push(TagImageItem {
                    encoded: bytes,
                    chw_u8: None,
                    width: 0,
                    height: 0,
                    format: "UNKNOWN",
                });
            }
        }
    }

    Ok(ParsedTagRequest {
        items,
        score_floor,
        encoding_format,
        caption_options,
        include_scored,
    })
}

fn tag_response(tagger: &LoadedTagger, computed: &ComputedTags) -> Response {
    let count = computed.items.len();
    let num_classes = computed.num_classes;
    let mut data = Vec::with_capacity(count);
    for (idx, &(width, height, format)) in computed.items.iter().enumerate() {
        let row = &computed.probs[idx * num_classes..(idx + 1) * num_classes];
        let mut entry = serde_json::Map::new();
        entry.insert("index".to_owned(), json!(idx));
        entry.insert("width".to_owned(), json!(width));
        entry.insert("height".to_owned(), json!(height));
        entry.insert("format".to_owned(), json!(format));

        match computed.encoding_format {
            TagEncodingFormat::ProbsBase64 => {
                entry.insert("probs_base64".to_owned(), json!(encode_base64(row)));
            }
            TagEncodingFormat::Sparse => {
                let floor = computed.score_floor;
                let mut tags = Vec::new();
                for (tid, &prob) in row.iter().enumerate() {
                    let is_rating = tagger.rating_indices.contains(&tid);
                    if prob >= floor || is_rating {
                        tags.push(json!({
                            "id": tid,
                            "name": tagger.tag_names[tid],
                            "category": tagger.tag_categories[tid],
                            "prob": prob,
                        }));
                    }
                }
                entry.insert("tags".to_owned(), Value::Array(tags));
            }
            TagEncodingFormat::Caption => {}
        }

        if let Some(ref opts) = computed.caption_options {
            let rendered = render_caption(&tagger.vocab, row, width, height, opts);
            entry.insert("caption".to_owned(), json!(rendered.text));
            entry.insert("entries".to_owned(), json!(rendered.entries));
            if computed.include_scored {
                let mut scored_obj = serde_json::Map::new();
                for &cat in &TAGGER_CATEGORIES {
                    let list: Vec<Value> = rendered.scored[cat]
                        .iter()
                        .map(|(name, prob)| json!({ "name": name, "prob": prob }))
                        .collect();
                    scored_obj.insert(cat.to_owned(), Value::Array(list));
                }
                entry.insert("scored".to_owned(), Value::Object(scored_obj));
            }
        }

        data.push(Value::Object(entry));
    }
    (
        StatusCode::OK,
        Json(json!({
            "object": "list",
            "model": "pixai-tagger-v1.0",
            "precision": computed.precision,
            "data": data,
            "usage": {
                "images": count,
                "prompt_tokens": computed.timing.prompt_tokens,
                "total_tokens": computed.timing.prompt_tokens,
            }
        })),
    )
        .into_response()
}

pub(super) async fn tag_images(State(state): State<Arc<AppState>>, request: Request) -> Response {
    let admitted = match admit_and_read_body(&state, request).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let dto: TagRequestDto = match admitted.deserialize_json() {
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

    let loaded_models = state.models.loaded_model_ids();
    let tagger = &state.models.tagger;
    let mut parsed = match parse_tag_request(
        dto,
        tagger.is_some(),
        &loaded_models,
        state.max_samples_per_request,
    ) {
        Ok(r) => r,
        Err(error) => return audit.finish_counted_error(error),
    };
    let tagger = tagger.as_ref().expect("checked in parse_tag_request");
    let img_size = tagger.model.config().img_size;
    let num_classes = tagger.model.config().num_classes;
    let img_count = parsed.items.len();
    audit.set_meta(
        ModelKind::PixaiTagger,
        RequestKind::Image,
        img_count,
        img_count,
        0,
    );

    let decode_started = Instant::now();
    let abandoned_cl = audit.abandoned_flag.clone();
    if let Err(error) = decode_and_preprocess_tag_request(
        &state,
        &mut parsed,
        img_size,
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

    let est_queued_bytes = img_count
        .saturating_mul(3 * img_size * img_size)
        .max(BYTE_PERMIT_UNIT);
    let ticket = match state
        .queue_budget
        .acquire(&state.metrics, &state.drain, est_queued_bytes, deadline)
        .await
    {
        Ok(t) => t,
        Err(error) => return audit.finish_counted_error(error),
    };

    let item_meta: Vec<(usize, usize, &'static str)> = parsed
        .items
        .iter()
        .map(|it| (it.width, it.height, it.format))
        .collect();
    let (response_tx, response_rx) = oneshot::channel();
    let meta = JobMeta::new(
        audit.req_id.clone(),
        deadline,
        audit.abandoned_flag.clone(),
        ticket,
    );
    let job = SteppableJob {
        meta,
        slot: HeavyQueueSlot::Tagger,
        payload: HeavyPayload::Tag(HeavyTagState {
            request: parsed,
            item_meta,
            next_idx: 0,
            all_probs: Vec::with_capacity(img_count * num_classes),
            response: response_tx,
        }),
    };
    if !state.work_queue.enqueue_steppable(job) {
        return audit.finish_counted_error(ApiError::drain_timeout());
    }

    match await_worker_response(audit, deadline, response_rx, "tagger worker").await {
        Ok((audit, computed)) => {
            let timing = computed.timing;
            let resp = tag_response(tagger, &computed);
            audit.finish_ok_response(resp, timing)
        }
        Err(resp) => resp,
    }
}
