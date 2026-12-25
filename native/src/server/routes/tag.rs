//! `POST /v1/tag`: typed PixAI Tagger DTOs (`deny_unknown_fields`), caption option resolution,
//! Stage-1 white-composited decode, and response serialization.

use super::super::AppState;
use super::super::body::{
    JsonVisit, Key, MediaField, MediaFieldSeed, ReadCtx, SMALL_ALLOC_BYTES, Scalar, Skip,
    read_body, skip_map, skip_seq, visit_json,
};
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
use serde::de::{self, DeserializeSeed, Deserializer, MapAccess, SeqAccess};
use serde_json::{Value, json};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::oneshot;

// --- Request body record ---
//
// The readers below record what the body contains. `parse_tag_request` validates the record.

#[derive(Clone, Copy)]
enum OptionKind {
    Scalar,
    List,
    Thresholds,
    Replacements,
}

/// The caption options. Each one is accepted at the top level and inside `caption`.
const CAPTION_KEYS: [(&str, OptionKind); 24] = [
    ("include_scored", OptionKind::Scalar),
    ("style", OptionKind::Scalar),
    ("caption_separator", OptionKind::Scalar),
    ("separator", OptionKind::Scalar),
    ("threshold", OptionKind::Scalar),
    ("thresholds", OptionKind::Thresholds),
    ("general_threshold", OptionKind::Scalar),
    ("character_threshold", OptionKind::Scalar),
    ("copyright_threshold", OptionKind::Scalar),
    ("meta_threshold", OptionKind::Scalar),
    ("artist_threshold", OptionKind::Scalar),
    ("no_artist", OptionKind::Scalar),
    ("override_artist_tag", OptionKind::List),
    ("override_artists", OptionKind::List),
    ("rating", OptionKind::Scalar),
    ("meta", OptionKind::Scalar),
    ("resolution", OptionKind::Scalar),
    ("prefix", OptionKind::List),
    ("always_first_tags", OptionKind::List),
    ("always_first", OptionKind::List),
    ("undesired_tags", OptionKind::List),
    ("undesired", OptionKind::List),
    ("tag_replacement", OptionKind::Replacements),
    ("replacements", OptionKind::Replacements),
];

/// In byte order, which is the order in which a `thresholds` object is validated.
const THRESHOLD_CATEGORIES: [&str; 5] = ["artist", "character", "copyright", "general", "meta"];

fn caption_key_index(key: &str) -> Option<usize> {
    CAPTION_KEYS.iter().position(|(name, _)| *name == key)
}

/// Keep the unknown key that sorts first. Validation reports unknown keys in byte order.
fn keep_first_key<'de>(slot: &mut Option<Cow<'de, str>>, key: Cow<'de, str>) {
    if slot.as_ref().is_none_or(|kept| key < *kept) {
        *slot = Some(key);
    }
}

enum ListField<'de> {
    Str(Cow<'de, str>),
    /// The trimmed, non-empty entries of an array of strings.
    Items(Vec<String>),
    /// An array with an entry that is not a string.
    BadEntry,
    Other,
}

enum ThresholdsField<'de> {
    Object {
        /// Indexed as `THRESHOLD_CATEGORIES`.
        known: [Option<Scalar<'de>>; 5],
        unknown: Option<Cow<'de, str>>,
    },
    Other,
}

enum ReplacementsField<'de> {
    Str(Cow<'de, str>),
    /// Entries in body order. The value is `None` if it is not a string.
    Object(Vec<(String, Option<String>)>),
    Other,
}

enum OptionValue<'de> {
    Scalar(Scalar<'de>),
    List(ListField<'de>),
    Thresholds(ThresholdsField<'de>),
    Replacements(ReplacementsField<'de>),
}

/// Reads one caption option by the kind of its key. `null` reads as `None`: an option that is
/// `null` is an option that is not set.
struct OptionSeed<'c, 'a> {
    ctx: &'c ReadCtx<'a>,
    kind: OptionKind,
}

impl<'de> JsonVisit<'de> for OptionSeed<'_, '_> {
    type Out = Option<OptionValue<'de>>;

    fn scalar<E: de::Error>(self, value: Scalar<'de>) -> Result<Self::Out, E> {
        if value.is_null() {
            return Ok(None);
        }
        Ok(Some(match (self.kind, value) {
            (OptionKind::Scalar, value) => OptionValue::Scalar(value),
            (OptionKind::List, Scalar::Str(s)) => OptionValue::List(ListField::Str(s)),
            (OptionKind::List, _) => OptionValue::List(ListField::Other),
            (OptionKind::Thresholds, _) => OptionValue::Thresholds(ThresholdsField::Other),
            (OptionKind::Replacements, Scalar::Str(s)) => {
                OptionValue::Replacements(ReplacementsField::Str(s))
            }
            (OptionKind::Replacements, _) => OptionValue::Replacements(ReplacementsField::Other),
        }))
    }

    fn seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Out, A::Error> {
        let OptionKind::List = self.kind else {
            skip_seq(seq)?;
            return Ok(Some(match self.kind {
                OptionKind::Thresholds => OptionValue::Thresholds(ThresholdsField::Other),
                OptionKind::Replacements => OptionValue::Replacements(ReplacementsField::Other),
                OptionKind::Scalar | OptionKind::List => OptionValue::Scalar(Scalar::Array),
            }));
        };
        let mut items = Vec::new();
        while let Some(entry) = seq.next_element::<Scalar<'de>>()? {
            let Scalar::Str(entry) = entry else {
                skip_seq(seq)?;
                return Ok(Some(OptionValue::List(ListField::BadEntry)));
            };
            let trimmed = entry.trim();
            if !trimmed.is_empty() {
                self.ctx.charge(size_of::<String>() + SMALL_ALLOC_BYTES)?;
                items.push(trimmed.to_owned());
            }
        }
        Ok(Some(OptionValue::List(ListField::Items(items))))
    }

    fn map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Out, A::Error> {
        match self.kind {
            OptionKind::Scalar => {
                skip_map(map)?;
                Ok(Some(OptionValue::Scalar(Scalar::Object)))
            }
            OptionKind::List => {
                skip_map(map)?;
                Ok(Some(OptionValue::List(ListField::Other)))
            }
            OptionKind::Thresholds => {
                let mut known: [Option<Scalar<'de>>; 5] = Default::default();
                let mut unknown = None;
                while let Some(Key(key)) = map.next_key()? {
                    match THRESHOLD_CATEGORIES.iter().position(|cat| *cat == key) {
                        Some(index) => known[index] = Some(map.next_value()?),
                        None => {
                            map.next_value::<Skip>()?;
                            keep_first_key(&mut unknown, key);
                        }
                    }
                }
                Ok(Some(OptionValue::Thresholds(ThresholdsField::Object {
                    known,
                    unknown,
                })))
            }
            OptionKind::Replacements => {
                let mut pairs = Vec::new();
                while let Some(Key(key)) = map.next_key()? {
                    let value: Scalar<'de> = map.next_value()?;
                    self.ctx
                        .charge(2 * (size_of::<String>() + SMALL_ALLOC_BYTES))?;
                    pairs.push((key.into_owned(), value.into_string()));
                }
                Ok(Some(OptionValue::Replacements(ReplacementsField::Object(
                    pairs,
                ))))
            }
        }
    }
}

impl<'de> DeserializeSeed<'de> for OptionSeed<'_, '_> {
    type Value = Option<OptionValue<'de>>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        visit_json(deserializer, self)
    }
}

/// The caption options of one object (the request body or `caption`), indexed as `CAPTION_KEYS`.
/// A later duplicate key replaces the earlier value.
#[derive(Default)]
struct CaptionFields<'de> {
    values: [Option<OptionValue<'de>>; 24],
    /// The key that is not accepted in this object and sorts first.
    unknown_key: Option<Cow<'de, str>>,
}

impl<'de> CaptionFields<'de> {
    fn read_value<A: MapAccess<'de>>(
        &mut self,
        index: usize,
        map: &mut A,
        ctx: &ReadCtx<'_>,
    ) -> Result<(), A::Error> {
        // Free the replaced value before the new one is read.
        self.values[index] = None;
        self.values[index] = map.next_value_seed(OptionSeed {
            ctx,
            kind: CAPTION_KEYS[index].1,
        })?;
        Ok(())
    }

    fn any_set(&self) -> bool {
        self.values.iter().any(Option::is_some)
    }

    fn is_set(&self, key: &str) -> bool {
        caption_key_index(key).is_some_and(|index| self.values[index].is_some())
    }

    fn take(&mut self, key: &str) -> Option<OptionValue<'de>> {
        caption_key_index(key).and_then(|index| self.values[index].take())
    }
}

enum CaptionValue<'de> {
    Fields(Box<CaptionFields<'de>>),
    Other,
}

struct CaptionSeed<'c, 'a>(&'c ReadCtx<'a>);

impl<'de> JsonVisit<'de> for CaptionSeed<'_, '_> {
    type Out = Option<CaptionValue<'de>>;

    fn scalar<E: de::Error>(self, value: Scalar<'de>) -> Result<Self::Out, E> {
        Ok((!value.is_null()).then_some(CaptionValue::Other))
    }

    fn seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Out, A::Error> {
        skip_seq(seq).map(|_| Some(CaptionValue::Other))
    }

    fn map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Out, A::Error> {
        let mut fields = Box::<CaptionFields<'de>>::default();
        while let Some(Key(key)) = map.next_key()? {
            match caption_key_index(&key) {
                Some(index) => fields.read_value(index, &mut map, self.0)?,
                None => {
                    map.next_value::<Skip>()?;
                    keep_first_key(&mut fields.unknown_key, key);
                }
            }
        }
        Ok(Some(CaptionValue::Fields(fields)))
    }
}

impl<'de> DeserializeSeed<'de> for CaptionSeed<'_, '_> {
    type Value = Option<CaptionValue<'de>>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        visit_json(deserializer, self)
    }
}

fn input_error(message: &str) -> ApiError {
    ApiError::bad_request(message, Some("input"))
}

fn tag_item_error() -> ApiError {
    input_error("tagger `input` items must be base64/data-URL strings or image_url objects")
}

/// One image of `input`: a base64 string or data URL, an object with `image_url` or `url`, or an
/// array that wraps exactly one such value.
struct TagImageSeed;

impl<'de> JsonVisit<'de> for TagImageSeed {
    type Out = std::result::Result<Vec<u8>, ApiError>;

    fn scalar<E: de::Error>(self, value: Scalar<'de>) -> Result<Self::Out, E> {
        Ok(match value {
            Scalar::Str(url) => parse_data_url(&url),
            _ => Err(tag_item_error()),
        })
    }

    fn seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Out, A::Error> {
        let Some(first) = seq.next_element_seed(TagImageSeed)? else {
            return Ok(Err(tag_item_error()));
        };
        let more = skip_seq(seq)?;
        Ok(if more == 0 {
            first
        } else {
            Err(tag_item_error())
        })
    }

    fn map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Out, A::Error> {
        let mut image_url = None;
        let mut url: Option<Scalar<'de>> = None;
        while let Some(Key(key)) = map.next_key()? {
            match key.as_ref() {
                "image_url" => {
                    image_url = Some(map.next_value_seed(MediaFieldSeed { payload_key: "url" })?);
                }
                "url" => url = Some(map.next_value()?),
                _ => {
                    map.next_value::<Skip>()?;
                }
            }
        }
        Ok(match (image_url, url) {
            (Some(MediaField::Str(url)), _) => parse_data_url(&url),
            (Some(MediaField::Object { payload, .. }), _) => payload
                .as_ref()
                .and_then(Scalar::as_str)
                .ok_or_else(|| input_error("image_url object is missing string `url`"))
                .and_then(parse_data_url),
            (Some(MediaField::Other), _) => Err(input_error(
                "`image_url` must be a string or an object with `url`",
            )),
            (None, Some(Scalar::Str(url))) => parse_data_url(&url),
            (None, _) => Err(input_error(
                "tagger input object must contain `image_url` or `url`",
            )),
        })
    }
}

impl<'de> DeserializeSeed<'de> for TagImageSeed {
    type Value = std::result::Result<Vec<u8>, ApiError>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        visit_json(deserializer, self)
    }
}

/// The value of `input` or `images`.
enum TagInput {
    /// An array. Only the first `max_samples` images are stored: a longer array is refused by its
    /// length alone. The images after the first invalid one are dropped.
    Array {
        len: usize,
        images: Vec<Vec<u8>>,
        error: Option<ApiError>,
    },
    Single(std::result::Result<Vec<u8>, ApiError>),
}

struct TagInputSeed<'c, 'a>(&'c ReadCtx<'a>);

impl<'de> JsonVisit<'de> for TagInputSeed<'_, '_> {
    type Out = TagInput;

    fn scalar<E: de::Error>(self, value: Scalar<'de>) -> Result<TagInput, E> {
        TagImageSeed.scalar(value).map(TagInput::Single)
    }

    fn seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<TagInput, A::Error> {
        let mut len = 0usize;
        let mut images = Vec::new();
        let mut error = None;
        loop {
            if len < self.0.max_samples && error.is_none() {
                match seq.next_element_seed(TagImageSeed)? {
                    Some(Ok(image)) => images.push(image),
                    Some(Err(err)) => error = Some(err),
                    None => break,
                }
            } else if seq.next_element::<Skip>()?.is_none() {
                break;
            }
            len += 1;
        }
        Ok(TagInput::Array { len, images, error })
    }

    fn map<A: MapAccess<'de>>(self, map: A) -> Result<TagInput, A::Error> {
        TagImageSeed.map(map).map(TagInput::Single)
    }
}

impl<'de> DeserializeSeed<'de> for TagInputSeed<'_, '_> {
    type Value = TagInput;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        visit_json(deserializer, self)
    }
}

/// The top-level fields of a `/v1/tag` body. A later duplicate key replaces the earlier value.
#[derive(Default)]
pub(in super::super) struct TagFields<'de> {
    model: Option<Scalar<'de>>,
    score_floor: Option<Scalar<'de>>,
    encoding_format: Option<Scalar<'de>>,
    include_caption: Option<Scalar<'de>>,
    caption: Option<CaptionValue<'de>>,
    input: Option<TagInput>,
    /// Read only while `input` is absent: `input` has priority.
    images: Option<TagInput>,
    options: CaptionFields<'de>,
}

/// A `/v1/tag` body: its fields if it is a JSON object.
pub(in super::super) struct TagBody<'de>(Option<TagFields<'de>>);

struct TagBodySeed<'c, 'a>(&'c ReadCtx<'a>);

impl<'de> JsonVisit<'de> for TagBodySeed<'_, '_> {
    type Out = TagBody<'de>;

    fn scalar<E: de::Error>(self, _: Scalar<'de>) -> Result<TagBody<'de>, E> {
        Ok(TagBody(None))
    }

    fn seq<A: SeqAccess<'de>>(self, seq: A) -> Result<TagBody<'de>, A::Error> {
        skip_seq(seq).map(|_| TagBody(None))
    }

    fn map<A: MapAccess<'de>>(self, mut map: A) -> Result<TagBody<'de>, A::Error> {
        let ctx = self.0;
        let mut fields = TagFields::default();
        while let Some(Key(key)) = map.next_key()? {
            match key.as_ref() {
                "model" => fields.model = Some(map.next_value()?),
                "score_floor" => fields.score_floor = Some(map.next_value()?),
                "encoding_format" => fields.encoding_format = Some(map.next_value()?),
                "include_caption" => fields.include_caption = Some(map.next_value()?),
                "caption" => {
                    fields.caption = None;
                    fields.caption = map.next_value_seed(CaptionSeed(ctx))?;
                }
                "input" => {
                    fields.input = None;
                    fields.images = None;
                    fields.input = Some(map.next_value_seed(TagInputSeed(ctx))?);
                }
                "images" if fields.input.is_none() => {
                    fields.images = None;
                    fields.images = Some(map.next_value_seed(TagInputSeed(ctx))?);
                }
                "images" => {
                    map.next_value::<Skip>()?;
                }
                other => match caption_key_index(other) {
                    Some(index) => fields.options.read_value(index, &mut map, ctx)?,
                    None => {
                        map.next_value::<Skip>()?;
                        keep_first_key(&mut fields.options.unknown_key, key);
                    }
                },
            }
        }
        Ok(TagBody(Some(fields)))
    }
}

impl<'de> DeserializeSeed<'de> for TagBodySeed<'_, '_> {
    type Value = TagBody<'de>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        visit_json(deserializer, self)
    }
}

pub(in super::super) fn read_tag_body<'de>(
    raw: &'de [u8],
    ctx: &ReadCtx<'_>,
) -> std::result::Result<TagBody<'de>, ApiError> {
    read_body(raw, ctx, TagBodySeed(ctx))
}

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

fn optional_bool(
    value: Option<OptionValue<'_>>,
    key: &str,
) -> std::result::Result<Option<bool>, ApiError> {
    match value {
        None => Ok(None),
        Some(OptionValue::Scalar(Scalar::Bool(flag))) => Ok(Some(flag)),
        Some(_) => Err(ApiError::bad_request(
            format!("`{key}` must be a boolean"),
            Some(key),
        )),
    }
}

fn optional_finite(
    value: Option<OptionValue<'_>>,
    key: &str,
) -> std::result::Result<Option<f64>, ApiError> {
    let number = match &value {
        None => return Ok(None),
        Some(OptionValue::Scalar(scalar)) => scalar.as_f64(),
        Some(_) => None,
    };
    match number {
        Some(f) if f.is_finite() => Ok(Some(f)),
        _ => Err(ApiError::bad_request(
            format!("`{key}` must be a finite number"),
            Some(key),
        )),
    }
}

fn merge_thresholds(
    value: Option<OptionValue<'_>>,
    out: &mut HashMap<String, f64>,
) -> std::result::Result<(), ApiError> {
    let (known, unknown) = match value {
        None => return Ok(()),
        Some(OptionValue::Thresholds(ThresholdsField::Object { known, unknown })) => {
            (known, unknown)
        }
        Some(_) => {
            return Err(ApiError::bad_request(
                "`thresholds` must be a JSON object mapping category names to finite numbers",
                Some("thresholds"),
            ));
        }
    };
    let unknown_error = |cat: &str| {
        let safe_cat = sanitize_for_message(cat, 64);
        ApiError::bad_request(
            format!(
                "unknown threshold category `{safe_cat}`; expected general, character, copyright, artist, or meta"
            ),
            Some("thresholds"),
        )
    };
    // The entries are checked in byte order of their keys, and the first invalid entry is reported.
    for (cat, value) in THRESHOLD_CATEGORIES.into_iter().zip(known) {
        if let Some(unknown) = unknown.as_deref()
            && unknown < cat
        {
            return Err(unknown_error(unknown));
        }
        let Some(value) = value else {
            continue;
        };
        let Some(f) = value.as_f64().filter(|f| f.is_finite()) else {
            return Err(ApiError::bad_request(
                format!("`thresholds.{cat}` must be a finite number"),
                Some("thresholds"),
            ));
        };
        out.insert(cat.to_owned(), f);
    }
    match unknown.as_deref() {
        Some(unknown) => Err(unknown_error(unknown)),
        None => Ok(()),
    }
}

fn string_list(value: OptionValue<'_>, key: &str) -> std::result::Result<Vec<String>, ApiError> {
    match value {
        OptionValue::List(ListField::Str(s)) => Ok(split_tag_list(&s)),
        OptionValue::List(ListField::Items(items)) => Ok(items),
        OptionValue::List(ListField::BadEntry) => Err(ApiError::bad_request(
            format!("`{key}` array entries must be strings"),
            Some(key),
        )),
        _ => Err(ApiError::bad_request(
            format!("`{key}` must be a comma-separated string or an array of strings"),
            Some(key),
        )),
    }
}

fn resolve_caption_options(
    mut top: CaptionFields<'_>,
    caption: Option<CaptionValue<'_>>,
    include_caption: Option<Scalar<'_>>,
    encoding_format: TagEncodingFormat,
) -> std::result::Result<(Option<CaptionOptions>, bool), ApiError> {
    if let Some(key) = &top.unknown_key {
        let safe_key = sanitize_for_message(key, 64);
        return Err(ApiError::bad_request(
            format!("unknown `/v1/tag` request parameter `{safe_key}`"),
            Some("caption"),
        ));
    }
    let mut nested = match caption {
        None => None,
        Some(CaptionValue::Fields(fields)) => {
            if let Some(key) = &fields.unknown_key {
                let safe_key = sanitize_for_message(key, 64);
                return Err(ApiError::bad_request(
                    format!("unknown `caption` option `{safe_key}`"),
                    Some("caption"),
                ));
            }
            Some(*fields)
        }
        Some(CaptionValue::Other) => {
            return Err(ApiError::bad_request(
                "`caption` must be a JSON object",
                Some("caption"),
            ));
        }
    };

    let include_caption = include_caption
        .filter(|value| !value.is_null())
        .map(OptionValue::Scalar);
    let any_caption_key = nested.is_some() || include_caption.is_some() || top.any_set();

    let top_scored = optional_bool(top.take("include_scored"), "include_scored")?;
    let nested_scored = optional_bool(
        nested.as_mut().and_then(|n| n.take("include_scored")),
        "include_scored",
    )?;
    let include_scored = top_scored.or(nested_scored).unwrap_or(false);
    let include_caption_flag = optional_bool(include_caption, "include_caption")?;
    let wants_caption = encoding_format == TagEncodingFormat::Caption
        || include_scored
        || include_caption_flag.unwrap_or(any_caption_key);
    if !wants_caption {
        return Ok((None, false));
    }

    // An option inside `caption` has priority over the same option at the top level.
    macro_rules! field {
        ($key:expr) => {
            match nested.as_mut().and_then(|n| n.take($key)) {
                Some(value) => Some(value),
                None => top.take($key),
            }
        };
    }
    // Of two names for one option, the first name has priority wherever it is set.
    macro_rules! either {
        ($a:expr, $b:expr) => {
            if nested.as_ref().is_some_and(|n| n.is_set($a)) || top.is_set($a) {
                field!($a).map(|value| ($a, value))
            } else {
                field!($b).map(|value| ($b, value))
            }
        };
    }
    // Both places are validated in priority order until one of them has a value.
    macro_rules! finite {
        ($key:expr) => {
            match optional_finite(nested.as_mut().and_then(|n| n.take($key)), $key)? {
                Some(value) => Some(value),
                None => optional_finite(top.take($key), $key)?,
            }
        };
    }
    macro_rules! boolean {
        ($key:expr) => {
            match optional_bool(nested.as_mut().and_then(|n| n.take($key)), $key)? {
                Some(value) => Some(value),
                None => optional_bool(top.take($key), $key)?,
            }
        };
    }

    let style = match field!("style") {
        None => CaptionStyle::Anima,
        Some(OptionValue::Scalar(Scalar::Str(s))) => {
            CaptionStyle::parse(&s).map_err(|msg| ApiError::bad_request(msg, Some("style")))?
        }
        Some(_) => {
            return Err(ApiError::bad_request(
                "`style` must be \"anima\" or \"sdxl\"",
                Some("style"),
            ));
        }
    };

    let separator = match either!("caption_separator", "separator") {
        None => ", ".to_owned(),
        Some((_, OptionValue::Scalar(Scalar::Str(s)))) => s.into_owned(),
        Some((key, _)) => {
            return Err(ApiError::bad_request(
                format!("`{key}` must be a string"),
                Some(key),
            ));
        }
    };

    let mut thresholds = HashMap::new();
    merge_thresholds(top.take("thresholds"), &mut thresholds)?;
    merge_thresholds(
        nested.as_mut().and_then(|n| n.take("thresholds")),
        &mut thresholds,
    )?;

    let global_th = finite!("threshold");
    for (cat, key) in [
        ("general", "general_threshold"),
        ("character", "character_threshold"),
        ("copyright", "copyright_threshold"),
        ("meta", "meta_threshold"),
    ] {
        if let Some(v) = finite!(key) {
            thresholds.insert(cat.to_owned(), v);
        } else if let Some(g) = global_th {
            thresholds.entry(cat.to_owned()).or_insert(g);
        }
    }
    let no_artist = boolean!("no_artist").unwrap_or(false);
    if no_artist {
        thresholds.insert("artist".to_owned(), 2.0);
    } else if let Some(v) = finite!("artist_threshold") {
        thresholds.insert("artist".to_owned(), v);
    }

    let rating = boolean!("rating").unwrap_or(true);
    let meta = match field!("meta") {
        None => MetaMode::Filtered,
        Some(OptionValue::Scalar(Scalar::Str(s))) => {
            MetaMode::parse(&s).map_err(|msg| ApiError::bad_request(msg, Some("meta")))?
        }
        Some(_) => {
            return Err(ApiError::bad_request(
                "`meta` must be \"filtered\", \"all\", or \"none\"",
                Some("meta"),
            ));
        }
    };
    let resolution = match field!("resolution") {
        None => ResolutionMode::Size,
        Some(OptionValue::Scalar(Scalar::Str(s))) => ResolutionMode::parse(&s)
            .map_err(|msg| ApiError::bad_request(msg, Some("resolution")))?,
        Some(_) => {
            return Err(ApiError::bad_request(
                "`resolution` must be \"size\", \"predicted\", or \"none\"",
                Some("resolution"),
            ));
        }
    };

    let prefix = match field!("prefix") {
        None => Vec::new(),
        Some(value) => string_list(value, "prefix")?,
    };
    let always_first = match either!("always_first_tags", "always_first") {
        None => match style {
            CaptionStyle::Anima => Vec::new(),
            CaptionStyle::Sdxl => vec!["1girl".to_owned(), "1boy".to_owned()],
        },
        Some((key, value)) => string_list(value, key)?,
    };
    let override_artists = match either!("override_artist_tag", "override_artists") {
        None => None,
        Some((key, value)) => {
            let parsed: Vec<String> = string_list(value, key)?
                .into_iter()
                .map(|a| normalize_tag(a.trim_start_matches('@')))
                .filter(|a| !a.is_empty())
                .collect();
            Some(parsed)
        }
    };
    let undesired: HashSet<String> = match either!("undesired_tags", "undesired") {
        None => HashSet::new(),
        Some((key, value)) => string_list(value, key)?
            .into_iter()
            .map(|t| normalize_tag(&t))
            .collect(),
    };
    let replacements = match either!("tag_replacement", "replacements") {
        None => HashMap::new(),
        Some((key, OptionValue::Replacements(ReplacementsField::Str(s)))) => {
            parse_replacements(&s).map_err(|msg| ApiError::bad_request(msg, Some(key)))?
        }
        Some((key, OptionValue::Replacements(ReplacementsField::Object(mut pairs)))) => {
            // Entries apply in byte order of their keys. Of entries with one key, the last one in
            // the body counts. Entries can still collide after normalization: the later one wins.
            pairs.sort_by(|a, b| a.0.cmp(&b.0));
            let mut out = HashMap::with_capacity(pairs.len());
            let mut pairs = pairs.into_iter().peekable();
            while let Some((src, dst)) = pairs.next() {
                if pairs.peek().is_some_and(|next| next.0 == src) {
                    continue;
                }
                let Some(dst) = dst else {
                    return Err(ApiError::bad_request(
                        format!("`{key}` object values must be strings"),
                        Some(key),
                    ));
                };
                out.insert(normalize_tag(&src), normalize_tag(&dst));
            }
            out
        }
        Some((key, _)) => {
            return Err(ApiError::bad_request(
                format!("`{key}` must be a 'src,dst;...' string or a JSON object"),
                Some(key),
            ));
        }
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

fn pending_item(encoded: Vec<u8>) -> TagImageItem {
    TagImageItem {
        encoded,
        chw_u8: None,
        width: 0,
        height: 0,
        format: "UNKNOWN",
    }
}

pub(in super::super) fn parse_tag_request(
    body: TagBody<'_>,
    has_tagger: bool,
    loaded_models: &[&str],
    max_samples: usize,
) -> std::result::Result<ParsedTagRequest, ApiError> {
    let Some(fields) = body.0 else {
        return Err(ApiError::bad_request(
            "request body must be a JSON object",
            None,
        ));
    };
    let model_name = match &fields.model {
        None | Some(Scalar::Null) => "pixai-tagger-v1.0",
        Some(Scalar::Str(name)) if !name.is_empty() => name.as_ref(),
        Some(_) => {
            return Err(ApiError::bad_request(
                "`model` must be a string",
                Some("model"),
            ));
        }
    };
    if !has_tagger || model_name != "pixai-tagger-v1.0" {
        return Err(ApiError::model_not_found(model_name, loaded_models));
    }

    let score_floor = match &fields.score_floor {
        None | Some(Scalar::Null) => 0.05f32,
        Some(value) => {
            let Some(f) = value.as_f64() else {
                return Err(ApiError::bad_request(
                    "`score_floor` must be a number in [0.0, 1.0]",
                    Some("score_floor"),
                ));
            };
            if !f.is_finite() || !(0.0..=1.0).contains(&f) {
                return Err(ApiError::bad_request(
                    "`score_floor` must be in [0.0, 1.0]",
                    Some("score_floor"),
                ));
            }
            f as f32
        }
    };

    let encoding_format = match &fields.encoding_format {
        None | Some(Scalar::Null) => TagEncodingFormat::Sparse,
        Some(Scalar::Str(s)) if s == "sparse" => TagEncodingFormat::Sparse,
        Some(Scalar::Str(s)) if s == "probs_base64" || s == "base64" => {
            TagEncodingFormat::ProbsBase64
        }
        Some(Scalar::Str(s)) if s == "caption" => TagEncodingFormat::Caption,
        Some(_) => {
            return Err(ApiError::bad_request(
                "`encoding_format` must be \"sparse\", \"probs_base64\", or \"caption\"",
                Some("encoding_format"),
            ));
        }
    };

    let (caption_options, include_scored) = resolve_caption_options(
        fields.options,
        fields.caption,
        fields.include_caption,
        encoding_format,
    )?;

    let input = fields
        .input
        .or(fields.images)
        .ok_or_else(|| input_error("`input` is required"))?;
    let items = match input {
        TagInput::Single(image) => vec![pending_item(image?)],
        TagInput::Array { len, images, error } => {
            if len == 0 {
                return Err(input_error("`input` must not be empty"));
            }
            if len > max_samples {
                return Err(ApiError::bad_request(
                    format!("`input` has {len} items; server limit is {max_samples}"),
                    Some("input"),
                ));
            }
            if let Some(error) = error {
                return Err(error);
            }
            images.into_iter().map(pending_item).collect()
        }
    };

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
    let AdmittedRequestBody {
        mut audit,
        _in_flight,
        deadline,
        mut ingress_guard,
        raw_body,
    } = admitted;

    let loaded_models = state.models.loaded_model_ids();
    let tagger = &state.models.tagger;
    let (parse_result, structure_bytes) = {
        let ctx = ReadCtx::new(
            state.max_samples_per_request,
            raw_body.len(),
            state.max_body_bytes,
            &state.ingress_budget,
            &mut ingress_guard,
        );
        let result = read_tag_body(&raw_body, &ctx).and_then(|body| {
            parse_tag_request(
                body,
                tagger.is_some(),
                &loaded_models,
                state.max_samples_per_request,
            )
        });
        (result, ctx.structure_bytes())
    };
    drop(raw_body);
    let mut parsed = match parse_result {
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

    // The caption option collections stay in memory until the response is written. Their charge
    // stays in the ingress budget during Stage 1 and moves to the queue budget after it.
    let structure_ingress = (structure_bytes > 0)
        .then(|| ingress_guard.split_for_bytes(structure_bytes))
        .flatten();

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
        .saturating_add(structure_bytes)
        .max(BYTE_PERMIT_UNIT);
    let ticket = match state
        .queue_budget
        .acquire(&state.metrics, &state.drain, est_queued_bytes, deadline)
        .await
    {
        Ok(t) => t,
        Err(error) => return audit.finish_counted_error(error),
    };
    drop(structure_ingress);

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
