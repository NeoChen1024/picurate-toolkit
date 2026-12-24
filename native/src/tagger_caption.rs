//! Caption rendering for PixAI tagger probabilities, matching ``src/picurate/tagger/captions.py``.
//!
//! Supports both ``anima`` and ``sdxl`` prompt conventions, per-category thresholds, rating selection,
//! visual meta filtering, Danbooru pixel-size resolution rules, prefix/always-first ordering, artist
//! overrides, undesired tag filtering, and Danbooru-name tag replacements.

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use serde_json::Value;

use crate::error::{Error, Result};

pub const CATEGORIES: [&str; 6] = [
    "general",
    "character",
    "copyright",
    "artist",
    "meta",
    "rating",
];

const RESOLUTION_TAGS: [&str; 4] = ["lowres", "highres", "absurdres", "incredibly_absurdres"];

const VISUAL_META_TAGS: [&str; 30] = [
    "official_art",
    "anime_screenshot",
    "game_screenshot",
    "jpeg_artifacts",
    "scan",
    "magazine_scan",
    "scan_artifacts",
    "crease",
    "aliasing",
    "traditional_media",
    "mixed_media",
    "unfinished",
    "concept_art",
    "key_visual",
    "promotional_art",
    "novel_illustration",
    "visual_novel_cg",
    "artbook",
    "official_wallpaper",
    "production_art",
    "game_asset",
    "eyecatch",
    "end_card",
    "cosplay_photo",
    "ai-generated",
    "ai-assisted",
    "colorized",
    "upscaled",
    "waifu2x",
    "adversarial_noise",
];

const SOFTWARE_MEDIUM_TAGS: [&str; 9] = [
    "photoshop_(medium)",
    "painttool_sai_(medium)",
    "clip_studio_paint_(medium)",
    "procreate_(medium)",
    "paint.net_(medium)",
    "gimp_(medium)",
    "ibispaint_(medium)",
    "krita_(medium)",
    "paint_chat_(medium)",
];

fn sanitize_caption_err_val(raw: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (count, ch) in raw.chars().enumerate() {
        if count >= max_chars {
            out.push_str("...");
            break;
        }
        if ch.is_control() {
            for esc in ch.escape_default() {
                out.push(esc);
            }
        } else {
            out.push(ch);
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptionStyle {
    Anima,
    Sdxl,
}

impl CaptionStyle {
    pub fn parse(s: &str) -> std::result::Result<Self, String> {
        match s {
            "anima" => Ok(Self::Anima),
            "sdxl" => Ok(Self::Sdxl),
            other => Err(format!(
                "unknown style {:?}; expected \"anima\" or \"sdxl\"",
                sanitize_caption_err_val(other, 64)
            )),
        }
    }

    fn rating_word(self, tag: &str) -> Option<&'static str> {
        match (self, tag) {
            (Self::Anima, "rating:g") => Some("safe"),
            (Self::Anima, "rating:s") => Some("sensitive"),
            (Self::Anima, "rating:q") => Some("nsfw"),
            (Self::Anima, "rating:e") => Some("explicit"),
            (Self::Sdxl, "rating:g") => Some("general"),
            (Self::Sdxl, "rating:s") => Some("sensitive"),
            (Self::Sdxl, "rating:q") => Some("questionable"),
            (Self::Sdxl, "rating:e") => Some("explicit"),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetaMode {
    Filtered,
    All,
    None,
}

impl MetaMode {
    pub fn parse(s: &str) -> std::result::Result<Self, String> {
        match s {
            "filtered" => Ok(Self::Filtered),
            "all" => Ok(Self::All),
            "none" => Ok(Self::None),
            other => Err(format!(
                "unknown meta mode {:?}; expected \"filtered\", \"all\", or \"none\"",
                sanitize_caption_err_val(other, 64)
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolutionMode {
    Size,
    Predicted,
    None,
}

impl ResolutionMode {
    pub fn parse(s: &str) -> std::result::Result<Self, String> {
        match s {
            "size" => Ok(Self::Size),
            "predicted" => Ok(Self::Predicted),
            "none" => Ok(Self::None),
            other => Err(format!(
                "unknown resolution mode {:?}; expected \"size\", \"predicted\", or \"none\"",
                sanitize_caption_err_val(other, 64)
            )),
        }
    }
}

#[derive(Debug, Clone)]
pub struct TaggerVocabulary {
    pub tags: Vec<String>,
    pub slices: HashMap<String, Range<usize>>,
    pub thresholds: HashMap<String, f64>,
    pub order: HashMap<String, usize>,
}

impl TaggerVocabulary {
    pub fn from_extra(extra: &Value, expected_num_classes: usize) -> Result<Self> {
        let tags: Vec<String> = extra
            .get("tags")
            .and_then(Value::as_array)
            .ok_or_else(|| Error::new("pixai_tagger config.json extra is missing `tags`"))?
            .iter()
            .map(|v| {
                v.as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| Error::new("pixai_tagger `tags` entries must be strings"))
            })
            .collect::<Result<Vec<_>>>()?;
        if tags.len() != expected_num_classes {
            return Err(Error::new(format!(
                "pixai_tagger tags length {} != num_classes {expected_num_classes}",
                tags.len()
            )));
        }

        let split = extra
            .get("tags_split")
            .and_then(Value::as_array)
            .ok_or_else(|| Error::new("pixai_tagger config.json extra is missing `tags_split`"))?;
        let mut slices = HashMap::new();
        let mut start = 0usize;
        for entry in split {
            let pair = entry.as_array().filter(|a| a.len() == 2).ok_or_else(|| {
                Error::new("pixai_tagger `tags_split` entry must be [name, count]")
            })?;
            let raw_cat = pair[0]
                .as_str()
                .ok_or_else(|| Error::new("pixai_tagger category name must be a string"))?;
            let count = pair[1]
                .as_u64()
                .ok_or_else(|| Error::new("pixai_tagger category count must be an integer"))?
                as usize;
            let norm_cat = normalize_checkpoint_category(raw_cat);
            slices.insert(norm_cat.to_owned(), start..(start + count).min(tags.len()));
            start += count;
        }
        for cat in CATEGORIES {
            if !slices.contains_key(cat) {
                return Err(Error::new(format!(
                    "pixai_tagger checkpoint lacks tag category {cat:?}"
                )));
            }
        }

        let mut thresholds = HashMap::new();
        if let Some(best) = extra
            .get("category_best_threshold")
            .and_then(Value::as_object)
        {
            for (k, v) in best {
                if let Some(f) = v.as_f64() {
                    thresholds.insert(normalize_checkpoint_category(k).to_owned(), f);
                }
            }
        }

        let mut order = HashMap::with_capacity(tags.len());
        for (i, t) in tags.iter().enumerate() {
            order.insert(t.clone(), i);
        }

        Ok(Self {
            tags,
            slices,
            thresholds,
            order,
        })
    }
}

fn normalize_checkpoint_category(name: &str) -> &str {
    if name == "style" { "artist" } else { name }
}

#[derive(Debug, Clone)]
pub struct CaptionOptions {
    pub style: CaptionStyle,
    pub thresholds: HashMap<String, f64>,
    pub rating: bool,
    pub meta: MetaMode,
    pub resolution: ResolutionMode,
    pub prefix: Vec<String>,
    pub always_first: Vec<String>,
    pub override_artists: Option<Vec<String>>,
    pub undesired: HashSet<String>,
    pub replacements: HashMap<String, String>,
    pub separator: String,
}

impl Default for CaptionOptions {
    fn default() -> Self {
        Self {
            style: CaptionStyle::Anima,
            thresholds: HashMap::new(),
            rating: true,
            meta: MetaMode::Filtered,
            resolution: ResolutionMode::Size,
            prefix: Vec::new(),
            always_first: Vec::new(),
            override_artists: None,
            undesired: HashSet::new(),
            replacements: HashMap::new(),
            separator: ", ".to_owned(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct RenderedCaption {
    pub text: String,
    pub entries: Vec<String>,
    pub scored: HashMap<&'static str, Vec<(String, f32)>>,
}

/// User spelling -> Danbooru name: `"Simple Background "` -> `"simple_background"`.
pub fn normalize(tag: &str) -> String {
    tag.trim().to_lowercase().replace(' ', "_")
}

/// Danbooru name -> prompt spelling. Short tags (<= 3 chars) keep underscores (emoticons like `^_^`).
pub fn prompt_form(tag: &str) -> String {
    if tag.chars().count() > 3 {
        tag.replace('_', " ")
    } else {
        tag.to_owned()
    }
}

pub fn split_tag_list(text: &str) -> Vec<String> {
    text.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

/// Parse `"src1,dst1;src2,dst2"` (`\,` and `\;` escape literal commas/semicolons) into Danbooru name map.
pub fn parse_replacements(text: &str) -> std::result::Result<HashMap<String, String>, String> {
    let mut out = HashMap::new();
    if text.is_empty() {
        return Ok(out);
    }
    let escaped = text.replace("\\,", "\0c").replace("\\;", "\0s");
    for pair in escaped.split(';') {
        if pair.trim().is_empty() {
            continue;
        }
        let parts: Vec<&str> = pair.split(',').collect();
        if parts.len() != 2 {
            let pretty = pair.replace("\0c", ",").replace("\0s", ";");
            return Err(format!(
                "tag replacement must be 'source,target': {:?}",
                sanitize_caption_err_val(&pretty, 64)
            ));
        }
        let src = normalize(&parts[0].replace("\0c", ",").replace("\0s", ";"));
        let dst = normalize(&parts[1].replace("\0c", ",").replace("\0s", ";"));
        out.insert(src, dst);
    }
    Ok(out)
}

fn is_resolution_tag(tag: &str) -> bool {
    RESOLUTION_TAGS.contains(&tag)
}

fn is_visual_meta(tag: &str) -> bool {
    (!tag.is_empty() && VISUAL_META_TAGS.contains(&tag))
        || is_resolution_tag(tag)
        || (tag.ends_with("_(medium)") && !SOFTWARE_MEDIUM_TAGS.contains(&tag))
}

fn resolution_tags(width: usize, height: usize) -> Vec<&'static str> {
    let mut tags = Vec::new();
    if width <= 500 && height <= 500 {
        tags.push("lowres");
    }
    if width >= 1600 || height >= 1200 {
        tags.push("highres");
    }
    if width >= 3200 || height >= 2400 {
        tags.push("absurdres");
    }
    if width >= 10000 || height >= 10000 {
        tags.push("incredibly_absurdres");
    }
    tags
}

/// Exact match for Python regex `r"^\d+\+?(girl|boy|other)s?$"`.
fn is_count_tag(tag: &str) -> bool {
    let bytes = tag.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == 0 {
        return false;
    }
    if i < bytes.len() && bytes[i] == b'+' {
        i += 1;
    }
    let rest = &tag[i..];
    matches!(rest, "girl" | "girls" | "boy" | "boys" | "other" | "others")
}

/// `name_(series)` -> `[name, series]`; `name_(costume)_(series)` -> `[name_(costume), series]`.
fn expand_character(tag: &str) -> Vec<&str> {
    if !tag.ends_with(')') || !tag.contains('(') {
        return vec![tag];
    }
    let without_end = &tag[..tag.len() - 1];
    let Some((head, series)) = without_end.rsplit_once('(') else {
        return vec![tag];
    };
    let head = head.trim_end_matches('_');
    if !head.is_empty() && !series.is_empty() {
        vec![head, series]
    } else {
        vec![tag]
    }
}

fn dedupe_preserve_order(items: Vec<String>) -> Vec<String> {
    let mut seen = HashSet::with_capacity(items.len());
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        if seen.insert(item.clone()) {
            out.push(item);
        }
    }
    out
}

pub fn render_caption(
    vocab: &TaggerVocabulary,
    probs: &[f32],
    width: usize,
    height: usize,
    options: &CaptionOptions,
) -> RenderedCaption {
    let mut scored: HashMap<&'static str, Vec<(String, f32)>> = HashMap::with_capacity(6);
    for &cat in &CATEGORIES {
        scored.insert(cat, Vec::new());
    }

    for &cat in &CATEGORIES {
        if cat == "rating" {
            continue;
        }
        let th = options
            .thresholds
            .get(cat)
            .copied()
            .or_else(|| vocab.thresholds.get(cat).copied())
            .unwrap_or(0.35);
        if th > 1.0 {
            continue;
        }
        let th_f32 = th as f32;
        let range = vocab.slices[cat].clone();
        let slice = &probs[range.clone()];
        let mut hits: Vec<(usize, f32)> = slice
            .iter()
            .enumerate()
            .filter(|(_, p)| **p >= th_f32)
            .map(|(i, p)| (i, *p))
            .collect();
        // Rust's sort_by is stable, matching numpy's argsort(-p, kind="stable").
        hits.sort_by(|a, b| b.1.total_cmp(&a.1));
        let items = hits
            .into_iter()
            .map(|(i, p)| (vocab.tags[range.start + i].clone(), p))
            .collect();
        scored.insert(cat, items);
    }

    match options.meta {
        MetaMode::None => {
            scored.get_mut("meta").unwrap().clear();
        }
        MetaMode::Filtered => {
            scored
                .get_mut("meta")
                .unwrap()
                .retain(|(t, _)| is_visual_meta(t));
        }
        MetaMode::All => {}
    }

    if options.resolution != ResolutionMode::Predicted {
        let meta = scored.get_mut("meta").unwrap();
        meta.retain(|(t, _)| !is_resolution_tag(t));
        if options.resolution == ResolutionMode::Size && options.meta != MetaMode::None {
            let mut prefix_res: Vec<(String, f32)> = resolution_tags(width, height)
                .into_iter()
                .map(|t| (t.to_owned(), 1.0f32))
                .collect();
            prefix_res.append(meta);
            *meta = prefix_res;
        }
    }

    if let Some(ref artists) = options.override_artists {
        let items = artists.iter().map(|a| (a.clone(), 1.0f32)).collect();
        scored.insert("artist", items);
    }

    if options.rating {
        let range = vocab.slices["rating"].clone();
        let slice = &probs[range.clone()];
        if !slice.is_empty() {
            let mut best_idx = 0usize;
            let mut best_val = slice[0];
            for (i, &val) in slice.iter().enumerate().skip(1) {
                if val > best_val {
                    best_val = val;
                    best_idx = i;
                }
            }
            scored.insert(
                "rating",
                vec![(vocab.tags[range.start + best_idx].clone(), best_val)],
            );
        }
    }

    for &cat in &CATEGORIES {
        let items = scored.get_mut(cat).unwrap();
        let mut kept = Vec::with_capacity(items.len());
        for (t, p) in items.drain(..) {
            if options.undesired.contains(&t) {
                continue;
            }
            let replaced = options.replacements.get(&t).cloned().unwrap_or(t);
            if !replaced.is_empty() && !options.undesired.contains(&replaced) {
                kept.push((replaced, p));
            }
        }
        *items = kept;
    }

    let mut body = match options.style {
        CaptionStyle::Anima => build_anima(&scored, options.style),
        CaptionStyle::Sdxl => build_sdxl(&scored, vocab, options),
    };

    let mut combined = Vec::with_capacity(options.prefix.len() + body.len());
    combined.extend(options.prefix.iter().cloned());
    combined.append(&mut body);

    let entries: Vec<String> = dedupe_preserve_order(combined)
        .into_iter()
        .filter(|e| !options.undesired.contains(&normalize(e)))
        .collect();
    let text = entries.join(&options.separator);
    RenderedCaption {
        text,
        entries,
        scored,
    }
}

fn rating_entries(
    scored: &HashMap<&'static str, Vec<(String, f32)>>,
    style: CaptionStyle,
) -> Vec<String> {
    scored["rating"]
        .iter()
        .map(|(t, _)| {
            style
                .rating_word(t)
                .map(str::to_owned)
                .unwrap_or_else(|| prompt_form(t))
        })
        .collect()
}

fn build_anima(
    scored: &HashMap<&'static str, Vec<(String, f32)>>,
    style: CaptionStyle,
) -> Vec<String> {
    let mut counts = Vec::new();
    let mut rest = Vec::new();
    for (t, _) in &scored["general"] {
        if is_count_tag(t) {
            counts.push(prompt_form(t));
        } else {
            rest.push(prompt_form(t));
        }
    }
    let mut out = Vec::new();
    out.extend(scored["meta"].iter().map(|(t, _)| prompt_form(t)));
    out.extend(rating_entries(scored, style));
    out.extend(counts);
    out.extend(scored["character"].iter().map(|(t, _)| prompt_form(t)));
    out.extend(scored["copyright"].iter().map(|(t, _)| prompt_form(t)));
    out.extend(
        scored["artist"]
            .iter()
            .map(|(t, _)| format!("@{}", prompt_form(t))),
    );
    out.extend(rest);
    out
}

fn build_sdxl(
    scored: &HashMap<&'static str, Vec<(String, f32)>>,
    vocab: &TaggerVocabulary,
    options: &CaptionOptions,
) -> Vec<String> {
    let last = vocab.order.len();
    let mut general: Vec<&str> = scored["general"].iter().map(|(t, _)| t.as_str()).collect();
    general.sort_by_key(|t| vocab.order.get(*t).copied().unwrap_or(last));

    let mut entries = Vec::new();
    for (t, _) in &scored["character"] {
        for part in expand_character(t) {
            entries.push(prompt_form(part));
        }
    }
    entries.extend(scored["copyright"].iter().map(|(t, _)| prompt_form(t)));
    entries.extend(scored["artist"].iter().map(|(t, _)| prompt_form(t)));
    entries.extend(general.into_iter().map(prompt_form));
    entries.extend(scored["meta"].iter().map(|(t, _)| prompt_form(t)));
    entries.extend(rating_entries(scored, options.style));

    for raw in &options.always_first {
        let tag = prompt_form(&normalize(raw));
        if let Some(pos) = entries.iter().position(|e| e == &tag) {
            entries.remove(pos);
            entries.insert(0, tag);
        }
    }
    entries
}
