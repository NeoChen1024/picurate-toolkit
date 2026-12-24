use crate::ENGINE_NAME;
use crate::audio::{
    AudioDecodeError, AudioFrontendConfig, GemmaPreprocessedAudio, preprocess_gemma_audio_owned,
};
use crate::embeddinggemma2::EmbeddingGemma2TextModel;
use crate::embeddinggemma2_model::EmbeddingGemma2Model;
use crate::engine::{InputPart, InputSample, encode_siglip_samples};
use crate::error::{Error, ErrorKind, Result};
use crate::image::{
    AlphaPolicy, GEMMA_PATCH, GEMMA_POOLING, GEMMA_SOFT_TOKEN_BUDGETS, RgbImage, SIGLIP_PATCH,
    decode_image_with_policy, downscale_gemma_image, downscale_siglip_image,
    patchify_gemma_downscaled, peek_image_decode_info, preprocess_tagger_u8_chw,
};
use crate::model_dir::ModelDir;
use crate::ops::{l2_normalize_prefix_rows, l2_normalize_rows};
use crate::siglip2::Siglip2TextModel;
use crate::siglip2_image::Siglip2Model;
use crate::simd::{IsaChoice, active_isa, init_isa};
use crate::tagger::PixaiTaggerModel;
use crate::tagger_caption::{
    CATEGORIES as TAGGER_CATEGORIES, CaptionOptions, CaptionStyle, MetaMode, ResolutionMode,
    TaggerVocabulary, normalize as normalize_tag, parse_replacements, render_caption,
    split_tag_list,
};
use crate::tokenizer::{EmbeddingGemma2Tokenizer, Siglip2Tokenizer};
use axum::body::HttpBody as _;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine as _;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fmt;
use std::io::IsTerminal as _;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};
use tokio::net::TcpListener;
#[cfg(unix)]
use tokio::net::UnixListener;
use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore, oneshot, watch};
use tracing::{debug, error, info, warn};
use tracing_subscriber::EnvFilter;

pub const DEFAULT_MAX_BODY_BYTES: usize = 256 * 1024 * 1024;
pub const DEFAULT_MAX_DECODE_BUFFER_BYTES: usize = 1024 * 1024 * 1024;
pub const DEFAULT_SERVER_MAX_IMAGE_PIXELS: usize = 179_000_000;
pub const DEFAULT_MAX_QUEUE_DEPTH: usize = 64;
pub const DEFAULT_MAX_QUEUED_BYTES: usize = 256 * 1024 * 1024;
pub const DEFAULT_MAX_SAMPLES_PER_REQUEST: usize = 64;
pub const DEFAULT_QUEUE_WAIT_MS: u64 = 0;
pub const DEFAULT_REQUEST_TIMEOUT_MS: u64 = 30_000;
pub const DEFAULT_DRAIN_TIMEOUT_MS: u64 = 10_000;

/// 4 KiB unit for byte-budget semaphores so `u32` permit counts scale up to 16 TiB without overflow.
const BYTE_PERMIT_UNIT: usize = 4096;
/// Maximum time allowed to receive a complete HTTP/1.1 request head (and idle keep-alive gap).
const HEADER_READ_TIMEOUT: Duration = Duration::from_secs(15);
/// Maximum idle gap between HTTP request body frames before aborting a stalled upload (`SRV-04`).
const BODY_READ_IDLE_TIMEOUT: Duration = Duration::from_secs(30);
/// Grace window before enforcing `BODY_UPLOAD_MIN_BYTES_PER_SEC` on streaming uploads (`SH-05`).
const BODY_UPLOAD_BASE_GRACE: Duration = Duration::from_secs(30);
/// Minimum sustained upload transfer rate required past `BODY_UPLOAD_BASE_GRACE` (`SH-05`).
const BODY_UPLOAD_MIN_BYTES_PER_SEC: usize = 256 * 1024;
/// Maximum packed tokens executed in a single text or mixed forward sub-batch (`SRV-02`, `SS-02`).
const MAX_TEXT_SUBBATCH_TOKENS: usize = 8192;
/// Hard ceiling on diagnostic error strings emitted to logs or JSON error payloads (`SH-08`).
const MAX_API_ERROR_MESSAGE_CHARS: usize = 512;

const HEADER_X_REQUEST_ID: HeaderName = HeaderName::from_static("x-request-id");
const HEADER_SERVER_TIMING: HeaderName = HeaderName::from_static("server-timing");

const HIST_BOUNDS_MICROS: [u64; 12] = [
    5_000, 10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, 2_500_000, 5_000_000,
    10_000_000, 30_000_000,
];
const HIST_BOUNDS_LABELS: [&str; 12] = [
    "0.005", "0.01", "0.025", "0.05", "0.1", "0.25", "0.5", "1", "2.5", "5", "10", "30",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LogFormat {
    #[default]
    Text,
    Json,
}

impl LogFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Json => "json",
        }
    }
}

impl fmt::Display for LogFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for LogFormat {
    type Err = String;

    fn from_str(raw: &str) -> std::result::Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "text" => Ok(Self::Text),
            "json" => Ok(Self::Json),
            other => Err(format!(
                "unsupported --log-format {other:?}; expected text or json"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LogLevel {
    Error,
    Warn,
    #[default]
    Info,
    Debug,
}

impl LogLevel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::Warn => "warn",
            Self::Info => "info",
            Self::Debug => "debug",
        }
    }
}

impl fmt::Display for LogLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for LogLevel {
    type Err = String;

    fn from_str(raw: &str) -> std::result::Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "error" => Ok(Self::Error),
            "warn" | "warning" => Ok(Self::Warn),
            "info" => Ok(Self::Info),
            "debug" => Ok(Self::Debug),
            other => Err(format!(
                "unsupported --log-level {other:?}; expected error, warn, info, or debug"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LogTimestamps {
    #[default]
    Auto,
    On,
    Off,
}

impl LogTimestamps {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::On => "on",
            Self::Off => "off",
        }
    }
}

impl fmt::Display for LogTimestamps {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for LogTimestamps {
    type Err = String;

    fn from_str(raw: &str) -> std::result::Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "on" | "true" => Ok(Self::On),
            "off" | "false" => Ok(Self::Off),
            other => Err(format!(
                "unsupported --log-timestamps {other:?}; expected auto, on, or off"
            )),
        }
    }
}

fn init_server_logging(format: LogFormat, level: LogLevel, timestamps: LogTimestamps) {
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new(format!("picurate_cpu={},warn", level.as_str())));
    let show_ts = match timestamps {
        LogTimestamps::On => true,
        LogTimestamps::Off => false,
        LogTimestamps::Auto => match format {
            LogFormat::Json => true,
            LogFormat::Text => std::env::var_os("JOURNAL_STREAM").is_none(),
        },
    };
    let ansi = format == LogFormat::Text && std::io::stderr().is_terminal();

    match (format, show_ts) {
        (LogFormat::Text, true) => {
            let _ = tracing_subscriber::fmt()
                .with_writer(std::io::stderr)
                .with_env_filter(filter)
                .with_target(false)
                .with_ansi(ansi)
                .try_init();
        }
        (LogFormat::Text, false) => {
            let _ = tracing_subscriber::fmt()
                .with_writer(std::io::stderr)
                .with_env_filter(filter)
                .with_target(false)
                .with_ansi(ansi)
                .without_time()
                .try_init();
        }
        (LogFormat::Json, true) => {
            let _ = tracing_subscriber::fmt()
                .with_writer(std::io::stderr)
                .with_env_filter(filter)
                .with_target(false)
                .json()
                .flatten_event(true)
                .try_init();
        }
        (LogFormat::Json, false) => {
            let _ = tracing_subscriber::fmt()
                .with_writer(std::io::stderr)
                .with_env_filter(filter)
                .with_target(false)
                .json()
                .flatten_event(true)
                .without_time()
                .try_init();
        }
    }
}

#[inline]
fn round2(val: f64) -> f64 {
    (val * 100.0).round() / 100.0
}

#[inline]
fn round1(val: f64) -> f64 {
    (val * 10.0).round() / 10.0
}

fn sanitize_client_request_id(headers: &HeaderMap) -> Option<String> {
    let raw = headers.get(&HEADER_X_REQUEST_ID)?.to_str().ok()?.trim();
    if raw.is_empty() || raw.len() > 128 {
        return None;
    }
    if raw.bytes().all(|b| b.is_ascii_graphic()) {
        Some(raw.to_owned())
    } else {
        None
    }
}

/// Escape control characters and cap client-controlled identifiers before embedding in error messages (`SRV-15`).
fn sanitize_for_message(raw: &str, max_chars: usize) -> String {
    let mut out = String::new();
    let mut count = 0usize;
    for ch in raw.chars() {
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
        count += 1;
    }
    out
}

fn panic_payload_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unexpected worker panic".to_owned()
    }
}

fn attach_request_id(resp: &mut Response, req_id: &str) {
    if let Ok(val) = HeaderValue::from_str(req_id) {
        resp.headers_mut().insert(HEADER_X_REQUEST_ID, val);
    }
}

fn attach_server_timing(
    resp: &mut Response,
    decode_ms: f64,
    queue_ms: f64,
    compute_ms: f64,
    total_ms: f64,
) {
    let header_str = format!(
        "decode;dur={decode_ms:.2}, queue;dur={queue_ms:.2}, compute;dur={compute_ms:.2}, total;dur={total_ms:.2}"
    );
    if let Ok(val) = HeaderValue::from_str(&header_str) {
        resp.headers_mut().insert(HEADER_SERVER_TIMING, val);
    }
}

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

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub embeddinggemma_dir: Option<PathBuf>,
    pub siglip2_dir: Option<PathBuf>,
    pub tagger_dir: Option<PathBuf>,
    pub host: String,
    pub port: u16,
    pub unix_socket: Option<PathBuf>,
    pub siglip_seq_len: usize,
    pub threads: usize,
    pub worker_groups: usize,
    pub decode_threads: usize,
    pub isa: IsaChoice,
    pub max_batch_size: usize,
    pub batch_window_ms: u64,
    pub max_body_bytes: usize,
    pub max_ingress_bytes: usize,
    pub max_decode_buffer_bytes: usize,
    pub max_connections: usize,
    pub max_image_pixels: usize,
    pub max_audio_seconds: f32,
    pub max_queue_depth: usize,
    pub max_queued_bytes: usize,
    pub max_samples_per_request: usize,
    pub queue_wait_ms: u64,
    pub request_timeout_ms: u64,
    pub drain_timeout_ms: u64,
    pub log_format: LogFormat,
    pub log_level: LogLevel,
    pub log_timestamps: LogTimestamps,
    pub slow_request_ms: u64,
    pub stats_interval_secs: u64,
}

struct LoadedGemma {
    dir: ModelDir,
    tokenizer: EmbeddingGemma2Tokenizer,
    text: EmbeddingGemma2TextModel,
    full: Option<EmbeddingGemma2Model>,
}

struct LoadedSiglip {
    dir: ModelDir,
    tokenizer: Siglip2Tokenizer,
    text: Siglip2TextModel,
    full: Option<Siglip2Model>,
}

struct LoadedTagger {
    dir: ModelDir,
    model: PixaiTaggerModel,
    tag_names: Vec<String>,
    tag_categories: Vec<String>,
    rating_indices: Vec<usize>,
    vocab: TaggerVocabulary,
    vocab_json: Value,
}

struct ModelSet {
    gemma: Option<LoadedGemma>,
    siglip: Option<LoadedSiglip>,
    tagger: Option<LoadedTagger>,
    siglip_seq_len: usize,
}

impl ModelSet {
    fn loaded_model_kinds(&self) -> Vec<ModelKind> {
        let mut out = Vec::with_capacity(3);
        if self.gemma.is_some() {
            out.push(ModelKind::EmbeddingGemma2);
        }
        if self.siglip.is_some() {
            out.push(ModelKind::Siglip2);
        }
        if self.tagger.is_some() {
            out.push(ModelKind::PixaiTagger);
        }
        out
    }

    fn loaded_model_ids(&self) -> Vec<&'static str> {
        self.loaded_model_kinds()
            .into_iter()
            .map(ModelKind::id)
            .collect()
    }

    fn loaded_embedding_model_ids(&self) -> Vec<&'static str> {
        let mut out = Vec::with_capacity(2);
        if self.gemma.is_some() {
            out.push(ModelKind::EmbeddingGemma2.id());
        }
        if self.siglip.is_some() {
            out.push(ModelKind::Siglip2.id());
        }
        out
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModelKind {
    EmbeddingGemma2,
    Siglip2,
    PixaiTagger,
}

impl ModelKind {
    fn id(self) -> &'static str {
        match self {
            Self::EmbeddingGemma2 => "embeddinggemma-2",
            Self::Siglip2 => "siglip2-so400m-patch16-naflex",
            Self::PixaiTagger => "pixai-tagger-v1.0",
        }
    }

    fn short_name(self) -> &'static str {
        match self {
            Self::EmbeddingGemma2 => "eg2",
            Self::Siglip2 => "siglip2",
            Self::PixaiTagger => "tagger",
        }
    }

    fn index(self) -> usize {
        match self {
            Self::EmbeddingGemma2 => 0,
            Self::Siglip2 => 1,
            Self::PixaiTagger => 2,
        }
    }

    fn from_id(id: &str) -> Option<Self> {
        match id {
            "embeddinggemma-2" => Some(Self::EmbeddingGemma2),
            "siglip2-so400m-patch16-naflex" => Some(Self::Siglip2),
            "pixai-tagger-v1.0" => Some(Self::PixaiTagger),
            _ => None,
        }
    }

    fn default_dimensions(self) -> usize {
        match self {
            Self::EmbeddingGemma2 => 768,
            Self::Siglip2 => 1152,
            Self::PixaiTagger => 0,
        }
    }

    fn allows_dimensions(self, dimensions: usize) -> bool {
        match self {
            Self::EmbeddingGemma2 => GEMMA_DIMENSIONS.contains(&dimensions),
            Self::Siglip2 => SIGLIP_DIMENSIONS.contains(&dimensions),
            Self::PixaiTagger => false,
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
            .replace(['_', '-'], " ")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RequestKind {
    Text,
    Image,
    Audio,
    Multimodal,
}

impl RequestKind {
    const ALL: [Self; 4] = [Self::Text, Self::Image, Self::Audio, Self::Multimodal];

    fn as_str(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Image => "image",
            Self::Audio => "audio",
            Self::Multimodal => "mm",
        }
    }

    fn metric_label(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Image => "image",
            Self::Audio => "audio",
            Self::Multimodal => "multimodal",
        }
    }

    fn index(self) -> usize {
        match self {
            Self::Text => 0,
            Self::Image => 1,
            Self::Audio => 2,
            Self::Multimodal => 3,
        }
    }
}

#[inline]
fn model_kind_slot(model: ModelKind, kind: RequestKind) -> usize {
    model.index() * 4 + kind.index()
}

struct ParsedRequest {
    model: ModelKind,
    samples: Vec<InputSample>,
    sample_token_counts: Vec<usize>,
    dimensions: usize,
    encoding_format: EncodingFormat,
    normalize: bool,
    prompt: Option<String>,
    max_soft_tokens: usize,
}

impl ParsedRequest {
    fn has_images(&self) -> bool {
        self.samples.iter().any(InputSample::has_image)
    }

    fn has_audios(&self) -> bool {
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

struct ComputedEmbeddings {
    model_id: &'static str,
    vectors: Vec<f32>,
    count: usize,
    dimensions: usize,
    prompt_tokens: usize,
    encoding_format: EncodingFormat,
    worker_group: usize,
    batch_samples: usize,
    queue_micros: u64,
    compute_micros: u64,
}

struct LatencyHistogram {
    buckets: [AtomicU64; 13],
    sum_micros: AtomicU64,
    count: AtomicU64,
}

impl Default for LatencyHistogram {
    fn default() -> Self {
        Self {
            buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            sum_micros: AtomicU64::new(0),
            count: AtomicU64::new(0),
        }
    }
}

impl LatencyHistogram {
    fn observe_micros(&self, micros: u64) {
        let mut idx = HIST_BOUNDS_MICROS.len();
        for (i, &bound) in HIST_BOUNDS_MICROS.iter().enumerate() {
            if micros <= bound {
                idx = i;
                break;
            }
        }
        self.buckets[idx].fetch_add(1, Ordering::Relaxed);
        self.sum_micros.fetch_add(micros, Ordering::Relaxed);
        self.count.fetch_add(1, Ordering::Relaxed);
    }

    fn render_prometheus(&self, out: &mut String, metric_name: &str) {
        use std::fmt::Write as _;
        let _ = writeln!(out, "# TYPE {metric_name} histogram");
        let mut cumulative = 0u64;
        for (i, label) in HIST_BOUNDS_LABELS.iter().enumerate() {
            cumulative += self.buckets[i].load(Ordering::Relaxed);
            let _ = writeln!(out, "{metric_name}_bucket{{le=\"{label}\"}} {cumulative}");
        }
        cumulative += self.buckets[HIST_BOUNDS_MICROS.len()].load(Ordering::Relaxed);
        let _ = writeln!(out, "{metric_name}_bucket{{le=\"+Inf\"}} {cumulative}");
        let sum_secs = self.sum_micros.load(Ordering::Relaxed) as f64 / 1_000_000.0;
        let _ = writeln!(out, "{metric_name}_sum {sum_secs:.6}");
        let _ = writeln!(
            out,
            "{metric_name}_count {}",
            self.count.load(Ordering::Relaxed)
        );
    }
}

struct ServerMetrics {
    next_req_id: AtomicU64,
    queued_requests: AtomicUsize,
    queue_depth_peak: AtomicUsize,
    queued_bytes: AtomicUsize,
    ingress_bytes: AtomicUsize,
    ingress_bytes_peak: AtomicUsize,
    decode_bytes: AtomicUsize,
    decode_bytes_peak: AtomicUsize,
    active_connections: AtomicUsize,
    in_flight_requests: AtomicUsize,
    active_compute_jobs: AtomicUsize,
    requests_ok: AtomicU64,
    requests_bad_request: AtomicU64,
    requests_overloaded: AtomicU64,
    requests_timed_out: AtomicU64,
    requests_cancelled: AtomicU64,
    requests_internal_error: AtomicU64,
    images_downscaled: AtomicU64,
    audios_preprocessed: AtomicU64,
    total_samples: AtomicU64,
    total_tokens: AtomicU64,
    requests_by_model_kind: [AtomicU64; 12],
    samples_by_model_kind: [AtomicU64; 12],
    tokens_by_model_kind: [AtomicU64; 12],
    request_duration_hist: LatencyHistogram,
    compute_duration_hist: LatencyHistogram,
}

impl Default for ServerMetrics {
    fn default() -> Self {
        Self {
            next_req_id: AtomicU64::new(0),
            queued_requests: AtomicUsize::new(0),
            queue_depth_peak: AtomicUsize::new(0),
            queued_bytes: AtomicUsize::new(0),
            ingress_bytes: AtomicUsize::new(0),
            ingress_bytes_peak: AtomicUsize::new(0),
            decode_bytes: AtomicUsize::new(0),
            decode_bytes_peak: AtomicUsize::new(0),
            active_connections: AtomicUsize::new(0),
            in_flight_requests: AtomicUsize::new(0),
            active_compute_jobs: AtomicUsize::new(0),
            requests_ok: AtomicU64::new(0),
            requests_bad_request: AtomicU64::new(0),
            requests_overloaded: AtomicU64::new(0),
            requests_timed_out: AtomicU64::new(0),
            requests_cancelled: AtomicU64::new(0),
            requests_internal_error: AtomicU64::new(0),
            images_downscaled: AtomicU64::new(0),
            audios_preprocessed: AtomicU64::new(0),
            total_samples: AtomicU64::new(0),
            total_tokens: AtomicU64::new(0),
            requests_by_model_kind: std::array::from_fn(|_| AtomicU64::new(0)),
            samples_by_model_kind: std::array::from_fn(|_| AtomicU64::new(0)),
            tokens_by_model_kind: std::array::from_fn(|_| AtomicU64::new(0)),
            request_duration_hist: LatencyHistogram::default(),
            compute_duration_hist: LatencyHistogram::default(),
        }
    }
}

impl ServerMetrics {
    /// Single unified status-to-counter mapping across all endpoints and stages (`SRV-14`).
    fn record_error_status(&self, status: StatusCode) {
        match status {
            StatusCode::TOO_MANY_REQUESTS => {
                self.requests_overloaded.fetch_add(1, Ordering::Relaxed);
            }
            StatusCode::GATEWAY_TIMEOUT | StatusCode::REQUEST_TIMEOUT => {
                self.requests_timed_out.fetch_add(1, Ordering::Relaxed);
            }
            s if s.is_client_error() => {
                self.requests_bad_request.fetch_add(1, Ordering::Relaxed);
            }
            _ => {
                self.requests_internal_error.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

struct InFlightGuard {
    state: Arc<AppState>,
}

impl InFlightGuard {
    fn enter(state: Arc<AppState>) -> Self {
        state
            .metrics
            .in_flight_requests
            .fetch_add(1, Ordering::AcqRel);
        Self { state }
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        let prev = self
            .state
            .metrics
            .in_flight_requests
            .fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            self.state.drain_notify.notify_waiters();
        }
    }
}

struct ActiveComputeGuard {
    state: Arc<AppState>,
}

impl ActiveComputeGuard {
    fn enter(state: Arc<AppState>) -> Self {
        state
            .metrics
            .active_compute_jobs
            .fetch_add(1, Ordering::AcqRel);
        Self { state }
    }
}

impl Drop for ActiveComputeGuard {
    fn drop(&mut self) {
        let prev = self
            .state
            .metrics
            .active_compute_jobs
            .fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            self.state.drain_notify.notify_waiters();
        }
    }
}

struct QueueTicket {
    _depth_permit: OwnedSemaphorePermit,
    _byte_permit: OwnedSemaphorePermit,
    metrics: Arc<ServerMetrics>,
    tracked_bytes: usize,
}

impl QueueTicket {
    fn new(
        depth_permit: OwnedSemaphorePermit,
        byte_permit: OwnedSemaphorePermit,
        metrics: Arc<ServerMetrics>,
        tracked_bytes: usize,
    ) -> Self {
        let new_q = metrics.queued_requests.fetch_add(1, Ordering::Relaxed) + 1;
        metrics.queue_depth_peak.fetch_max(new_q, Ordering::Relaxed);
        metrics
            .queued_bytes
            .fetch_add(tracked_bytes, Ordering::Relaxed);
        Self {
            _depth_permit: depth_permit,
            _byte_permit: byte_permit,
            metrics,
            tracked_bytes,
        }
    }
}

impl Drop for QueueTicket {
    fn drop(&mut self) {
        self.metrics.queued_requests.fetch_sub(1, Ordering::Relaxed);
        self.metrics
            .queued_bytes
            .fetch_sub(self.tracked_bytes, Ordering::Relaxed);
    }
}

struct DecodeBufferGuard {
    _permit: OwnedSemaphorePermit,
    metrics: Arc<ServerMetrics>,
    tracked_bytes: usize,
}

impl DecodeBufferGuard {
    fn new(
        permit: OwnedSemaphorePermit,
        metrics: Arc<ServerMetrics>,
        tracked_bytes: usize,
    ) -> Self {
        let new_dec = metrics
            .decode_bytes
            .fetch_add(tracked_bytes, Ordering::Relaxed)
            + tracked_bytes;
        metrics
            .decode_bytes_peak
            .fetch_max(new_dec, Ordering::Relaxed);
        Self {
            _permit: permit,
            metrics,
            tracked_bytes,
        }
    }
}

impl Drop for DecodeBufferGuard {
    fn drop(&mut self) {
        self.metrics
            .decode_bytes
            .fetch_sub(self.tracked_bytes, Ordering::Relaxed);
    }
}

/// Non-blocking per-frame ingress memory guard (`SH-01`, `SH-02`, `SH-03`).
/// Supports splitting per-item shares into Stage-1 decode tasks so encoded media payloads stay
/// charged to `ingress_bytes_sem` and `metrics.ingress_bytes` until decoded or dropped.
struct IngressGuard {
    permit: OwnedSemaphorePermit,
    metrics: Arc<ServerMetrics>,
    tracked_units: u32,
}

impl IngressGuard {
    fn try_acquire(state: &AppState, units: u32) -> std::result::Result<Self, ApiError> {
        let units = units.max(1);
        let permit = state
            .ingress_bytes_sem
            .clone()
            .try_acquire_many_owned(units)
            .map_err(|_| {
                ApiError::overloaded("server ingress memory budget reached; retry shortly")
            })?;
        let added_bytes = (units as usize).saturating_mul(BYTE_PERMIT_UNIT);
        let new_ing = state
            .metrics
            .ingress_bytes
            .fetch_add(added_bytes, Ordering::Relaxed)
            + added_bytes;
        state
            .metrics
            .ingress_bytes_peak
            .fetch_max(new_ing, Ordering::Relaxed);
        Ok(Self {
            permit,
            metrics: state.metrics.clone(),
            tracked_units: units,
        })
    }

    fn try_grow_to_bytes(
        &mut self,
        state: &AppState,
        bytes: usize,
    ) -> std::result::Result<(), ApiError> {
        let needed_units = bytes_to_permits(bytes.max(BYTE_PERMIT_UNIT));
        if needed_units <= self.tracked_units {
            return Ok(());
        }
        let delta = needed_units - self.tracked_units;
        let extra = state
            .ingress_bytes_sem
            .clone()
            .try_acquire_many_owned(delta)
            .map_err(|_| {
                ApiError::overloaded("server ingress memory budget reached; retry shortly")
            })?;
        self.permit.merge(extra);
        self.tracked_units = needed_units;
        let added_bytes = (delta as usize).saturating_mul(BYTE_PERMIT_UNIT);
        let new_ing = self
            .metrics
            .ingress_bytes
            .fetch_add(added_bytes, Ordering::Relaxed)
            + added_bytes;
        self.metrics
            .ingress_bytes_peak
            .fetch_max(new_ing, Ordering::Relaxed);
        Ok(())
    }

    fn split_for_bytes(&mut self, bytes: usize) -> Option<Self> {
        let take = bytes_to_permits(bytes.max(BYTE_PERMIT_UNIT)).min(self.tracked_units);
        if take == 0 {
            return None;
        }
        let sub_permit = self.permit.split(take as usize)?;
        self.tracked_units -= take;
        Some(Self {
            permit: sub_permit,
            metrics: self.metrics.clone(),
            tracked_units: take,
        })
    }
}

impl Drop for IngressGuard {
    fn drop(&mut self) {
        if self.tracked_units > 0 {
            let sub_bytes = (self.tracked_units as usize).saturating_mul(BYTE_PERMIT_UNIT);
            self.metrics
                .ingress_bytes
                .fetch_sub(sub_bytes, Ordering::Relaxed);
        }
    }
}

struct ActiveConnectionGuard {
    _permit: OwnedSemaphorePermit,
    metrics: Arc<ServerMetrics>,
}

impl ActiveConnectionGuard {
    fn new(permit: OwnedSemaphorePermit, metrics: Arc<ServerMetrics>) -> Self {
        metrics.active_connections.fetch_add(1, Ordering::Relaxed);
        Self {
            _permit: permit,
            metrics,
        }
    }
}

impl Drop for ActiveConnectionGuard {
    fn drop(&mut self) {
        self.metrics
            .active_connections
            .fetch_sub(1, Ordering::Relaxed);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TagEncodingFormat {
    Sparse,
    ProbsBase64,
    Caption,
}

struct TagImageItem {
    encoded: Vec<u8>,
    chw_u8: Option<Vec<u8>>,
    width: usize,
    height: usize,
    format: &'static str,
}

struct ParsedTagRequest {
    items: Vec<TagImageItem>,
    score_floor: f32,
    encoding_format: TagEncodingFormat,
    caption_options: Option<CaptionOptions>,
    include_scored: bool,
}

struct ComputedTags {
    precision: String,
    items: Vec<(usize, usize, &'static str)>,
    probs: Vec<f32>,
    num_classes: usize,
    prompt_tokens: usize,
    score_floor: f32,
    encoding_format: TagEncodingFormat,
    caption_options: Option<CaptionOptions>,
    include_scored: bool,
    worker_group: usize,
    batch_samples: usize,
    queue_micros: u64,
    compute_micros: u64,
}

/// Pre-tokenized, validated text-only request ready for bounded sub-batching and micro-batch coalescing.
enum TokenizedTextPayload {
    Gemma {
        /// Token IDs per sample (`samples.len()` entries, each `1..=max_length` tokens, no media placeholders).
        sample_ids: Vec<Vec<u32>>,
    },
    Siglip {
        /// Fixed-context (`context` tokens per sample) flat token IDs and non-pad counts per sample.
        token_ids: Vec<u32>,
        context: usize,
        non_pad_counts: Vec<usize>,
    },
}

impl TokenizedTextPayload {
    fn sample_count(&self) -> usize {
        match self {
            Self::Gemma { sample_ids } => sample_ids.len(),
            Self::Siglip { non_pad_counts, .. } => non_pad_counts.len(),
        }
    }

    fn sample_tokens(&self, idx: usize) -> usize {
        match self {
            Self::Gemma { sample_ids } => sample_ids[idx].len(),
            Self::Siglip { context, .. } => *context,
        }
    }

    fn total_tokens(&self) -> usize {
        match self {
            Self::Gemma { sample_ids } => sample_ids.iter().map(Vec::len).sum(),
            Self::Siglip { non_pad_counts, .. } => non_pad_counts.iter().sum(),
        }
    }

    fn byte_footprint(&self) -> usize {
        match self {
            Self::Gemma { sample_ids } => sample_ids
                .iter()
                .map(|v| v.len().saturating_mul(size_of::<u32>()) + 64)
                .sum(),
            Self::Siglip { token_ids, .. } => {
                token_ids.len().saturating_mul(size_of::<u32>()) + 128
            }
        }
    }
}

struct PendingTextRequest {
    req_id: String,
    model: ModelKind,
    payload: TokenizedTextPayload,
    dimensions: usize,
    encoding_format: EncodingFormat,
    normalize: bool,
    next_idx: usize,
    vectors: Vec<f32>,
    prompt_tokens: usize,
    compute_micros: u64,
    first_queue_micros: Option<u64>,
    last_batch_samples: usize,
    enqueued_at: Instant,
    deadline: Option<Instant>,
    abandoned_flag: Arc<AtomicBool>,
    _ticket: QueueTicket,
    response: oneshot::Sender<std::result::Result<ComputedEmbeddings, ApiError>>,
}

impl PendingTextRequest {
    fn remaining_samples(&self) -> usize {
        self.payload.sample_count().saturating_sub(self.next_idx)
    }

    fn is_single_coalesceable_batch(&self, max_batch_size: usize) -> bool {
        self.next_idx == 0
            && self.payload.sample_count() < max_batch_size
            && self.payload.total_tokens() <= MAX_TEXT_SUBBATCH_TOKENS
    }
}

/// Incremental state for a single EmbeddingGemma 2 multimodal sample with many media parts (`SRV-17`),
/// allowing vision and audio towers to execute in bounded preemptible sub-batches before text fusion.
struct LargeGemmaSampleState {
    input_ids: Vec<u32>,
    downscaled_images: Vec<RgbImage>,
    next_image: usize,
    vision_soft_tokens: Vec<f32>,
    preprocessed_audios: Vec<GemmaPreprocessedAudio>,
    next_audio: usize,
    audio_soft_tokens: Vec<f32>,
}

struct PendingHeavyRequest {
    req_id: String,
    request: ParsedRequest,
    next_idx: usize,
    large_sample: Option<Box<LargeGemmaSampleState>>,
    all_vectors: Vec<f32>,
    total_tokens: usize,
    compute_micros: u64,
    first_queue_micros: Option<u64>,
    enqueued_at: Instant,
    deadline: Option<Instant>,
    abandoned_flag: Arc<AtomicBool>,
    _ticket: QueueTicket,
    response: oneshot::Sender<std::result::Result<ComputedEmbeddings, ApiError>>,
}

struct PendingTagRequest {
    req_id: String,
    request: ParsedTagRequest,
    item_meta: Vec<(usize, usize, &'static str)>,
    next_idx: usize,
    all_probs: Vec<f32>,
    compute_micros: u64,
    first_queue_micros: Option<u64>,
    enqueued_at: Instant,
    deadline: Option<Instant>,
    abandoned_flag: Arc<AtomicBool>,
    _ticket: QueueTicket,
    response: oneshot::Sender<std::result::Result<ComputedTags, ApiError>>,
}

enum WorkItem {
    Text(ModelKind, PendingTextRequest),
    Heavy(PendingHeavyRequest),
    Tag(PendingTagRequest),
}

#[derive(Default)]
struct QueueInner {
    gemma_text: VecDeque<PendingTextRequest>,
    siglip_text: VecDeque<PendingTextRequest>,
    gemma_heavy: VecDeque<PendingHeavyRequest>,
    siglip_heavy: VecDeque<PendingHeavyRequest>,
    tagger_heavy: VecDeque<PendingTagRequest>,
    consecutive_text_turns: usize,
    prefer_siglip_text: bool,
    heavy_rr: usize,
    closed: bool,
}

fn check_live_text(pending: PendingTextRequest) -> Option<PendingTextRequest> {
    let closed = pending.response.is_closed();
    if pending.abandoned_flag.load(Ordering::Acquire) || closed {
        return None;
    }
    if pending.deadline.is_some_and(|dl| Instant::now() >= dl) {
        let _ = pending
            .response
            .send(Err(ApiError::gateway_timeout("request timed out in queue")));
        return None;
    }
    Some(pending)
}

fn check_live_heavy(pending: PendingHeavyRequest) -> Option<PendingHeavyRequest> {
    let closed = pending.response.is_closed();
    if pending.abandoned_flag.load(Ordering::Acquire) || closed {
        return None;
    }
    if pending.deadline.is_some_and(|dl| Instant::now() >= dl) {
        let _ = pending
            .response
            .send(Err(ApiError::gateway_timeout("request timed out in queue")));
        return None;
    }
    Some(pending)
}

fn check_live_tag(pending: PendingTagRequest) -> Option<PendingTagRequest> {
    let closed = pending.response.is_closed();
    if pending.abandoned_flag.load(Ordering::Acquire) || closed {
        return None;
    }
    if pending.deadline.is_some_and(|dl| Instant::now() >= dl) {
        let _ = pending
            .response
            .send(Err(ApiError::gateway_timeout("request timed out in queue")));
        return None;
    }
    Some(pending)
}

impl QueueInner {
    fn has_any(&self) -> bool {
        !self.gemma_text.is_empty()
            || !self.siglip_text.is_empty()
            || !self.gemma_heavy.is_empty()
            || !self.siglip_heavy.is_empty()
            || !self.tagger_heavy.is_empty()
    }

    fn pop_live_text(q: &mut VecDeque<PendingTextRequest>) -> Option<PendingTextRequest> {
        while let Some(req) = q.pop_front() {
            if let Some(live) = check_live_text(req) {
                return Some(live);
            }
        }
        None
    }

    fn pop_live_heavy(q: &mut VecDeque<PendingHeavyRequest>) -> Option<PendingHeavyRequest> {
        while let Some(req) = q.pop_front() {
            if let Some(live) = check_live_heavy(req) {
                return Some(live);
            }
        }
        None
    }

    fn pop_live_tag(q: &mut VecDeque<PendingTagRequest>) -> Option<PendingTagRequest> {
        while let Some(req) = q.pop_front() {
            if let Some(live) = check_live_tag(req) {
                return Some(live);
            }
        }
        None
    }

    fn pop_text(&mut self) -> Option<WorkItem> {
        let order = if self.prefer_siglip_text {
            [ModelKind::Siglip2, ModelKind::EmbeddingGemma2]
        } else {
            [ModelKind::EmbeddingGemma2, ModelKind::Siglip2]
        };
        for kind in order {
            let q = match kind {
                ModelKind::EmbeddingGemma2 => &mut self.gemma_text,
                ModelKind::Siglip2 => &mut self.siglip_text,
                ModelKind::PixaiTagger => unreachable!(),
            };
            if let Some(live) = Self::pop_live_text(q) {
                self.prefer_siglip_text = kind == ModelKind::EmbeddingGemma2;
                self.consecutive_text_turns += 1;
                return Some(WorkItem::Text(kind, live));
            }
        }
        None
    }

    fn pop_heavy(&mut self) -> Option<WorkItem> {
        let start = self.heavy_rr % 3;
        for step in 0..3 {
            let slot = (start + step) % 3;
            match slot {
                0 => {
                    if let Some(live) = Self::pop_live_heavy(&mut self.gemma_heavy) {
                        self.heavy_rr = 1;
                        self.consecutive_text_turns = 0;
                        return Some(WorkItem::Heavy(live));
                    }
                }
                1 => {
                    if let Some(live) = Self::pop_live_heavy(&mut self.siglip_heavy) {
                        self.heavy_rr = 2;
                        self.consecutive_text_turns = 0;
                        return Some(WorkItem::Heavy(live));
                    }
                }
                _ => {
                    if let Some(live) = Self::pop_live_tag(&mut self.tagger_heavy) {
                        self.heavy_rr = 0;
                        self.consecutive_text_turns = 0;
                        return Some(WorkItem::Tag(live));
                    }
                }
            }
        }
        None
    }
}

struct SharedWorkQueue {
    inner: StdMutex<QueueInner>,
    work_notify: Notify,
    text_coal_notify: Notify,
}

impl SharedWorkQueue {
    fn new() -> Self {
        Self {
            inner: StdMutex::new(QueueInner::default()),
            work_notify: Notify::new(),
            text_coal_notify: Notify::new(),
        }
    }

    fn enqueue_text(&self, pending: PendingTextRequest) -> bool {
        {
            let mut inner = self.inner.lock().expect("work queue lock");
            if inner.closed {
                return false;
            }
            match pending.model {
                ModelKind::EmbeddingGemma2 => inner.gemma_text.push_back(pending),
                ModelKind::Siglip2 => inner.siglip_text.push_back(pending),
                ModelKind::PixaiTagger => unreachable!(),
            }
        }
        self.text_coal_notify.notify_waiters();
        self.work_notify.notify_one();
        true
    }

    fn requeue_text_back(&self, pending: PendingTextRequest) {
        let pushed = {
            let mut inner = self.inner.lock().expect("work queue lock");
            if inner.closed {
                let _ = pending.response.send(Err(ApiError::drain_timeout()));
                false
            } else {
                match pending.model {
                    ModelKind::EmbeddingGemma2 => inner.gemma_text.push_back(pending),
                    ModelKind::Siglip2 => inner.siglip_text.push_back(pending),
                    ModelKind::PixaiTagger => unreachable!(),
                }
                true
            }
        };
        if pushed {
            self.work_notify.notify_one();
        }
    }

    fn enqueue_heavy(&self, pending: PendingHeavyRequest) -> bool {
        {
            let mut inner = self.inner.lock().expect("work queue lock");
            if inner.closed {
                return false;
            }
            match pending.request.model {
                ModelKind::EmbeddingGemma2 => inner.gemma_heavy.push_back(pending),
                ModelKind::Siglip2 => inner.siglip_heavy.push_back(pending),
                ModelKind::PixaiTagger => unreachable!(),
            }
        }
        self.work_notify.notify_one();
        true
    }

    fn requeue_heavy_back(&self, pending: PendingHeavyRequest) {
        let pushed = {
            let mut inner = self.inner.lock().expect("work queue lock");
            if inner.closed {
                let _ = pending.response.send(Err(ApiError::drain_timeout()));
                false
            } else {
                match pending.request.model {
                    ModelKind::EmbeddingGemma2 => inner.gemma_heavy.push_back(pending),
                    ModelKind::Siglip2 => inner.siglip_heavy.push_back(pending),
                    ModelKind::PixaiTagger => unreachable!(),
                }
                true
            }
        };
        if pushed {
            self.work_notify.notify_one();
        }
    }

    fn enqueue_tag(&self, pending: PendingTagRequest) -> bool {
        {
            let mut inner = self.inner.lock().expect("work queue lock");
            if inner.closed {
                return false;
            }
            inner.tagger_heavy.push_back(pending);
        }
        self.work_notify.notify_one();
        true
    }

    fn requeue_tag_back(&self, pending: PendingTagRequest) {
        let pushed = {
            let mut inner = self.inner.lock().expect("work queue lock");
            if inner.closed {
                let _ = pending.response.send(Err(ApiError::drain_timeout()));
                false
            } else {
                inner.tagger_heavy.push_back(pending);
                true
            }
        };
        if pushed {
            self.work_notify.notify_one();
        }
    }

    fn is_closed(&self) -> bool {
        self.inner.lock().expect("work queue lock").closed
    }

    /// Immediately evict abandoned or expired entries across all queues so timed-out (504) and
    /// disconnected (499) requests release their `QueueTicket` (`queue_depth` and `queued_bytes`)
    /// even while all worker groups are busy (`SS-02`).
    fn prune_dead(&self) {
        let mut inner = self.inner.lock().expect("work queue lock");
        fn drain_filter_text(q: &mut VecDeque<PendingTextRequest>) {
            let old = std::mem::take(q);
            for item in old {
                if let Some(live) = check_live_text(item) {
                    q.push_back(live);
                }
            }
        }
        fn drain_filter_heavy(q: &mut VecDeque<PendingHeavyRequest>) {
            let old = std::mem::take(q);
            for item in old {
                if let Some(live) = check_live_heavy(item) {
                    q.push_back(live);
                }
            }
        }
        fn drain_filter_tag(q: &mut VecDeque<PendingTagRequest>) {
            let old = std::mem::take(q);
            for item in old {
                if let Some(live) = check_live_tag(item) {
                    q.push_back(live);
                }
            }
        }
        drain_filter_text(&mut inner.gemma_text);
        drain_filter_text(&mut inner.siglip_text);
        drain_filter_heavy(&mut inner.gemma_heavy);
        drain_filter_heavy(&mut inner.siglip_heavy);
        drain_filter_tag(&mut inner.tagger_heavy);
    }

    fn close(&self) {
        {
            let mut inner = self.inner.lock().expect("work queue lock");
            inner.closed = true;
            for req in inner.gemma_text.drain(..) {
                let _ = req.response.send(Err(ApiError::drain_timeout()));
            }
            for req in inner.siglip_text.drain(..) {
                let _ = req.response.send(Err(ApiError::drain_timeout()));
            }
            for req in inner.gemma_heavy.drain(..) {
                let _ = req.response.send(Err(ApiError::drain_timeout()));
            }
            for req in inner.siglip_heavy.drain(..) {
                let _ = req.response.send(Err(ApiError::drain_timeout()));
            }
            for req in inner.tagger_heavy.drain(..) {
                let _ = req.response.send(Err(ApiError::drain_timeout()));
            }
        }
        self.text_coal_notify.notify_waiters();
        self.work_notify.notify_waiters();
    }

    /// Pop the next fair sub-batch work item synchronously (never holds a lock across `.await`).
    fn try_pop(&self) -> (Option<WorkItem>, bool) {
        let (picked, has_more, closed) = {
            let mut inner = self.inner.lock().expect("work queue lock");
            let item = if inner.consecutive_text_turns >= 2 {
                inner.pop_heavy().or_else(|| inner.pop_text())
            } else {
                inner.pop_text().or_else(|| inner.pop_heavy())
            };
            (item, inner.has_any(), inner.closed)
        };
        if picked.is_some() && has_more {
            self.work_notify.notify_one();
        }
        (picked, closed)
    }

    /// Coalesce additional single-chunk text requests that fit within BOTH `max_batch_size` samples
    /// and `MAX_TEXT_SUBBATCH_TOKENS` tokens (`SRV-02`).
    fn drain_coalesce_text(
        &self,
        model_kind: ModelKind,
        max_batch_size: usize,
        samples: &mut usize,
        tokens: &mut usize,
        batch: &mut Vec<PendingTextRequest>,
    ) -> bool {
        let (stop, wake_peer) = {
            let mut inner = self.inner.lock().expect("work queue lock");
            if inner.closed {
                return true;
            }
            let q = match model_kind {
                ModelKind::EmbeddingGemma2 => &mut inner.gemma_text,
                ModelKind::Siglip2 => &mut inner.siglip_text,
                ModelKind::PixaiTagger => return false,
            };
            let mut oversized_waiting = false;
            while *samples < max_batch_size && *tokens < MAX_TEXT_SUBBATCH_TOKENS {
                let Some(front) = q.pop_front() else {
                    break;
                };
                let Some(live) = check_live_text(front) else {
                    continue;
                };
                let count = live.remaining_samples();
                let req_toks = live.payload.total_tokens();
                if !live.is_single_coalesceable_batch(max_batch_size)
                    || *samples + count > max_batch_size
                    || *tokens + req_toks > MAX_TEXT_SUBBATCH_TOKENS
                {
                    q.push_front(live);
                    oversized_waiting = true;
                    break;
                }
                *samples += count;
                *tokens += req_toks;
                batch.push(live);
            }
            let stop_now = *samples >= max_batch_size
                || *tokens >= MAX_TEXT_SUBBATCH_TOKENS
                || oversized_waiting;
            (stop_now, oversized_waiting || inner.has_any())
        };
        if wake_peer {
            self.work_notify.notify_one();
        }
        stop
    }
}

struct AppState {
    models: Arc<ModelSet>,
    decode_pool: Arc<rayon::ThreadPool>,
    work_queue: Arc<SharedWorkQueue>,
    queue_depth_sem: Arc<Semaphore>,
    queue_bytes_sem: Arc<Semaphore>,
    ingress_bytes_sem: Arc<Semaphore>,
    decode_buffer_sem: Arc<Semaphore>,
    metrics: Arc<ServerMetrics>,
    live_worker_groups: AtomicUsize,
    drain_cut: Arc<AtomicBool>,
    drain_cut_rx: watch::Receiver<bool>,
    drain_notify: Notify,
    total_threads: usize,
    worker_group_count: usize,
    decode_threads: usize,
    numa_replicas: usize,
    siglip_seq_len: usize,
    max_batch_size: usize,
    batch_window_ms: u64,
    max_body_bytes: usize,
    max_ingress_bytes: usize,
    max_decode_buffer_bytes: usize,
    max_connections: usize,
    max_image_pixels: usize,
    max_audio_seconds: f32,
    max_queue_depth: usize,
    max_queued_bytes: usize,
    max_samples_per_request: usize,
    queue_wait_ms: u64,
    request_timeout_ms: u64,
    slow_request_ms: u64,
}

#[derive(Debug)]
struct ApiError {
    status: StatusCode,
    message: String,
    param: Option<String>,
    code: Option<String>,
    error_type: &'static str,
    retry_after_secs: Option<u32>,
}

impl ApiError {
    fn bad_request(message: impl Into<String>, param: Option<&str>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
            param: param.map(str::to_owned),
            code: None,
            error_type: "invalid_request_error",
            retry_after_secs: None,
        }
    }

    fn payload_too_large(message: impl Into<String>, param: Option<&str>) -> Self {
        Self {
            status: StatusCode::PAYLOAD_TOO_LARGE,
            message: message.into(),
            param: param.map(str::to_owned),
            code: Some("payload_too_large".to_owned()),
            error_type: "invalid_request_error",
            retry_after_secs: None,
        }
    }

    fn overloaded(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::TOO_MANY_REQUESTS,
            message: message.into(),
            param: None,
            code: Some("queue_full".to_owned()),
            error_type: "rate_limit_error",
            retry_after_secs: Some(1),
        }
    }

    fn request_timeout(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::REQUEST_TIMEOUT,
            message: message.into(),
            param: None,
            code: Some("upload_timeout".to_owned()),
            error_type: "invalid_request_error",
            retry_after_secs: None,
        }
    }

    fn gateway_timeout(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::GATEWAY_TIMEOUT,
            message: message.into(),
            param: None,
            code: Some("request_timeout".to_owned()),
            error_type: "server_error",
            retry_after_secs: None,
        }
    }

    fn drain_timeout() -> Self {
        Self {
            status: StatusCode::GATEWAY_TIMEOUT,
            message: "server drain timeout expired".to_owned(),
            param: None,
            code: Some("server_drain_timeout".to_owned()),
            error_type: "server_error",
            retry_after_secs: None,
        }
    }

    fn model_not_found(model: &str, loaded_models: &[&str]) -> Self {
        let safe_model = sanitize_for_message(model, 96);
        let available = loaded_models.join(", ");
        Self {
            status: StatusCode::NOT_FOUND,
            message: format!(
                "The model `{safe_model}` is not available on this server; loaded OpenAI API models: [{available}]"
            ),
            param: Some("model".to_owned()),
            code: Some("model_not_found".to_owned()),
            error_type: "invalid_request_error",
            retry_after_secs: None,
        }
    }

    fn not_found() -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            message: "route not found".to_owned(),
            param: None,
            code: Some("not_found".to_owned()),
            error_type: "invalid_request_error",
            retry_after_secs: None,
        }
    }

    fn internal(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: message.into(),
            param: None,
            code: Some("internal_error".to_owned()),
            error_type: "server_error",
            retry_after_secs: None,
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let retry_after = self.retry_after_secs;
        let safe_message = sanitize_for_message(&self.message, MAX_API_ERROR_MESSAGE_CHARS);
        let body = json!({
            "error": {
                "message": safe_message,
                "type": self.error_type,
                "param": self.param,
                "code": self.code,
            }
        });
        let mut resp = (self.status, Json(body)).into_response();
        if let Some(secs) = retry_after
            && let Ok(val) = HeaderValue::from_str(&secs.to_string())
        {
            resp.headers_mut().insert(header::RETRY_AFTER, val);
        }
        resp
    }
}

#[inline]
fn bytes_to_permits(bytes: usize) -> u32 {
    let units = bytes.div_ceil(BYTE_PERMIT_UNIT).max(1);
    u32::try_from(units).unwrap_or(u32::MAX)
}

fn parse_base64_or_data_url(
    url: &str,
    kind_label: &str,
) -> std::result::Result<(Vec<u8>, Option<String>), ApiError> {
    let (payload, mime_hint) = if let Some(rest) = url.strip_prefix("data:") {
        let comma = rest.find(',').ok_or_else(|| {
            ApiError::bad_request(
                format!("{kind_label} data URL is missing a comma separator"),
                Some("input"),
            )
        })?;
        let meta = &rest[..comma];
        if !meta.to_ascii_lowercase().contains(";base64") {
            return Err(ApiError::bad_request(
                format!("{kind_label} data URL must be base64 encoded"),
                Some("input"),
            ));
        }
        let mime = meta
            .split(';')
            .next()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        (&rest[comma + 1..], mime.map(str::to_owned))
    } else {
        (url, None)
    };
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(payload.trim())
        .map_err(|error| {
            ApiError::bad_request(
                format!("invalid base64 {kind_label} data: {error}"),
                Some("input"),
            )
        })?;
    if bytes.is_empty() {
        return Err(ApiError::bad_request(
            format!("{kind_label} data is empty"),
            Some("input"),
        ));
    }
    Ok((bytes, mime_hint))
}

fn parse_data_url(url: &str) -> std::result::Result<Vec<u8>, ApiError> {
    parse_base64_or_data_url(url, "image").map(|(b, _)| b)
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
        "input_audio" => {
            let ia = object
                .get("input_audio")
                .and_then(Value::as_object)
                .ok_or_else(|| {
                    ApiError::bad_request(
                        "input_audio content part requires an `input_audio` object",
                        Some("input"),
                    )
                })?;
            let data = ia.get("data").and_then(Value::as_str).ok_or_else(|| {
                ApiError::bad_request(
                    "`input_audio` object is missing string `data`",
                    Some("input"),
                )
            })?;
            let explicit_fmt = match ia.get("format") {
                None | Some(Value::Null) => None,
                Some(Value::String(s)) => Some(s.clone()),
                Some(_) => {
                    return Err(ApiError::bad_request(
                        "`input_audio.format` must be a string",
                        Some("input"),
                    ));
                }
            };
            let (bytes, mime_hint) = parse_base64_or_data_url(data, "audio")?;
            Ok(InputPart::Audio {
                bytes,
                format_hint: explicit_fmt.or(mime_hint),
            })
        }
        "audio_url" => {
            let audio_url = object.get("audio_url").ok_or_else(|| {
                ApiError::bad_request(
                    "audio_url content part is missing `audio_url`",
                    Some("input"),
                )
            })?;
            let (url, explicit_fmt) = match audio_url {
                Value::String(url) => (url.as_str(), None),
                Value::Object(map) => {
                    let u = map.get("url").and_then(Value::as_str).ok_or_else(|| {
                        ApiError::bad_request(
                            "audio_url object is missing string `url`",
                            Some("input"),
                        )
                    })?;
                    let fmt = match map.get("format") {
                        None | Some(Value::Null) => None,
                        Some(Value::String(s)) => Some(s.clone()),
                        Some(_) => {
                            return Err(ApiError::bad_request(
                                "`audio_url.format` must be a string",
                                Some("input"),
                            ));
                        }
                    };
                    (u, fmt)
                }
                _ => {
                    return Err(ApiError::bad_request(
                        "`audio_url` must be a string or an object with `url`",
                        Some("input"),
                    ));
                }
            };
            let (bytes, mime_hint) = parse_base64_or_data_url(url, "audio")?;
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
    max_samples: usize,
) -> std::result::Result<Vec<InputSample>, ApiError> {
    let Some(value) = value else {
        return Err(ApiError::bad_request("`input` is required", Some("input")));
    };
    let samples = match value {
        Value::String(text) => vec![InputSample::text(text.clone())],
        Value::Object(_) => vec![parse_parts_sample(std::slice::from_ref(value))?],
        Value::Array(items) => {
            if items.is_empty() {
                return Err(ApiError::bad_request(
                    "`input` must not be an empty array",
                    Some("input"),
                ));
            }
            if items.iter().all(Value::is_string) {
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
                    .iter()
                    .map(|item| InputSample::text(item.as_str().unwrap_or_default()))
                    .collect()
            } else if items.iter().all(Value::is_object) {
                vec![parse_parts_sample(items)?]
            } else if items.iter().all(|item| item.is_string() || item.is_array()) {
                if items.len() > max_samples {
                    return Err(ApiError::bad_request(
                        format!(
                            "`input` contains {} samples, exceeding server limit {max_samples}",
                            items.len()
                        ),
                        Some("input"),
                    ));
                }
                let mut samples = Vec::with_capacity(items.len());
                for item in items {
                    match item {
                        Value::String(text) => samples.push(InputSample::text(text.clone())),
                        Value::Array(parts) => {
                            samples.push(parse_parts_sample(parts)?);
                        }
                        _ => unreachable!(),
                    }
                }
                samples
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
        _ => {
            return Err(ApiError::bad_request(
                "`input` must be a string or an array of inputs",
                Some("input"),
            ));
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
    // Count media parts toward `max_samples` as well so a single sample cannot smuggle an unbounded
    // number of images or audio clips (`SRV-17`).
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

fn parse_embeddings_request(
    value: Value,
    models: &ModelSet,
    max_samples: usize,
) -> std::result::Result<ParsedRequest, ApiError> {
    let loaded_models = models.loaded_embedding_model_ids();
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
    let samples = parse_input(object.get("input"), model, max_samples)?;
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
                    format!(
                        "unsupported `encoding_format` {:?}; use \"float\" or \"base64\"",
                        sanitize_for_message(other, 64)
                    ),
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

    let normalize = match object.get("normalize") {
        None | Some(Value::Null) => true,
        Some(Value::Bool(flag)) => *flag,
        Some(_) => {
            return Err(ApiError::bad_request(
                "`normalize` must be a boolean",
                Some("normalize"),
            ));
        }
    };

    let task = match object.get("task") {
        None | Some(Value::Null) => None,
        Some(Value::String(raw)) => Some(Task::parse(raw).ok_or_else(|| {
            ApiError::bad_request(
                format!("unsupported `task` {:?}", sanitize_for_message(raw, 64)),
                Some("task"),
            )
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

    // Fast byte-bound pre-check on EmbeddingGemma 2 text before tokenization (`SRV-02`).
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
                    // Each media placeholder expands to at least BOI/BOA + 1 soft token + EOI/EOA (3 tokens).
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

fn map_engine_error(error: Error) -> ApiError {
    let kind = error.kind();
    let message = error.to_string();
    match kind {
        ErrorKind::InvalidInput => ApiError::bad_request(message, Some("input")),
        ErrorKind::TooLarge => ApiError::payload_too_large(message, Some("input")),
        ErrorKind::Cancelled => ApiError::gateway_timeout(message),
        ErrorKind::Internal => ApiError::internal(message),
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

/// Tokenize and validate a text-only request before enqueueing (`SRV-02`, `SRV-08`, `SRV-10`):
/// checks context limits and rejects literal `<|image|>` / `<|audio|>` placeholders with HTTP 400.
fn tokenize_and_validate_text_request(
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

/// Prepare a multimodal EmbeddingGemma 2 sample (or small sub-batch of samples) into pre-expanded
/// `input_ids`, verifying the 8,192-token context limit before any vision/audio tower compute (`SRV-17`).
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

/// Validate and compute exact expanded token counts for every sample in a multimodal/mixed request
/// during Stage 1 without cloning media buffers (`SS-02`, `SS-05`).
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
            let encoded = crate::engine::encode_gemma_samples(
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
            "prompt_tokens": computed.prompt_tokens,
            "total_tokens": computed.prompt_tokens,
        },
    }))
    .into_response()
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

async fn wait_for_drain_cut(state: &AppState) {
    if state.drain_cut.load(Ordering::Acquire) {
        return;
    }
    let mut rx = state.drain_cut_rx.clone();
    let _ = rx.wait_for(|&cut| cut).await;
}

async fn sleep_until_deadline(deadline: Option<Instant>) {
    match deadline {
        Some(dl) => {
            let rem = dl.saturating_duration_since(Instant::now());
            tokio::time::sleep(rem).await;
        }
        None => std::future::pending::<()>().await,
    }
}

fn is_body_framing_error(err: &axum::Error) -> bool {
    let mut cur: Option<&(dyn std::error::Error + 'static)> = Some(err);
    while let Some(e) = cur {
        if let Some(he) = e.downcast_ref::<hyper::Error>() {
            if he.is_parse() {
                return true;
            }
            if he.is_incomplete_message() || he.is_canceled() || he.is_closed() || he.is_timeout() {
                return false;
            }
        }
        if let Some(ioe) = e.downcast_ref::<std::io::Error>() {
            return matches!(
                ioe.kind(),
                std::io::ErrorKind::InvalidInput | std::io::ErrorKind::InvalidData
            );
        }
        cur = e.source();
    }
    false
}

/// Acquire both queue-depth and queue-byte permits together at Stage-2 admission (`SH-01`, `SH-06`),
/// ensuring `queue_depth` and `/readyz` reflect requests actually entering or running on the inference queue.
async fn acquire_queue_ticket(
    state: &AppState,
    est_bytes: usize,
    deadline: Option<Instant>,
) -> std::result::Result<QueueTicket, ApiError> {
    if state.drain_cut.load(Ordering::Acquire) {
        return Err(ApiError::drain_timeout());
    }
    if est_bytes > state.max_queued_bytes {
        return Err(ApiError::payload_too_large(
            format!(
                "post-downscale request footprint ({est_bytes} bytes) exceeds queue byte budget ({})",
                state.max_queued_bytes
            ),
            Some("input"),
        ));
    }
    let byte_units = bytes_to_permits(est_bytes);
    if state.queue_wait_ms == 0 {
        let depth_permit = state
            .queue_depth_sem
            .clone()
            .try_acquire_owned()
            .map_err(|_| {
                ApiError::overloaded("inference queue depth limit reached; retry shortly")
            })?;
        let byte_permit = state
            .queue_bytes_sem
            .clone()
            .try_acquire_many_owned(byte_units)
            .map_err(|_| {
                ApiError::overloaded("inference queue memory budget reached; retry shortly")
            })?;
        return Ok(QueueTicket::new(
            depth_permit,
            byte_permit,
            state.metrics.clone(),
            est_bytes,
        ));
    }

    let wait_started = Instant::now();
    let max_wait = Duration::from_millis(state.queue_wait_ms);
    let wait_deadline = match deadline {
        Some(dl) => (wait_started + max_wait).min(dl),
        None => wait_started + max_wait,
    };

    let rem_depth = wait_deadline.saturating_duration_since(Instant::now());
    if rem_depth.is_zero() && deadline.is_some_and(|dl| Instant::now() >= dl) {
        return Err(ApiError::gateway_timeout(
            "request timed out waiting for queue slot",
        ));
    }
    let depth_permit = tokio::select! {
        _ = wait_for_drain_cut(state) => return Err(ApiError::drain_timeout()),
        res = tokio::time::timeout(rem_depth, state.queue_depth_sem.clone().acquire_owned()) => {
            match res {
                Ok(Ok(p)) => p,
                Ok(Err(_)) => return Err(ApiError::drain_timeout()),
                Err(_) if deadline.is_some_and(|dl| Instant::now() >= dl) => {
                    return Err(ApiError::gateway_timeout("request timed out waiting for queue slot"));
                }
                Err(_) => {
                    return Err(ApiError::overloaded("inference queue depth limit reached; retry shortly"));
                }
            }
        }
    };

    let rem_bytes = wait_deadline.saturating_duration_since(Instant::now());
    if rem_bytes.is_zero() && deadline.is_some_and(|dl| Instant::now() >= dl) {
        return Err(ApiError::gateway_timeout(
            "request timed out waiting for queue memory budget",
        ));
    }
    let byte_permit = tokio::select! {
        _ = wait_for_drain_cut(state) => return Err(ApiError::drain_timeout()),
        res = tokio::time::timeout(rem_bytes, state.queue_bytes_sem.clone().acquire_many_owned(byte_units)) => {
            match res {
                Ok(Ok(p)) => p,
                Ok(Err(_)) => return Err(ApiError::drain_timeout()),
                Err(_) if deadline.is_some_and(|dl| Instant::now() >= dl) => {
                    return Err(ApiError::gateway_timeout("request timed out waiting for queue memory budget"));
                }
                Err(_) => {
                    return Err(ApiError::overloaded("inference queue memory budget reached; retry shortly"));
                }
            }
        }
    };

    Ok(QueueTicket::new(
        depth_permit,
        byte_permit,
        state.metrics.clone(),
        est_bytes,
    ))
}

/// Stage 0 (`SRV-04`, `SRV-07`, `SRV-14`, `SH-01`, `SH-03`, `SH-05`, `SH-06`, `SH-07`, `SH-09`):
/// - Starts request timer, `X-Request-Id`, `InFlightGuard`, and `deadline` BEFORE reading the body.
/// - Rejects `Content-Length > max_body_bytes` immediately with JSON HTTP 413.
/// - Charges ingress bytes per received frame via non-blocking `IngressGuard` (returning HTTP 429
///   immediately on exhaustion without holding queue-depth slots or blocking behind large headers).
/// - Enforces both per-frame idle timeout (`BODY_READ_IDLE_TIMEOUT`) and an independent total upload
///   rate/duration limit (`SH-05`) that applies even when `--request-timeout-ms 0`.
struct AdmittedJsonBody {
    audit: RequestAuditGuard,
    _in_flight: InFlightGuard,
    deadline: Option<Instant>,
    ingress_guard: IngressGuard,
    value: Value,
}

const MAX_REJECT_DRAIN_BYTES: usize = 16 * 1024 * 1024;
const REJECT_DRAIN_TIMEOUT: Duration = Duration::from_millis(500);

/// Discard up to 16 MiB (within 500 ms) of unread HTTP/1.1 request body frames without heap accumulation
/// before returning an early 429/503/413 response, preventing client-side `EPIPE` during `sendall()` while
/// still cutting huge (>16 MiB) or stalled uploads immediately.
async fn drain_body_for_clean_reject(
    body: &mut axum::body::Body,
    content_length_hint: Option<usize>,
) {
    if content_length_hint.is_some_and(|cl| cl > MAX_REJECT_DRAIN_BYTES) {
        return;
    }
    let mut discarded = 0usize;
    let _ = tokio::time::timeout(REJECT_DRAIN_TIMEOUT, async {
        while let Some(Ok(frame)) =
            std::future::poll_fn(|cx| Pin::new(&mut *body).poll_frame(cx)).await
        {
            if let Ok(chunk) = frame.into_data() {
                discarded = discarded.saturating_add(chunk.len());
                if discarded > MAX_REJECT_DRAIN_BYTES {
                    break;
                }
            }
        }
    })
    .await;
}

async fn admit_and_read_json_body(
    state: &Arc<AppState>,
    request: Request,
) -> std::result::Result<AdmittedJsonBody, Response> {
    let started_at = Instant::now();
    let (parts, mut body) = request.into_parts();
    let req_id = sanitize_client_request_id(&parts.headers).unwrap_or_else(|| {
        let seq = state.metrics.next_req_id.fetch_add(1, Ordering::Relaxed) + 1;
        format!("r{seq:06}")
    });
    let audit = RequestAuditGuard::new(state.clone(), req_id, started_at);
    let in_flight = InFlightGuard::enter(state.clone());
    if state.drain_cut.load(Ordering::Acquire) {
        return Err(audit.finish_counted_error(ApiError::drain_timeout()));
    }
    let deadline = (state.request_timeout_ms > 0)
        .then(|| started_at + Duration::from_millis(state.request_timeout_ms));

    let content_length_hint = if let Some(raw_cl) = parts.headers.get(header::CONTENT_LENGTH) {
        let Ok(s) = raw_cl.to_str() else {
            return Err(audit.finish_counted_error(ApiError::bad_request(
                "invalid Content-Length header",
                None,
            )));
        };
        let Ok(cl) = s.trim().parse::<usize>() else {
            return Err(audit.finish_counted_error(ApiError::bad_request(
                "invalid Content-Length header",
                None,
            )));
        };
        if cl > state.max_body_bytes {
            drain_body_for_clean_reject(&mut body, Some(cl)).await;
            return Err(audit.finish_counted_error(ApiError::payload_too_large(
                format!(
                    "request body ({cl} bytes) exceeds server limit ({})",
                    state.max_body_bytes
                ),
                None,
            )));
        }
        Some(cl)
    } else {
        None
    };

    let mut ingress_guard = match IngressGuard::try_acquire(state, 1) {
        Ok(g) => g,
        Err(err) => {
            drain_body_for_clean_reject(&mut body, content_length_hint).await;
            return Err(audit.finish_counted_error(err));
        }
    };

    let upload_cap_bytes = content_length_hint.unwrap_or(state.max_body_bytes);
    let upload_budget_secs = ((upload_cap_bytes as f64) / (BODY_UPLOAD_MIN_BYTES_PER_SEC as f64)
        + BODY_UPLOAD_BASE_GRACE.as_secs_f64())
    .min(600.0);
    let upload_deadline = started_at + Duration::from_secs_f64(upload_budget_secs);

    let init_cap = content_length_hint.unwrap_or(4096).min(64 * 1024);
    let mut buf = Vec::with_capacity(init_cap);

    loop {
        let now = Instant::now();
        if let Some(dl) = deadline
            && now >= dl
        {
            return Err(audit.finish_counted_error(ApiError::gateway_timeout(
                "request timed out while reading request body",
            )));
        }
        let elapsed = now.saturating_duration_since(started_at);
        if now >= upload_deadline {
            return Err(audit
                .finish_counted_error(ApiError::request_timeout("request body upload timed out")));
        }
        if elapsed > BODY_UPLOAD_BASE_GRACE {
            let active_secs = (elapsed - BODY_UPLOAD_BASE_GRACE).as_secs_f64();
            let min_bytes = (active_secs * (BODY_UPLOAD_MIN_BYTES_PER_SEC as f64)) as usize;
            if buf.len() < min_bytes {
                return Err(audit.finish_counted_error(ApiError::request_timeout(
                    "request body upload transfer rate too slow",
                )));
            }
        }

        let mut step_wait =
            BODY_READ_IDLE_TIMEOUT.min(upload_deadline.saturating_duration_since(now));
        if let Some(dl) = deadline {
            step_wait = step_wait.min(dl.saturating_duration_since(now));
        }

        let frame_opt = tokio::select! {
            _ = wait_for_drain_cut(state) => {
                return Err(audit.finish_counted_error(ApiError::drain_timeout()));
            }
            res = tokio::time::timeout(
                step_wait,
                std::future::poll_fn(|cx| Pin::new(&mut body).poll_frame(cx)),
            ) => {
                match res {
                    Ok(opt) => opt,
                    Err(_) => {
                        if deadline.is_some_and(|dl| Instant::now() >= dl) {
                            return Err(audit.finish_counted_error(ApiError::gateway_timeout(
                                "request timed out while reading request body",
                            )));
                        }
                        return Err(audit.finish_counted_error(ApiError::request_timeout(
                            "request body upload timed out",
                        )));
                    }
                }
            }
        };

        let Some(frame_res) = frame_opt else {
            break;
        };
        let frame = match frame_res {
            Ok(f) => f,
            Err(err) => {
                if is_body_framing_error(&err) {
                    return Err(audit.finish_counted_error(ApiError::bad_request(
                        format!("failed to read request body: {err}"),
                        None,
                    )));
                }
                // Client closed or reset connection mid-upload (`SH-07`): drop `audit` without
                // `finish_error` so `RequestAuditGuard::drop` records `499 client_cancelled`.
                drop(audit);
                return Err(StatusCode::BAD_REQUEST.into_response());
            }
        };
        if let Ok(chunk) = frame.into_data() {
            let new_len = buf.len().saturating_add(chunk.len());
            if new_len > state.max_body_bytes {
                drop(buf);
                drain_body_for_clean_reject(&mut body, Some(new_len)).await;
                return Err(audit.finish_counted_error(ApiError::payload_too_large(
                    format!(
                        "request body exceeds server limit ({} bytes)",
                        state.max_body_bytes
                    ),
                    None,
                )));
            }
            if let Err(err) = ingress_guard.try_grow_to_bytes(state, new_len) {
                drop(buf);
                drain_body_for_clean_reject(&mut body, Some(new_len)).await;
                return Err(audit.finish_counted_error(err));
            }
            buf.extend_from_slice(&chunk);
        }
    }

    let value: Value = match serde_json::from_slice(&buf) {
        Ok(v) => v,
        Err(error) => {
            return Err(audit.finish_counted_error(ApiError::bad_request(
                format!("invalid JSON body: {error}"),
                None,
            )));
        }
    };
    drop(buf);

    Ok(AdmittedJsonBody {
        audit,
        _in_flight: in_flight,
        deadline,
        ingress_guard,
        value,
    })
}

async fn acquire_decode_buffer_guard(
    state: &AppState,
    est_decode_bytes: usize,
    item_label: &str,
    deadline: Option<Instant>,
) -> std::result::Result<DecodeBufferGuard, ApiError> {
    if state.drain_cut.load(Ordering::Acquire) {
        return Err(ApiError::drain_timeout());
    }
    let est_decode_bytes = est_decode_bytes.max(BYTE_PERMIT_UNIT);
    if est_decode_bytes > state.max_decode_buffer_bytes {
        return Err(ApiError::payload_too_large(
            format!(
                "{item_label} transient decode footprint ({est_decode_bytes} bytes) exceeds decode buffer limit ({})",
                state.max_decode_buffer_bytes
            ),
            Some("input"),
        ));
    }
    let permit_units = bytes_to_permits(est_decode_bytes);
    let permit_fut = state
        .decode_buffer_sem
        .clone()
        .acquire_many_owned(permit_units);
    let decode_permit = tokio::select! {
        _ = wait_for_drain_cut(state) => return Err(ApiError::drain_timeout()),
        _ = sleep_until_deadline(deadline) => {
            return Err(ApiError::gateway_timeout("request timed out waiting for decode buffer"));
        }
        res = permit_fut => {
            res.map_err(|_| ApiError::drain_timeout())?
        }
    };
    Ok(DecodeBufferGuard::new(
        decode_permit,
        state.metrics.clone(),
        est_decode_bytes,
    ))
}

/// Unified Stage-1 image decode footprint estimation across `/v1/embeddings` and `/v1/tag` (`SRV-05`).
fn inspect_and_estimate_image_decode(
    encoded: &[u8],
    policy: AlphaPolicy,
    target_out_bytes: usize,
    max_pixels: usize,
    item_label: &str,
) -> std::result::Result<usize, ApiError> {
    let (width, height, bpp) = peek_image_decode_info(encoded, policy).map_err(|err| {
        ApiError::bad_request(format!("{item_label} header failed: {err}"), Some("input"))
    })?;
    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| ApiError::payload_too_large("image dimensions overflow", Some("input")))?;
    if pixels > max_pixels {
        return Err(ApiError::payload_too_large(
            format!("{item_label} has {pixels} pixels, exceeding server limit {max_pixels}"),
            Some("input"),
        ));
    }
    Ok(pixels
        .saturating_mul(bpp)
        .saturating_add(target_out_bytes)
        .max(encoded.len().saturating_mul(2))
        .max(BYTE_PERMIT_UNIT))
}

/// Stage 1 (`/v1/embeddings`): Decode all images and audio clips of a request across `decode_pool`
/// under `decode_buffer_sem` using a request-owned `JoinSet` bounded to `decode_threads` concurrent
/// jobs (`SH-02`, `SS-03`, `SS-05`), holding per-item `IngressGuard` shares until each encoded
/// buffer is dropped and validating all mixed/multimodal sample token counts before Stage-2 queueing.
async fn decode_and_preprocess_request_media(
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
                    if est_decode_bytes > state.max_decode_buffer_bytes {
                        return Err(ApiError::payload_too_large(
                            format!(
                                "sample {sample_idx} transient audio decode footprint ({est_decode_bytes} bytes) exceeds decode buffer limit ({})",
                                state.max_decode_buffer_bytes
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
    // Release JSON/base64 framing slack immediately while keeping per-item raw bytes accounted.
    drop(ingress_guard);

    let total_jobs = jobs.len();
    let per_req_limit = state.decode_threads.max(1);
    let mut jobs_iter = jobs.into_iter();
    let mut join_set = tokio::task::JoinSet::new();

    let spawn_media_job = |join_set: &mut tokio::task::JoinSet<
        std::result::Result<DecodedMedia, ApiError>,
    >,
                           job: MediaJob| {
        let st = state.clone();
        let ab = abandoned_flag.clone();
        join_set.spawn(async move {
            match job {
                MediaJob::Image {
                    sample_idx,
                    part_idx,
                    raw_bytes,
                    item_ingress,
                    est_decode_bytes,
                } => {
                    let label = format!("sample {sample_idx} image");
                    let guard =
                        acquire_decode_buffer_guard(&st, est_decode_bytes, &label, deadline)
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
                        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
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
                    Ok::<DecodedMedia, ApiError>(DecodedMedia::Image {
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
                    let guard =
                        acquire_decode_buffer_guard(&st, est_decode_bytes, &label, deadline)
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
                        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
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
        });
    };

    for _ in 0..per_req_limit {
        let Some(job) = jobs_iter.next() else {
            break;
        };
        spawn_media_job(&mut join_set, job);
    }

    let mut decoded_items = Vec::with_capacity(total_jobs);
    while !join_set.is_empty() {
        let joined = tokio::select! {
            _ = wait_for_drain_cut(state) => {
                return Err(ApiError::drain_timeout());
            }
            _ = sleep_until_deadline(deadline) => {
                return Err(ApiError::gateway_timeout("request timed out"));
            }
            next = join_set.join_next() => next,
        };
        let Some(res) = joined else {
            break;
        };
        match res {
            Ok(Ok(item)) => {
                decoded_items.push(item);
                if let Some(next_job) = jobs_iter.next() {
                    spawn_media_job(&mut join_set, next_job);
                }
            }
            Ok(Err(err)) => return Err(err),
            Err(join_err) => {
                return Err(ApiError::internal(format!(
                    "media decode task failed: {join_err}"
                )));
            }
        }
    }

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

    // Tokenize and validate every sample's text + post-downscale media soft tokens against context
    // limits BEFORE acquiring a Stage-2 `QueueTicket` (`SS-05`, `SS-06`).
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
        _ = wait_for_drain_cut(state) => return Err(ApiError::drain_timeout()),
        _ = sleep_until_deadline(deadline) => return Err(ApiError::gateway_timeout("request timed out")),
        joined = tok_fut => {
            joined.map_err(|e| ApiError::internal(format!("tokenizer task failed: {e}")))?
        }
    };
    request.samples = restored_samples;
    request.sample_token_counts = counts_res?;

    Ok(())
}

struct RequestAuditGuard {
    state: Arc<AppState>,
    req_id: String,
    started_at: Instant,
    model: Option<ModelKind>,
    kind: Option<RequestKind>,
    samples: usize,
    images: usize,
    audios: usize,
    decode_ms: f64,
    abandoned_flag: Arc<AtomicBool>,
    finished: bool,
}

impl RequestAuditGuard {
    fn new(state: Arc<AppState>, req_id: String, started_at: Instant) -> Self {
        Self {
            state,
            req_id,
            started_at,
            model: None,
            kind: None,
            samples: 0,
            images: 0,
            audios: 0,
            decode_ms: 0.0,
            abandoned_flag: Arc::new(AtomicBool::new(false)),
            finished: false,
        }
    }

    fn set_parsed(&mut self, req: &ParsedRequest) {
        self.model = Some(req.model);
        self.kind = Some(req.kind());
        self.samples = req.samples.len();
        self.images = req.image_count();
        self.audios = req.audio_count();
    }

    fn set_tag_parsed(&mut self, image_count: usize) {
        self.model = Some(ModelKind::PixaiTagger);
        self.kind = Some(RequestKind::Image);
        self.samples = image_count;
        self.images = image_count;
        self.audios = 0;
    }

    fn finish_counted_error(self, err: ApiError) -> Response {
        self.state.metrics.record_error_status(err.status);
        self.finish_error(err)
    }

    fn finish_error(mut self, err: ApiError) -> Response {
        self.finished = true;
        self.abandoned_flag.store(true, Ordering::Release);
        self.state.work_queue.prune_dead();
        let status = err.status.as_u16();
        let code = err.code.as_deref().unwrap_or(err.error_type);
        let msg = sanitize_for_message(&err.message, MAX_API_ERROR_MESSAGE_CHARS);
        let total_ms = round2(self.started_at.elapsed().as_secs_f64() * 1000.0);
        let decode_ms = round2(self.decode_ms);
        let model = self.model.map_or("unknown", ModelKind::short_name);
        let kind = self.kind.map_or("unknown", RequestKind::as_str);
        if status >= 500 && status != 503 && status != 504 {
            error!(
                event = "request",
                req = %self.req_id,
                status,
                model,
                kind,
                samples = self.samples,
                images = self.images,
                audios = self.audios,
                total_ms,
                decode_ms,
                code,
                msg = ?msg,
            );
        } else {
            warn!(
                event = "request",
                req = %self.req_id,
                status,
                model,
                kind,
                samples = self.samples,
                images = self.images,
                audios = self.audios,
                total_ms,
                decode_ms,
                code,
                msg = ?msg,
            );
        }
        let mut resp = err.into_response();
        attach_request_id(&mut resp, &self.req_id);
        resp
    }

    fn finish_ok(self, computed: ComputedEmbeddings) -> Response {
        let queue_micros = computed.queue_micros;
        let compute_micros = computed.compute_micros;
        let tokens = computed.prompt_tokens;
        let wg = computed.worker_group;
        let batch_samples = computed.batch_samples;
        let resp = embeddings_response(computed);
        self.finish_ok_response(
            resp,
            queue_micros,
            compute_micros,
            tokens,
            wg,
            batch_samples,
        )
    }

    fn finish_tag_ok(self, tagger: &LoadedTagger, computed: ComputedTags) -> Response {
        let queue_micros = computed.queue_micros;
        let compute_micros = computed.compute_micros;
        let tokens = computed.prompt_tokens;
        let wg = computed.worker_group;
        let batch_samples = computed.batch_samples;
        let resp = tag_response(tagger, computed);
        self.finish_ok_response(
            resp,
            queue_micros,
            compute_micros,
            tokens,
            wg,
            batch_samples,
        )
    }

    fn finish_ok_response(
        mut self,
        mut resp: Response,
        queue_micros: u64,
        compute_micros: u64,
        tokens: usize,
        wg: usize,
        batch_samples: usize,
    ) -> Response {
        self.finished = true;
        let total_micros = u64::try_from(self.started_at.elapsed().as_micros()).unwrap_or(u64::MAX);
        let total_ms = total_micros as f64 / 1000.0;
        let decode_ms = self.decode_ms;
        let queue_ms = queue_micros as f64 / 1000.0;
        let compute_ms = compute_micros as f64 / 1000.0;
        let model_kind = self.model.unwrap_or(ModelKind::EmbeddingGemma2);
        let req_kind = self.kind.unwrap_or(RequestKind::Text);

        let m = &self.state.metrics;
        m.requests_ok.fetch_add(1, Ordering::Relaxed);
        m.total_samples
            .fetch_add(self.samples as u64, Ordering::Relaxed);
        m.total_tokens.fetch_add(tokens as u64, Ordering::Relaxed);
        let slot = model_kind_slot(model_kind, req_kind);
        m.requests_by_model_kind[slot].fetch_add(1, Ordering::Relaxed);
        m.samples_by_model_kind[slot].fetch_add(self.samples as u64, Ordering::Relaxed);
        m.tokens_by_model_kind[slot].fetch_add(tokens as u64, Ordering::Relaxed);
        m.request_duration_hist.observe_micros(total_micros);
        m.compute_duration_hist.observe_micros(compute_micros);

        let compute_secs = compute_micros as f64 / 1_000_000.0;
        let tok_per_s = if compute_secs > 0.0 {
            round1(tokens as f64 / compute_secs)
        } else {
            0.0
        };
        let img_per_s = if self.images > 0 && compute_secs > 0.0 {
            Some(round2(self.images as f64 / compute_secs))
        } else {
            None
        };
        let is_slow = self.state.slow_request_ms > 0
            && total_micros >= self.state.slow_request_ms.saturating_mul(1000);

        match (is_slow, img_per_s) {
            (true, Some(ips)) => warn!(
                event = "request",
                slow = true,
                req = %self.req_id,
                status = 200u16,
                model = model_kind.short_name(),
                kind = req_kind.as_str(),
                samples = self.samples,
                images = self.images,
                audios = self.audios,
                tokens,
                total_ms = round2(total_ms),
                decode_ms = round2(decode_ms),
                queue_ms = round2(queue_ms),
                compute_ms = round2(compute_ms),
                wg,
                batch = batch_samples,
                tok_per_s,
                img_per_s = ips,
            ),
            (true, None) => warn!(
                event = "request",
                slow = true,
                req = %self.req_id,
                status = 200u16,
                model = model_kind.short_name(),
                kind = req_kind.as_str(),
                samples = self.samples,
                images = self.images,
                audios = self.audios,
                tokens,
                total_ms = round2(total_ms),
                decode_ms = round2(decode_ms),
                queue_ms = round2(queue_ms),
                compute_ms = round2(compute_ms),
                wg,
                batch = batch_samples,
                tok_per_s,
            ),
            (false, Some(ips)) => info!(
                event = "request",
                req = %self.req_id,
                status = 200u16,
                model = model_kind.short_name(),
                kind = req_kind.as_str(),
                samples = self.samples,
                images = self.images,
                audios = self.audios,
                tokens,
                total_ms = round2(total_ms),
                decode_ms = round2(decode_ms),
                queue_ms = round2(queue_ms),
                compute_ms = round2(compute_ms),
                wg,
                batch = batch_samples,
                tok_per_s,
                img_per_s = ips,
            ),
            (false, None) => info!(
                event = "request",
                req = %self.req_id,
                status = 200u16,
                model = model_kind.short_name(),
                kind = req_kind.as_str(),
                samples = self.samples,
                images = self.images,
                audios = self.audios,
                tokens,
                total_ms = round2(total_ms),
                decode_ms = round2(decode_ms),
                queue_ms = round2(queue_ms),
                compute_ms = round2(compute_ms),
                wg,
                batch = batch_samples,
                tok_per_s,
            ),
        }

        attach_request_id(&mut resp, &self.req_id);
        attach_server_timing(&mut resp, decode_ms, queue_ms, compute_ms, total_ms);
        resp
    }
}

impl Drop for RequestAuditGuard {
    fn drop(&mut self) {
        if !self.finished {
            self.abandoned_flag.store(true, Ordering::Release);
            self.state.work_queue.prune_dead();
            let total_ms = round2(self.started_at.elapsed().as_secs_f64() * 1000.0);
            let decode_ms = round2(self.decode_ms);
            // Only client disconnects reach `Drop` without sending an HTTP response (`SH-09`);
            // drain cuts wake handlers via `drain_cut_rx` and send a real HTTP 504.
            self.state
                .metrics
                .requests_cancelled
                .fetch_add(1, Ordering::Relaxed);
            warn!(
                event = "request",
                req = %self.req_id,
                status = 499u16,
                model = self.model.map_or("unknown", ModelKind::short_name),
                kind = self.kind.map_or("unknown", RequestKind::as_str),
                samples = self.samples,
                images = self.images,
                audios = self.audios,
                total_ms,
                decode_ms,
                code = "client_cancelled",
            );
        }
    }
}

async fn await_worker_response<T>(
    audit: RequestAuditGuard,
    deadline: Option<Instant>,
    response_rx: oneshot::Receiver<std::result::Result<T, ApiError>>,
    worker_label: &str,
) -> std::result::Result<(RequestAuditGuard, T), Response> {
    let st = audit.state.clone();
    let wait_res = tokio::select! {
        _ = wait_for_drain_cut(&st) => {
            return Err(audit.finish_counted_error(ApiError::drain_timeout()));
        }
        _ = sleep_until_deadline(deadline) => {
            return Err(audit.finish_counted_error(ApiError::gateway_timeout("request timed out")));
        }
        res = response_rx => res,
    };

    match wait_res {
        Ok(Ok(computed)) => Ok((audit, computed)),
        Ok(Err(error)) => Err(audit.finish_counted_error(error)),
        Err(_) => Err(audit.finish_counted_error(ApiError::internal(format!(
            "{worker_label} dropped the response"
        )))),
    }
}

async fn embeddings(State(state): State<Arc<AppState>>, request: Request) -> Response {
    let AdmittedJsonBody {
        mut audit,
        _in_flight,
        deadline,
        ingress_guard,
        value,
    } = match admit_and_read_json_body(&state, request).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };

    let mut parsed =
        match parse_embeddings_request(value, &state.models, state.max_samples_per_request) {
            Ok(r) => r,
            Err(error) => return audit.finish_counted_error(error),
        };
    audit.set_parsed(&parsed);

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
            _ = wait_for_drain_cut(&state) => {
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
        let ticket = match acquire_queue_ticket(&state, est_queued_bytes, deadline).await {
            Ok(t) => t,
            Err(error) => return audit.finish_counted_error(error),
        };

        let sample_count = payload.sample_count();
        let (response_tx, response_rx) = oneshot::channel();
        if !state.work_queue.enqueue_text(PendingTextRequest {
            req_id: audit.req_id.clone(),
            model: parsed.model,
            payload,
            dimensions: parsed.dimensions,
            encoding_format: parsed.encoding_format,
            normalize: parsed.normalize,
            next_idx: 0,
            vectors: Vec::with_capacity(sample_count * parsed.dimensions),
            prompt_tokens: 0,
            compute_micros: 0,
            first_queue_micros: None,
            last_batch_samples: 0,
            enqueued_at: Instant::now(),
            deadline,
            abandoned_flag: audit.abandoned_flag.clone(),
            _ticket: ticket,
            response: response_tx,
        }) {
            return audit.finish_counted_error(ApiError::drain_timeout());
        }

        return match await_worker_response(audit, deadline, response_rx, "inference worker").await {
            Ok((audit, computed)) => audit.finish_ok(computed),
            Err(resp) => resp,
        };
    }

    let decode_started = Instant::now();
    let abandoned_cl = audit.abandoned_flag.clone();
    if let Err(error) = decode_and_preprocess_request_media(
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
    let ticket = match acquire_queue_ticket(&state, est_queued_bytes, deadline).await {
        Ok(t) => t,
        Err(error) => return audit.finish_counted_error(error),
    };

    let total_samples = parsed.samples.len();
    let dims = parsed.dimensions;
    let (response_tx, response_rx) = oneshot::channel();
    if !state.work_queue.enqueue_heavy(PendingHeavyRequest {
        req_id: audit.req_id.clone(),
        request: parsed,
        next_idx: 0,
        large_sample: None,
        all_vectors: Vec::with_capacity(total_samples * dims),
        total_tokens: 0,
        compute_micros: 0,
        first_queue_micros: None,
        enqueued_at: Instant::now(),
        deadline,
        abandoned_flag: audit.abandoned_flag.clone(),
        _ticket: ticket,
        response: response_tx,
    }) {
        return audit.finish_counted_error(ApiError::drain_timeout());
    }

    match await_worker_response(audit, deadline, response_rx, "inference worker").await {
        Ok((audit, computed)) => audit.finish_ok(computed),
        Err(resp) => resp,
    }
}

#[inline]
fn current_queue_depth(state: &AppState) -> usize {
    let sem_used = state
        .max_queue_depth
        .saturating_sub(state.queue_depth_sem.available_permits());
    sem_used.max(state.metrics.queued_requests.load(Ordering::Relaxed))
}

async fn health(State(state): State<Arc<AppState>>) -> Json<Value> {
    debug!(event = "probe", path = "/health", status = 200u16);
    let live_wg = state.live_worker_groups.load(Ordering::Relaxed);
    let status_str = if live_wg == state.worker_group_count {
        "ok"
    } else {
        "degraded"
    };
    Json(json!({
        "status": status_str,
        "models": state.models.loaded_model_ids(),
        "threads": state.total_threads,
        "worker_groups": state.worker_group_count,
        "live_worker_groups": live_wg,
        "decode_threads": state.decode_threads,
        "numa_replicas": state.numa_replicas,
        "isa": active_isa().as_str(),
        "max_batch_size": state.max_batch_size,
        "batch_window_ms": state.batch_window_ms,
        "max_body_bytes": state.max_body_bytes,
        "max_samples_per_request": state.max_samples_per_request,
        "max_image_pixels": state.max_image_pixels,
        "queue_depth": current_queue_depth(&state),
        "max_queue_depth": state.max_queue_depth,
        "queued_bytes": state.metrics.queued_bytes.load(Ordering::Relaxed),
        "max_queued_bytes": state.max_queued_bytes,
        "ingress_bytes": state.metrics.ingress_bytes.load(Ordering::Relaxed),
        "max_ingress_bytes": state.max_ingress_bytes,
        "decode_bytes": state.metrics.decode_bytes.load(Ordering::Relaxed),
        "max_decode_buffer_bytes": state.max_decode_buffer_bytes,
        "active_connections": state.metrics.active_connections.load(Ordering::Relaxed),
        "max_connections": state.max_connections,
        "in_flight_requests": state.metrics.in_flight_requests.load(Ordering::Relaxed),
        "active_compute_jobs": state.metrics.active_compute_jobs.load(Ordering::Relaxed),
    }))
}

async fn readyz(State(state): State<Arc<AppState>>) -> Response {
    if state.live_worker_groups.load(Ordering::Acquire) == 0 {
        debug!(
            event = "probe",
            path = "/readyz",
            status = 503u16,
            reason = "degraded"
        );
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "status": "degraded" })),
        )
            .into_response();
    }
    if state.queue_depth_sem.available_permits() == 0
        || state.ingress_bytes_sem.available_permits() == 0
    {
        debug!(
            event = "probe",
            path = "/readyz",
            status = 503u16,
            reason = "overloaded"
        );
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "status": "overloaded" })),
        )
            .into_response();
    }
    debug!(event = "probe", path = "/readyz", status = 200u16);
    (StatusCode::OK, Json(json!({ "status": "ready" }))).into_response()
}

async fn prometheus_metrics(State(state): State<Arc<AppState>>) -> Response {
    use std::fmt::Write as _;
    debug!(event = "probe", path = "/metrics", status = 200u16);
    let m = &state.metrics;
    let live_wg = state.live_worker_groups.load(Ordering::Relaxed);
    let ready = live_wg > 0
        && state.queue_depth_sem.available_permits() > 0
        && state.ingress_bytes_sem.available_permits() > 0;
    let mut body = format!(
        "# TYPE picurate_cpu_up gauge\n\
         picurate_cpu_up 1\n\
         # TYPE picurate_cpu_ready gauge\n\
         picurate_cpu_ready {}\n\
         # TYPE picurate_cpu_worker_groups gauge\n\
         picurate_cpu_worker_groups {}\n\
         # TYPE picurate_cpu_live_worker_groups gauge\n\
         picurate_cpu_live_worker_groups {}\n\
         # TYPE picurate_cpu_worker_threads gauge\n\
         picurate_cpu_worker_threads {}\n\
         # TYPE picurate_cpu_decode_threads gauge\n\
         picurate_cpu_decode_threads {}\n\
         # TYPE picurate_cpu_numa_replicas gauge\n\
         picurate_cpu_numa_replicas {}\n\
         # TYPE picurate_cpu_queue_depth gauge\n\
         picurate_cpu_queue_depth {}\n\
         # TYPE picurate_cpu_queue_capacity gauge\n\
         picurate_cpu_queue_capacity {}\n\
         # TYPE picurate_cpu_queued_bytes gauge\n\
         picurate_cpu_queued_bytes {}\n\
         # TYPE picurate_cpu_ingress_bytes gauge\n\
         picurate_cpu_ingress_bytes {}\n\
         # TYPE picurate_cpu_ingress_capacity_bytes gauge\n\
         picurate_cpu_ingress_capacity_bytes {}\n\
         # TYPE picurate_cpu_decode_buffer_bytes gauge\n\
         picurate_cpu_decode_buffer_bytes {}\n\
         # TYPE picurate_cpu_active_connections gauge\n\
         picurate_cpu_active_connections {}\n\
         # TYPE picurate_cpu_max_connections gauge\n\
         picurate_cpu_max_connections {}\n\
         # TYPE picurate_cpu_in_flight_requests gauge\n\
         picurate_cpu_in_flight_requests {}\n\
         # TYPE picurate_cpu_active_compute_jobs gauge\n\
         picurate_cpu_active_compute_jobs {}\n\
         # TYPE picurate_cpu_images_downscaled_total counter\n\
         picurate_cpu_images_downscaled_total {}\n\
         # TYPE picurate_cpu_audios_preprocessed_total counter\n\
         picurate_cpu_audios_preprocessed_total {}\n\
         # TYPE picurate_cpu_requests_total counter\n\
         picurate_cpu_requests_total{{status=\"ok\"}} {}\n\
         picurate_cpu_requests_total{{status=\"bad_request\"}} {}\n\
         picurate_cpu_requests_total{{status=\"overloaded\"}} {}\n\
         picurate_cpu_requests_total{{status=\"timeout\"}} {}\n\
         picurate_cpu_requests_total{{status=\"cancelled\"}} {}\n\
         picurate_cpu_requests_total{{status=\"error\"}} {}\n",
        usize::from(ready),
        state.worker_group_count,
        live_wg,
        state.total_threads,
        state.decode_threads,
        state.numa_replicas,
        current_queue_depth(&state),
        state.max_queue_depth,
        m.queued_bytes.load(Ordering::Relaxed),
        m.ingress_bytes.load(Ordering::Relaxed),
        state.max_ingress_bytes,
        m.decode_bytes.load(Ordering::Relaxed),
        m.active_connections.load(Ordering::Relaxed),
        state.max_connections,
        m.in_flight_requests.load(Ordering::Relaxed),
        m.active_compute_jobs.load(Ordering::Relaxed),
        m.images_downscaled.load(Ordering::Relaxed),
        m.audios_preprocessed.load(Ordering::Relaxed),
        m.requests_ok.load(Ordering::Relaxed),
        m.requests_bad_request.load(Ordering::Relaxed),
        m.requests_overloaded.load(Ordering::Relaxed),
        m.requests_timed_out.load(Ordering::Relaxed),
        m.requests_cancelled.load(Ordering::Relaxed),
        m.requests_internal_error.load(Ordering::Relaxed),
    );
    let loaded_kinds = state.models.loaded_model_kinds();
    let _ = writeln!(body, "# TYPE picurate_cpu_requests_by_model_total counter");
    for &model in &loaded_kinds {
        for kind in RequestKind::ALL {
            let v = m.requests_by_model_kind[model_kind_slot(model, kind)].load(Ordering::Relaxed);
            let _ = writeln!(
                body,
                "picurate_cpu_requests_by_model_total{{model=\"{}\",kind=\"{}\"}} {v}",
                model.id(),
                kind.metric_label()
            );
        }
    }
    let _ = writeln!(body, "# TYPE picurate_cpu_samples_total counter");
    for &model in &loaded_kinds {
        for kind in RequestKind::ALL {
            let v = m.samples_by_model_kind[model_kind_slot(model, kind)].load(Ordering::Relaxed);
            let _ = writeln!(
                body,
                "picurate_cpu_samples_total{{model=\"{}\",kind=\"{}\"}} {v}",
                model.id(),
                kind.metric_label()
            );
        }
    }
    let _ = writeln!(body, "# TYPE picurate_cpu_tokens_total counter");
    for &model in &loaded_kinds {
        for kind in RequestKind::ALL {
            let v = m.tokens_by_model_kind[model_kind_slot(model, kind)].load(Ordering::Relaxed);
            let _ = writeln!(
                body,
                "picurate_cpu_tokens_total{{model=\"{}\",kind=\"{}\"}} {v}",
                model.id(),
                kind.metric_label()
            );
        }
    }
    m.request_duration_hist
        .render_prometheus(&mut body, "picurate_cpu_request_duration_seconds");
    m.compute_duration_hist
        .render_prometheus(&mut body, "picurate_cpu_compute_duration_seconds");
    (
        StatusCode::OK,
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
        .into_response()
}

async fn model_list(State(state): State<Arc<AppState>>) -> Json<Value> {
    debug!(event = "probe", path = "/v1/models", status = 200u16);
    let models = &state.models;
    let limits = json!({
        "max_body_bytes": state.max_body_bytes,
        "max_ingress_bytes": state.max_ingress_bytes,
        "max_samples_per_request": state.max_samples_per_request,
        "max_queue_depth": state.max_queue_depth,
        "max_queued_bytes": state.max_queued_bytes,
        "max_decode_buffer_bytes": state.max_decode_buffer_bytes,
        "max_connections": state.max_connections,
        "max_image_pixels": state.max_image_pixels,
        "max_batch_size": state.max_batch_size,
    });
    let mut data = Vec::with_capacity(3);
    if let Some(gemma) = &models.gemma {
        let gemma_meta = gemma.dir.metadata();
        let gemma_bound_id = format!("embeddinggemma-2:native-{}", gemma_meta.precision);
        data.push(json!({
            "id": "embeddinggemma-2",
            "object": "model",
            "created": 0,
            "owned_by": "picurate",
            "repo": gemma_meta.repo.as_deref(),
            "revision": gemma_meta.revision.as_deref(),
            "precision": gemma_meta.precision,
            "database_model_id": Value::Null,
            "bound_database_model_id": gemma_bound_id,
            "dimensions": GEMMA_DIMENSIONS,
            "default_dimensions": 768,
            "context_length": gemma.text.config().max_length,
            "image_supported": gemma.full.is_some(),
            "audio_supported": gemma.full.is_some(),
            "max_audio_seconds": state.max_audio_seconds as f64,
            "tasks": TASK_NAMES,
            "limits": limits,
        }));
    }
    if let Some(siglip) = &models.siglip {
        let siglip_meta = siglip.dir.metadata();
        let siglip_bound_id = format!(
            "{SIGLIP_DATABASE_MODEL_ID}:native-{}@{}",
            siglip_meta.precision, models.siglip_seq_len
        );
        data.push(json!({
            "id": "siglip2-so400m-patch16-naflex",
            "object": "model",
            "created": 0,
            "owned_by": "picurate",
            "repo": siglip_meta.repo.as_deref(),
            "revision": siglip_meta.revision.as_deref(),
            "precision": siglip_meta.precision,
            "database_model_id": SIGLIP_DATABASE_MODEL_ID,
            "bound_database_model_id": siglip_bound_id,
            "dimensions": SIGLIP_DIMENSIONS,
            "default_dimensions": 1152,
            "patch_budget": models.siglip_seq_len,
            "image_supported": siglip.full.is_some(),
            "audio_supported": false,
            "logit_scale": siglip.text.logit_scale() as f64,
            "logit_bias": siglip.text.logit_bias() as f64,
            "limits": limits,
        }));
    }
    if let Some(tagger) = &models.tagger {
        let meta = tagger.dir.metadata();
        let repo = meta
            .repo
            .as_deref()
            .unwrap_or("pixai-labs/pixai-tagger-v1.0");
        let rev = meta.revision.as_deref().unwrap_or("main");
        let prec = if tagger.dir.is_w8a8_quantized() {
            "w8a8"
        } else {
            meta.precision.as_str()
        };
        data.push(json!({
            "id": "pixai-tagger-v1.0",
            "object": "model",
            "created": 0,
            "owned_by": "picurate",
            "endpoint": "/v1/tag",
            "vocabulary_endpoint": "/v1/tagger/vocabulary",
            "repo": repo,
            "revision": rev,
            "precision": prec,
            "dtype_name": format!("native-{prec}"),
            "database_model_id": format!("{repo}@{rev}"),
            "bound_database_model_id": format!("{repo}@{rev}"),
            "image_size": tagger.model.config().img_size,
            "num_classes": tagger.model.config().num_classes,
            "image_supported": true,
            "audio_supported": false,
            "limits": limits,
        }));
    }
    Json(json!({ "object": "list", "data": data, "limits": limits }))
}

async fn tagger_vocabulary(State(state): State<Arc<AppState>>) -> Response {
    debug!(
        event = "probe",
        path = "/v1/tagger/vocabulary",
        status = 200u16
    );
    match &state.models.tagger {
        Some(tagger) => (StatusCode::OK, Json(tagger.vocab_json.clone())).into_response(),
        None => ApiError::model_not_found("pixai-tagger-v1.0", &state.models.loaded_model_ids())
            .into_response(),
    }
}

fn parse_tag_image_entry(value: &Value) -> std::result::Result<Vec<u8>, ApiError> {
    match value {
        Value::String(url) => parse_data_url(url),
        Value::Object(obj) => {
            if let Some(url) = obj.get("image_url") {
                match url {
                    Value::String(s) => parse_data_url(s),
                    Value::Object(map) => {
                        let u = map.get("url").and_then(Value::as_str).ok_or_else(|| {
                            ApiError::bad_request(
                                "image_url object is missing string `url`",
                                Some("input"),
                            )
                        })?;
                        parse_data_url(u)
                    }
                    _ => Err(ApiError::bad_request(
                        "`image_url` must be a string or an object with `url`",
                        Some("input"),
                    )),
                }
            } else if let Some(Value::String(url)) = obj.get("url") {
                parse_data_url(url)
            } else {
                Err(ApiError::bad_request(
                    "tagger input object must contain `image_url` or `url`",
                    Some("input"),
                ))
            }
        }
        Value::Array(parts) if parts.len() == 1 => parse_tag_image_entry(&parts[0]),
        _ => Err(ApiError::bad_request(
            "tagger `input` items must be base64/data-URL strings or image_url objects",
            Some("input"),
        )),
    }
}

fn parse_string_list_param(val: &Value, param: &str) -> std::result::Result<Vec<String>, ApiError> {
    match val {
        Value::String(s) => Ok(split_tag_list(s)),
        Value::Array(arr) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let Some(s) = item.as_str() else {
                    return Err(ApiError::bad_request(
                        format!("`{param}` array entries must be strings"),
                        Some(param),
                    ));
                };
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    out.push(trimmed.to_owned());
                }
            }
            Ok(out)
        }
        _ => Err(ApiError::bad_request(
            format!("`{param}` must be a comma-separated string or an array of strings"),
            Some(param),
        )),
    }
}

fn parse_opt_finite_f64(
    obj: &serde_json::Map<String, Value>,
    key: &str,
) -> std::result::Result<Option<f64>, ApiError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let Some(f) = v.as_f64() else {
                return Err(ApiError::bad_request(
                    format!("`{key}` must be a finite number"),
                    Some(key),
                ));
            };
            if !f.is_finite() {
                return Err(ApiError::bad_request(
                    format!("`{key}` must be a finite number"),
                    Some(key),
                ));
            }
            Ok(Some(f))
        }
    }
}

fn parse_opt_bool(
    obj: &serde_json::Map<String, Value>,
    key: &str,
) -> std::result::Result<Option<bool>, ApiError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(ApiError::bad_request(
            format!("`{key}` must be a boolean"),
            Some(key),
        )),
    }
}

const KNOWN_NESTED_CAPTION_KEYS: [&str; 24] = [
    "include_scored",
    "style",
    "caption_separator",
    "separator",
    "threshold",
    "thresholds",
    "general_threshold",
    "character_threshold",
    "copyright_threshold",
    "meta_threshold",
    "artist_threshold",
    "no_artist",
    "override_artist_tag",
    "override_artists",
    "rating",
    "meta",
    "resolution",
    "prefix",
    "always_first_tags",
    "always_first",
    "undesired_tags",
    "undesired",
    "tag_replacement",
    "replacements",
];

const KNOWN_TOP_TAG_KEYS: [&str; 30] = [
    "model",
    "input",
    "images",
    "score_floor",
    "encoding_format",
    "caption",
    "include_caption",
    "include_scored",
    "style",
    "caption_separator",
    "separator",
    "threshold",
    "thresholds",
    "general_threshold",
    "character_threshold",
    "copyright_threshold",
    "meta_threshold",
    "artist_threshold",
    "no_artist",
    "override_artist_tag",
    "override_artists",
    "rating",
    "meta",
    "resolution",
    "prefix",
    "always_first_tags",
    "always_first",
    "undesired_tags",
    "undesired",
    "tag_replacement",
];

fn parse_thresholds_object(
    val: &Value,
    out: &mut HashMap<String, f64>,
) -> std::result::Result<(), ApiError> {
    let Some(map) = val.as_object() else {
        return Err(ApiError::bad_request(
            "`thresholds` must be a JSON object mapping category names to finite numbers",
            Some("thresholds"),
        ));
    };
    for (cat, raw_v) in map {
        if !matches!(
            cat.as_str(),
            "general" | "character" | "copyright" | "artist" | "meta"
        ) {
            let safe_cat = sanitize_for_message(cat, 64);
            return Err(ApiError::bad_request(
                format!(
                    "unknown threshold category `{safe_cat}`; expected general, character, copyright, artist, or meta"
                ),
                Some("thresholds"),
            ));
        }
        let Some(f) = raw_v.as_f64().filter(|f| f.is_finite()) else {
            return Err(ApiError::bad_request(
                format!("`thresholds.{cat}` must be a finite number"),
                Some("thresholds"),
            ));
        };
        out.insert(cat.clone(), f);
    }
    Ok(())
}

fn parse_tag_caption_options(
    top: &serde_json::Map<String, Value>,
    encoding_format: TagEncodingFormat,
) -> std::result::Result<(Option<CaptionOptions>, bool), ApiError> {
    for key in top.keys() {
        if key != "replacements" && !KNOWN_TOP_TAG_KEYS.contains(&key.as_str()) {
            let safe_key = sanitize_for_message(key, 64);
            return Err(ApiError::bad_request(
                format!("unknown `/v1/tag` request parameter `{safe_key}`"),
                Some("caption"),
            ));
        }
    }

    let nested = match top.get("caption") {
        None | Some(Value::Null) => None,
        Some(Value::Object(map)) => {
            for key in map.keys() {
                if !KNOWN_NESTED_CAPTION_KEYS.contains(&key.as_str()) {
                    let safe_key = sanitize_for_message(key, 64);
                    return Err(ApiError::bad_request(
                        format!("unknown `caption` option `{safe_key}`"),
                        Some("caption"),
                    ));
                }
            }
            Some(map)
        }
        Some(_) => {
            return Err(ApiError::bad_request(
                "`caption` must be a JSON object",
                Some("caption"),
            ));
        }
    };
    let get_field = |key: &str| -> Option<&Value> {
        nested
            .and_then(|m| m.get(key))
            .filter(|v| !v.is_null())
            .or_else(|| top.get(key).filter(|v| !v.is_null()))
    };
    let get_either = |a: &'static str, b: &'static str| -> Option<(&'static str, &Value)> {
        if let Some(v) = get_field(a) {
            Some((a, v))
        } else {
            get_field(b).map(|v| (b, v))
        }
    };

    let any_caption_key = nested.is_some()
        || top.get("include_caption").is_some_and(|v| !v.is_null())
        || KNOWN_NESTED_CAPTION_KEYS
            .iter()
            .any(|k| top.get(*k).is_some_and(|v| !v.is_null()));

    let include_scored = parse_opt_bool(top, "include_scored")?
        .or(match nested {
            Some(m) => parse_opt_bool(m, "include_scored")?,
            None => None,
        })
        .unwrap_or(false);
    let include_caption_flag = parse_opt_bool(top, "include_caption")?;
    let wants_caption = encoding_format == TagEncodingFormat::Caption
        || include_scored
        || include_caption_flag.unwrap_or(any_caption_key);
    if !wants_caption {
        return Ok((None, false));
    }

    let style = match get_field("style") {
        None => CaptionStyle::Anima,
        Some(Value::String(s)) => {
            CaptionStyle::parse(s).map_err(|msg| ApiError::bad_request(msg, Some("style")))?
        }
        Some(_) => {
            return Err(ApiError::bad_request(
                "`style` must be \"anima\" or \"sdxl\"",
                Some("style"),
            ));
        }
    };

    let separator = match get_either("caption_separator", "separator") {
        None => ", ".to_owned(),
        Some((_, Value::String(s))) => s.clone(),
        Some((k, _)) => {
            return Err(ApiError::bad_request(
                format!("`{k}` must be a string"),
                Some(k),
            ));
        }
    };

    let get_f64 = |key: &str| -> std::result::Result<Option<f64>, ApiError> {
        if let Some(m) = nested
            && let Some(val) = parse_opt_finite_f64(m, key)?
        {
            return Ok(Some(val));
        }
        parse_opt_finite_f64(top, key)
    };
    let get_bool = |key: &str| -> std::result::Result<Option<bool>, ApiError> {
        if let Some(m) = nested
            && let Some(val) = parse_opt_bool(m, key)?
        {
            return Ok(Some(val));
        }
        parse_opt_bool(top, key)
    };

    let mut thresholds = HashMap::new();
    // Accept `CaptionOptions.to_json()` `thresholds: {category: value}` at top-level and nested (`PT-08`).
    if let Some(top_th) = top.get("thresholds").filter(|v| !v.is_null()) {
        parse_thresholds_object(top_th, &mut thresholds)?;
    }
    if let Some(nested_th) = nested
        .and_then(|m| m.get("thresholds"))
        .filter(|v| !v.is_null())
    {
        parse_thresholds_object(nested_th, &mut thresholds)?;
    }

    let global_th = get_f64("threshold")?;
    for (cat, key) in [
        ("general", "general_threshold"),
        ("character", "character_threshold"),
        ("copyright", "copyright_threshold"),
        ("meta", "meta_threshold"),
    ] {
        if let Some(v) = get_f64(key)? {
            thresholds.insert(cat.to_owned(), v);
        } else if let Some(g) = global_th {
            thresholds.entry(cat.to_owned()).or_insert(g);
        }
    }
    let no_artist = get_bool("no_artist")?.unwrap_or(false);
    if no_artist {
        thresholds.insert("artist".to_owned(), 2.0);
    } else if let Some(v) = get_f64("artist_threshold")? {
        thresholds.insert("artist".to_owned(), v);
    }

    let rating = get_bool("rating")?.unwrap_or(true);
    let meta = match get_field("meta") {
        None => MetaMode::Filtered,
        Some(Value::String(s)) => {
            MetaMode::parse(s).map_err(|msg| ApiError::bad_request(msg, Some("meta")))?
        }
        Some(_) => {
            return Err(ApiError::bad_request(
                "`meta` must be \"filtered\", \"all\", or \"none\"",
                Some("meta"),
            ));
        }
    };
    let resolution = match get_field("resolution") {
        None => ResolutionMode::Size,
        Some(Value::String(s)) => ResolutionMode::parse(s)
            .map_err(|msg| ApiError::bad_request(msg, Some("resolution")))?,
        Some(_) => {
            return Err(ApiError::bad_request(
                "`resolution` must be \"size\", \"predicted\", or \"none\"",
                Some("resolution"),
            ));
        }
    };

    let prefix = match get_field("prefix") {
        None => Vec::new(),
        Some(v) => parse_string_list_param(v, "prefix")?,
    };
    let always_first = match get_either("always_first_tags", "always_first") {
        None => match style {
            CaptionStyle::Anima => Vec::new(),
            CaptionStyle::Sdxl => vec!["1girl".to_owned(), "1boy".to_owned()],
        },
        Some((k, v)) => parse_string_list_param(v, k)?,
    };
    let override_artists = match get_either("override_artist_tag", "override_artists") {
        None => None,
        Some((k, v)) => {
            let parsed: Vec<String> = parse_string_list_param(v, k)?
                .into_iter()
                .map(|a| normalize_tag(a.trim_start_matches('@')))
                .filter(|a| !a.is_empty())
                .collect();
            if parsed.is_empty() {
                None
            } else {
                Some(parsed)
            }
        }
    };
    let undesired = match get_either("undesired_tags", "undesired") {
        None => HashSet::new(),
        Some((k, v)) => parse_string_list_param(v, k)?
            .into_iter()
            .map(|t| normalize_tag(&t))
            .collect(),
    };
    let replacements = match get_either("tag_replacement", "replacements") {
        None => HashMap::new(),
        Some((k, Value::String(s))) => {
            parse_replacements(s).map_err(|msg| ApiError::bad_request(msg, Some(k)))?
        }
        Some((k, Value::Object(map))) => {
            let mut out = HashMap::with_capacity(map.len());
            for (src, dst_val) in map {
                let Some(dst) = dst_val.as_str() else {
                    return Err(ApiError::bad_request(
                        format!("`{k}` object values must be strings"),
                        Some(k),
                    ));
                };
                out.insert(normalize_tag(src), normalize_tag(dst));
            }
            out
        }
        Some((k, _)) => {
            return Err(ApiError::bad_request(
                format!("`{k}` must be a 'src,dst;...' string or a JSON object"),
                Some(k),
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

fn parse_tag_request(
    value: Value,
    has_tagger: bool,
    loaded_models: &[&str],
    max_samples: usize,
) -> std::result::Result<ParsedTagRequest, ApiError> {
    let object = value
        .as_object()
        .ok_or_else(|| ApiError::bad_request("request body must be a JSON object", None))?;
    let model_name = match object.get("model") {
        None | Some(Value::Null) => "pixai-tagger-v1.0",
        Some(Value::String(name)) if !name.is_empty() => name.as_str(),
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

    let score_floor = match object.get("score_floor") {
        None | Some(Value::Null) => 0.05f32,
        Some(v) => {
            let Some(f) = v.as_f64() else {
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

    let encoding_format = match object.get("encoding_format") {
        None | Some(Value::Null) => TagEncodingFormat::Sparse,
        Some(Value::String(s)) if s == "sparse" => TagEncodingFormat::Sparse,
        Some(Value::String(s)) if s == "probs_base64" || s == "base64" => {
            TagEncodingFormat::ProbsBase64
        }
        Some(Value::String(s)) if s == "caption" => TagEncodingFormat::Caption,
        Some(_) => {
            return Err(ApiError::bad_request(
                "`encoding_format` must be \"sparse\", \"probs_base64\", or \"caption\"",
                Some("encoding_format"),
            ));
        }
    };

    let (caption_options, include_scored) = parse_tag_caption_options(object, encoding_format)?;

    let input = object
        .get("input")
        .or_else(|| object.get("images"))
        .ok_or_else(|| ApiError::bad_request("`input` is required", Some("input")))?;
    let raw_items: Vec<&Value> = match input {
        Value::Array(arr) => {
            if arr.is_empty() {
                return Err(ApiError::bad_request(
                    "`input` must not be empty",
                    Some("input"),
                ));
            }
            if arr.len() > max_samples {
                return Err(ApiError::bad_request(
                    format!(
                        "`input` has {} items; server limit is {max_samples}",
                        arr.len()
                    ),
                    Some("input"),
                ));
            }
            arr.iter().collect()
        }
        single => vec![single],
    };

    let mut items = Vec::with_capacity(raw_items.len());
    for entry in raw_items {
        let bytes = parse_tag_image_entry(entry)?;
        items.push(TagImageItem {
            encoded: bytes,
            chw_u8: None,
            width: 0,
            height: 0,
            format: "UNKNOWN",
        });
    }

    Ok(ParsedTagRequest {
        items,
        score_floor,
        encoding_format,
        caption_options,
        include_scored,
    })
}

/// Stage 1 (`/v1/tag`): Decode and white-composite all images across `decode_pool` using a
/// request-owned `JoinSet` bounded to `decode_threads` concurrent jobs, per-item `IngressGuard`
/// accounting, and `catch_unwind` isolation (`SRV-01`, `SRV-05`, `SRV-11`, `SH-02`, `SS-03`).
async fn decode_and_preprocess_tag_request(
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

    let total_jobs = jobs.len();
    let per_req_limit = state.decode_threads.max(1);
    let mut jobs_iter = jobs.into_iter();
    let mut join_set = tokio::task::JoinSet::new();

    let spawn_tag_job = |join_set: &mut tokio::task::JoinSet<
        std::result::Result<(usize, usize, usize, &'static str, Vec<u8>), ApiError>,
    >,
                         (idx, encoded, item_ingress, est_decode_bytes): (
        usize,
        Vec<u8>,
        Option<IngressGuard>,
        usize,
    )| {
        let st = state.clone();
        let ab = abandoned_flag.clone();
        join_set.spawn(async move {
            let label = format!("image {idx}");
            let dec_guard =
                acquire_decode_buffer_guard(&st, est_decode_bytes, &label, deadline).await?;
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
        });
    };

    for _ in 0..per_req_limit {
        let Some(job) = jobs_iter.next() else {
            break;
        };
        spawn_tag_job(&mut join_set, job);
    }

    let mut results = Vec::with_capacity(total_jobs);
    while !join_set.is_empty() {
        let joined = tokio::select! {
            _ = wait_for_drain_cut(state) => {
                return Err(ApiError::drain_timeout());
            }
            _ = sleep_until_deadline(deadline) => {
                return Err(ApiError::gateway_timeout("request timed out"));
            }
            next = join_set.join_next() => next,
        };
        let Some(res) = joined else {
            break;
        };
        match res {
            Ok(Ok(tuple)) => {
                results.push(tuple);
                if let Some(next_job) = jobs_iter.next() {
                    spawn_tag_job(&mut join_set, next_job);
                }
            }
            Ok(Err(err)) => return Err(err),
            Err(join_err) => {
                return Err(ApiError::internal(format!(
                    "tagger decode task failed: {join_err}"
                )));
            }
        }
    }

    for (idx, orig_w, orig_h, fmt, chw) in results {
        let item = &mut request.items[idx];
        item.width = orig_w;
        item.height = orig_h;
        item.format = fmt;
        item.chw_u8 = Some(chw);
    }
    Ok(())
}

fn tag_response(tagger: &LoadedTagger, computed: ComputedTags) -> Response {
    let num_classes = computed.num_classes;
    let count = computed.items.len();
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
                "prompt_tokens": computed.prompt_tokens,
                "total_tokens": computed.prompt_tokens,
            }
        })),
    )
        .into_response()
}

async fn tag_images(State(state): State<Arc<AppState>>, request: Request) -> Response {
    let AdmittedJsonBody {
        mut audit,
        _in_flight,
        deadline,
        ingress_guard,
        value,
    } = match admit_and_read_json_body(&state, request).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };

    let loaded_models = state.models.loaded_model_ids();
    let tagger = &state.models.tagger;
    let mut parsed = match parse_tag_request(
        value,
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
    audit.set_tag_parsed(img_count);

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
    let ticket = match acquire_queue_ticket(&state, est_queued_bytes, deadline).await {
        Ok(t) => t,
        Err(error) => return audit.finish_counted_error(error),
    };

    let item_meta: Vec<(usize, usize, &'static str)> = parsed
        .items
        .iter()
        .map(|it| (it.width, it.height, it.format))
        .collect();
    let (response_tx, response_rx) = oneshot::channel();
    let pending = PendingTagRequest {
        req_id: audit.req_id.clone(),
        request: parsed,
        item_meta,
        next_idx: 0,
        all_probs: Vec::with_capacity(img_count * num_classes),
        compute_micros: 0,
        first_queue_micros: None,
        enqueued_at: Instant::now(),
        deadline,
        abandoned_flag: audit.abandoned_flag.clone(),
        _ticket: ticket,
        response: response_tx,
    };
    if !state.work_queue.enqueue_tag(pending) {
        return audit.finish_counted_error(ApiError::drain_timeout());
    }

    match await_worker_response(audit, deadline, response_rx, "tagger worker").await {
        Ok((audit, computed)) => audit.finish_tag_ok(tagger, computed),
        Err(resp) => resp,
    }
}

async fn not_found() -> ApiError {
    ApiError::not_found()
}

fn load_models(config: &ServerConfig) -> Result<ModelSet> {
    if config.embeddinggemma_dir.is_none()
        && config.siglip2_dir.is_none()
        && config.tagger_dir.is_none()
    {
        return Err(Error::new(
            "serve requires at least one of --embeddinggemma-dir, --siglip2-dir, or --tagger-dir",
        ));
    }
    if config.siglip2_dir.is_some() && config.siglip_seq_len == 0 {
        return Err(Error::new("SigLIP2 patch budget must be positive"));
    }

    let gemma = match &config.embeddinggemma_dir {
        Some(dir_path) => {
            let dir = ModelDir::load_ram(dir_path)?;
            let is_full = match dir.metadata().model.as_str() {
                "embeddinggemma2_text" => false,
                "embeddinggemma2" => true,
                other => {
                    return Err(Error::new(format!(
                        "{} is not an EmbeddingGemma 2 model directory (model {other:?})",
                        dir_path.display()
                    )));
                }
            };
            let full = if is_full {
                Some(EmbeddingGemma2Model::from_dir(&dir)?)
            } else {
                None
            };
            let text = match &full {
                Some(m) => m.text.clone(),
                None => EmbeddingGemma2TextModel::from_dir(&dir)?,
            };
            let tokenizer = EmbeddingGemma2Tokenizer::from_dir(&dir)?;
            Some(LoadedGemma {
                dir,
                tokenizer,
                text,
                full,
            })
        }
        None => None,
    };

    let siglip = match &config.siglip2_dir {
        Some(dir_path) => {
            let dir = ModelDir::load_ram(dir_path)?;
            let is_full = match dir.metadata().model.as_str() {
                "siglip2_text" => false,
                "siglip2" => true,
                other => {
                    return Err(Error::new(format!(
                        "{} is not a SigLIP2 model directory (model {other:?})",
                        dir_path.display()
                    )));
                }
            };
            let full = if is_full {
                Some(Siglip2Model::from_dir(&dir)?)
            } else {
                None
            };
            let text = match &full {
                Some(m) => m.text.clone(),
                None => Siglip2TextModel::from_dir(&dir)?,
            };
            let tokenizer =
                Siglip2Tokenizer::from_dir(&dir, text.config().max_position_embeddings)?;
            Some(LoadedSiglip {
                dir,
                tokenizer,
                text,
                full,
            })
        }
        None => None,
    };

    let tagger = match &config.tagger_dir {
        Some(dir_path) => {
            let dir = ModelDir::load_ram(dir_path)?;
            if dir.metadata().model != "pixai_tagger" {
                return Err(Error::new(format!(
                    "{} is not a PixAI tagger model directory (model {:?})",
                    dir_path.display(),
                    dir.metadata().model
                )));
            }
            let model = PixaiTaggerModel::from_dir(&dir)?;
            let num_classes = model.config().num_classes;
            let extra = &dir.metadata().extra;
            let tag_names: Vec<String> = extra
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
            if tag_names.len() != num_classes {
                return Err(Error::new(format!(
                    "pixai_tagger tags length {} != num_classes {num_classes}",
                    tag_names.len()
                )));
            }
            let mut tag_categories = vec![String::new(); num_classes];
            let mut rating_indices = Vec::new();
            let mut offset = 0usize;
            let split = extra
                .get("tags_split")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    Error::new("pixai_tagger config.json extra is missing `tags_split`")
                })?;
            for entry in split {
                let pair = entry.as_array().filter(|a| a.len() == 2).ok_or_else(|| {
                    Error::new("pixai_tagger `tags_split` entry must be [name, count]")
                })?;
                let cat = pair[0]
                    .as_str()
                    .ok_or_else(|| Error::new("pixai_tagger category name must be a string"))?;
                let count = pair[1]
                    .as_u64()
                    .ok_or_else(|| Error::new("pixai_tagger category count must be an integer"))?
                    as usize;
                let norm_cat = if cat == "style" { "artist" } else { cat };
                for idx in offset..(offset + count).min(num_classes) {
                    tag_categories[idx] = norm_cat.to_owned();
                    if norm_cat == "rating" {
                        rating_indices.push(idx);
                    }
                }
                offset += count;
            }
            let meta = dir.metadata();
            let repo = meta
                .repo
                .as_deref()
                .unwrap_or("pixai-labs/pixai-tagger-v1.0");
            let rev = meta.revision.as_deref().unwrap_or("main");
            let prec = if dir.is_w8a8_quantized() {
                "w8a8"
            } else {
                meta.precision.as_str()
            };
            let vocab_json = json!({
                "model": "pixai-tagger-v1.0",
                "model_id": format!("{repo}@{rev}"),
                "precision": prec,
                "dtype_name": format!("native-{prec}"),
                "image_size": model.config().img_size,
                "num_classes": num_classes,
                "tags": extra.get("tags").cloned().unwrap_or(Value::Null),
                "tags_split": extra.get("tags_split").cloned().unwrap_or(Value::Null),
                "category_best_threshold": extra.get("category_best_threshold").cloned().unwrap_or(Value::Null),
                "tags_best_threshold": extra.get("tags_best_threshold").cloned().unwrap_or(Value::Null),
            });
            let vocab = TaggerVocabulary::from_extra(extra, num_classes)?;
            Some(LoadedTagger {
                dir,
                model,
                tag_names,
                tag_categories,
                rating_indices,
                vocab,
                vocab_json,
            })
        }
        None => None,
    };

    Ok(ModelSet {
        gemma,
        siglip,
        tagger,
        siglip_seq_len: config.siglip_seq_len,
    })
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
            let mut cu_seqlens = Vec::new();
            cu_seqlens.push(0usize);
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

#[inline]
fn record_first_queue_micros(slot: &mut Option<u64>, enqueued_at: Instant, now: Instant) -> u64 {
    *slot.get_or_insert_with(|| {
        u64::try_from(now.saturating_duration_since(enqueued_at).as_micros()).unwrap_or(u64::MAX)
    })
}

#[inline]
fn heavy_media_chunk_cap(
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

/// Stage 3: Execute exactly ONE cost-bounded sub-batch per scheduler turn on one `WorkerGroup`
/// (`SRV-02`, `SRV-03`, `SRV-17`, `SS-01`, `SS-02`, `SS-06`). Requests with remaining sub-batches
/// yield to the back of their queue (round-robin) so waiting single-chunk requests of the same
/// model interleave fairly, and timed-out/cancelled forwards abort cooperatively at the next layer.
async fn group_worker_loop(
    state: Arc<AppState>,
    group: Arc<crate::runtime::WorkerGroup>,
    models: Arc<ModelSet>,
    work_queue: Arc<SharedWorkQueue>,
    max_batch_size: usize,
    batch_window_ms: u64,
) {
    let window = Duration::from_millis(batch_window_ms);
    let wg_id = group.id();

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
                let Some(first) = check_live_text(first) else {
                    continue;
                };
                let can_coalesce =
                    first.is_single_coalesceable_batch(max_batch_size) && max_batch_size > 1;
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
                            let remaining = coal_deadline
                                .saturating_duration_since(tokio::time::Instant::now());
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

                // Build bounded sub-batch slices (`<= max_batch_size` samples and `<= MAX_TEXT_SUBBATCH_TOKENS` tokens).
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
                    let _ = record_first_queue_micros(
                        &mut req.first_queue_micros,
                        req.enqueued_at,
                        compute_started,
                    );
                }

                let _compute_guard = ActiveComputeGuard::enter(state.clone());
                let wg = group.clone();
                let worker_models = models.clone();
                let slices_cl = slices.clone();
                let drain_abort = state.clone();
                let (returned_batch, step_res) = tokio::task::spawn_blocking(move || {
                    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let abort_flag = if batch.len() == 1 {
                            batch[0].abandoned_flag.clone()
                        } else {
                            drain_abort.drain_cut.clone()
                        };
                        wg.install_cancellable(abort_flag, || {
                            compute_tokenized_text_subbatch(
                                &worker_models,
                                model_kind,
                                &batch,
                                &slices_cl,
                            )
                        })
                    }));
                    let res = match outcome {
                        Ok(r) => r,
                        Err(payload) => {
                            let msg = panic_payload_message(payload);
                            let ids: Vec<&str> = batch.iter().map(|r| r.req_id.as_str()).collect();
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
                })
                .await
                .unwrap_or_else(|join_err| {
                    (
                        Vec::new(),
                        Err(ApiError::internal(format!(
                            "inference worker failed: {join_err}"
                        ))),
                    )
                });
                let elapsed_us =
                    u64::try_from(compute_started.elapsed().as_micros()).unwrap_or(u64::MAX);

                match step_res {
                    Ok(chunk_outs) => {
                        for ((mut req, sl), (vecs, toks)) in
                            returned_batch.into_iter().zip(slices).zip(chunk_outs)
                        {
                            req.vectors.extend_from_slice(&vecs);
                            req.prompt_tokens += toks;
                            req.compute_micros = req.compute_micros.saturating_add(elapsed_us);
                            req.next_idx = sl.end;
                            req.last_batch_samples = req.last_batch_samples.max(sub_samples);

                            if req.next_idx < req.payload.sample_count() {
                                if let Some(live) = check_live_text(req) {
                                    work_queue.requeue_text_back(live);
                                }
                            } else {
                                let total_count = req.payload.sample_count();
                                let q_us = req.first_queue_micros.unwrap_or(0);
                                let _ = req.response.send(Ok(ComputedEmbeddings {
                                    model_id: req.model.id(),
                                    vectors: req.vectors,
                                    count: total_count,
                                    dimensions: req.dimensions,
                                    prompt_tokens: req.prompt_tokens,
                                    encoding_format: req.encoding_format,
                                    worker_group: wg_id,
                                    batch_samples: req.last_batch_samples.max(total_count),
                                    queue_micros: q_us,
                                    compute_micros: req.compute_micros,
                                }));
                            }
                        }
                    }
                    Err(err) => {
                        for req in returned_batch {
                            let _ = req.response.send(Err(ApiError {
                                status: err.status,
                                message: err.message.clone(),
                                param: err.param.clone(),
                                code: err.code.clone(),
                                error_type: err.error_type,
                                retry_after_secs: err.retry_after_secs,
                            }));
                        }
                    }
                }
            }

            WorkItem::Heavy(pending) => {
                let Some(mut pending) = check_live_heavy(pending) else {
                    continue;
                };
                let chunk_media_cap = heavy_media_chunk_cap(
                    pending.request.model,
                    pending.request.max_soft_tokens,
                    models.siglip_seq_len,
                    max_batch_size,
                );
                let chunk_sample_cap = max_batch_size.clamp(1, 4);
                let compute_started = Instant::now();
                let _ = record_first_queue_micros(
                    &mut pending.first_queue_micros,
                    pending.enqueued_at,
                    compute_started,
                );

                // Check whether the current sample is an EmbeddingGemma 2 sample with `> chunk_media_cap` media parts (`SRV-17`).
                let cur_idx = pending.next_idx;
                let sample_media_parts = pending.request.samples[cur_idx]
                    .parts
                    .iter()
                    .filter(|p| !matches!(p, InputPart::Text(_)))
                    .count();
                let use_large_sample_stepper = pending.large_sample.is_some()
                    || (pending.request.model == ModelKind::EmbeddingGemma2
                        && sample_media_parts > chunk_media_cap);

                let _compute_guard = ActiveComputeGuard::enter(state.clone());
                if use_large_sample_stepper {
                    let existing_ls = pending.large_sample.take();
                    let sample_for_plan = existing_ls
                        .is_none()
                        .then(|| pending.request.samples[cur_idx].clone());
                    let prompt_for_plan = pending.request.prompt.clone();
                    let max_soft_tokens = pending.request.max_soft_tokens;
                    let dimensions = pending.request.dimensions;
                    let normalize = pending.request.normalize;
                    let ab_flag = pending.abandoned_flag.clone();
                    let req_id_cl = pending.req_id.clone();
                    let wg = group.clone();
                    let worker_models = models.clone();

                    enum LargeStepOutcome {
                        MoreMedia(Box<LargeGemmaSampleState>),
                        FinishedSample { vec: Vec<f32>, tokens: usize },
                    }

                    let step = tokio::task::spawn_blocking(move || {
                        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            wg.install_cancellable(ab_flag, || -> std::result::Result<LargeStepOutcome, ApiError> {
                                let Some(gemma) = &worker_models.gemma else {
                                    return Err(ApiError::model_not_found(
                                        ModelKind::EmbeddingGemma2.id(),
                                        &worker_models.loaded_model_ids(),
                                    ));
                                };
                                let Some(full) = &gemma.full else {
                                    return Err(ApiError::bad_request(
                                        "multimodal image/audio inputs require a server loaded with a full embeddinggemma2 model",
                                        Some("input"),
                                    ));
                                };
                                let mut ls = match existing_ls {
                                    Some(ls) => ls,
                                    None => {
                                        let sample_ref = sample_for_plan
                                            .as_ref()
                                            .expect("sample cloned when large_sample is None");
                                        Box::new(plan_gemma_multimodal_sample(
                                            gemma,
                                            cur_idx,
                                            sample_ref,
                                            prompt_for_plan.as_deref(),
                                        )?)
                                    }
                                };
                                if ls.next_image < ls.downscaled_images.len() {
                                    let end_img = (ls.next_image + chunk_media_cap)
                                        .min(ls.downscaled_images.len());
                                    let count = end_img - ls.next_image;
                                    let max_patches =
                                        max_soft_tokens * GEMMA_POOLING * GEMMA_POOLING;
                                    let mut pixel_values = Vec::new();
                                    let mut position_ids = Vec::new();
                                    for img in &ls.downscaled_images[ls.next_image..end_img] {
                                        let prep = patchify_gemma_downscaled(img, max_soft_tokens)
                                            .map_err(map_engine_error)?;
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
                                    return Ok(LargeStepOutcome::MoreMedia(ls));
                                }
                                if ls.next_audio < ls.preprocessed_audios.len() {
                                    let aud_cap = max_batch_size.clamp(1, 2);
                                    let end_aud = (ls.next_audio + aud_cap)
                                        .min(ls.preprocessed_audios.len());
                                    let soft = full
                                        .audio
                                        .encode_clips_with_trace(
                                            &ls.preprocessed_audios[ls.next_audio..end_aud],
                                            |_, _, _| Ok(()),
                                        )
                                        .map_err(map_engine_error)?;
                                    ls.audio_soft_tokens.extend_from_slice(&soft);
                                    ls.next_audio = end_aud;
                                    return Ok(LargeStepOutcome::MoreMedia(ls));
                                }

                                let cu_seqlens = [0usize, ls.input_ids.len()];
                                let img_feats = (!ls.vision_soft_tokens.is_empty())
                                    .then_some(ls.vision_soft_tokens.as_slice());
                                let aud_feats = (!ls.audio_soft_tokens.is_empty())
                                    .then_some(ls.audio_soft_tokens.as_slice());
                                let raw = full
                                    .text
                                    .encode_packed_with_multimodal(
                                        &ls.input_ids,
                                        &cu_seqlens,
                                        img_feats,
                                        aud_feats,
                                    )
                                    .map_err(map_engine_error)?;
                                let vec = slice_or_normalize_gemma_rows(
                                    &raw,
                                    full.text.config().embedding_dim,
                                    dimensions,
                                    normalize,
                                );
                                Ok(LargeStepOutcome::FinishedSample {
                                    vec,
                                    tokens: ls.input_ids.len(),
                                })
                            })
                        }));
                        match outcome {
                            Ok(r) => r,
                            Err(payload) => {
                                let msg = panic_payload_message(payload);
                                error!(
                                    event = "worker_panic",
                                    wg = wg_id,
                                    kind = "heavy_stepper",
                                    req = %req_id_cl,
                                    panic = ?msg,
                                );
                                Err(ApiError::internal(format!(
                                    "inference worker panicked: {msg}"
                                )))
                            }
                        }
                    })
                    .await;

                    let elapsed_us =
                        u64::try_from(compute_started.elapsed().as_micros()).unwrap_or(u64::MAX);
                    pending.compute_micros = pending.compute_micros.saturating_add(elapsed_us);

                    match step {
                        Ok(Ok(LargeStepOutcome::MoreMedia(next_ls))) => {
                            pending.large_sample = Some(next_ls);
                            if let Some(live) = check_live_heavy(pending) {
                                work_queue.requeue_heavy_back(live);
                            }
                        }
                        Ok(Ok(LargeStepOutcome::FinishedSample { vec, tokens })) => {
                            pending.all_vectors.extend_from_slice(&vec);
                            pending.total_tokens += tokens;
                            pending.next_idx += 1;
                            if pending.next_idx < pending.request.samples.len() {
                                if let Some(live) = check_live_heavy(pending) {
                                    work_queue.requeue_heavy_back(live);
                                }
                            } else {
                                let total_samples = pending.request.samples.len();
                                let q_us = pending.first_queue_micros.unwrap_or(0);
                                let _ = pending.response.send(Ok(ComputedEmbeddings {
                                    model_id: pending.request.model.id(),
                                    vectors: pending.all_vectors,
                                    count: total_samples,
                                    dimensions: pending.request.dimensions,
                                    prompt_tokens: pending.total_tokens,
                                    encoding_format: pending.request.encoding_format,
                                    worker_group: wg_id,
                                    batch_samples: total_samples,
                                    queue_micros: q_us,
                                    compute_micros: pending.compute_micros,
                                }));
                            }
                        }
                        Ok(Err(api_err)) => {
                            let _ = pending.response.send(Err(api_err));
                        }
                        Err(join_err) => {
                            let _ = pending.response.send(Err(ApiError::internal(format!(
                                "inference worker failed: {join_err}"
                            ))));
                        }
                    }
                    continue;
                }

                // Cost-bounded multi-sample heavy sub-batch (`SS-02`): bound by sample count,
                // cost-weighted media cap (`chunk_media_cap`), and expanded token cap (`MAX_TEXT_SUBBATCH_TOKENS`).
                let total_samples = pending.request.samples.len();
                let mut end_idx = cur_idx;
                let mut chunk_media = 0usize;
                let mut chunk_tokens = 0usize;
                while end_idx < total_samples && (end_idx - cur_idx) < chunk_sample_cap {
                    let media_parts = pending.request.samples[end_idx]
                        .parts
                        .iter()
                        .filter(|p| !matches!(p, InputPart::Text(_)))
                        .count();
                    let tok_cost = pending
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

                let chunk_vec = pending.request.samples[cur_idx..end_idx].to_vec();
                let prompt_cl = pending.request.prompt.clone();
                let model = pending.request.model;
                let max_soft_tokens = pending.request.max_soft_tokens;
                let dimensions = pending.request.dimensions;
                let normalize = pending.request.normalize;
                let ab_flag = pending.abandoned_flag.clone();
                let req_id_cl = pending.req_id.clone();
                let wg = group.clone();
                let worker_models = models.clone();
                let step = tokio::task::spawn_blocking(move || {
                    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        wg.install_cancellable(ab_flag, || {
                            compute_heavy_subbatch(
                                &worker_models,
                                model,
                                &chunk_vec,
                                prompt_cl.as_deref(),
                                max_soft_tokens,
                                dimensions,
                                normalize,
                            )
                        })
                    }));
                    match outcome {
                        Ok(r) => r,
                        Err(payload) => {
                            let msg = panic_payload_message(payload);
                            error!(
                                event = "worker_panic",
                                wg = wg_id,
                                kind = "heavy",
                                req = %req_id_cl,
                                panic = ?msg,
                            );
                            Err(ApiError::internal(format!(
                                "inference worker panicked: {msg}"
                            )))
                        }
                    }
                })
                .await;

                let elapsed_us =
                    u64::try_from(compute_started.elapsed().as_micros()).unwrap_or(u64::MAX);
                pending.compute_micros = pending.compute_micros.saturating_add(elapsed_us);

                match step {
                    Ok(Ok((vecs, toks))) => {
                        pending.all_vectors.extend_from_slice(&vecs);
                        pending.total_tokens += toks;
                        pending.next_idx = end_idx;
                        if pending.next_idx < total_samples {
                            if let Some(live) = check_live_heavy(pending) {
                                work_queue.requeue_heavy_back(live);
                            }
                        } else {
                            let q_us = pending.first_queue_micros.unwrap_or(0);
                            let _ = pending.response.send(Ok(ComputedEmbeddings {
                                model_id: model.id(),
                                vectors: pending.all_vectors,
                                count: total_samples,
                                dimensions,
                                prompt_tokens: pending.total_tokens,
                                encoding_format: pending.request.encoding_format,
                                worker_group: wg_id,
                                batch_samples: total_samples,
                                queue_micros: q_us,
                                compute_micros: pending.compute_micros,
                            }));
                        }
                    }
                    Ok(Err(api_err)) => {
                        let _ = pending.response.send(Err(api_err));
                    }
                    Err(join_err) => {
                        let _ = pending.response.send(Err(ApiError::internal(format!(
                            "inference worker failed: {join_err}"
                        ))));
                    }
                }
            }

            WorkItem::Tag(pending) => {
                let Some(mut pending) = check_live_tag(pending) else {
                    continue;
                };
                let Some(tagger_ref) = &models.tagger else {
                    let _ = pending.response.send(Err(ApiError::model_not_found(
                        "pixai-tagger-v1.0",
                        &models.loaded_model_ids(),
                    )));
                    continue;
                };
                let num_classes = tagger_ref.model.config().num_classes;
                let num_patches = tagger_ref.model.config().num_patches();
                let img_size = tagger_ref.model.config().img_size;
                let plane_bytes = 3 * img_size * img_size;
                let chunk_cap = max_batch_size.clamp(1, 2);

                let compute_started = Instant::now();
                let _ = record_first_queue_micros(
                    &mut pending.first_queue_micros,
                    pending.enqueued_at,
                    compute_started,
                );

                let total_samples = pending.request.items.len();
                let cur_idx = pending.next_idx;
                let end_idx = (cur_idx + chunk_cap).min(total_samples);
                let count = end_idx - cur_idx;
                let mut flat_chw = Vec::with_capacity(count * plane_bytes);
                for it in &mut pending.request.items[cur_idx..end_idx] {
                    if let Some(chw) = it.chw_u8.take() {
                        flat_chw.extend_from_slice(&chw);
                    }
                }

                let _compute_guard = ActiveComputeGuard::enter(state.clone());
                let wg = group.clone();
                let worker_models = models.clone();
                let ab_flag = pending.abandoned_flag.clone();
                let req_id_cl = pending.req_id.clone();
                let step = tokio::task::spawn_blocking(move || {
                    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        wg.install_cancellable(ab_flag, || {
                            let tagger = worker_models
                                .tagger
                                .as_ref()
                                .ok_or_else(|| Error::new("tagger model not loaded"))?;
                            tagger.model.encode_u8_chw_probs(&flat_chw, count)
                        })
                    }));
                    match outcome {
                        Ok(Ok(probs)) => Ok(probs),
                        Ok(Err(err)) => Err(map_engine_error(err)),
                        Err(payload) => {
                            let msg = panic_payload_message(payload);
                            error!(
                                event = "worker_panic",
                                wg = wg_id,
                                kind = "tagger",
                                req = %req_id_cl,
                                panic = ?msg,
                            );
                            Err(ApiError::internal(format!("tagger worker panicked: {msg}")))
                        }
                    }
                })
                .await;

                let elapsed_us =
                    u64::try_from(compute_started.elapsed().as_micros()).unwrap_or(u64::MAX);
                pending.compute_micros = pending.compute_micros.saturating_add(elapsed_us);

                match step {
                    Ok(Ok(probs)) => {
                        pending.all_probs.extend_from_slice(&probs);
                        pending.next_idx = end_idx;
                        if pending.next_idx < total_samples {
                            if let Some(live) = check_live_tag(pending) {
                                work_queue.requeue_tag_back(live);
                            }
                        } else {
                            let precision = if tagger_ref.dir.is_w8a8_quantized() {
                                "w8a8".to_owned()
                            } else {
                                tagger_ref.dir.metadata().precision.clone()
                            };
                            let q_us = pending.first_queue_micros.unwrap_or(0);
                            let _ = pending.response.send(Ok(ComputedTags {
                                precision,
                                items: pending.item_meta,
                                probs: pending.all_probs,
                                num_classes,
                                prompt_tokens: total_samples * num_patches,
                                score_floor: pending.request.score_floor,
                                encoding_format: pending.request.encoding_format,
                                caption_options: pending.request.caption_options,
                                include_scored: pending.request.include_scored,
                                worker_group: wg_id,
                                batch_samples: total_samples,
                                queue_micros: q_us,
                                compute_micros: pending.compute_micros,
                            }));
                        }
                    }
                    Ok(Err(api_err)) => {
                        let _ = pending.response.send(Err(api_err));
                    }
                    Err(join_err) => {
                        let _ = pending.response.send(Err(ApiError::internal(format!(
                            "tagger worker failed: {join_err}"
                        ))));
                    }
                }
            }
        }
    }
}

#[cfg(unix)]
struct BoundUnixSocket {
    path: PathBuf,
    dev: u64,
    ino: u64,
    _lock_file: std::fs::File,
}

#[cfg(unix)]
impl BoundUnixSocket {
    /// Safely bind `--unix-socket` (`SRV-06`, `SRV-16`, `SH-10`):
    /// - Acquires an exclusive non-blocking `flock` on `<uds_path>.lock` held for the lifetime
    ///   of the server process so concurrent startups cannot race on stale socket removal.
    /// - Never deletes a non-socket file or directory.
    /// - Probes an existing socket with `connect()` and refuses to start if another server is
    ///   listening on it; removes it only on `ECONNREFUSED` (stale socket).
    /// - Records `(st_dev, st_ino)` so Drop only unlinks the exact socket inode this process created.
    fn bind(uds_path: &Path) -> Result<(UnixListener, Self)> {
        use std::os::unix::fs::{FileTypeExt, MetadataExt, OpenOptionsExt};
        use std::os::unix::io::AsRawFd;

        // Fast check before creating `.lock` if `uds_path` already points to a non-socket file or directory.
        if let Ok(meta) = std::fs::symlink_metadata(uds_path)
            && !meta.file_type().is_socket()
        {
            return Err(Error::new(format!(
                "refusing to bind --unix-socket {}: path already exists and is not a socket",
                uds_path.display()
            )));
        }
        if let Some(parent) = uds_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| {
                Error::new(format!(
                    "create parent directory for unix socket {}: {e}",
                    uds_path.display()
                ))
            })?;
        }

        let mut lock_os = uds_path.as_os_str().to_os_string();
        lock_os.push(".lock");
        let lock_path = PathBuf::from(lock_os);
        let lock_file = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .mode(0o660)
            .open(&lock_path)
            .map_err(|e| {
                Error::new(format!(
                    "open unix socket lockfile {}: {e}",
                    lock_path.display()
                ))
            })?;
        let flock_rc = unsafe { libc::flock(lock_file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if flock_rc != 0 {
            let io_err = std::io::Error::last_os_error();
            if io_err.kind() == std::io::ErrorKind::WouldBlock {
                return Err(Error::new(format!(
                    "unix socket {} is already active (lockfile {} held by another server)",
                    uds_path.display(),
                    lock_path.display()
                )));
            }
            return Err(Error::new(format!(
                "lock unix socket lockfile {}: {io_err}",
                lock_path.display()
            )));
        }

        match std::fs::symlink_metadata(uds_path) {
            Ok(meta) => {
                if !meta.file_type().is_socket() {
                    return Err(Error::new(format!(
                        "refusing to bind --unix-socket {}: path already exists and is not a socket",
                        uds_path.display()
                    )));
                }
                match std::os::unix::net::UnixStream::connect(uds_path) {
                    Ok(_) => {
                        return Err(Error::new(format!(
                            "unix socket {} is already active (another server is listening)",
                            uds_path.display()
                        )));
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::ConnectionRefused => {
                        std::fs::remove_file(uds_path).map_err(|e| {
                            Error::new(format!(
                                "remove stale unix socket {}: {e}",
                                uds_path.display()
                            ))
                        })?;
                    }
                    Err(err) => {
                        return Err(Error::new(format!(
                            "cannot verify existing unix socket {}: {err}",
                            uds_path.display()
                        )));
                    }
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => {
                return Err(Error::new(format!(
                    "inspect unix socket {}: {err}",
                    uds_path.display()
                )));
            }
        }
        let listener = UnixListener::bind(uds_path)
            .map_err(|e| Error::new(format!("bind unix socket {}: {e}", uds_path.display())))?;
        let bound_meta = std::fs::symlink_metadata(uds_path).map_err(|e| {
            Error::new(format!(
                "stat bound unix socket {}: {e}",
                uds_path.display()
            ))
        })?;
        Ok((
            listener,
            Self {
                path: uds_path.to_path_buf(),
                dev: bound_meta.dev(),
                ino: bound_meta.ino(),
                _lock_file: lock_file,
            },
        ))
    }

    fn unlink_if_owned(&self) {
        use std::os::unix::fs::{FileTypeExt, MetadataExt};
        if let Ok(meta) = std::fs::symlink_metadata(&self.path)
            && meta.file_type().is_socket()
            && meta.dev() == self.dev
            && meta.ino() == self.ino
        {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

#[cfg(unix)]
impl Drop for BoundUnixSocket {
    fn drop(&mut self) {
        self.unlink_if_owned();
    }
}

#[cfg(unix)]
fn sd_notify(payload: &str) {
    use std::os::unix::net::UnixDatagram;
    let Some(raw_sock) = std::env::var_os("NOTIFY_SOCKET") else {
        return;
    };
    let sock_str = raw_sock.to_string_lossy();
    if sock_str.is_empty() {
        return;
    }
    let Ok(datagram) = UnixDatagram::unbound() else {
        return;
    };
    #[cfg(target_os = "linux")]
    if let Some(abstract_name) = sock_str.strip_prefix('@') {
        use std::os::linux::net::SocketAddrExt;
        use std::os::unix::net::SocketAddr;
        if let Ok(addr) = SocketAddr::from_abstract_name(abstract_name.as_bytes()) {
            let _ = datagram.send_to_addr(payload.as_bytes(), &addr);
        }
        return;
    }
    let _ = datagram.send_to(payload.as_bytes(), sock_str.as_ref());
}

#[cfg(not(unix))]
fn sd_notify(_payload: &str) {}

async fn wait_for_shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut sigterm = signal(SignalKind::terminate()).ok();
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = async {
                match &mut sigterm {
                    Some(s) => { let _ = s.recv().await; }
                    None => std::future::pending::<()>().await,
                }
            } => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

pub fn serve(config: ServerConfig) -> Result<()> {
    if config.max_batch_size == 0 || config.max_batch_size > 16 {
        return Err(Error::new(
            "--max-batch-size must be between 1 and 16 on CPU",
        ));
    }
    if config.max_queue_depth == 0 {
        return Err(Error::new("--max-queue-depth must be positive"));
    }
    if config.max_queued_bytes < BYTE_PERMIT_UNIT {
        return Err(Error::new("--max-queued-bytes must be at least 4096"));
    }
    if config.max_decode_buffer_bytes < BYTE_PERMIT_UNIT {
        return Err(Error::new(
            "--max-decode-buffer-bytes must be at least 4096",
        ));
    }
    if config.max_body_bytes < BYTE_PERMIT_UNIT {
        return Err(Error::new("--max-body-bytes must be at least 4096"));
    }
    if config.max_ingress_bytes > 0 && config.max_ingress_bytes < config.max_body_bytes {
        return Err(Error::new(
            "--max-ingress-bytes must be 0 (auto) or at least --max-body-bytes",
        ));
    }
    if config.max_samples_per_request == 0 {
        return Err(Error::new("--max-samples-per-request must be positive"));
    }
    if !config.max_audio_seconds.is_finite() || config.max_audio_seconds <= 0.0 {
        return Err(Error::new(
            "--max-audio-seconds must be positive and finite",
        ));
    }
    if config.embeddinggemma_dir.is_none()
        && config.siglip2_dir.is_none()
        && config.tagger_dir.is_none()
    {
        return Err(Error::new(
            "serve requires at least one of --embeddinggemma-dir, --siglip2-dir, or --tagger-dir",
        ));
    }
    let tcp_enabled = !config.host.is_empty() && config.port > 0;
    let uds_enabled = config.unix_socket.is_some();
    if !tcp_enabled && !uds_enabled {
        return Err(Error::new(
            "serve requires at least a TCP endpoint (--host/--port) or --unix-socket",
        ));
    }
    #[cfg(not(unix))]
    if config.unix_socket.is_some() {
        return Err(Error::new(
            "--unix-socket is only supported on Unix platforms",
        ));
    }

    init_server_logging(config.log_format, config.log_level, config.log_timestamps);
    init_isa(config.isa)?;
    let _ = crate::runtime::init_groups(config.threads, config.worker_groups)?;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|error| Error::new(format!("build tokio runtime: {error}")))?;
    let res = runtime.block_on(serve_async(config));
    runtime.shutdown_timeout(Duration::from_millis(250));
    res
}

async fn periodic_stats_loop(
    state: Arc<AppState>,
    interval_secs: u64,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let mut ticker = tokio::time::interval(Duration::from_secs(interval_secs));
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    ticker.tick().await;

    let m = &state.metrics;
    let mut prev_ok = 0u64;
    let mut prev_err = 0u64;
    let mut prev_samples = 0u64;
    let mut prev_tokens = 0u64;
    let mut prev_req_us = 0u64;
    let mut prev_comp_us = 0u64;

    loop {
        tokio::select! {
            _ = ticker.tick() => {
                let ok = m.requests_ok.load(Ordering::Relaxed);
                let err = m.requests_bad_request.load(Ordering::Relaxed)
                    + m.requests_overloaded.load(Ordering::Relaxed)
                    + m.requests_timed_out.load(Ordering::Relaxed)
                    + m.requests_cancelled.load(Ordering::Relaxed)
                    + m.requests_internal_error.load(Ordering::Relaxed);
                let samples = m.total_samples.load(Ordering::Relaxed);
                let tokens = m.total_tokens.load(Ordering::Relaxed);
                let req_us = m.request_duration_hist.sum_micros.load(Ordering::Relaxed);
                let comp_us = m.compute_duration_hist.sum_micros.load(Ordering::Relaxed);

                let d_ok = ok.saturating_sub(prev_ok);
                let d_err = err.saturating_sub(prev_err);
                let d_total = d_ok + d_err;
                let d_samples = samples.saturating_sub(prev_samples);
                let d_tokens = tokens.saturating_sub(prev_tokens);
                let d_req_us = req_us.saturating_sub(prev_req_us);
                let d_comp_us = comp_us.saturating_sub(prev_comp_us);

                let q_now = current_queue_depth(&state);
                let q_peak = m.queue_depth_peak.swap(q_now, Ordering::Relaxed).max(q_now);
                let dec_now = m.decode_bytes.load(Ordering::Relaxed);
                let dec_peak = m.decode_bytes_peak.swap(dec_now, Ordering::Relaxed).max(dec_now);

                prev_ok = ok;
                prev_err = err;
                prev_samples = samples;
                prev_tokens = tokens;
                prev_req_us = req_us;
                prev_comp_us = comp_us;

                if d_total == 0 {
                    continue;
                }
                let qps = round2(d_total as f64 / interval_secs as f64);
                let tok_per_s = if d_comp_us > 0 {
                    round1(d_tokens as f64 / (d_comp_us as f64 / 1_000_000.0))
                } else {
                    0.0
                };
                let avg_total_ms = if d_ok > 0 {
                    round2(d_req_us as f64 / d_ok as f64 / 1000.0)
                } else {
                    0.0
                };
                let avg_compute_ms = if d_ok > 0 {
                    round2(d_comp_us as f64 / d_ok as f64 / 1000.0)
                } else {
                    0.0
                };
                info!(
                    event = "stats",
                    window_secs = interval_secs,
                    requests = d_total,
                    ok = d_ok,
                    errors = d_err,
                    qps,
                    samples = d_samples,
                    tokens = d_tokens,
                    tok_per_s,
                    avg_total_ms,
                    avg_compute_ms,
                    queue_depth = q_now,
                    queue_peak = q_peak,
                    decode_peak_mib = round1(dec_peak as f64 / (1024.0 * 1024.0)),
                );
            }
            _ = shutdown_rx.changed() => {
                break;
            }
        }
    }
}

#[cfg(unix)]
fn compute_max_connections(configured: usize) -> usize {
    let mut rlim = libc::rlimit {
        rlim_cur: 1024,
        rlim_max: 1024,
    };
    let soft_limit = if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut rlim) } == 0 {
        usize::try_from(rlim.rlim_cur).unwrap_or(65_536)
    } else {
        1024
    };
    let open_fds = std::fs::read_dir("/proc/self/fd")
        .map(|it| it.count())
        .unwrap_or(32);
    let safe_ceiling = soft_limit.saturating_sub(open_fds + 24).max(8);
    if configured == 0 {
        safe_ceiling.min(4096)
    } else {
        configured.min(safe_ceiling).max(1)
    }
}

#[cfg(not(unix))]
fn compute_max_connections(configured: usize) -> usize {
    if configured == 0 {
        1024
    } else {
        configured.max(1)
    }
}

fn spawn_http1_connection<I>(
    stream: I,
    app: Router,
    conn_guard: ActiveConnectionGuard,
    mut shutdown_rx: watch::Receiver<bool>,
    mut hard_close_rx: watch::Receiver<bool>,
    conn_tasks: &mut tokio::task::JoinSet<()>,
) where
    I: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static,
{
    conn_tasks.spawn(async move {
        let _conn_guard = conn_guard;
        let io = hyper_util::rt::TokioIo::new(stream);
        let svc = hyper_util::service::TowerToHyperService::new(app);
        let mut http1 = hyper::server::conn::http1::Builder::new();
        http1
            .timer(hyper_util::rt::TokioTimer::new())
            .header_read_timeout(HEADER_READ_TIMEOUT);
        let conn = http1.serve_connection(io, svc);
        tokio::pin!(conn);

        let mut graceful_started = *shutdown_rx.borrow();
        if graceful_started {
            conn.as_mut().graceful_shutdown();
        }

        loop {
            tokio::select! {
                _ = conn.as_mut() => break,
                _ = shutdown_rx.wait_for(|&v| v), if !graceful_started => {
                    graceful_started = true;
                    conn.as_mut().graceful_shutdown();
                }
                _ = hard_close_rx.wait_for(|&v| v) => break,
            }
        }
    });
}

async fn serve_async(config: ServerConfig) -> Result<()> {
    let server_started = Instant::now();
    let groups = crate::runtime::groups();
    if groups.is_empty() {
        return Err(Error::new("no worker groups initialized"));
    }

    // Bind TCP and Unix domain socket listeners BEFORE loading multi-GiB model weights (`SRV-16`, `SRV-06`).
    let mut endpoints = Vec::new();
    let bound_tcp = if !config.host.is_empty() && config.port > 0 {
        let address = format!("{}:{}", config.host, config.port);
        let listener = TcpListener::bind(&address)
            .await
            .map_err(|e| Error::new(format!("bind TCP {address}: {e}")))?;
        endpoints.push(format!("http://{address}"));
        Some(listener)
    } else {
        None
    };

    #[cfg(unix)]
    let (bound_uds, uds_guard) = if let Some(uds_path) = &config.unix_socket {
        let (listener, guard) = BoundUnixSocket::bind(uds_path)?;
        endpoints.push(format!("unix://{}", uds_path.display()));
        (Some(listener), Some(guard))
    } else {
        (None, None)
    };

    // Allocate one 2 MiB THP `ModelSet` replica per distinct NUMA node, faulted directly inside
    // a thread pinned to that NUMA node so pages bind to local DRAM channels.
    let mut numa_models: BTreeMap<u32, Arc<ModelSet>> = BTreeMap::new();
    for group in groups {
        let node = group.numa_node();
        if !numa_models.contains_key(&node) {
            let loaded = group.install(|| load_models(&config))?;
            numa_models.insert(node, Arc::new(loaded));
        }
    }
    let primary_models = numa_models
        .values()
        .next()
        .expect("at least one NUMA replica")
        .clone();
    let total_threads: usize = groups.iter().map(|g| g.num_threads()).sum();
    let numa_replicas = numa_models.len();

    let decode_threads = if config.decode_threads == 0 {
        total_threads.div_ceil(2).clamp(2, 4)
    } else {
        config.decode_threads.max(1)
    };
    let decode_pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(decode_threads)
            .thread_name(|idx| format!("picurate-decode-{idx}"))
            .panic_handler(|_| {
                error!(
                    event = "decode_worker_panic",
                    "caught unexpected panic on Stage-1 decode thread"
                );
            })
            .build()
            .map_err(|error| Error::new(format!("build decode worker pool: {error}")))?,
    );

    let work_queue = Arc::new(SharedWorkQueue::new());
    let metrics = Arc::new(ServerMetrics::default());

    let queue_depth_sem = Arc::new(Semaphore::new(config.max_queue_depth));
    let queue_bytes_sem = Arc::new(Semaphore::new(
        bytes_to_permits(config.max_queued_bytes) as usize
    ));
    let ingress_budget = if config.max_ingress_bytes > 0 {
        config.max_ingress_bytes
    } else {
        config
            .max_decode_buffer_bytes
            .max(config.max_body_bytes.saturating_mul(2))
    };
    let ingress_bytes_sem = Arc::new(Semaphore::new(bytes_to_permits(ingress_budget) as usize));
    let decode_buffer_sem = Arc::new(Semaphore::new(
        bytes_to_permits(config.max_decode_buffer_bytes) as usize,
    ));
    let max_connections = compute_max_connections(config.max_connections);
    let conn_sem = Arc::new(Semaphore::new(max_connections));
    let (drain_cut_tx, drain_cut_rx) = watch::channel(false);

    let state = Arc::new(AppState {
        models: primary_models,
        decode_pool,
        work_queue: work_queue.clone(),
        queue_depth_sem,
        queue_bytes_sem,
        ingress_bytes_sem,
        decode_buffer_sem,
        metrics,
        live_worker_groups: AtomicUsize::new(groups.len()),
        drain_cut: Arc::new(AtomicBool::new(false)),
        drain_cut_rx,
        drain_notify: Notify::new(),
        total_threads,
        worker_group_count: groups.len(),
        decode_threads,
        numa_replicas,
        siglip_seq_len: config.siglip_seq_len,
        max_batch_size: config.max_batch_size,
        batch_window_ms: config.batch_window_ms,
        max_body_bytes: config.max_body_bytes,
        max_ingress_bytes: ingress_budget,
        max_decode_buffer_bytes: config.max_decode_buffer_bytes,
        max_connections,
        max_image_pixels: config.max_image_pixels,
        max_audio_seconds: config.max_audio_seconds,
        max_queue_depth: config.max_queue_depth,
        max_queued_bytes: config.max_queued_bytes,
        max_samples_per_request: config.max_samples_per_request,
        queue_wait_ms: config.queue_wait_ms,
        request_timeout_ms: config.request_timeout_ms,
        slow_request_ms: config.slow_request_ms,
    });

    // Supervise each worker group loop (`SS-06`): if a loop task ever panics unexpectedly before
    // shutdown, log the panic, mark live_worker_groups during recovery, and restart the loop.
    for group in groups {
        let replica = numa_models[&group.numa_node()].clone();
        let st = state.clone();
        let grp = group.clone();
        let wq = work_queue.clone();
        let mb = config.max_batch_size;
        let bw = config.batch_window_ms;
        tokio::spawn(async move {
            let wg_id = grp.id();
            loop {
                let handle = tokio::spawn(group_worker_loop(
                    st.clone(),
                    grp.clone(),
                    replica.clone(),
                    wq.clone(),
                    mb,
                    bw,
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

    let app = Router::new()
        .route("/health", get(health))
        .route("/readyz", get(readyz))
        .route("/metrics", get(prometheus_metrics))
        .route("/v1/models", get(model_list))
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/tag", post(tag_images))
        .route("/v1/tagger/vocabulary", get(tagger_vocabulary))
        .fallback(not_found)
        .layer(DefaultBodyLimit::disable())
        .with_state(state.clone());

    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let (hard_close_tx, hard_close_rx) = watch::channel(false);
    let mut server_tasks = Vec::new();

    if let Some(listener) = bound_tcp {
        let tcp_app = app.clone();
        let sem = conn_sem.clone();
        let metrics = state.metrics.clone();
        let mut rx = shutdown_rx.clone();
        let hrx = hard_close_rx.clone();
        server_tasks.push(tokio::spawn(async move {
            let mut conn_tasks = tokio::task::JoinSet::new();
            loop {
                while conn_tasks.try_join_next().is_some() {}
                let permit = tokio::select! {
                    _ = rx.wait_for(|&v| v) => break,
                    Ok(p) = sem.clone().acquire_owned() => p,
                };
                let accepted = tokio::select! {
                    _ = rx.wait_for(|&v| v) => break,
                    res = listener.accept() => res,
                };
                match accepted {
                    Ok((stream, _peer)) => {
                        let _ = stream.set_nodelay(true);
                        let guard = ActiveConnectionGuard::new(permit, metrics.clone());
                        spawn_http1_connection(
                            stream,
                            tcp_app.clone(),
                            guard,
                            rx.clone(),
                            hrx.clone(),
                            &mut conn_tasks,
                        );
                    }
                    Err(err) => {
                        drop(permit);
                        warn!(event = "accept_error", transport = "tcp", err = %err);
                        tokio::time::sleep(Duration::from_millis(25)).await;
                    }
                }
            }
            drop(listener);
            while conn_tasks.join_next().await.is_some() {}
        }));
    }

    #[cfg(unix)]
    if let Some(listener) = bound_uds {
        let uds_app = app.clone();
        let sem = conn_sem.clone();
        let metrics = state.metrics.clone();
        let mut rx = shutdown_rx.clone();
        let hrx = hard_close_rx.clone();
        server_tasks.push(tokio::spawn(async move {
            let mut conn_tasks = tokio::task::JoinSet::new();
            loop {
                while conn_tasks.try_join_next().is_some() {}
                let permit = tokio::select! {
                    _ = rx.wait_for(|&v| v) => break,
                    Ok(p) = sem.clone().acquire_owned() => p,
                };
                let accepted = tokio::select! {
                    _ = rx.wait_for(|&v| v) => break,
                    res = listener.accept() => res,
                };
                match accepted {
                    Ok((stream, _peer)) => {
                        let guard = ActiveConnectionGuard::new(permit, metrics.clone());
                        spawn_http1_connection(
                            stream,
                            uds_app.clone(),
                            guard,
                            rx.clone(),
                            hrx.clone(),
                            &mut conn_tasks,
                        );
                    }
                    Err(err) => {
                        drop(permit);
                        warn!(event = "accept_error", transport = "unix", err = %err);
                        tokio::time::sleep(Duration::from_millis(25)).await;
                    }
                }
            }
            drop(listener);
            while conn_tasks.join_next().await.is_some() {}
        }));
    }

    let loaded_openai_models = state.models.loaded_model_ids();
    let gemma_summary = match &state.models.gemma {
        Some(g) => {
            let prec = g.dir.metadata().precision.as_str();
            let modes = if g.full.is_some() {
                "text+image+audio"
            } else {
                "text"
            };
            format!("{prec}({modes})")
        }
        None => "disabled".to_owned(),
    };
    let siglip_summary = match &state.models.siglip {
        Some(s) => {
            let prec = s.dir.metadata().precision.as_str();
            let modes = if s.full.is_some() {
                "text+image"
            } else {
                "text"
            };
            format!("{prec}({modes},seq={})", config.siglip_seq_len)
        }
        None => "disabled".to_owned(),
    };
    let tagger_summary = match &state.models.tagger {
        Some(t) => {
            let prec = if t.dir.is_w8a8_quantized() {
                "w8a8"
            } else {
                t.dir.metadata().precision.as_str()
            };
            format!("{prec}(image,{})", t.model.config().img_size)
        }
        None => "disabled".to_owned(),
    };
    info!(
        event = "startup",
        engine = ENGINE_NAME,
        version = crate::VERSION,
        endpoints = %endpoints.join(","),
        openai_models = %loaded_openai_models.join(","),
        isa = active_isa().as_str(),
        groups = groups.len(),
        threads = total_threads,
        decode_threads,
        numa_replicas,
        eg2 = %gemma_summary,
        siglip2 = %siglip_summary,
        tagger = %tagger_summary,
        max_batch_size = config.max_batch_size,
        batch_window_ms = config.batch_window_ms,
        max_body_mib = config.max_body_bytes / (1024 * 1024),
        max_ingress_mib = ingress_budget / (1024 * 1024),
        max_queue_depth = config.max_queue_depth,
        max_queued_mib = config.max_queued_bytes / (1024 * 1024),
        max_decode_mib = config.max_decode_buffer_bytes / (1024 * 1024),
        max_connections,
        request_timeout_ms = config.request_timeout_ms,
        slow_request_ms = config.slow_request_ms,
        stats_interval_secs = config.stats_interval_secs,
    );
    if let Some(g) = &state.models.gemma {
        let modes = if g.full.is_some() {
            "text+image+audio"
        } else {
            "text"
        };
        info!(
            event = "model_ready",
            openai_model = "embeddinggemma-2",
            endpoint = "/v1/embeddings",
            precision = g.dir.metadata().precision.as_str(),
            modalities = modes,
            dimensions = "128,256,512,768",
            context_length = g.text.config().max_length,
        );
    }
    if let Some(s) = &state.models.siglip {
        let modes = if s.full.is_some() {
            "text+image"
        } else {
            "text"
        };
        info!(
            event = "model_ready",
            openai_model = "siglip2-so400m-patch16-naflex",
            endpoint = "/v1/embeddings",
            precision = s.dir.metadata().precision.as_str(),
            modalities = modes,
            dimensions = 1152usize,
            patch_budget = config.siglip_seq_len,
        );
    }
    if let Some(t) = &state.models.tagger {
        let prec = if t.dir.is_w8a8_quantized() {
            "w8a8"
        } else {
            t.dir.metadata().precision.as_str()
        };
        info!(
            event = "model_ready",
            openai_model = "pixai-tagger-v1.0",
            endpoint = "/v1/tag",
            precision = prec,
            modalities = "image",
            image_size = t.model.config().img_size,
            num_classes = t.model.config().num_classes,
        );
    }

    let stats_handle = if config.stats_interval_secs > 0 {
        Some(tokio::spawn(periodic_stats_loop(
            state.clone(),
            config.stats_interval_secs,
            shutdown_rx.clone(),
        )))
    } else {
        None
    };

    sd_notify("READY=1\n");

    wait_for_shutdown_signal().await;
    sd_notify("STOPPING=1\n");
    let _ = shutdown_tx.send(true);

    let drain_deadline_ms = config.drain_timeout_ms;
    info!(
        event = "draining",
        in_flight = state.metrics.in_flight_requests.load(Ordering::Relaxed),
        active_compute = state.metrics.active_compute_jobs.load(Ordering::Relaxed),
        drain_timeout_ms = drain_deadline_ms,
    );

    // Wait up to `drain_timeout_ms` for accepted in-flight requests to complete cleanly,
    // while allowing a second SIGINT/SIGTERM to skip the remaining drain (`SRV-18`).
    let mut drain_forced = false;
    if drain_deadline_ms > 0 {
        let drain_fut = async {
            loop {
                let notified = state.drain_notify.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                if state.metrics.in_flight_requests.load(Ordering::Acquire) == 0 {
                    break;
                }
                notified.await;
            }
        };
        tokio::select! {
            res = tokio::time::timeout(Duration::from_millis(drain_deadline_ms), drain_fut) => {
                if res.is_err() {
                    drain_forced = true;
                }
            }
            _ = wait_for_shutdown_signal() => {
                warn!(event = "drain_aborted", "received second shutdown signal; ending drain immediately");
                drain_forced = true;
            }
        }
    } else if state.metrics.in_flight_requests.load(Ordering::Acquire) > 0 {
        drain_forced = true;
    }

    if drain_forced {
        state.drain_cut.store(true, Ordering::Release);
        let _ = drain_cut_tx.send(true);
    }
    work_queue.close();

    // Give woken handlers up to 500 ms to write their HTTP 504 `server_drain_timeout` responses
    // and update metrics/logs before force-closing remaining sockets (`SH-09`).
    if drain_forced {
        let flush_fut = async {
            loop {
                let notified = state.drain_notify.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                if state.metrics.in_flight_requests.load(Ordering::Acquire) == 0 {
                    break;
                }
                notified.await;
            }
        };
        let _ = tokio::time::timeout(Duration::from_millis(500), flush_fut).await;
    }

    let _ = hard_close_tx.send(true);
    for mut handle in server_tasks {
        if tokio::time::timeout(Duration::from_millis(500), &mut handle)
            .await
            .is_err()
        {
            handle.abort();
            let _ = handle.await;
        }
    }

    if let Some(handle) = stats_handle {
        let _ = tokio::time::timeout(Duration::from_millis(250), handle).await;
    }

    #[cfg(unix)]
    if let Some(guard) = uds_guard {
        guard.unlink_if_owned();
    }

    let m = &state.metrics;
    info!(
        event = "shutdown",
        uptime_secs = round2(server_started.elapsed().as_secs_f64()),
        requests_ok = m.requests_ok.load(Ordering::Relaxed),
        requests_bad_request = m.requests_bad_request.load(Ordering::Relaxed),
        requests_overloaded = m.requests_overloaded.load(Ordering::Relaxed),
        requests_timed_out = m.requests_timed_out.load(Ordering::Relaxed),
        requests_cancelled = m.requests_cancelled.load(Ordering::Relaxed),
        requests_error = m.requests_internal_error.load(Ordering::Relaxed),
        total_samples = m.total_samples.load(Ordering::Relaxed),
        total_tokens = m.total_tokens.load(Ordering::Relaxed),
    );

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_dummy_ticket(
        depth_sem: &Arc<Semaphore>,
        bytes_sem: &Arc<Semaphore>,
        metrics: &Arc<ServerMetrics>,
        bytes: usize,
    ) -> QueueTicket {
        let dp = depth_sem.clone().try_acquire_owned().unwrap();
        let bp = bytes_sem
            .clone()
            .try_acquire_many_owned(bytes_to_permits(bytes))
            .unwrap();
        QueueTicket::new(dp, bp, metrics.clone(), bytes)
    }

    #[test]
    fn round_robin_requeue_and_proactive_prune_release_tickets() {
        let q = SharedWorkQueue::new();
        let depth_sem = Arc::new(Semaphore::new(4));
        let bytes_sem = Arc::new(Semaphore::new(64));
        let metrics = Arc::new(ServerMetrics::default());

        let (tx1, _rx1) = oneshot::channel();
        let ab1 = Arc::new(AtomicBool::new(false));
        q.enqueue_text(PendingTextRequest {
            req_id: "bulk-1".to_owned(),
            model: ModelKind::EmbeddingGemma2,
            payload: TokenizedTextPayload::Gemma {
                sample_ids: vec![vec![1, 2]; 12],
            },
            dimensions: 768,
            encoding_format: EncodingFormat::Float,
            normalize: true,
            next_idx: 0,
            vectors: Vec::new(),
            prompt_tokens: 0,
            compute_micros: 0,
            first_queue_micros: None,
            last_batch_samples: 0,
            enqueued_at: Instant::now(),
            deadline: None,
            abandoned_flag: ab1,
            _ticket: make_dummy_ticket(&depth_sem, &bytes_sem, &metrics, 4096),
            response: tx1,
        });

        let (tx2, _rx2) = oneshot::channel();
        let ab2 = Arc::new(AtomicBool::new(false));
        q.enqueue_text(PendingTextRequest {
            req_id: "short-2".to_owned(),
            model: ModelKind::EmbeddingGemma2,
            payload: TokenizedTextPayload::Gemma {
                sample_ids: vec![vec![3, 4]],
            },
            dimensions: 768,
            encoding_format: EncodingFormat::Float,
            normalize: true,
            next_idx: 0,
            vectors: Vec::new(),
            prompt_tokens: 0,
            compute_micros: 0,
            first_queue_micros: None,
            last_batch_samples: 0,
            enqueued_at: Instant::now(),
            deadline: None,
            abandoned_flag: ab2.clone(),
            _ticket: make_dummy_ticket(&depth_sem, &bytes_sem, &metrics, 4096),
            response: tx2,
        });

        assert_eq!(metrics.queued_requests.load(Ordering::Relaxed), 2);

        // Pop bulk-1, advance its slice, and requeue via `requeue_text_back`: short-2 MUST pop next!
        let (Some(WorkItem::Text(_, mut popped1)), _) = q.try_pop() else {
            panic!("expected bulk-1");
        };
        assert_eq!(popped1.req_id, "bulk-1");
        popped1.next_idx = 8;
        q.requeue_text_back(popped1);

        let (Some(WorkItem::Text(_, popped2)), _) = q.try_pop() else {
            panic!("expected short-2 ahead of requeued bulk-1");
        };
        assert_eq!(popped2.req_id, "short-2");
        drop(popped2);
        assert_eq!(metrics.queued_requests.load(Ordering::Relaxed), 1);

        // Abandon bulk-1 while queued and verify `prune_dead()` immediately frees its QueueTicket.
        let (Some(WorkItem::Text(_, mut popped1_again)), _) = q.try_pop() else {
            panic!("expected bulk-1 remainder");
        };
        let ab_bulk = popped1_again.abandoned_flag.clone();
        popped1_again.next_idx = 10;
        q.requeue_text_back(popped1_again);
        assert_eq!(metrics.queued_requests.load(Ordering::Relaxed), 1);

        ab_bulk.store(true, Ordering::Release);
        q.prune_dead();
        assert_eq!(metrics.queued_requests.load(Ordering::Relaxed), 0);
        assert_eq!(metrics.queued_bytes.load(Ordering::Relaxed), 0);
        assert_eq!(depth_sem.available_permits(), 4);
    }

    #[test]
    fn cost_based_heavy_chunk_cap_scales_with_soft_tokens() {
        assert_eq!(
            heavy_media_chunk_cap(ModelKind::EmbeddingGemma2, 1120, 1024, 8),
            1
        );
        assert_eq!(
            heavy_media_chunk_cap(ModelKind::EmbeddingGemma2, 560, 1024, 8),
            1
        );
        assert_eq!(
            heavy_media_chunk_cap(ModelKind::EmbeddingGemma2, 280, 1024, 8),
            2
        );
        assert_eq!(
            heavy_media_chunk_cap(ModelKind::EmbeddingGemma2, 140, 1024, 8),
            4
        );
        assert_eq!(heavy_media_chunk_cap(ModelKind::Siglip2, 280, 1024, 8), 2);
        assert_eq!(heavy_media_chunk_cap(ModelKind::Siglip2, 280, 256, 8), 4);
    }

    #[test]
    fn caption_and_api_error_messages_are_capped_and_escaped() {
        let huge = "A\n INFO forged=true ".repeat(5000);
        let style_err = CaptionStyle::parse(&huge).unwrap_err();
        assert!(style_err.len() < 200, "style_err len={}", style_err.len());
        assert!(!style_err.contains('\n'));

        let meta_err = MetaMode::parse(&huge).unwrap_err();
        assert!(meta_err.len() < 200);
        assert!(!meta_err.contains('\n'));

        let res_err = ResolutionMode::parse(&huge).unwrap_err();
        assert!(res_err.len() < 200);
        assert!(!res_err.contains('\n'));

        let rep_err = parse_replacements(&huge).unwrap_err();
        assert!(rep_err.len() < 200);
        assert!(!rep_err.contains('\n'));
    }

    #[cfg(unix)]
    #[test]
    fn unix_socket_flock_rejects_second_bind_on_live_lock() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let dir = std::env::temp_dir().join(format!(
                "picurate-uds-lock-test-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            let sock_path = dir.join("test.sock");
            let (_listener1, guard1) = BoundUnixSocket::bind(&sock_path).unwrap();
            assert!(sock_path.exists());

            // Second bind while guard1 holds flock MUST fail without unlinking sock_path.
            let second = BoundUnixSocket::bind(&sock_path);
            assert!(second.is_err());
            assert!(sock_path.exists());

            drop(guard1);
            assert!(!sock_path.exists());

            // Re-binding after guard1 dropped succeeds cleanly.
            let (_listener2, guard2) = BoundUnixSocket::bind(&sock_path).unwrap();
            assert!(sock_path.exists());
            drop(guard2);
            let _ = std::fs::remove_dir_all(&dir);
        });
    }
}
