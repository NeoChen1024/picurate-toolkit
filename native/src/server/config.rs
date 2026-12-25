//! Server configuration, domain enums, logging initialization, and shared protocol constants.

use crate::error::{Error, Result};
use crate::simd::IsaChoice;
use axum::http::HeaderName;
use std::fmt;
use std::io::IsTerminal as _;
use std::path::PathBuf;
use std::str::FromStr;
use std::time::Duration;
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
pub(super) const BYTE_PERMIT_UNIT: usize = 4096;
/// Maximum time allowed to receive a complete HTTP/1.1 request head (and idle keep-alive gap).
pub(super) const HEADER_READ_TIMEOUT: Duration = Duration::from_secs(15);
/// Shortest time that the shutdown gives the connections to deliver their last responses.
pub(super) const RESPONSE_FLUSH_GRACE: Duration = Duration::from_millis(500);
/// Maximum idle gap between HTTP request body frames before aborting a stalled upload.
pub(super) const BODY_READ_IDLE_TIMEOUT: Duration = Duration::from_secs(30);
/// Grace window before enforcing `BODY_UPLOAD_MIN_BYTES_PER_SEC` on streaming uploads.
pub(super) const BODY_UPLOAD_BASE_GRACE: Duration = Duration::from_secs(30);
/// Minimum sustained upload transfer rate required past `BODY_UPLOAD_BASE_GRACE`.
pub(super) const BODY_UPLOAD_MIN_BYTES_PER_SEC: usize = 256 * 1024;
/// Maximum packed tokens executed in a single text or mixed forward sub-batch.
pub(super) const MAX_TEXT_SUBBATCH_TOKENS: usize = 8192;
/// Hard ceiling on diagnostic error strings emitted to logs or JSON error payloads.
pub(super) const MAX_API_ERROR_MESSAGE_CHARS: usize = 512;

pub(super) const HEADER_X_REQUEST_ID: HeaderName = HeaderName::from_static("x-request-id");
pub(super) const HEADER_SERVER_TIMING: HeaderName = HeaderName::from_static("server-timing");

pub(super) const GEMMA_DIMENSIONS: [usize; 4] = [128, 256, 512, 768];
pub(super) const SIGLIP_DIMENSIONS: [usize; 1] = [1152];
pub(super) const SIGLIP_DATABASE_MODEL_ID: &str = "naflexvit_so400m_patch16_siglip.v2_webli";
pub(super) const TASK_NAMES: [&str; 8] = [
    "query",
    "document",
    "question answering",
    "fact checking",
    "code retrieval",
    "classification",
    "clustering",
    "sentence similarity",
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

pub(super) fn init_server_logging(format: LogFormat, level: LogLevel, timestamps: LogTimestamps) {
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

impl ServerConfig {
    pub(super) fn validate(&self) -> Result<()> {
        if self.max_batch_size == 0 || self.max_batch_size > 16 {
            return Err(Error::new(
                "--max-batch-size must be between 1 and 16 on CPU",
            ));
        }
        if self.max_queue_depth == 0 {
            return Err(Error::new("--max-queue-depth must be positive"));
        }
        if self.max_queued_bytes < BYTE_PERMIT_UNIT {
            return Err(Error::new("--max-queued-bytes must be at least 4096"));
        }
        if self.max_decode_buffer_bytes < BYTE_PERMIT_UNIT {
            return Err(Error::new(
                "--max-decode-buffer-bytes must be at least 4096",
            ));
        }
        if self.max_body_bytes < BYTE_PERMIT_UNIT {
            return Err(Error::new("--max-body-bytes must be at least 4096"));
        }
        if self.max_ingress_bytes > 0 && self.max_ingress_bytes < self.max_body_bytes {
            return Err(Error::new(
                "--max-ingress-bytes must be 0 (auto) or at least --max-body-bytes",
            ));
        }
        if self.max_samples_per_request == 0 {
            return Err(Error::new("--max-samples-per-request must be positive"));
        }
        if !self.max_audio_seconds.is_finite() || self.max_audio_seconds <= 0.0 {
            return Err(Error::new(
                "--max-audio-seconds must be positive and finite",
            ));
        }
        if self.embeddinggemma_dir.is_none()
            && self.siglip2_dir.is_none()
            && self.tagger_dir.is_none()
        {
            return Err(Error::new(
                "serve requires at least one of --embeddinggemma-dir, --siglip2-dir, or --tagger-dir",
            ));
        }
        let tcp_enabled = !self.host.is_empty() && self.port > 0;
        let uds_enabled = self.unix_socket.is_some();
        if !tcp_enabled && !uds_enabled {
            return Err(Error::new(
                "serve requires at least a TCP endpoint (--host/--port) or --unix-socket",
            ));
        }
        #[cfg(not(unix))]
        if self.unix_socket.is_some() {
            return Err(Error::new(
                "--unix-socket is only supported on Unix platforms",
            ));
        }
        Ok(())
    }

    pub(super) fn effective_ingress_budget(&self) -> usize {
        if self.max_ingress_bytes > 0 {
            self.max_ingress_bytes
        } else {
            self.max_decode_buffer_bytes
                .max(self.max_body_bytes.saturating_mul(2))
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ModelKind {
    EmbeddingGemma2,
    Siglip2,
    PixaiTagger,
}

impl ModelKind {
    pub(super) fn id(self) -> &'static str {
        match self {
            Self::EmbeddingGemma2 => "embeddinggemma-2",
            Self::Siglip2 => "siglip2-so400m-patch16-naflex",
            Self::PixaiTagger => "pixai-tagger-v1.0",
        }
    }

    pub(super) fn short_name(self) -> &'static str {
        match self {
            Self::EmbeddingGemma2 => "eg2",
            Self::Siglip2 => "siglip2",
            Self::PixaiTagger => "tagger",
        }
    }

    pub(super) fn index(self) -> usize {
        match self {
            Self::EmbeddingGemma2 => 0,
            Self::Siglip2 => 1,
            Self::PixaiTagger => 2,
        }
    }

    pub(super) fn from_id(id: &str) -> Option<Self> {
        match id {
            "embeddinggemma-2" => Some(Self::EmbeddingGemma2),
            "siglip2-so400m-patch16-naflex" => Some(Self::Siglip2),
            "pixai-tagger-v1.0" => Some(Self::PixaiTagger),
            _ => None,
        }
    }

    pub(super) fn default_dimensions(self) -> usize {
        match self {
            Self::EmbeddingGemma2 => 768,
            Self::Siglip2 => 1152,
            Self::PixaiTagger => 0,
        }
    }

    pub(super) fn allows_dimensions(self, dimensions: usize) -> bool {
        match self {
            Self::EmbeddingGemma2 => GEMMA_DIMENSIONS.contains(&dimensions),
            Self::Siglip2 => SIGLIP_DIMENSIONS.contains(&dimensions),
            Self::PixaiTagger => false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Task {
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
    pub(super) fn parse(raw: &str) -> Option<Self> {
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

    pub(super) fn prompt(self, title: Option<&str>) -> String {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum EncodingFormat {
    Float,
    Base64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TagEncodingFormat {
    Sparse,
    ProbsBase64,
    Caption,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RequestKind {
    Text,
    Image,
    Audio,
    Multimodal,
}

impl RequestKind {
    pub(super) const ALL: [Self; 4] = [Self::Text, Self::Image, Self::Audio, Self::Multimodal];

    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Image => "image",
            Self::Audio => "audio",
            Self::Multimodal => "mm",
        }
    }

    pub(super) fn metric_label(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Image => "image",
            Self::Audio => "audio",
            Self::Multimodal => "multimodal",
        }
    }

    pub(super) fn index(self) -> usize {
        match self {
            Self::Text => 0,
            Self::Image => 1,
            Self::Audio => 2,
            Self::Multimodal => 3,
        }
    }
}

#[inline]
pub(super) fn model_kind_slot(model: ModelKind, kind: RequestKind) -> usize {
    model.index() * 4 + kind.index()
}
