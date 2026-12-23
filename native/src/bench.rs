//! Built-in `llama-bench`-style benchmark runner for `picurate-cpu`.
//!
//! Runs pure in-process synthetic and real-image benchmarks across configurable sweeps of
//! `--isa`, `--threads`, `--worker-groups`, `--batch-size`, `--backing` (`ram` vs `mmap`), and
//! workload geometry, reporting `preprocess_ms` vs `compute_ms`, latency percentiles, aggregate
//! throughput, minor page fault rate, system CPU share, and RSS / THP memory footprint.

use crate::audio::{AudioFrontendConfig, extract_gemma_log_mel};
use crate::embeddinggemma2::EmbeddingGemma2TextModel;
use crate::embeddinggemma2_model::EmbeddingGemma2Model;
use crate::engine::{InputPart, InputSample, MAX_IMAGE_PIXELS, encode_gemma_samples};
use crate::error::{Error, Result};
use crate::image::{
    AlphaPolicy, GEMMA_SOFT_TOKEN_BUDGETS, RgbImage, decode_image, decode_image_with_policy,
    downscale_gemma_image, preprocess_siglip_image, preprocess_tagger_u8_chw,
};
use crate::model_dir::{ModelDir, ModelMetadata};
use crate::runtime::{WorkerGroup, build_worker_groups, discover_physical_cores};
use crate::siglip2::Siglip2TextModel;
use crate::siglip2_image::Siglip2Model;
use crate::simd::{
    IsaChoice, cpu_has_avx_vnni, cpu_has_avx2_fma, cpu_has_avx512_vnni, cpu_has_avx512f, init_isa,
    validate_model_isa,
};
use crate::tagger::PixaiTaggerModel;
use crate::tokenizer::{EmbeddingGemma2Tokenizer, Siglip2Tokenizer};
use crate::{ENGINE_NAME, VERSION};
use rayon::prelude::*;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BenchBacking {
    Ram,
    Mmap,
}

impl BenchBacking {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ram => "ram",
            Self::Mmap => "mmap",
        }
    }
}

impl fmt::Display for BenchBacking {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for BenchBacking {
    type Err = String;

    fn from_str(raw: &str) -> std::result::Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "ram" => Ok(Self::Ram),
            "mmap" => Ok(Self::Mmap),
            other => Err(format!(
                "unsupported --backing {other:?}; expected ram or mmap"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BenchWorkloadChoice {
    Auto,
    Text,
    Image,
    Audio,
    ImageDir,
}

impl BenchWorkloadChoice {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Text => "text",
            Self::Image => "image",
            Self::Audio => "audio",
            Self::ImageDir => "image-dir",
        }
    }
}

impl fmt::Display for BenchWorkloadChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for BenchWorkloadChoice {
    type Err = String;

    fn from_str(raw: &str) -> std::result::Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "text" => Ok(Self::Text),
            "image" => Ok(Self::Image),
            "audio" => Ok(Self::Audio),
            "image-dir" | "image_dir" | "imagedir" => Ok(Self::ImageDir),
            other => Err(format!(
                "unsupported --workloads item {other:?}; expected auto, text, image, audio, or image-dir"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BenchOutputFormat {
    #[default]
    Table,
    Json,
    Csv,
}

impl BenchOutputFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Table => "table",
            Self::Json => "json",
            Self::Csv => "csv",
        }
    }
}

impl fmt::Display for BenchOutputFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for BenchOutputFormat {
    type Err = String;

    fn from_str(raw: &str) -> std::result::Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "table" | "md" | "markdown" => Ok(Self::Table),
            "json" => Ok(Self::Json),
            "csv" => Ok(Self::Csv),
            other => Err(format!(
                "unsupported --format {other:?}; expected table, json, or csv"
            )),
        }
    }
}

#[derive(Debug, Clone)]
pub struct BenchConfig {
    pub model_dir: PathBuf,
    pub workloads: Vec<BenchWorkloadChoice>,
    pub isas: Vec<IsaChoice>,
    pub threads: Vec<usize>,
    pub worker_groups: Vec<usize>,
    pub batch_sizes: Vec<usize>,
    pub backings: Vec<BenchBacking>,
    pub text_tokens: Vec<usize>,
    pub seq_lens: Vec<usize>,
    pub soft_tokens: Vec<usize>,
    pub audio_seconds: Vec<f32>,
    pub image_dir: Option<PathBuf>,
    pub max_images: usize,
    pub concurrency: usize,
    pub warmup: Option<usize>,
    pub iters: Option<usize>,
    pub min_seconds: f64,
    pub format: BenchOutputFormat,
}

#[derive(Debug, Clone, Serialize)]
pub struct HostInfo {
    pub engine: String,
    pub version: String,
    pub os_arch: String,
    pub cpu_model: String,
    pub physical_cores: usize,
    pub logical_cpus: usize,
    pub numa_nodes: usize,
    pub l3_domains: usize,
    pub supported_isas: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelInfo {
    pub model: String,
    pub precision: String,
    pub repo: Option<String>,
    pub revision: Option<String>,
    pub weights_mib: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct BenchRow {
    pub workload: String,
    pub kind: String,
    pub isa: String,
    pub backing: String,
    pub threads: usize,
    pub worker_groups: usize,
    pub concurrency: usize,
    pub batch_size: usize,
    pub warmup: usize,
    pub iters: usize,
    pub samples: usize,
    pub skipped: usize,
    pub tokens_per_batch: f64,
    pub total_tokens: usize,
    pub load_ms: f64,
    pub wall_secs: f64,
    pub pre_ms: f64,
    pub cmp_ms: f64,
    pub mean_ms: f64,
    pub min_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub max_ms: f64,
    pub tok_per_s: f64,
    pub compute_tok_per_s: f64,
    pub samples_per_s: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_xrt: Option<f64>,
    pub minflt_per_s: f64,
    pub sys_pct: f64,
    pub rss_mib: f64,
    pub peak_rss_mib: f64,
    pub anon_hugepages_mib: f64,
}

#[derive(Debug, Clone, Serialize)]
struct BenchReport {
    host: HostInfo,
    model: ModelInfo,
    results: Vec<BenchRow>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModelKind {
    Siglip2,
    Siglip2Text,
    EmbeddingGemma2,
    EmbeddingGemma2Text,
    PixaiTagger,
}

impl ModelKind {
    fn from_metadata(meta: &ModelMetadata) -> Result<Self> {
        match meta.model.as_str() {
            "siglip2" => Ok(Self::Siglip2),
            "siglip2_text" => Ok(Self::Siglip2Text),
            "embeddinggemma2" => Ok(Self::EmbeddingGemma2),
            "embeddinggemma2_text" => Ok(Self::EmbeddingGemma2Text),
            "pixai_tagger" => Ok(Self::PixaiTagger),
            other => Err(Error::new(format!(
                "unsupported model kind {other:?} in config.json"
            ))),
        }
    }

    fn has_text(self) -> bool {
        !matches!(self, Self::PixaiTagger)
    }

    fn has_image(self) -> bool {
        matches!(
            self,
            Self::Siglip2 | Self::EmbeddingGemma2 | Self::PixaiTagger
        )
    }

    fn has_audio(self) -> bool {
        matches!(self, Self::EmbeddingGemma2)
    }
}

#[derive(Debug, Clone)]
enum ConcreteWorkload {
    Text { target_tokens: usize },
    SiglipImage { seq_len: usize },
    GemmaImage { soft_tokens: usize },
    GemmaAudio { seconds: f32 },
    TaggerImage,
    ImageDirSiglip { seq_len: usize },
    ImageDirGemma { soft_tokens: usize },
    ImageDirTagger,
}

impl ConcreteWorkload {
    fn label(&self, image_dir_count: usize) -> String {
        match *self {
            Self::Text { target_tokens } => format!("text:{target_tokens}"),
            Self::SiglipImage { seq_len } => format!("image:{seq_len}p"),
            Self::GemmaImage { soft_tokens } => format!("image:{soft_tokens}t"),
            Self::GemmaAudio { seconds } => format!("audio:{seconds:.1}s"),
            Self::TaggerImage => "image:tagger".to_owned(),
            Self::ImageDirSiglip { seq_len } => format!("image-dir:{image_dir_count}({seq_len}p)"),
            Self::ImageDirGemma { soft_tokens } => {
                format!("image-dir:{image_dir_count}({soft_tokens}t)")
            }
            Self::ImageDirTagger => format!("image-dir:{image_dir_count}(tagger)"),
        }
    }

    fn kind_str(&self) -> &'static str {
        match self {
            Self::Text { .. } => "text",
            Self::SiglipImage { .. } | Self::GemmaImage { .. } | Self::TaggerImage => "image",
            Self::GemmaAudio { .. } => "audio",
            Self::ImageDirSiglip { .. } | Self::ImageDirGemma { .. } | Self::ImageDirTagger => {
                "image-dir"
            }
        }
    }

    fn is_image_dir(&self) -> bool {
        matches!(
            self,
            Self::ImageDirSiglip { .. } | Self::ImageDirGemma { .. } | Self::ImageDirTagger
        )
    }
}

enum LoadedReplica {
    Siglip2(Siglip2Model),
    Siglip2Text(Siglip2TextModel),
    EmbeddingGemma2(EmbeddingGemma2Model),
    EmbeddingGemma2Text(EmbeddingGemma2TextModel),
    PixaiTagger(PixaiTaggerModel),
}

enum LoadedTokenizer {
    Siglip2(Siglip2Tokenizer),
    EmbeddingGemma2(EmbeddingGemma2Tokenizer),
    None,
}

struct ReplicaCache {
    backing: BenchBacking,
    numa_nodes: BTreeSet<u32>,
    replicas: BTreeMap<u32, Arc<LoadedReplica>>,
    tokenizer: Arc<LoadedTokenizer>,
    load_ms: f64,
}

#[derive(Debug, Clone, Copy, Default)]
struct ProcMemSnapshot {
    rss_mib: f64,
    peak_rss_mib: f64,
    anon_hugepages_mib: f64,
}

#[derive(Debug, Clone, Copy, Default)]
struct RusageSnapshot {
    user_secs: f64,
    sys_secs: f64,
    minflt: i64,
}

#[derive(Debug, Clone, Copy)]
struct JobSample {
    pre_ms: f64,
    cmp_ms: f64,
    total_ms: f64,
    samples: usize,
    skipped: usize,
    tokens: usize,
    audio_secs: f64,
}

#[inline]
fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

#[inline]
fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn read_cpu_model() -> String {
    #[cfg(target_os = "linux")]
    if let Ok(content) = fs::read_to_string("/proc/cpuinfo") {
        for line in content.lines() {
            if let Some(rest) = line.strip_prefix("model name") {
                if let Some((_, val)) = rest.split_once(':') {
                    let trimmed = val.trim();
                    if !trimmed.is_empty() {
                        return trimmed.to_owned();
                    }
                }
            }
        }
    }
    "unknown".to_owned()
}

fn collect_host_info() -> HostInfo {
    let cores = discover_physical_cores();
    let logical_cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let physical_cores = if cores.is_empty() {
        logical_cpus
    } else {
        cores.len()
    };
    let numa_nodes = if cores.is_empty() {
        1
    } else {
        cores
            .iter()
            .map(|c| c.numa_node)
            .collect::<BTreeSet<_>>()
            .len()
            .max(1)
    };
    let l3_domains = if cores.is_empty() {
        1
    } else {
        cores
            .iter()
            .map(|c| (c.numa_node, c.l3_domain))
            .collect::<BTreeSet<_>>()
            .len()
            .max(1)
    };
    let mut supported_isas = Vec::new();
    if cpu_has_avx2_fma() {
        supported_isas.push("avx2".to_owned());
    }
    if cpu_has_avx_vnni() {
        supported_isas.push("avx-vnni".to_owned());
    }
    if cpu_has_avx512f() {
        supported_isas.push("avx512f".to_owned());
    }
    if cpu_has_avx512_vnni() {
        supported_isas.push("avx512-vnni".to_owned());
    }
    HostInfo {
        engine: ENGINE_NAME.to_owned(),
        version: VERSION.to_owned(),
        os_arch: format!("{}/{}", std::env::consts::OS, std::env::consts::ARCH),
        cpu_model: read_cpu_model(),
        physical_cores,
        logical_cpus,
        numa_nodes,
        l3_domains,
        supported_isas,
    }
}

fn parse_proc_kib(content: &str, key: &str) -> f64 {
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix(key) {
            if let Some(num) = rest.split_whitespace().next() {
                if let Ok(kib) = num.parse::<f64>() {
                    return kib / 1024.0;
                }
            }
        }
    }
    0.0
}

fn read_proc_mem() -> ProcMemSnapshot {
    #[cfg(target_os = "linux")]
    {
        let mut snap = ProcMemSnapshot::default();
        if let Ok(status) = fs::read_to_string("/proc/self/status") {
            snap.rss_mib = parse_proc_kib(&status, "VmRSS:");
            snap.peak_rss_mib = parse_proc_kib(&status, "VmHWM:");
        }
        if let Ok(rollup) = fs::read_to_string("/proc/self/smaps_rollup") {
            snap.anon_hugepages_mib = parse_proc_kib(&rollup, "AnonHugePages:");
        }
        snap
    }
    #[cfg(not(target_os = "linux"))]
    {
        ProcMemSnapshot::default()
    }
}

fn read_rusage() -> RusageSnapshot {
    #[cfg(unix)]
    {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
        let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) };
        if rc == 0 {
            let u = unsafe { usage.assume_init() };
            let user_secs = u.ru_utime.tv_sec as f64 + (u.ru_utime.tv_usec as f64) / 1_000_000.0;
            let sys_secs = u.ru_stime.tv_sec as f64 + (u.ru_stime.tv_usec as f64) / 1_000_000.0;
            return RusageSnapshot {
                user_secs,
                sys_secs,
                minflt: u.ru_minflt,
            };
        }
    }
    RusageSnapshot::default()
}

fn inspect_model_metadata(model_dir: &Path) -> Result<(ModelMetadata, ModelKind, bool, f64)> {
    let config_path = model_dir.join("config.json");
    let config_bytes = fs::read(&config_path)
        .map_err(|e| Error::new(format!("read {}: {e}", config_path.display())))?;
    let meta: ModelMetadata = serde_json::from_slice(&config_bytes)
        .map_err(|e| Error::new(format!("parse {}: {e}", config_path.display())))?;
    let kind = ModelKind::from_metadata(&meta)?;
    let is_w8a8 =
        meta.precision == "w8a8" || meta.extra.get("quantization").is_some_and(|v| !v.is_null());
    let weights_path = model_dir.join("model.safetensors");
    let weights_bytes = fs::metadata(&weights_path)
        .map_err(|e| Error::new(format!("stat {}: {e}", weights_path.display())))?
        .len();
    let weights_mib = weights_bytes as f64 / (1024.0 * 1024.0);
    Ok((meta, kind, is_w8a8, weights_mib))
}

fn is_supported_image_ext(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "jpg" | "jpeg" | "png" | "webp" | "gif" | "bmp" | "tif" | "tiff" | "ico"
    )
}

fn load_image_dir_files(dir: &Path, max_images: usize) -> Result<Vec<Vec<u8>>> {
    if !dir.is_dir() {
        return Err(Error::new(format!(
            "--image-dir {} is not a directory",
            dir.display()
        )));
    }
    let mut paths = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        if max_images > 0 && paths.len() >= max_images {
            break;
        }
        let mut entries: Vec<PathBuf> = fs::read_dir(&cur)
            .map_err(|e| Error::new(format!("read_dir {}: {e}", cur.display())))?
            .filter_map(|res| res.ok().map(|e| e.path()))
            .collect();
        entries.sort();
        let mut subdirs = Vec::new();
        for path in entries {
            let hidden = path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with('.'));
            if hidden {
                continue;
            }
            if path.is_dir() {
                subdirs.push(path);
            } else if path.is_file() && is_supported_image_ext(&path) {
                paths.push(path);
                if max_images > 0 && paths.len() >= max_images {
                    break;
                }
            }
        }
        if max_images == 0 || paths.len() < max_images {
            // Push subdirectories in reverse sorted order so DFS visits them in ascending order.
            for sub in subdirs.into_iter().rev() {
                stack.push(sub);
            }
        }
    }
    if max_images == 0 {
        paths.sort();
    }
    if paths.is_empty() {
        return Err(Error::new(format!(
            "no supported images found in {}",
            dir.display()
        )));
    }
    let mut out = Vec::with_capacity(paths.len());
    let mut total_bytes = 0usize;
    for path in &paths {
        let bytes =
            fs::read(path).map_err(|e| Error::new(format!("read {}: {e}", path.display())))?;
        total_bytes += bytes.len();
        out.push(bytes);
    }
    eprintln!(
        "[bench] loaded {} image files ({:.1} MiB encoded) from {}",
        out.len(),
        total_bytes as f64 / (1024.0 * 1024.0),
        dir.display()
    );
    Ok(out)
}

fn resolve_workloads(config: &BenchConfig, model_kind: ModelKind) -> Result<Vec<ConcreteWorkload>> {
    let mut choices = config.workloads.clone();
    if choices.is_empty() {
        choices.push(BenchWorkloadChoice::Auto);
    }
    let mut expanded = Vec::new();
    for choice in choices {
        match choice {
            BenchWorkloadChoice::Auto => {
                if config.image_dir.is_some() {
                    if !model_kind.has_image() {
                        return Err(Error::new(
                            "--image-dir requires a model with a vision tower (siglip2 or embeddinggemma2)",
                        ));
                    }
                    expanded.push(BenchWorkloadChoice::ImageDir);
                } else {
                    if model_kind.has_text() {
                        expanded.push(BenchWorkloadChoice::Text);
                    }
                    if model_kind.has_image() {
                        expanded.push(BenchWorkloadChoice::Image);
                    }
                    if model_kind.has_audio() {
                        expanded.push(BenchWorkloadChoice::Audio);
                    }
                }
            }
            other => expanded.push(other),
        }
    }

    let mut seen_kind = BTreeSet::new();
    let mut out = Vec::new();
    for choice in expanded {
        if !seen_kind.insert(choice.as_str()) {
            continue;
        }
        match choice {
            BenchWorkloadChoice::Text => match model_kind {
                ModelKind::Siglip2 | ModelKind::Siglip2Text => {
                    out.push(ConcreteWorkload::Text { target_tokens: 64 });
                }
                ModelKind::EmbeddingGemma2 | ModelKind::EmbeddingGemma2Text => {
                    for &len in &config.text_tokens {
                        if !(2..=8192).contains(&len) {
                            return Err(Error::new(format!(
                                "--text-tokens value {len} must be in 2..=8192"
                            )));
                        }
                        out.push(ConcreteWorkload::Text { target_tokens: len });
                    }
                }
                ModelKind::PixaiTagger => {
                    return Err(Error::new(
                        "workload `text` is not supported for pixai_tagger models",
                    ));
                }
            },
            BenchWorkloadChoice::Image => match model_kind {
                ModelKind::Siglip2 => {
                    for &seq_len in &config.seq_lens {
                        if seq_len == 0 {
                            return Err(Error::new("--seq-len must be > 0"));
                        }
                        out.push(ConcreteWorkload::SiglipImage { seq_len });
                    }
                }
                ModelKind::EmbeddingGemma2 => {
                    for &budget in &config.soft_tokens {
                        if !GEMMA_SOFT_TOKEN_BUDGETS.contains(&budget) {
                            return Err(Error::new(format!(
                                "--soft-tokens value {budget} is not supported; expected one of {GEMMA_SOFT_TOKEN_BUDGETS:?}"
                            )));
                        }
                        out.push(ConcreteWorkload::GemmaImage {
                            soft_tokens: budget,
                        });
                    }
                }
                ModelKind::PixaiTagger => {
                    out.push(ConcreteWorkload::TaggerImage);
                }
                ModelKind::Siglip2Text | ModelKind::EmbeddingGemma2Text => {
                    return Err(Error::new(
                        "workload `image` is not supported for text-only models",
                    ));
                }
            },
            BenchWorkloadChoice::Audio => match model_kind {
                ModelKind::EmbeddingGemma2 => {
                    for &secs in &config.audio_seconds {
                        if !secs.is_finite() || secs <= 0.0 || secs > 30.0 {
                            return Err(Error::new(format!(
                                "--audio-seconds value {secs} must be in (0.0, 30.0]"
                            )));
                        }
                        out.push(ConcreteWorkload::GemmaAudio { seconds: secs });
                    }
                }
                _ => {
                    return Err(Error::new(
                        "workload `audio` is only supported for full embeddinggemma2 models",
                    ));
                }
            },
            BenchWorkloadChoice::ImageDir => {
                if config.image_dir.is_none() {
                    return Err(Error::new(
                        "workload `image-dir` requires --image-dir <DIR>",
                    ));
                }
                match model_kind {
                    ModelKind::Siglip2 => {
                        for &seq_len in &config.seq_lens {
                            if seq_len == 0 {
                                return Err(Error::new("--seq-len must be > 0"));
                            }
                            out.push(ConcreteWorkload::ImageDirSiglip { seq_len });
                        }
                    }
                    ModelKind::EmbeddingGemma2 => {
                        for &budget in &config.soft_tokens {
                            if !GEMMA_SOFT_TOKEN_BUDGETS.contains(&budget) {
                                return Err(Error::new(format!(
                                    "--soft-tokens value {budget} is not supported; expected one of {GEMMA_SOFT_TOKEN_BUDGETS:?}"
                                )));
                            }
                            out.push(ConcreteWorkload::ImageDirGemma {
                                soft_tokens: budget,
                            });
                        }
                    }
                    ModelKind::PixaiTagger => {
                        out.push(ConcreteWorkload::ImageDirTagger);
                    }
                    ModelKind::Siglip2Text | ModelKind::EmbeddingGemma2Text => {
                        return Err(Error::new(
                            "workload `image-dir` requires a model with a vision tower",
                        ));
                    }
                }
            }
            BenchWorkloadChoice::Auto => unreachable!(),
        }
    }
    if out.is_empty() {
        return Err(Error::new("no benchmark workloads resolved"));
    }
    Ok(out)
}

const PROSE_SNIPPETS: &[&str] = &[
    "Modern CPU inference for dense vision and text embeddings depends on cache-resident GEMM microkernels, aligned memory access, and low page-fault overhead.",
    "During prefill execution, bidirectional self-attention combines queries, keys, and values across every valid token or spatial patch without autoregressive decoding.",
    "High-resolution photographs are resized with antialiased convolution kernels before patch projection so aspect ratios and fine textures stay preserved.",
    "Topology-aware thread pinning partitions multi-socket and multi-CCD processors into isolated worker groups backed by NUMA-local Transparent Huge Pages.",
    "Quantizing linear projections and attention dot products with smooth per-channel scales cuts memory bandwidth pressure while preserving Euclidean retrieval geometry.",
    "Audio waveforms sampled at sixteen kilohertz pass through a windowed real Fourier transform and a Mel filterbank before entering the causal Conformer encoder.",
];

fn build_siglip_prompt(variant: usize) -> String {
    let mut words = Vec::with_capacity(96);
    let mut idx = variant % PROSE_SNIPPETS.len();
    while words.len() < 80 {
        words.extend(PROSE_SNIPPETS[idx].split_whitespace());
        idx = (idx + 1) % PROSE_SNIPPETS.len();
    }
    words.join(" ")
}

fn build_gemma_prompt_exact(
    tokenizer: &EmbeddingGemma2Tokenizer,
    target_tokens: usize,
    variant: usize,
) -> Result<String> {
    let mut words = Vec::with_capacity(target_tokens * 2);
    let mut idx = variant % PROSE_SNIPPETS.len();
    // Grow until tokenized length is at least `target_tokens`.
    loop {
        words.extend(PROSE_SNIPPETS[idx].split_whitespace());
        idx = (idx + 1) % PROSE_SNIPPETS.len();
        if words.len() >= target_tokens {
            let candidate = words.join(" ");
            let len = tokenizer.encode_batch(&[candidate])?.seq_len;
            if len >= target_tokens {
                break;
            }
        }
    }
    let mut lo = 0usize;
    let mut hi = words.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let candidate = words[..mid].join(" ");
        let len = tokenizer.encode_batch(&[candidate])?.seq_len;
        if len < target_tokens {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let best = words[..lo.min(words.len())].join(" ");
    Ok(best)
}

fn make_synthetic_rgb(width: usize, height: usize, variant: usize) -> RgbImage {
    let mut rgb = vec![0u8; width * height * 3];
    let shift = (variant * 37) % 256;
    for y in 0..height {
        let gy = ((y * 255) / height.max(1)) as u8;
        let stripe_y = ((y / 16) + variant) & 1;
        for x in 0..width {
            let gx = ((x * 255) / width.max(1)) as u8;
            let checker = (((x / 16) ^ stripe_y) & 1) as u8;
            let fine = (((x * 7 + y * 13 + shift) & 31) * 4) as u8;
            let base = (y * width + x) * 3;
            rgb[base] = gx.wrapping_add(fine).wrapping_add(checker * 24);
            rgb[base + 1] = gy.wrapping_add((shift as u8) ^ fine);
            rgb[base + 2] = (gx ^ gy).wrapping_add(checker * 48);
        }
    }
    RgbImage { width, height, rgb }
}

fn make_synthetic_audio_16k(seconds: f32, variant: usize) -> Vec<f32> {
    let n = (seconds as f64 * 16_000.0).round().max(160.0) as usize;
    let mut pcm = Vec::with_capacity(n);
    let base_hz = 200.0 + (variant as f64 % 5.0) * 35.0;
    let two_pi = std::f64::consts::TAU;
    for i in 0..n {
        let t = i as f64 / 16_000.0;
        let env = 0.5 + 0.5 * (two_pi * 1.7 * t).sin();
        let f1 = base_hz + 140.0 * (two_pi * 0.5 * t).sin();
        let sample = 0.45 * (two_pi * f1 * t).sin()
            + 0.25 * (two_pi * (2.0 * f1 + 40.0) * t).sin()
            + 0.12 * (two_pi * (3.0 * f1 + 90.0) * t).sin();
        pcm.push((env * sample) as f32);
    }
    pcm
}

fn load_model_dir(path: &Path, backing: BenchBacking) -> Result<ModelDir> {
    match backing {
        BenchBacking::Ram => ModelDir::load_ram(path),
        BenchBacking::Mmap => ModelDir::open(path),
    }
}

fn build_replica_from_dir(dir: &ModelDir, kind: ModelKind) -> Result<LoadedReplica> {
    match kind {
        ModelKind::Siglip2 => Ok(LoadedReplica::Siglip2(Siglip2Model::from_dir(dir)?)),
        ModelKind::Siglip2Text => Ok(LoadedReplica::Siglip2Text(Siglip2TextModel::from_dir(dir)?)),
        ModelKind::EmbeddingGemma2 => Ok(LoadedReplica::EmbeddingGemma2(
            EmbeddingGemma2Model::from_dir(dir)?,
        )),
        ModelKind::EmbeddingGemma2Text => Ok(LoadedReplica::EmbeddingGemma2Text(
            EmbeddingGemma2TextModel::from_dir(dir)?,
        )),
        ModelKind::PixaiTagger => Ok(LoadedReplica::PixaiTagger(PixaiTaggerModel::from_dir(dir)?)),
    }
}

fn load_tokenizer_from_dir(dir: &ModelDir, kind: ModelKind) -> Result<LoadedTokenizer> {
    match kind {
        ModelKind::Siglip2 => {
            let max_pos = dir
                .metadata()
                .config
                .get("text")
                .and_then(|v| v.get("max_position_embeddings"))
                .and_then(|v| v.as_u64())
                .unwrap_or(64) as usize;
            Ok(LoadedTokenizer::Siglip2(Siglip2Tokenizer::from_dir(
                dir, max_pos,
            )?))
        }
        ModelKind::Siglip2Text => {
            let max_pos = dir
                .metadata()
                .config
                .get("max_position_embeddings")
                .and_then(|v| v.as_u64())
                .unwrap_or(64) as usize;
            Ok(LoadedTokenizer::Siglip2(Siglip2Tokenizer::from_dir(
                dir, max_pos,
            )?))
        }
        ModelKind::EmbeddingGemma2 | ModelKind::EmbeddingGemma2Text => Ok(
            LoadedTokenizer::EmbeddingGemma2(EmbeddingGemma2Tokenizer::from_dir(dir)?),
        ),
        ModelKind::PixaiTagger => Ok(LoadedTokenizer::None),
    }
}

fn ensure_replicas<'a>(
    cache: &'a mut Option<ReplicaCache>,
    model_dir: &Path,
    model_kind: ModelKind,
    backing: BenchBacking,
    groups: &[Arc<WorkerGroup>],
) -> Result<&'a ReplicaCache> {
    let needed_nodes: BTreeSet<u32> = groups.iter().map(|g| g.numa_node()).collect();
    let hit = cache.as_ref().is_some_and(|c| {
        c.backing == backing && (backing == BenchBacking::Mmap || c.numa_nodes == needed_nodes)
    });
    if !hit {
        // Drop previous replicas before allocating new RAM buffers so peak RSS does not double.
        *cache = None;
        let started = Instant::now();
        let mut replicas: BTreeMap<u32, Arc<LoadedReplica>> = BTreeMap::new();
        let mut tokenizer: Option<Arc<LoadedTokenizer>> = None;
        match backing {
            BenchBacking::Mmap => {
                let dir = load_model_dir(model_dir, backing)?;
                tokenizer = Some(Arc::new(load_tokenizer_from_dir(&dir, model_kind)?));
                let rep = Arc::new(build_replica_from_dir(&dir, model_kind)?);
                for &node in &needed_nodes {
                    replicas.insert(node, Arc::clone(&rep));
                }
            }
            BenchBacking::Ram => {
                for &node in &needed_nodes {
                    let group = groups
                        .iter()
                        .find(|g| g.numa_node() == node)
                        .expect("group for numa node");
                    let path = model_dir.to_path_buf();
                    let (dir, rep) = group.install(|| -> Result<(ModelDir, LoadedReplica)> {
                        let d = load_model_dir(&path, BenchBacking::Ram)?;
                        let r = build_replica_from_dir(&d, model_kind)?;
                        Ok((d, r))
                    })?;
                    if tokenizer.is_none() {
                        tokenizer = Some(Arc::new(load_tokenizer_from_dir(&dir, model_kind)?));
                    }
                    replicas.insert(node, Arc::new(rep));
                }
            }
        }
        let load_ms = started.elapsed().as_secs_f64() * 1000.0;
        *cache = Some(ReplicaCache {
            backing,
            numa_nodes: needed_nodes,
            replicas,
            tokenizer: tokenizer.expect("tokenizer loaded"),
            load_ms,
        });
    }
    Ok(cache.as_ref().expect("cache populated"))
}

enum PreparedSynthetic {
    SiglipText {
        texts: Vec<String>,
    },
    GemmaText {
        texts: Vec<String>,
    },
    SiglipImage {
        images: Vec<RgbImage>,
        seq_len: usize,
    },
    GemmaImage {
        images: Vec<RgbImage>,
        soft_tokens: usize,
    },
    GemmaAudio {
        pcms: Vec<Vec<f32>>,
        seconds: f32,
    },
    TaggerImage {
        images: Vec<RgbImage>,
    },
}

fn prepare_synthetic(
    workload: &ConcreteWorkload,
    model_kind: ModelKind,
    tokenizer: &LoadedTokenizer,
    batch_size: usize,
) -> Result<PreparedSynthetic> {
    match (workload, model_kind, tokenizer) {
        (
            ConcreteWorkload::Text { .. },
            ModelKind::Siglip2 | ModelKind::Siglip2Text,
            LoadedTokenizer::Siglip2(_),
        ) => {
            let texts = (0..batch_size).map(build_siglip_prompt).collect();
            Ok(PreparedSynthetic::SiglipText { texts })
        }
        (
            ConcreteWorkload::Text { target_tokens },
            ModelKind::EmbeddingGemma2 | ModelKind::EmbeddingGemma2Text,
            LoadedTokenizer::EmbeddingGemma2(tok),
        ) => {
            let mut texts = Vec::with_capacity(batch_size);
            for i in 0..batch_size {
                texts.push(build_gemma_prompt_exact(tok, *target_tokens, i)?);
            }
            Ok(PreparedSynthetic::GemmaText { texts })
        }
        (ConcreteWorkload::SiglipImage { seq_len }, ModelKind::Siglip2, _) => {
            let images = (0..batch_size)
                .map(|i| make_synthetic_rgb(1024, 768, i))
                .collect();
            Ok(PreparedSynthetic::SiglipImage {
                images,
                seq_len: *seq_len,
            })
        }
        (ConcreteWorkload::GemmaImage { soft_tokens }, ModelKind::EmbeddingGemma2, _) => {
            let images = (0..batch_size)
                .map(|i| make_synthetic_rgb(1024, 768, i))
                .collect();
            Ok(PreparedSynthetic::GemmaImage {
                images,
                soft_tokens: *soft_tokens,
            })
        }
        (ConcreteWorkload::GemmaAudio { seconds }, ModelKind::EmbeddingGemma2, _) => {
            let pcms = (0..batch_size)
                .map(|i| make_synthetic_audio_16k(*seconds, i))
                .collect();
            Ok(PreparedSynthetic::GemmaAudio {
                pcms,
                seconds: *seconds,
            })
        }
        (ConcreteWorkload::TaggerImage, ModelKind::PixaiTagger, _) => {
            let images = (0..batch_size)
                .map(|i| make_synthetic_rgb(1024, 768, i))
                .collect();
            Ok(PreparedSynthetic::TaggerImage { images })
        }
        _ => Err(Error::new(
            "internal mismatch between workload, model kind, and tokenizer",
        )),
    }
}

fn run_synthetic_job(
    replica: &LoadedReplica,
    tokenizer: &LoadedTokenizer,
    prepared: &PreparedSynthetic,
) -> Result<JobSample> {
    let job_start = Instant::now();
    match (replica, tokenizer, prepared) {
        (
            LoadedReplica::Siglip2(model),
            LoadedTokenizer::Siglip2(tok),
            PreparedSynthetic::SiglipText { texts },
        ) => {
            let pre_start = Instant::now();
            let token_ids = tok.encode_batch(texts)?;
            let tokens = token_ids.iter().filter(|&&id| id != 0).count();
            let pre_ms = pre_start.elapsed().as_secs_f64() * 1000.0;

            let cmp_start = Instant::now();
            let out = model.text.encode_ids(&token_ids, texts.len())?;
            std::hint::black_box(&out);
            let cmp_ms = cmp_start.elapsed().as_secs_f64() * 1000.0;

            Ok(JobSample {
                pre_ms,
                cmp_ms,
                total_ms: job_start.elapsed().as_secs_f64() * 1000.0,
                samples: texts.len(),
                skipped: 0,
                tokens,
                audio_secs: 0.0,
            })
        }
        (
            LoadedReplica::Siglip2Text(model),
            LoadedTokenizer::Siglip2(tok),
            PreparedSynthetic::SiglipText { texts },
        ) => {
            let pre_start = Instant::now();
            let token_ids = tok.encode_batch(texts)?;
            let tokens = token_ids.iter().filter(|&&id| id != 0).count();
            let pre_ms = pre_start.elapsed().as_secs_f64() * 1000.0;

            let cmp_start = Instant::now();
            let out = model.encode_ids(&token_ids, texts.len())?;
            std::hint::black_box(&out);
            let cmp_ms = cmp_start.elapsed().as_secs_f64() * 1000.0;

            Ok(JobSample {
                pre_ms,
                cmp_ms,
                total_ms: job_start.elapsed().as_secs_f64() * 1000.0,
                samples: texts.len(),
                skipped: 0,
                tokens,
                audio_secs: 0.0,
            })
        }
        (
            LoadedReplica::EmbeddingGemma2(model),
            LoadedTokenizer::EmbeddingGemma2(tok),
            PreparedSynthetic::GemmaText { texts },
        ) => {
            let pre_start = Instant::now();
            let batch = tok.encode_batch(texts)?;
            let tokens = batch.attention_mask.iter().filter(|&&m| m != 0).count();
            let pre_ms = pre_start.elapsed().as_secs_f64() * 1000.0;

            let cmp_start = Instant::now();
            let out = model.text.encode_ids(
                &batch.input_ids,
                &batch.attention_mask,
                batch.batch,
                batch.seq_len,
            )?;
            std::hint::black_box(&out);
            let cmp_ms = cmp_start.elapsed().as_secs_f64() * 1000.0;

            Ok(JobSample {
                pre_ms,
                cmp_ms,
                total_ms: job_start.elapsed().as_secs_f64() * 1000.0,
                samples: texts.len(),
                skipped: 0,
                tokens,
                audio_secs: 0.0,
            })
        }
        (
            LoadedReplica::EmbeddingGemma2Text(model),
            LoadedTokenizer::EmbeddingGemma2(tok),
            PreparedSynthetic::GemmaText { texts },
        ) => {
            let pre_start = Instant::now();
            let batch = tok.encode_batch(texts)?;
            let tokens = batch.attention_mask.iter().filter(|&&m| m != 0).count();
            let pre_ms = pre_start.elapsed().as_secs_f64() * 1000.0;

            let cmp_start = Instant::now();
            let out = model.encode_ids(
                &batch.input_ids,
                &batch.attention_mask,
                batch.batch,
                batch.seq_len,
            )?;
            std::hint::black_box(&out);
            let cmp_ms = cmp_start.elapsed().as_secs_f64() * 1000.0;

            Ok(JobSample {
                pre_ms,
                cmp_ms,
                total_ms: job_start.elapsed().as_secs_f64() * 1000.0,
                samples: texts.len(),
                skipped: 0,
                tokens,
                audio_secs: 0.0,
            })
        }
        (LoadedReplica::Siglip2(model), _, PreparedSynthetic::SiglipImage { images, seq_len }) => {
            let pre_start = Instant::now();
            let preprocessed: Result<Vec<_>> = if images.len() > 1 {
                images
                    .par_iter()
                    .map(|img| preprocess_siglip_image(img, *seq_len))
                    .collect()
            } else {
                images
                    .iter()
                    .map(|img| preprocess_siglip_image(img, *seq_len))
                    .collect()
            };
            let preprocessed = preprocessed?;
            let mut patches = Vec::with_capacity(images.len() * (*seq_len) * 768);
            let mut coords = Vec::with_capacity(images.len() * (*seq_len) * 2);
            let mut valid = Vec::with_capacity(images.len() * (*seq_len));
            let mut tokens = 0usize;
            for pre in preprocessed {
                tokens += pre.valid_patches;
                patches.extend_from_slice(&pre.patches);
                coords.extend_from_slice(&pre.patch_coord);
                valid.extend_from_slice(&pre.patch_valid);
            }
            let pre_ms = pre_start.elapsed().as_secs_f64() * 1000.0;

            let cmp_start = Instant::now();
            let out = model.image.encode_with_trace(
                &patches,
                &coords,
                &valid,
                images.len(),
                *seq_len,
                |_, _, _| Ok(()),
            )?;
            std::hint::black_box(&out);
            let cmp_ms = cmp_start.elapsed().as_secs_f64() * 1000.0;

            Ok(JobSample {
                pre_ms,
                cmp_ms,
                total_ms: job_start.elapsed().as_secs_f64() * 1000.0,
                samples: images.len(),
                skipped: 0,
                tokens,
                audio_secs: 0.0,
            })
        }
        (
            LoadedReplica::EmbeddingGemma2(model),
            LoadedTokenizer::EmbeddingGemma2(tok),
            PreparedSynthetic::GemmaImage {
                images,
                soft_tokens,
            },
        ) => {
            let pre_start = Instant::now();
            let downscaled: Result<Vec<_>> = if images.len() > 1 {
                images
                    .par_iter()
                    .map(|img| downscale_gemma_image(img, *soft_tokens))
                    .collect()
            } else {
                images
                    .iter()
                    .map(|img| downscale_gemma_image(img, *soft_tokens))
                    .collect()
            };
            let samples: Vec<InputSample> = downscaled?
                .into_iter()
                .map(|img| InputSample {
                    parts: vec![InputPart::DownscaledImage(img)],
                })
                .collect();
            let pre_ms = pre_start.elapsed().as_secs_f64() * 1000.0;

            let cmp_start = Instant::now();
            let encoded = encode_gemma_samples(model, tok, &samples, None, *soft_tokens, None)?;
            std::hint::black_box(&encoded.vectors);
            let cmp_ms = cmp_start.elapsed().as_secs_f64() * 1000.0;

            Ok(JobSample {
                pre_ms,
                cmp_ms,
                total_ms: job_start.elapsed().as_secs_f64() * 1000.0,
                samples: samples.len(),
                skipped: 0,
                tokens: encoded.token_count,
                audio_secs: 0.0,
            })
        }
        (
            LoadedReplica::EmbeddingGemma2(model),
            LoadedTokenizer::EmbeddingGemma2(tok),
            PreparedSynthetic::GemmaAudio { pcms, seconds },
        ) => {
            let pre_start = Instant::now();
            let cfg = AudioFrontendConfig::default();
            let features: Result<Vec<_>> = if pcms.len() > 1 {
                pcms.par_iter()
                    .map(|pcm| extract_gemma_log_mel(pcm, &cfg))
                    .collect()
            } else {
                pcms.iter()
                    .map(|pcm| extract_gemma_log_mel(pcm, &cfg))
                    .collect()
            };
            let samples: Vec<InputSample> = features?
                .into_iter()
                .map(|feat| InputSample {
                    parts: vec![InputPart::PreprocessedAudio(feat)],
                })
                .collect();
            let pre_ms = pre_start.elapsed().as_secs_f64() * 1000.0;

            let cmp_start = Instant::now();
            let encoded = encode_gemma_samples(model, tok, &samples, None, 280, None)?;
            std::hint::black_box(&encoded.vectors);
            let cmp_ms = cmp_start.elapsed().as_secs_f64() * 1000.0;

            Ok(JobSample {
                pre_ms,
                cmp_ms,
                total_ms: job_start.elapsed().as_secs_f64() * 1000.0,
                samples: samples.len(),
                skipped: 0,
                tokens: encoded.token_count,
                audio_secs: (*seconds as f64) * (samples.len() as f64),
            })
        }
        (LoadedReplica::PixaiTagger(model), _, PreparedSynthetic::TaggerImage { images }) => {
            let img_size = model.config().img_size;
            let pre_start = Instant::now();
            let chws: Result<Vec<Vec<u8>>> = if images.len() > 1 {
                images
                    .par_iter()
                    .map(|img| preprocess_tagger_u8_chw(img, img_size))
                    .collect()
            } else {
                images
                    .iter()
                    .map(|img| preprocess_tagger_u8_chw(img, img_size))
                    .collect()
            };
            let chws = chws?;
            let mut batch_chw = Vec::with_capacity(images.len() * 3 * img_size * img_size);
            for c in chws {
                batch_chw.extend_from_slice(&c);
            }
            let pre_ms = pre_start.elapsed().as_secs_f64() * 1000.0;

            let cmp_start = Instant::now();
            let probs = model.encode_u8_chw_probs(&batch_chw, images.len())?;
            std::hint::black_box(&probs);
            let cmp_ms = cmp_start.elapsed().as_secs_f64() * 1000.0;

            Ok(JobSample {
                pre_ms,
                cmp_ms,
                total_ms: job_start.elapsed().as_secs_f64() * 1000.0,
                samples: images.len(),
                skipped: 0,
                tokens: images.len() * model.config().num_patches(),
                audio_secs: 0.0,
            })
        }
        _ => Err(Error::new("incompatible replica/workload combination")),
    }
}

fn run_image_dir_chunk(
    replica: &LoadedReplica,
    tokenizer: &LoadedTokenizer,
    workload: &ConcreteWorkload,
    chunk: &[Vec<u8>],
) -> Result<JobSample> {
    let job_start = Instant::now();
    match (replica, tokenizer, workload) {
        (LoadedReplica::Siglip2(model), _, ConcreteWorkload::ImageDirSiglip { seq_len }) => {
            let pre_start = Instant::now();
            let decoded_results: Vec<Result<_>> = if chunk.len() > 1 {
                chunk
                    .par_iter()
                    .map(|bytes| {
                        let img = decode_image(bytes, MAX_IMAGE_PIXELS)?;
                        preprocess_siglip_image(&img, *seq_len)
                    })
                    .collect()
            } else {
                chunk
                    .iter()
                    .map(|bytes| {
                        let img = decode_image(bytes, MAX_IMAGE_PIXELS)?;
                        preprocess_siglip_image(&img, *seq_len)
                    })
                    .collect()
            };
            let mut valid_items = Vec::with_capacity(chunk.len());
            let mut skipped = 0usize;
            for res in decoded_results {
                match res {
                    Ok(pre) => valid_items.push(pre),
                    Err(_) => skipped += 1,
                }
            }
            if valid_items.is_empty() {
                let pre_ms = pre_start.elapsed().as_secs_f64() * 1000.0;
                return Ok(JobSample {
                    pre_ms,
                    cmp_ms: 0.0,
                    total_ms: job_start.elapsed().as_secs_f64() * 1000.0,
                    samples: 0,
                    skipped,
                    tokens: 0,
                    audio_secs: 0.0,
                });
            }
            let count = valid_items.len();
            let mut patches = Vec::with_capacity(count * (*seq_len) * 768);
            let mut coords = Vec::with_capacity(count * (*seq_len) * 2);
            let mut valid = Vec::with_capacity(count * (*seq_len));
            let mut tokens = 0usize;
            for pre in valid_items {
                tokens += pre.valid_patches;
                patches.extend_from_slice(&pre.patches);
                coords.extend_from_slice(&pre.patch_coord);
                valid.extend_from_slice(&pre.patch_valid);
            }
            let pre_ms = pre_start.elapsed().as_secs_f64() * 1000.0;

            let cmp_start = Instant::now();
            let out = model.image.encode_with_trace(
                &patches,
                &coords,
                &valid,
                count,
                *seq_len,
                |_, _, _| Ok(()),
            )?;
            std::hint::black_box(&out);
            let cmp_ms = cmp_start.elapsed().as_secs_f64() * 1000.0;

            Ok(JobSample {
                pre_ms,
                cmp_ms,
                total_ms: job_start.elapsed().as_secs_f64() * 1000.0,
                samples: count,
                skipped,
                tokens,
                audio_secs: 0.0,
            })
        }
        (
            LoadedReplica::EmbeddingGemma2(model),
            LoadedTokenizer::EmbeddingGemma2(tok),
            ConcreteWorkload::ImageDirGemma { soft_tokens },
        ) => {
            let pre_start = Instant::now();
            let decoded_results: Vec<Result<RgbImage>> = if chunk.len() > 1 {
                chunk
                    .par_iter()
                    .map(|bytes| {
                        let img = decode_image(bytes, MAX_IMAGE_PIXELS)?;
                        downscale_gemma_image(&img, *soft_tokens)
                    })
                    .collect()
            } else {
                chunk
                    .iter()
                    .map(|bytes| {
                        let img = decode_image(bytes, MAX_IMAGE_PIXELS)?;
                        downscale_gemma_image(&img, *soft_tokens)
                    })
                    .collect()
            };
            let mut samples = Vec::with_capacity(chunk.len());
            let mut skipped = 0usize;
            for res in decoded_results {
                match res {
                    Ok(img) => samples.push(InputSample {
                        parts: vec![InputPart::DownscaledImage(img)],
                    }),
                    Err(_) => skipped += 1,
                }
            }
            let pre_ms = pre_start.elapsed().as_secs_f64() * 1000.0;
            if samples.is_empty() {
                return Ok(JobSample {
                    pre_ms,
                    cmp_ms: 0.0,
                    total_ms: job_start.elapsed().as_secs_f64() * 1000.0,
                    samples: 0,
                    skipped,
                    tokens: 0,
                    audio_secs: 0.0,
                });
            }

            let cmp_start = Instant::now();
            let encoded = encode_gemma_samples(model, tok, &samples, None, *soft_tokens, None)?;
            std::hint::black_box(&encoded.vectors);
            let cmp_ms = cmp_start.elapsed().as_secs_f64() * 1000.0;

            Ok(JobSample {
                pre_ms,
                cmp_ms,
                total_ms: job_start.elapsed().as_secs_f64() * 1000.0,
                samples: samples.len(),
                skipped,
                tokens: encoded.token_count,
                audio_secs: 0.0,
            })
        }
        (LoadedReplica::PixaiTagger(model), _, ConcreteWorkload::ImageDirTagger) => {
            let img_size = model.config().img_size;
            let pre_start = Instant::now();
            let decoded_results: Vec<Result<Vec<u8>>> = if chunk.len() > 1 {
                chunk
                    .par_iter()
                    .map(|bytes| {
                        let dec = decode_image_with_policy(
                            bytes,
                            MAX_IMAGE_PIXELS,
                            AlphaPolicy::CompositeWhite255,
                        )?;
                        preprocess_tagger_u8_chw(&dec.image, img_size)
                    })
                    .collect()
            } else {
                chunk
                    .iter()
                    .map(|bytes| {
                        let dec = decode_image_with_policy(
                            bytes,
                            MAX_IMAGE_PIXELS,
                            AlphaPolicy::CompositeWhite255,
                        )?;
                        preprocess_tagger_u8_chw(&dec.image, img_size)
                    })
                    .collect()
            };
            let mut batch_chw = Vec::with_capacity(chunk.len() * 3 * img_size * img_size);
            let mut count = 0usize;
            let mut skipped = 0usize;
            for res in decoded_results {
                match res {
                    Ok(chw) => {
                        batch_chw.extend_from_slice(&chw);
                        count += 1;
                    }
                    Err(_) => skipped += 1,
                }
            }
            let pre_ms = pre_start.elapsed().as_secs_f64() * 1000.0;
            if count == 0 {
                return Ok(JobSample {
                    pre_ms,
                    cmp_ms: 0.0,
                    total_ms: job_start.elapsed().as_secs_f64() * 1000.0,
                    samples: 0,
                    skipped,
                    tokens: 0,
                    audio_secs: 0.0,
                });
            }
            let cmp_start = Instant::now();
            let probs = model.encode_u8_chw_probs(&batch_chw, count)?;
            std::hint::black_box(&probs);
            let cmp_ms = cmp_start.elapsed().as_secs_f64() * 1000.0;

            Ok(JobSample {
                pre_ms,
                cmp_ms,
                total_ms: job_start.elapsed().as_secs_f64() * 1000.0,
                samples: count,
                skipped,
                tokens: count * model.config().num_patches(),
                audio_secs: 0.0,
            })
        }
        _ => Err(Error::new("incompatible replica/image-dir combination")),
    }
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((p / 100.0) * sorted.len() as f64).ceil() as usize;
    sorted[idx.saturating_sub(1).min(sorted.len() - 1)]
}

#[allow(clippy::too_many_arguments)]
fn summarize_cell(
    workload_label: String,
    kind: String,
    isa: String,
    backing: BenchBacking,
    total_threads: usize,
    worker_groups: usize,
    concurrency: usize,
    batch_size: usize,
    warmup: usize,
    iters_completed: usize,
    load_ms: f64,
    wall_secs: f64,
    jobs: &[JobSample],
    ru_before: RusageSnapshot,
    ru_after: RusageSnapshot,
    mem: ProcMemSnapshot,
) -> BenchRow {
    let valid_jobs: Vec<&JobSample> = jobs.iter().filter(|j| j.samples > 0).collect();
    let samples: usize = jobs.iter().map(|j| j.samples).sum();
    let skipped: usize = jobs.iter().map(|j| j.skipped).sum();
    let total_tokens: usize = jobs.iter().map(|j| j.tokens).sum();
    let total_audio_secs: f64 = jobs.iter().map(|j| j.audio_secs).sum();

    let n = valid_jobs.len().max(1) as f64;
    let pre_ms = valid_jobs.iter().map(|j| j.pre_ms).sum::<f64>() / n;
    let cmp_ms = valid_jobs.iter().map(|j| j.cmp_ms).sum::<f64>() / n;
    let mut totals: Vec<f64> = valid_jobs.iter().map(|j| j.total_ms).collect();
    totals.sort_by(|a, b| a.total_cmp(b));
    let mean_ms = if totals.is_empty() {
        0.0
    } else {
        totals.iter().sum::<f64>() / totals.len() as f64
    };
    let min_ms = totals.first().copied().unwrap_or(0.0);
    let max_ms = totals.last().copied().unwrap_or(0.0);
    let p50_ms = percentile_sorted(&totals, 50.0);
    let p95_ms = percentile_sorted(&totals, 95.0);

    let safe_wall = wall_secs.max(1e-9);
    let tok_per_s = total_tokens as f64 / safe_wall;
    let samples_per_s = samples as f64 / safe_wall;
    let mean_tokens_per_batch = if valid_jobs.is_empty() {
        0.0
    } else {
        total_tokens as f64 / valid_jobs.len() as f64
    };
    let compute_tok_per_s = if cmp_ms > 0.0 {
        (concurrency as f64) * mean_tokens_per_batch / (cmp_ms / 1000.0)
    } else {
        0.0
    };
    let audio_xrt = if total_audio_secs > 0.0 {
        Some(round2(total_audio_secs / safe_wall))
    } else {
        None
    };

    let d_minflt = (ru_after.minflt - ru_before.minflt).max(0) as f64;
    let minflt_per_s = d_minflt / safe_wall;
    let d_user = (ru_after.user_secs - ru_before.user_secs).max(0.0);
    let d_sys = (ru_after.sys_secs - ru_before.sys_secs).max(0.0);
    let cpu_total = d_user + d_sys;
    let sys_pct = if cpu_total > 1e-9 {
        100.0 * d_sys / cpu_total
    } else {
        0.0
    };

    BenchRow {
        workload: workload_label,
        kind,
        isa,
        backing: backing.as_str().to_owned(),
        threads: total_threads,
        worker_groups,
        concurrency,
        batch_size,
        warmup,
        iters: iters_completed,
        samples,
        skipped,
        tokens_per_batch: round1(mean_tokens_per_batch),
        total_tokens,
        load_ms: round1(load_ms),
        wall_secs: round2(wall_secs),
        pre_ms: round2(pre_ms),
        cmp_ms: round2(cmp_ms),
        mean_ms: round2(mean_ms),
        min_ms: round2(min_ms),
        p50_ms: round2(p50_ms),
        p95_ms: round2(p95_ms),
        max_ms: round2(max_ms),
        tok_per_s: round1(tok_per_s),
        compute_tok_per_s: round1(compute_tok_per_s),
        samples_per_s: round2(samples_per_s),
        audio_xrt,
        minflt_per_s: round1(minflt_per_s),
        sys_pct: round2(sys_pct),
        rss_mib: round1(mem.rss_mib),
        peak_rss_mib: round1(mem.peak_rss_mib),
        anon_hugepages_mib: round1(mem.anon_hugepages_mib),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_synthetic_cell(
    groups: &[Arc<WorkerGroup>],
    replicas: &BTreeMap<u32, Arc<LoadedReplica>>,
    tokenizer: &Arc<LoadedTokenizer>,
    prepared: &Arc<PreparedSynthetic>,
    concurrency: usize,
    warmup: usize,
    iters: usize,
    min_seconds: f64,
) -> Result<(f64, usize, Vec<JobSample>, RusageSnapshot, RusageSnapshot)> {
    let active_groups = &groups[..concurrency];
    let min_dur = if min_seconds > 0.0 {
        Some(Duration::from_secs_f64(min_seconds))
    } else {
        None
    };

    if concurrency == 1 {
        let group = &active_groups[0];
        let replica = replicas
            .get(&group.numa_node())
            .expect("replica for group numa node");
        for _ in 0..warmup {
            let _ = group.install(|| run_synthetic_job(replica, tokenizer, prepared))?;
        }
        let ru_before = read_rusage();
        let wall_start = Instant::now();
        let mut samples = Vec::with_capacity(iters);
        let mut completed = 0usize;
        loop {
            let sample = group.install(|| run_synthetic_job(replica, tokenizer, prepared))?;
            samples.push(sample);
            completed += 1;
            let hit_iters = completed >= iters;
            let hit_time = min_dur.is_none_or(|d| wall_start.elapsed() >= d);
            if hit_iters && hit_time {
                break;
            }
        }
        let wall_secs = wall_start.elapsed().as_secs_f64();
        let ru_after = read_rusage();
        return Ok((wall_secs, completed, samples, ru_before, ru_after));
    }

    // Parallel multi-WorkerGroup measurement: each thread owns one WorkerGroup and its NUMA-local replica.
    let barrier = Arc::new(Barrier::new(concurrency + 1));
    let mut ru_before = RusageSnapshot::default();
    let mut wall_start = Instant::now();
    let mut all_samples: Vec<JobSample> = Vec::new();
    let mut min_completed = usize::MAX;

    std::thread::scope(|scope| -> Result<()> {
        let mut handles = Vec::with_capacity(concurrency);
        for group in active_groups {
            let g = Arc::clone(group);
            let rep = Arc::clone(
                replicas
                    .get(&g.numa_node())
                    .expect("replica for group numa node"),
            );
            let tok = Arc::clone(tokenizer);
            let prep = Arc::clone(prepared);
            let bar = Arc::clone(&barrier);
            handles.push(scope.spawn(move || -> Result<(usize, Vec<JobSample>)> {
                for _ in 0..warmup {
                    let _ = g.install(|| run_synthetic_job(&rep, &tok, &prep))?;
                }
                bar.wait();
                let t0 = Instant::now();
                let mut local = Vec::with_capacity(iters);
                let mut done = 0usize;
                loop {
                    let s = g.install(|| run_synthetic_job(&rep, &tok, &prep))?;
                    local.push(s);
                    done += 1;
                    let hit_iters = done >= iters;
                    let hit_time = min_dur.is_none_or(|d| t0.elapsed() >= d);
                    if hit_iters && hit_time {
                        break;
                    }
                }
                Ok((done, local))
            }));
        }
        barrier.wait();
        ru_before = read_rusage();
        wall_start = Instant::now();
        for h in handles {
            let (done, local) = h
                .join()
                .map_err(|_| Error::new("benchmark worker thread panicked"))??;
            min_completed = min_completed.min(done);
            all_samples.extend(local);
        }
        Ok(())
    })?;
    let wall_secs = wall_start.elapsed().as_secs_f64();
    let ru_after = read_rusage();
    Ok((
        wall_secs,
        if min_completed == usize::MAX {
            iters
        } else {
            min_completed
        },
        all_samples,
        ru_before,
        ru_after,
    ))
}

#[allow(clippy::too_many_arguments)]
fn run_image_dir_cell(
    groups: &[Arc<WorkerGroup>],
    replicas: &BTreeMap<u32, Arc<LoadedReplica>>,
    tokenizer: &Arc<LoadedTokenizer>,
    workload: &ConcreteWorkload,
    files: &[Vec<u8>],
    batch_size: usize,
    concurrency: usize,
    warmup: usize,
    iters: usize,
    min_seconds: f64,
) -> Result<(f64, usize, Vec<JobSample>, RusageSnapshot, RusageSnapshot)> {
    let active_groups = &groups[..concurrency];
    let warmup_chunk = &files[..batch_size.min(files.len())];
    if warmup > 0 {
        std::thread::scope(|scope| -> Result<()> {
            let mut handles = Vec::with_capacity(concurrency);
            for group in active_groups {
                let g = Arc::clone(group);
                let rep = Arc::clone(
                    replicas
                        .get(&g.numa_node())
                        .expect("replica for group numa node"),
                );
                let tok = Arc::clone(tokenizer);
                handles.push(scope.spawn(move || -> Result<()> {
                    for _ in 0..warmup {
                        let _ =
                            g.install(|| run_image_dir_chunk(&rep, &tok, workload, warmup_chunk))?;
                    }
                    Ok(())
                }));
            }
            for h in handles {
                h.join()
                    .map_err(|_| Error::new("image-dir warmup thread panicked"))??;
            }
            Ok(())
        })?;
    }

    let min_dur = if min_seconds > 0.0 {
        Some(Duration::from_secs_f64(min_seconds))
    } else {
        None
    };

    let ru_before = read_rusage();
    let wall_start = Instant::now();
    let mut all_samples = Vec::new();
    let mut completed_iters = 0usize;

    loop {
        let cursor = AtomicUsize::new(0);
        std::thread::scope(|scope| -> Result<()> {
            let mut handles = Vec::with_capacity(concurrency);
            for group in active_groups {
                let g = Arc::clone(group);
                let rep = Arc::clone(
                    replicas
                        .get(&g.numa_node())
                        .expect("replica for group numa node"),
                );
                let tok = Arc::clone(tokenizer);
                let cur = &cursor;
                handles.push(scope.spawn(move || -> Result<Vec<JobSample>> {
                    let mut local = Vec::new();
                    loop {
                        let start = cur.fetch_add(batch_size, Ordering::Relaxed);
                        if start >= files.len() {
                            break;
                        }
                        let end = (start + batch_size).min(files.len());
                        let s = g.install(|| {
                            run_image_dir_chunk(&rep, &tok, workload, &files[start..end])
                        })?;
                        local.push(s);
                    }
                    Ok(local)
                }));
            }
            for h in handles {
                let local = h
                    .join()
                    .map_err(|_| Error::new("image-dir benchmark worker thread panicked"))??;
                all_samples.extend(local);
            }
            Ok(())
        })?;
        completed_iters += 1;
        let hit_iters = completed_iters >= iters;
        let hit_time = min_dur.is_none_or(|d| wall_start.elapsed() >= d);
        if hit_iters && hit_time {
            break;
        }
    }

    let wall_secs = wall_start.elapsed().as_secs_f64();
    let ru_after = read_rusage();
    Ok((wall_secs, completed_iters, all_samples, ru_before, ru_after))
}

fn format_markdown_table(report: &BenchReport) -> String {
    let has_audio = report.results.iter().any(|r| r.audio_xrt.is_some());
    let mut headers: Vec<&str> = vec![
        "workload", "isa", "backing", "thr", "grp", "conc", "bs", "tokens", "pre_ms", "cmp_ms",
        "p50_ms", "p95_ms", "tok/s", "sample/s",
    ];
    if has_audio {
        headers.push("xRT");
    }
    headers.extend(["minflt/s", "sys%", "rss_mib"]);

    let right_align_from = 3usize;
    let mut rows_str: Vec<Vec<String>> = Vec::with_capacity(report.results.len());
    for r in &report.results {
        let mut cols = vec![
            r.workload.clone(),
            r.isa.clone(),
            r.backing.clone(),
            r.threads.to_string(),
            r.worker_groups.to_string(),
            r.concurrency.to_string(),
            r.batch_size.to_string(),
            format!("{:.0}", r.tokens_per_batch),
            format!("{:.2}", r.pre_ms),
            format!("{:.2}", r.cmp_ms),
            format!("{:.2}", r.p50_ms),
            format!("{:.2}", r.p95_ms),
            format!("{:.1}", r.tok_per_s),
            format!("{:.2}", r.samples_per_s),
        ];
        if has_audio {
            cols.push(
                r.audio_xrt
                    .map_or_else(|| "-".to_owned(), |x| format!("{x:.2}x")),
            );
        }
        cols.push(format!("{:.0}", r.minflt_per_s));
        cols.push(format!("{:.1}%", r.sys_pct));
        cols.push(format!("{:.0}", r.rss_mib));
        rows_str.push(cols);
    }

    let mut widths: Vec<usize> = headers.iter().map(|h| h.len()).collect();
    for row in &rows_str {
        for (i, cell) in row.iter().enumerate() {
            widths[i] = widths[i].max(cell.len());
        }
    }

    let mut out = String::new();
    let h = &report.host;
    let m = &report.model;
    out.push_str(&format!(
        "Engine: {} {} ({}) | CPU: {} ({} physical / {} logical, {} NUMA, {} L3, ISAs: {})\n",
        h.engine,
        h.version,
        h.os_arch,
        h.cpu_model,
        h.physical_cores,
        h.logical_cpus,
        h.numa_nodes,
        h.l3_domains,
        h.supported_isas.join(",")
    ));
    out.push_str(&format!(
        "Model: {} ({}, {:.1} MiB weights{})\n\n",
        m.model,
        m.precision,
        m.weights_mib,
        m.repo
            .as_deref()
            .map_or_else(String::new, |r| format!(", repo={r}"))
    ));

    out.push('|');
    for (i, head) in headers.iter().enumerate() {
        if i >= right_align_from {
            out.push_str(&format!(" {:>width$} |", head, width = widths[i]));
        } else {
            out.push_str(&format!(" {:<width$} |", head, width = widths[i]));
        }
    }
    out.push('\n');

    out.push('|');
    for (i, w) in widths.iter().enumerate() {
        if i >= right_align_from {
            out.push_str(&format!(
                " {}: |",
                "-".repeat((*w).saturating_sub(1).max(1))
            ));
        } else {
            out.push_str(&format!(" {} |", "-".repeat(*w)));
        }
    }
    out.push('\n');

    for row in &rows_str {
        out.push('|');
        for (i, cell) in row.iter().enumerate() {
            if i >= right_align_from {
                out.push_str(&format!(" {:>width$} |", cell, width = widths[i]));
            } else {
                out.push_str(&format!(" {:<width$} |", cell, width = widths[i]));
            }
        }
        out.push('\n');
    }
    out
}

fn write_csv(report: &BenchReport) -> Result<()> {
    let stdout = io::stdout();
    let mut w = stdout.lock();
    writeln!(
        w,
        "model,precision,workload,kind,isa,backing,threads,worker_groups,concurrency,batch_size,warmup,iters,samples,skipped,tokens_per_batch,total_tokens,load_ms,wall_secs,pre_ms,cmp_ms,mean_ms,min_ms,p50_ms,p95_ms,max_ms,tok_per_s,compute_tok_per_s,samples_per_s,audio_xrt,minflt_per_s,sys_pct,rss_mib,peak_rss_mib,anon_hugepages_mib"
    )?;
    for r in &report.results {
        writeln!(
            w,
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.1},{},{:.1},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.1},{:.1},{:.2},{},{:.1},{:.2},{:.1},{:.1},{:.1}",
            report.model.model,
            report.model.precision,
            r.workload,
            r.kind,
            r.isa,
            r.backing,
            r.threads,
            r.worker_groups,
            r.concurrency,
            r.batch_size,
            r.warmup,
            r.iters,
            r.samples,
            r.skipped,
            r.tokens_per_batch,
            r.total_tokens,
            r.load_ms,
            r.wall_secs,
            r.pre_ms,
            r.cmp_ms,
            r.mean_ms,
            r.min_ms,
            r.p50_ms,
            r.p95_ms,
            r.max_ms,
            r.tok_per_s,
            r.compute_tok_per_s,
            r.samples_per_s,
            r.audio_xrt.map_or_else(String::new, |v| format!("{v:.2}")),
            r.minflt_per_s,
            r.sys_pct,
            r.rss_mib,
            r.peak_rss_mib,
            r.anon_hugepages_mib,
        )?;
    }
    w.flush()?;
    Ok(())
}

pub fn run_bench(config: BenchConfig) -> Result<()> {
    if config.isas.is_empty()
        || config.threads.is_empty()
        || config.worker_groups.is_empty()
        || config.batch_sizes.is_empty()
        || config.backings.is_empty()
    {
        return Err(Error::new("benchmark sweep lists must not be empty"));
    }
    for &bs in &config.batch_sizes {
        if bs == 0 {
            return Err(Error::new("--batch-size values must be >= 1"));
        }
    }
    if config.min_seconds < 0.0 || !config.min_seconds.is_finite() {
        return Err(Error::new("--min-seconds must be a finite value >= 0.0"));
    }

    let (meta, model_kind, is_w8a8, weights_mib) = inspect_model_metadata(&config.model_dir)?;
    let workloads = resolve_workloads(&config, model_kind)?;

    // Validate every requested ISA upfront so invalid sweeps fail before loading weights.
    for &isa_choice in &config.isas {
        init_isa(isa_choice)?;
        validate_model_isa(is_w8a8)?;
    }

    let host = collect_host_info();
    let model_info = ModelInfo {
        model: meta.model.clone(),
        precision: if is_w8a8 {
            "w8a8".to_owned()
        } else {
            meta.precision.clone()
        },
        repo: meta.repo.clone(),
        revision: meta.revision.clone(),
        weights_mib: round1(weights_mib),
    };

    let image_dir_files = if workloads.iter().any(|w| w.is_image_dir()) {
        let dir = config
            .image_dir
            .as_deref()
            .expect("image-dir checked in resolve_workloads");
        Some(load_image_dir_files(dir, config.max_images)?)
    } else {
        None
    };
    let image_dir_count = image_dir_files.as_ref().map_or(0, Vec::len);

    let total_cells = config.backings.len()
        * config.threads.len()
        * config.worker_groups.len()
        * config.isas.len()
        * workloads.len()
        * config.batch_sizes.len();

    let mut replica_cache: Option<ReplicaCache> = None;
    let mut results = Vec::with_capacity(total_cells);
    let mut cell_idx = 0usize;

    for &backing in &config.backings {
        for &req_threads in &config.threads {
            for &req_groups in &config.worker_groups {
                let groups = build_worker_groups(req_threads, req_groups)?;
                let actual_groups = groups.len();
                let actual_threads: usize = groups.iter().map(|g| g.num_threads()).sum();
                let actual_conc = if config.concurrency == 0 {
                    actual_groups
                } else {
                    config.concurrency.min(actual_groups).max(1)
                };

                // Ensure valid ISA before constructing replicas (Model::from_dir calls validate_model_isa).
                init_isa(config.isas[0])?;
                let cache = ensure_replicas(
                    &mut replica_cache,
                    &config.model_dir,
                    model_kind,
                    backing,
                    &groups,
                )?;
                let load_ms = cache.load_ms;

                for &isa_choice in &config.isas {
                    let resolved_isa = init_isa(isa_choice)?;
                    validate_model_isa(is_w8a8)?;

                    for workload in &workloads {
                        let w_label = workload.label(image_dir_count);
                        let warmup =
                            config
                                .warmup
                                .unwrap_or(if workload.is_image_dir() { 1 } else { 2 });
                        let iters = config
                            .iters
                            .unwrap_or(if workload.is_image_dir() { 1 } else { 5 })
                            .max(1);

                        for &batch_size in &config.batch_sizes {
                            cell_idx += 1;
                            eprintln!(
                                "[bench {cell_idx}/{total_cells}] {} isa={} backing={} thr={} grp={} conc={} bs={}",
                                w_label,
                                resolved_isa.as_str(),
                                backing.as_str(),
                                actual_threads,
                                actual_groups,
                                actual_conc,
                                batch_size,
                            );

                            let (wall_secs, completed_iters, job_samples, ru_before, ru_after) =
                                if workload.is_image_dir() {
                                    let files =
                                        image_dir_files.as_deref().expect("image-dir files loaded");
                                    run_image_dir_cell(
                                        &groups,
                                        &cache.replicas,
                                        &cache.tokenizer,
                                        workload,
                                        files,
                                        batch_size,
                                        actual_conc,
                                        warmup,
                                        iters,
                                        config.min_seconds,
                                    )?
                                } else {
                                    let prepared = Arc::new(prepare_synthetic(
                                        workload,
                                        model_kind,
                                        &cache.tokenizer,
                                        batch_size,
                                    )?);
                                    run_synthetic_cell(
                                        &groups,
                                        &cache.replicas,
                                        &cache.tokenizer,
                                        &prepared,
                                        actual_conc,
                                        warmup,
                                        iters,
                                        config.min_seconds,
                                    )?
                                };

                            let mem = read_proc_mem();
                            results.push(summarize_cell(
                                w_label.clone(),
                                workload.kind_str().to_owned(),
                                resolved_isa.as_str().to_owned(),
                                backing,
                                actual_threads,
                                actual_groups,
                                actual_conc,
                                batch_size,
                                warmup,
                                completed_iters,
                                load_ms,
                                wall_secs,
                                &job_samples,
                                ru_before,
                                ru_after,
                                mem,
                            ));
                        }
                    }
                }
            }
        }
    }

    let report = BenchReport {
        host,
        model: model_info,
        results,
    };

    match config.format {
        BenchOutputFormat::Table => {
            let table = format_markdown_table(&report);
            let stdout = io::stdout();
            let mut handle = stdout.lock();
            handle.write_all(table.as_bytes())?;
            handle.flush()?;
        }
        BenchOutputFormat::Json => {
            let stdout = io::stdout();
            let mut handle = stdout.lock();
            serde_json::to_writer_pretty(&mut handle, &report)?;
            handle.write_all(b"\n")?;
            handle.flush()?;
        }
        BenchOutputFormat::Csv => {
            write_csv(&report)?;
        }
    }
    Ok(())
}
