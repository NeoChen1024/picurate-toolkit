use clap::{Parser, Subcommand};
use picurate_cpu::audio::{
    AudioFrontendConfig, DEFAULT_MAX_AUDIO_SECONDS, GEMMA_AUDIO_PAD_MULTIPLE,
    decode_audio_mono_16k, extract_gemma_log_mel,
};
use picurate_cpu::engine::{InputPart, InputSample, encode_gemma_samples, encode_siglip_samples};
use picurate_cpu::image::{
    AlphaPolicy, DEFAULT_SIGLIP_SEQ_LEN, GEMMA_PATCH, GEMMA_POOLING, SIGLIP_PATCH, decode_image,
    decode_image_with_policy, preprocess_gemma_image, preprocess_siglip_image,
    preprocess_tagger_u8_chw,
};
use picurate_cpu::ops::{l2_normalize_rows, sigmoid_in_place};
use picurate_cpu::{
    BenchBacking, BenchConfig, BenchOutputFormat, BenchWorkloadChoice, ENGINE_NAME,
    EmbeddingGemma2Model, EmbeddingGemma2TextModel, EmbeddingGemma2Tokenizer, Error, IsaChoice,
    LogFormat, LogLevel, LogTimestamps, ModelDir, PixaiTaggerModel, Result, ServerConfig,
    Siglip2Model, Siglip2TextConfig, Siglip2TextModel, Siglip2Tokenizer, VERSION, init_isa,
    patchify_tagger_u8_chw, run_bench, serve,
};
use serde_json::{Value, json};
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

#[derive(Parser)]
#[command(
    name = "picurate-cpu",
    version = VERSION,
    about = "Native CPU inference engine for EmbeddingGemma 2 and SigLIP2 NaFlex"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Tokenize text with the model directory's tokenizer.json
    Tokenize {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long)]
        input_file: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Encode text or image inputs with a packed safetensors model directory
    Encode {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long, conflicts_with = "text")]
        input_file: Option<PathBuf>,
        #[arg(long = "text", allow_hyphen_values = true)]
        text: Vec<String>,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long)]
        dump_dir: Option<PathBuf>,
        #[arg(long)]
        normalize: bool,
        /// Load model.safetensors into 2 MiB THP RAM instead of file-backed mmap
        #[arg(long)]
        ram: bool,
        /// Worker threads for the process pool; 0 selects one per physical core.
        /// A count above the core count also uses SMT siblings. This helps on some CPUs,
        /// for example on the P-cores of a hybrid Intel CPU, and not on others
        #[arg(long, default_value_t = 0)]
        threads: usize,
        /// SIMD instruction set selection: auto, avx2, avx-vnni, avx512f, or avx512
        #[arg(long, default_value_t = IsaChoice::Auto)]
        isa: IsaChoice,
    },
    /// Run image or audio preprocessing and dump processed tensors for golden checks
    Preprocess {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long = "image")]
        images: Vec<PathBuf>,
        #[arg(long = "audio")]
        audios: Vec<PathBuf>,
        #[arg(long)]
        max_soft_tokens: Option<usize>,
        #[arg(long)]
        seq_len: Option<usize>,
        #[arg(long)]
        dump_dir: PathBuf,
        #[arg(long, default_value_t = IsaChoice::Auto)]
        isa: IsaChoice,
    },
    /// Serve the OpenAI-compatible embeddings API (and /v1/tag when --tagger-dir is loaded)
    Serve {
        /// Packed EmbeddingGemma 2 model directory (optional; provide at least one model directory)
        #[arg(long)]
        embeddinggemma_dir: Option<PathBuf>,
        /// Packed SigLIP2 NaFlex model directory (optional; provide at least one model directory)
        #[arg(long)]
        siglip2_dir: Option<PathBuf>,
        /// Packed PixAI Tagger model directory for POST /v1/tag (optional; provide at least one model directory)
        #[arg(long)]
        tagger_dir: Option<PathBuf>,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8000)]
        port: u16,
        /// Fixed SigLIP2 patch budget for image requests served by this deployment
        #[arg(long, default_value_t = DEFAULT_SIGLIP_SEQ_LEN)]
        siglip_seq_len: usize,
        /// Worker threads for the process pool; 0 selects one per physical core.
        /// A count above the core count also uses SMT siblings. This helps on some CPUs,
        /// for example on the P-cores of a hybrid Intel CPU, and not on others
        #[arg(long, default_value_t = 0)]
        threads: usize,
        /// Worker groups (isolated Rayon pools); 0 auto-partitions by NUMA node / L3 CCD
        #[arg(long, default_value_t = 0)]
        worker_groups: usize,
        /// Dedicated image decode/downscale worker threads; 0 selects min(4, max(2, ceil(threads/2)))
        #[arg(long, default_value_t = 0)]
        decode_threads: usize,
        /// Optional Unix domain socket path to listen on (alongside or instead of TCP when --port 0)
        #[arg(long)]
        unix_socket: Option<PathBuf>,
        /// SIMD instruction set selection: auto, avx2, avx-vnni, avx512f, or avx512
        #[arg(long, default_value_t = IsaChoice::Auto)]
        isa: IsaChoice,
        /// Maximum text samples coalesced into one CPU micro-batch (1-16)
        #[arg(long, default_value_t = 8, value_parser = parse_max_batch_size)]
        max_batch_size: usize,
        /// Milliseconds to wait for peer text requests before dispatching a batch
        #[arg(long, default_value_t = 2)]
        batch_window_ms: u64,
        /// Maximum HTTP request body size in bytes (default 256 MiB)
        #[arg(long, default_value_t = picurate_cpu::server::DEFAULT_MAX_BODY_BYTES)]
        max_body_bytes: usize,
        /// Global in-flight HTTP ingress and encoded payload cap in bytes (0 selects max(max_decode_buffer_bytes, 2 * max_body_bytes))
        #[arg(long, default_value_t = 0)]
        max_ingress_bytes: usize,
        /// Global transient image decode buffer cap in bytes (default 1 GiB)
        #[arg(long, default_value_t = picurate_cpu::server::DEFAULT_MAX_DECODE_BUFFER_BYTES)]
        max_decode_buffer_bytes: usize,
        /// Maximum concurrent open HTTP connections across listeners (0 sizes automatically below RLIMIT_NOFILE)
        #[arg(long, default_value_t = 0)]
        max_connections: usize,
        /// Maximum pixels allowed for a single decoded image on the server (default 179 Mpx)
        #[arg(long, default_value_t = picurate_cpu::server::DEFAULT_SERVER_MAX_IMAGE_PIXELS)]
        max_image_pixels: usize,
        /// Maximum audio clip duration in seconds allowed on the server (default 30.0)
        #[arg(long, default_value_t = DEFAULT_MAX_AUDIO_SECONDS)]
        max_audio_seconds: f32,
        /// Maximum queued inference requests before returning HTTP 429
        #[arg(long, default_value_t = picurate_cpu::server::DEFAULT_MAX_QUEUE_DEPTH)]
        max_queue_depth: usize,
        /// Maximum total post-downscale bytes buffered in the inference queue (default 256 MiB)
        #[arg(long, default_value_t = picurate_cpu::server::DEFAULT_MAX_QUEUED_BYTES)]
        max_queued_bytes: usize,
        /// Maximum input items allowed in a single /v1/embeddings request
        #[arg(long, default_value_t = picurate_cpu::server::DEFAULT_MAX_SAMPLES_PER_REQUEST)]
        max_samples_per_request: usize,
        /// Milliseconds to wait for queue capacity before returning HTTP 429 (0 = fail-fast)
        #[arg(long, default_value_t = picurate_cpu::server::DEFAULT_QUEUE_WAIT_MS)]
        queue_wait_ms: u64,
        /// End-to-end per-request timeout in milliseconds (default 30000; 0 disables)
        #[arg(long, default_value_t = picurate_cpu::server::DEFAULT_REQUEST_TIMEOUT_MS)]
        request_timeout_ms: u64,
        /// Milliseconds to wait for in-flight requests to drain on SIGINT/SIGTERM
        #[arg(long, default_value_t = picurate_cpu::server::DEFAULT_DRAIN_TIMEOUT_MS)]
        drain_timeout_ms: u64,
        /// Server log output format: text or json (JSONL)
        #[arg(long, default_value_t = LogFormat::Text)]
        log_format: LogFormat,
        /// Minimum log verbosity: error, warn, info, or debug (overridden by RUST_LOG when set)
        #[arg(long, default_value_t = LogLevel::Info)]
        log_level: LogLevel,
        /// Timestamp display for logs: auto (omits in text mode under systemd journald), on, or off
        #[arg(long, default_value_t = LogTimestamps::Auto)]
        log_timestamps: LogTimestamps,
        /// Log completed 200 requests at WARN with slow=true when total latency reaches this threshold in ms (0 disables)
        #[arg(long, default_value_t = 0)]
        slow_request_ms: u64,
        /// Emit periodic rolling throughput/queue summary every N seconds when traffic occurred (0 disables)
        #[arg(long, default_value_t = 0)]
        stats_interval_secs: u64,
    },
    /// Run built-in in-process CPU benchmarks and parameter sweeps (llama-bench style)
    Bench {
        /// Packed model directory (EmbeddingGemma 2 or SigLIP2 NaFlex)
        #[arg(long)]
        model_dir: PathBuf,
        /// Comma-separated workloads: auto, text, image, audio, or image-dir
        #[arg(long, value_delimiter = ',', default_value = "auto")]
        workloads: Vec<BenchWorkloadChoice>,
        /// Comma-separated ISA sweep: auto, avx2, avx-vnni, avx512f, avx512
        #[arg(long, value_delimiter = ',', default_value = "auto")]
        isa: Vec<IsaChoice>,
        /// Comma-separated thread counts (0 selects one per physical core; a count above the core count also uses SMT siblings)
        #[arg(long, value_delimiter = ',', default_value = "0")]
        threads: Vec<usize>,
        /// Comma-separated worker group counts (0 auto-partitions by NUMA/L3 when threads=0)
        #[arg(long, value_delimiter = ',', default_value = "0")]
        worker_groups: Vec<usize>,
        /// Comma-separated batch sizes to sweep
        #[arg(long, value_delimiter = ',', default_value = "1")]
        batch_size: Vec<usize>,
        /// Comma-separated weight backing modes: ram (2 MiB THP NUMA-local) or mmap
        #[arg(long, value_delimiter = ',', default_value = "ram")]
        backing: Vec<BenchBacking>,
        /// Comma-separated EmbeddingGemma 2 synthetic text token lengths (SigLIP2 is fixed 64)
        #[arg(long, value_delimiter = ',', default_value = "64,512")]
        text_tokens: Vec<usize>,
        /// Comma-separated SigLIP2 NaFlex patch budgets (e.g. 256,1024)
        #[arg(long, value_delimiter = ',', default_value = "1024")]
        seq_len: Vec<usize>,
        /// Comma-separated EmbeddingGemma 2 vision soft-token budgets (70,140,280,560,1120)
        #[arg(long, value_delimiter = ',', default_value = "280")]
        soft_tokens: Vec<usize>,
        /// Comma-separated EmbeddingGemma 2 synthetic audio durations in seconds (<= 30.0)
        #[arg(long, value_delimiter = ',', default_value = "5,15")]
        audio_seconds: Vec<f32>,
        /// Directory of real images to benchmark end-to-end decode + preprocess + forward
        #[arg(long)]
        image_dir: Option<PathBuf>,
        /// Maximum images to load from --image-dir (0 loads all supported images)
        #[arg(long, default_value_t = 128)]
        max_images: usize,
        /// Concurrent jobs across worker groups (0 matches active worker_groups; 1 measures single-stream latency)
        #[arg(long, default_value_t = 0)]
        concurrency: usize,
        /// Warmup rounds per sweep cell (default: 2 for synthetic, 1 batch per group for image-dir)
        #[arg(long)]
        warmup: Option<usize>,
        /// Timed iterations per sweep cell (default: 5 for synthetic, 1 full pass for image-dir)
        #[arg(long)]
        iters: Option<usize>,
        /// Minimum timed duration in seconds per cell (0.0 runs exact --iters only)
        #[arg(long, default_value_t = 0.0)]
        min_seconds: f64,
        /// Output format on stdout: table (Markdown), json, or csv
        #[arg(long, default_value_t = BenchOutputFormat::Table)]
        format: BenchOutputFormat,
    },
}

fn parse_max_batch_size(raw: &str) -> std::result::Result<usize, String> {
    let value: usize = raw
        .parse()
        .map_err(|_| "max batch size must be an integer".to_owned())?;
    if (1..=16).contains(&value) {
        Ok(value)
    } else {
        Err("max batch size must be between 1 and 16 on CPU".to_owned())
    }
}

fn write_raw_f32(path: &Path, values: &[f32]) -> Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    #[cfg(target_endian = "little")]
    writer.write_all(bytemuck::cast_slice::<f32, u8>(values))?;
    #[cfg(not(target_endian = "little"))]
    for value in values {
        writer.write_all(&value.to_le_bytes())?;
    }
    writer.flush()?;
    Ok(())
}

fn write_raw_i64(path: &Path, values: &[i64]) -> Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    for value in values {
        writer.write_all(&value.to_le_bytes())?;
    }
    writer.flush()?;
    Ok(())
}

fn write_raw_i32(path: &Path, values: &[i32]) -> Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    for value in values {
        writer.write_all(&value.to_le_bytes())?;
    }
    writer.flush()?;
    Ok(())
}

fn write_trace_file(dir: &Path, name: &str, values: &[f32], shape: &[usize]) -> Result<()> {
    let expected: usize = shape.iter().product();
    if values.len() != expected {
        return Err(Error::new(format!(
            "trace {name}: {} values do not match shape {shape:?}",
            values.len()
        )));
    }
    write_raw_f32(&dir.join(format!("{name}.f32")), values)
}

fn read_json(path: &Path) -> Result<Value> {
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}

fn read_texts(path: &Path) -> Result<Vec<String>> {
    let value = read_json(path)?;
    let array = value
        .as_array()
        .ok_or_else(|| Error::new("input file must contain a JSON array of strings"))?;
    array
        .iter()
        .map(|item| {
            item.as_str()
                .map(str::to_owned)
                .ok_or_else(|| Error::new("text input array must contain only strings"))
        })
        .collect()
}

fn write_json(path: Option<&Path>, value: &Value) -> Result<()> {
    if let Some(path) = path {
        fs::write(path, serde_json::to_vec(value)?)?;
    } else {
        let stdout = io::stdout();
        let mut handle = stdout.lock();
        serde_json::to_writer(&mut handle, value)?;
        handle.write_all(b"\n")?;
    }
    Ok(())
}

#[derive(Debug)]
enum CliRecord {
    Text(String),
    Object {
        text: Option<String>,
        images: Vec<PathBuf>,
        audios: Vec<PathBuf>,
        max_soft_tokens: Option<usize>,
        seq_len: Option<usize>,
    },
}

fn parse_path_field(
    object: &serde_json::Map<String, Value>,
    keys: &[&str],
    label: &str,
) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    for &key in keys {
        match object.get(key) {
            None | Some(Value::Null) => {}
            Some(Value::String(p)) => out.push(PathBuf::from(p)),
            Some(Value::Array(items)) => {
                for entry in items {
                    let p = entry.as_str().ok_or_else(|| {
                        Error::new(format!("record `{label}` must contain paths"))
                    })?;
                    out.push(PathBuf::from(p));
                }
            }
            Some(_) => {
                return Err(Error::new(format!(
                    "record `{label}` must be a string or array"
                )));
            }
        }
    }
    Ok(out)
}

fn parse_records(path: &Path) -> Result<Vec<CliRecord>> {
    let value = read_json(path)?;
    let array = value
        .as_array()
        .ok_or_else(|| Error::new("input file must contain a JSON array of records"))?;
    let mut records = Vec::with_capacity(array.len());
    for item in array {
        match item {
            Value::String(text) => records.push(CliRecord::Text(text.clone())),
            Value::Object(object) => {
                let text = match object.get("text") {
                    None | Some(Value::Null) => None,
                    Some(Value::String(t)) => Some(t.clone()),
                    Some(_) => return Err(Error::new("record `text` must be a string")),
                };
                let images = parse_path_field(object, &["images", "image"], "images")?;
                let audios = parse_path_field(object, &["audios", "audio"], "audios")?;
                let max_soft_tokens = match object.get("max_soft_tokens") {
                    None | Some(Value::Null) => None,
                    Some(v) => Some(
                        v.as_u64()
                            .and_then(|n| usize::try_from(n).ok())
                            .ok_or_else(|| {
                                Error::new("record `max_soft_tokens` must be positive")
                            })?,
                    ),
                };
                let seq_len = match object.get("seq_len") {
                    None | Some(Value::Null) => None,
                    Some(v) => Some(
                        v.as_u64()
                            .and_then(|n| usize::try_from(n).ok())
                            .ok_or_else(|| Error::new("record `seq_len` must be positive"))?,
                    ),
                };
                records.push(CliRecord::Object {
                    text,
                    images,
                    audios,
                    max_soft_tokens,
                    seq_len,
                });
            }
            _ => return Err(Error::new("record must be a string or object")),
        }
    }
    Ok(records)
}

fn read_image_bytes(path: &Path) -> Result<Vec<u8>> {
    fs::read(path).map_err(|error| Error::new(format!("{}: {error}", path.display())))
}

fn split_interleaved_text(
    text: &str,
    images: Vec<Vec<u8>>,
    audios: Vec<(Vec<u8>, Option<String>)>,
) -> Result<Vec<InputPart>> {
    const IMG_TAG: &str = "<|image|>";
    const AUD_TAG: &str = "<|audio|>";

    let mut parts = Vec::new();
    let mut img_iter = images.into_iter();
    let mut aud_iter = audios.into_iter();
    let mut img_placeholders = 0usize;
    let mut aud_placeholders = 0usize;
    let mut rest = text;

    loop {
        let next_img = rest.find(IMG_TAG);
        let next_aud = rest.find(AUD_TAG);
        match (next_img, next_aud) {
            (None, None) => {
                if !rest.is_empty() {
                    parts.push(InputPart::Text(rest.to_owned()));
                }
                break;
            }
            (Some(i_pos), None) => {
                if i_pos > 0 {
                    parts.push(InputPart::Text(rest[..i_pos].to_owned()));
                }
                img_placeholders += 1;
                if let Some(bytes) = img_iter.next() {
                    parts.push(InputPart::Image(bytes));
                }
                rest = &rest[i_pos + IMG_TAG.len()..];
            }
            (None, Some(a_pos)) => {
                if a_pos > 0 {
                    parts.push(InputPart::Text(rest[..a_pos].to_owned()));
                }
                aud_placeholders += 1;
                if let Some((bytes, format_hint)) = aud_iter.next() {
                    parts.push(InputPart::Audio { bytes, format_hint });
                }
                rest = &rest[a_pos + AUD_TAG.len()..];
            }
            (Some(i_pos), Some(a_pos)) if i_pos <= a_pos => {
                if i_pos > 0 {
                    parts.push(InputPart::Text(rest[..i_pos].to_owned()));
                }
                img_placeholders += 1;
                if let Some(bytes) = img_iter.next() {
                    parts.push(InputPart::Image(bytes));
                }
                rest = &rest[i_pos + IMG_TAG.len()..];
            }
            (Some(_), Some(a_pos)) => {
                if a_pos > 0 {
                    parts.push(InputPart::Text(rest[..a_pos].to_owned()));
                }
                aud_placeholders += 1;
                if let Some((bytes, format_hint)) = aud_iter.next() {
                    parts.push(InputPart::Audio { bytes, format_hint });
                }
                rest = &rest[a_pos + AUD_TAG.len()..];
            }
        }
    }

    let rem_imgs = img_iter.count();
    if rem_imgs > 0 {
        return Err(Error::new(format!(
            "record text has {img_placeholders} `<|image|>` placeholder(s) but supplied image count did not match"
        )));
    }
    let rem_auds = aud_iter.count();
    if rem_auds > 0
        || parts
            .iter()
            .filter(|p| matches!(p, InputPart::Audio { .. }))
            .count()
            != aud_placeholders
        || parts
            .iter()
            .filter(|p| matches!(p, InputPart::Image(_)))
            .count()
            != img_placeholders
    {
        return Err(Error::new(format!(
            "record text placeholder count (`<|image|>`={img_placeholders}, `<|audio|>`={aud_placeholders}) did not match supplied media"
        )));
    }
    if parts.is_empty() {
        return Err(Error::new("record has neither text nor media"));
    }
    Ok(parts)
}

fn read_audio_with_hint(path: &Path) -> Result<(Vec<u8>, Option<String>)> {
    let bytes = read_image_bytes(path)?;
    let hint = path.extension().and_then(|e| e.to_str()).map(str::to_owned);
    Ok((bytes, hint))
}

fn gemma_samples_from_record(record: &CliRecord) -> Result<(Vec<InputSample>, usize)> {
    match record {
        CliRecord::Text(text) => Ok((vec![InputSample::text(text.clone())], 280)),
        CliRecord::Object {
            text,
            images,
            audios,
            max_soft_tokens,
            seq_len: _,
        } => {
            let budget = max_soft_tokens.unwrap_or(280);
            let image_bytes = images
                .iter()
                .map(|p| read_image_bytes(p))
                .collect::<Result<Vec<_>>>()?;
            let audio_items = audios
                .iter()
                .map(|p| read_audio_with_hint(p))
                .collect::<Result<Vec<_>>>()?;
            let parts = if let Some(text) = text {
                split_interleaved_text(text, image_bytes, audio_items)?
            } else if image_bytes.is_empty() && audio_items.is_empty() {
                return Err(Error::new("record has neither text, images, nor audios"));
            } else {
                let mut media_parts: Vec<InputPart> =
                    image_bytes.into_iter().map(InputPart::Image).collect();
                media_parts.extend(
                    audio_items
                        .into_iter()
                        .map(|(bytes, format_hint)| InputPart::Audio { bytes, format_hint }),
                );
                media_parts
            };
            Ok((vec![InputSample { parts }], budget))
        }
    }
}

fn siglip_samples_from_record(
    record: &CliRecord,
    default_seq_len: usize,
) -> Result<(Vec<InputSample>, usize)> {
    match record {
        CliRecord::Text(text) => Ok((vec![InputSample::text(text.clone())], default_seq_len)),
        CliRecord::Object {
            text,
            images,
            audios,
            max_soft_tokens: _,
            seq_len,
        } => {
            if !audios.is_empty() {
                return Err(Error::new(
                    "SigLIP2 does not support audio inputs; use EmbeddingGemma 2",
                ));
            }
            let seq = seq_len.unwrap_or(default_seq_len);
            if let Some(text) = text {
                if !images.is_empty() {
                    return Err(Error::new("SigLIP2 record cannot mix text and images"));
                }
                return Ok((vec![InputSample::text(text.clone())], seq));
            }
            if images.is_empty() {
                return Err(Error::new("record has neither text nor images"));
            }
            let samples = images
                .iter()
                .map(|p| {
                    Ok(InputSample {
                        parts: vec![InputPart::Image(read_image_bytes(p)?)],
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            Ok((samples, seq))
        }
    }
}

fn write_preprocess_gemma(images: &[PathBuf], budget: usize, dump_dir: &Path) -> Result<()> {
    if images.is_empty() {
        return Err(Error::new("preprocess requires at least one --image"));
    }
    fs::create_dir_all(dump_dir)?;
    let max_patches = budget * GEMMA_POOLING * GEMMA_POOLING;
    let patch_dim = GEMMA_PATCH * GEMMA_PATCH * 3;
    let mut pixel_values = Vec::new();
    let mut positions = Vec::new();
    let mut soft_counts = Vec::new();
    let mut targets = Vec::new();
    for path in images {
        let image = decode_image(
            &read_image_bytes(path)?,
            picurate_cpu::engine::MAX_IMAGE_PIXELS,
        )?;
        let prep = preprocess_gemma_image(&image, budget)?;
        pixel_values.extend_from_slice(&prep.pixel_values);
        positions.extend_from_slice(&prep.position_ids);
        soft_counts.push(json!(prep.num_soft_tokens));
        targets.push(json!([prep.target_height, prep.target_width]));
    }
    write_raw_f32(&dump_dir.join("pixel_values.f32"), &pixel_values)?;
    write_raw_i64(&dump_dir.join("image_position_ids.i64"), &positions)?;
    let manifest = json!({
        "model": "embeddinggemma2",
        "batch": images.len(),
        "max_soft_tokens": budget,
        "max_patches": max_patches,
        "patch_dim": patch_dim,
        "num_soft_tokens": soft_counts,
        "target_shapes": targets,
    });
    fs::write(
        dump_dir.join("preprocess.json"),
        serde_json::to_vec(&manifest)?,
    )?;
    Ok(())
}

fn write_preprocess_gemma_audio(dir: &ModelDir, audios: &[PathBuf], dump_dir: &Path) -> Result<()> {
    if audios.is_empty() {
        return Err(Error::new("audio preprocess requires at least one --audio"));
    }
    fs::create_dir_all(dump_dir)?;
    let frontend = dir
        .metadata()
        .config
        .get("audio")
        .map(|v| serde_json::from_value::<picurate_cpu::EmbeddingGemma2AudioConfig>(v.clone()))
        .transpose()?
        .map(|c| c.frontend_config())
        .unwrap_or_else(AudioFrontendConfig::default);

    let mut preps = Vec::with_capacity(audios.len());
    for path in audios {
        let (bytes, hint) = read_audio_with_hint(path)?;
        let mono_16k =
            decode_audio_mono_16k(&bytes, hint.as_deref(), DEFAULT_MAX_AUDIO_SECONDS, false)?;
        let prep = extract_gemma_log_mel(&mono_16k, &frontend)?;
        preps.push(prep);
    }

    // Pad batch to `max_mel_frames` (`padding="longest"` with `pad_to_multiple_of=128`) so batched
    // golden checks match `Gemma4AudioFeatureExtractor`'s `[batch, max_mel_frames, feature_size]` output.
    let max_mel_frames = preps.iter().map(|p| p.num_mel_frames).max().unwrap_or(0);
    let feat_dim = frontend.feature_size;
    let _ = GEMMA_AUDIO_PAD_MULTIPLE;
    let mut input_features = vec![0.0f32; preps.len() * max_mel_frames * feat_dim];
    let mut input_features_mask = vec![0u8; preps.len() * max_mel_frames];
    let mut soft_counts = Vec::with_capacity(preps.len());
    for (b, prep) in preps.iter().enumerate() {
        let dst_f =
            &mut input_features[b * max_mel_frames * feat_dim..][..prep.num_mel_frames * feat_dim];
        dst_f.copy_from_slice(&prep.input_features);
        let dst_m = &mut input_features_mask[b * max_mel_frames..][..prep.num_mel_frames];
        dst_m.copy_from_slice(&prep.input_features_mask);
        soft_counts.push(json!(prep.num_soft_tokens));
    }

    write_raw_f32(&dump_dir.join("input_features.f32"), &input_features)?;
    fs::write(
        dump_dir.join("input_features_mask.u8"),
        &input_features_mask,
    )?;
    let manifest = json!({
        "model": "embeddinggemma2",
        "modality": "audio",
        "batch": preps.len(),
        "num_mel_frames": max_mel_frames,
        "feature_size": feat_dim,
        "num_soft_tokens": soft_counts,
    });
    fs::write(
        dump_dir.join("preprocess.json"),
        serde_json::to_vec(&manifest)?,
    )?;
    Ok(())
}

fn write_preprocess_siglip(images: &[PathBuf], seq_len: usize, dump_dir: &Path) -> Result<()> {
    if images.is_empty() {
        return Err(Error::new("preprocess requires at least one --image"));
    }
    fs::create_dir_all(dump_dir)?;
    let patch_dim = SIGLIP_PATCH * SIGLIP_PATCH * 3;
    let mut patches = Vec::new();
    let mut coords = Vec::new();
    let mut valid = Vec::new();
    let mut raw_patches = Vec::new();
    let mut raw_coords = Vec::new();
    let mut offsets = vec![0i64];
    let mut spatial_shapes = Vec::new();
    let mut valid_counts = Vec::new();
    for path in images {
        let image = decode_image(
            &read_image_bytes(path)?,
            picurate_cpu::engine::MAX_IMAGE_PIXELS,
        )?;
        let prep = preprocess_siglip_image(&image, seq_len)?;
        patches.extend_from_slice(&prep.patches);
        coords.extend_from_slice(&prep.patch_coord);
        valid.extend_from_slice(&prep.patch_valid);
        raw_patches.extend_from_slice(&prep.raw_patches);
        raw_coords.extend_from_slice(&prep.raw_coords);
        offsets.push(raw_patches.len() as i64 / patch_dim as i64);
        spatial_shapes.push(json!([prep.rows, prep.cols]));
        valid_counts.push(json!(prep.valid_patches));
    }
    write_raw_f32(&dump_dir.join("patches.f32"), &patches)?;
    write_raw_i64(&dump_dir.join("patch_coord.i64"), &coords)?;
    fs::write(dump_dir.join("patch_valid.u8"), &valid)?;
    fs::write(dump_dir.join("raw_patches.u8"), &raw_patches)?;
    write_raw_i32(&dump_dir.join("raw_coords.i32"), &raw_coords)?;
    write_raw_i64(&dump_dir.join("image_offsets.i64"), &offsets)?;
    let manifest = json!({
        "model": "siglip2",
        "batch": images.len(),
        "seq_len": seq_len,
        "patch_dim": patch_dim,
        "valid_counts": valid_counts,
        "spatial_shapes": spatial_shapes,
        "image_offsets": offsets,
    });
    fs::write(
        dump_dir.join("preprocess.json"),
        serde_json::to_vec(&manifest)?,
    )?;
    Ok(())
}

fn encode_full_records(
    dir: &ModelDir,
    records: &[CliRecord],
    dump_dir: Option<&Path>,
    normalize: bool,
) -> Result<(String, Vec<f32>, usize)> {
    if records.is_empty() {
        return Err(Error::new("input batch is empty"));
    }
    if dump_dir.is_some() && records.len() != 1 {
        return Err(Error::new("--dump-dir requires exactly one record"));
    }
    let model_name = dir.metadata().model.clone();
    if model_name == "embeddinggemma2" {
        let model = EmbeddingGemma2Model::from_dir(dir)?;
        let tokenizer = EmbeddingGemma2Tokenizer::from_dir(dir)?;
        let mut vectors = Vec::new();
        for record in records {
            let (samples, budget) = gemma_samples_from_record(record)?;
            let encoded = if let Some(d) = dump_dir {
                fs::create_dir_all(d)?;
                let mut trace = |name: &str, values: &[f32], shape: &[usize]| -> Result<()> {
                    write_trace_file(d, name, values, shape)
                };
                encode_gemma_samples(&model, &tokenizer, &samples, None, budget, Some(&mut trace))?
            } else {
                encode_gemma_samples(&model, &tokenizer, &samples, None, budget, None)?
            };
            vectors.extend_from_slice(&encoded.vectors);
        }
        let dimensions = model.text.config().embedding_dim;
        if normalize {
            l2_normalize_rows(&mut vectors, dimensions);
        }
        Ok((model_name, vectors, dimensions))
    } else if model_name == "siglip2" {
        let model = Siglip2Model::from_dir(dir)?;
        let tokenizer =
            Siglip2Tokenizer::from_dir(dir, model.text.config().max_position_embeddings)?;
        let mut vectors = Vec::new();
        for record in records {
            let (samples, seq_len) = siglip_samples_from_record(record, DEFAULT_SIGLIP_SEQ_LEN)?;
            let encoded = if let Some(d) = dump_dir {
                fs::create_dir_all(d)?;
                let mut trace = |name: &str, values: &[f32], shape: &[usize]| -> Result<()> {
                    write_trace_file(d, name, values, shape)
                };
                encode_siglip_samples(&model, &tokenizer, &samples, seq_len, Some(&mut trace))?
            } else {
                encode_siglip_samples(&model, &tokenizer, &samples, seq_len, None)?
            };
            vectors.extend_from_slice(&encoded.vectors);
        }
        let dimensions = model.text.config().projection_size;
        if normalize {
            l2_normalize_rows(&mut vectors, dimensions);
        }
        Ok((model_name, vectors, dimensions))
    } else {
        Err(Error::new(format!("unsupported full model {model_name:?}")))
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Tokenize {
            model_dir,
            input_file,
            output,
        } => {
            let dir = ModelDir::open(&model_dir)?;
            let texts = read_texts(&input_file)?;
            let value = match dir.metadata().model.as_str() {
                "siglip2_text" | "siglip2" => {
                    let config: Siglip2TextConfig = match dir.metadata().model.as_str() {
                        "siglip2_text" => serde_json::from_value(dir.metadata().config.clone())?,
                        _ => serde_json::from_value(
                            dir.metadata().config.get("text").cloned().ok_or_else(|| {
                                Error::new("SigLIP2 full config is missing `text`")
                            })?,
                        )?,
                    };
                    let tokenizer =
                        Siglip2Tokenizer::from_dir(&dir, config.max_position_embeddings)?;
                    let ids = tokenizer.encode_batch(&texts)?;
                    let rows: Vec<&[u32]> = ids.chunks_exact(tokenizer.context()).collect();
                    json!({
                        "model": "siglip2",
                        "input_ids": rows,
                        "attention_mask": Value::Null,
                        "context_length": tokenizer.context(),
                    })
                }
                "embeddinggemma2_text" | "embeddinggemma2" => {
                    let tokenizer = EmbeddingGemma2Tokenizer::from_dir(&dir)?;
                    let batch = tokenizer.encode_batch(&texts)?;
                    let id_rows: Vec<&[u32]> =
                        batch.input_ids.chunks_exact(batch.seq_len).collect();
                    let mask_rows: Vec<&[u8]> =
                        batch.attention_mask.chunks_exact(batch.seq_len).collect();
                    json!({
                        "model": "embeddinggemma2",
                        "input_ids": id_rows,
                        "attention_mask": mask_rows,
                        "sequence_length": batch.seq_len,
                        "token_count": batch.token_count,
                    })
                }
                other => {
                    return Err(Error::new(format!(
                        "model {other:?} has no supported tokenizer"
                    )));
                }
            };
            write_json(output.as_deref(), &value)?;
        }
        Command::Encode {
            model_dir,
            input_file,
            text,
            output,
            dump_dir,
            normalize,
            ram,
            threads,
            isa,
        } => {
            init_isa(isa)?;
            picurate_cpu::runtime::init(threads)?;
            let dir = if ram {
                ModelDir::load_ram(&model_dir)?
            } else {
                ModelDir::open(&model_dir)?
            };
            let model = dir.metadata().model.clone();
            if model == "pixai_tagger" {
                let Some(path) = input_file else {
                    return Err(Error::new(
                        "pixai_tagger encode requires --input-file with image paths",
                    ));
                };
                let records = parse_records(&path)?;
                let tagger = PixaiTaggerModel::from_dir(&dir)?;
                let cfg = tagger.config();
                let mut image_paths = Vec::with_capacity(records.len());
                for rec in &records {
                    match rec {
                        CliRecord::Object { images, .. } if images.len() == 1 => {
                            image_paths.push(images[0].clone());
                        }
                        _ => {
                            return Err(Error::new(
                                "pixai_tagger records must be objects with a single `image` path",
                            ));
                        }
                    }
                }
                let batch = image_paths.len();
                let plane_bytes = 3 * cfg.img_size * cfg.img_size;
                let mut chw_batch = vec![0u8; batch * plane_bytes];
                for (i, img_path) in image_paths.iter().enumerate() {
                    let bytes = fs::read(img_path)?;
                    let dec = decode_image_with_policy(
                        &bytes,
                        usize::MAX,
                        AlphaPolicy::CompositeWhite255,
                    )?;
                    let chw = preprocess_tagger_u8_chw(&dec.image, cfg.img_size)?;
                    chw_batch[i * plane_bytes..(i + 1) * plane_bytes].copy_from_slice(&chw);
                }
                let mut patches = vec![0.0f32; batch * cfg.num_patches() * cfg.patch_dim()];
                patchify_tagger_u8_chw(
                    &chw_batch,
                    batch,
                    cfg.img_size,
                    cfg.patch_size,
                    &mut patches,
                )?;
                let mut logits = if let Some(d) = dump_dir.as_deref() {
                    fs::create_dir_all(d)?;
                    fs::write(d.join("tagger_u8_chw.u8"), &chw_batch)?;
                    tagger.encode_patches_with_trace(&patches, batch, |name, values, shape| {
                        write_trace_file(d, name, values, shape)
                    })?
                } else {
                    tagger.encode_patches_with_trace(&patches, batch, |_, _, _| Ok(()))?
                };
                if normalize {
                    sigmoid_in_place(&mut logits);
                }
                if let Some(d) = dump_dir.as_deref() {
                    write_raw_f32(&d.join("final_raw.f32"), &logits)?;
                }
                if let Some(path) = output {
                    write_raw_f32(&path, &logits)?;
                } else {
                    let rows: Vec<&[f32]> = logits.chunks_exact(cfg.num_classes).collect();
                    write_json(
                        None,
                        &json!({
                            "model": "pixai_tagger",
                            "num_classes": cfg.num_classes,
                            "sigmoid": normalize,
                            "scores": rows,
                        }),
                    )?;
                }
                return Ok(());
            }
            if model == "embeddinggemma2" || model == "siglip2" {
                let records = match (input_file, text.is_empty()) {
                    (Some(path), true) => parse_records(&path)?,
                    (None, false) => text.into_iter().map(CliRecord::Text).collect(),
                    (Some(_), false) => {
                        return Err(Error::new("--input-file and --text cannot be combined"));
                    }
                    (None, true) => {
                        return Err(Error::new(
                            "encode needs --input-file or at least one --text",
                        ));
                    }
                };
                let (model_name, embeddings, dimensions) =
                    encode_full_records(&dir, &records, dump_dir.as_deref(), normalize)?;
                if let Some(d) = dump_dir.as_deref() {
                    write_raw_f32(&d.join("final_raw.f32"), &embeddings)?;
                }
                if let Some(path) = output {
                    write_raw_f32(&path, &embeddings)?;
                } else {
                    let rows: Vec<&[f32]> = embeddings.chunks_exact(dimensions).collect();
                    write_json(
                        None,
                        &json!({
                            "model": model_name,
                            "dimensions": dimensions,
                            "normalized": normalize,
                            "embeddings": rows,
                        }),
                    )?;
                }
                return Ok(());
            }

            let texts = match (input_file, text.is_empty()) {
                (Some(path), true) => read_texts(&path)?,
                (None, false) => text,
                (Some(_), false) => {
                    return Err(Error::new("--input-file and --text cannot be combined"));
                }
                (None, true) => {
                    return Err(Error::new(
                        "encode needs --input-file or at least one --text",
                    ));
                }
            };
            let (model_name, mut embeddings, dimensions) = match model.as_str() {
                "siglip2_text" => {
                    let tower = Siglip2TextModel::from_dir(&dir)?;
                    let tokenizer =
                        Siglip2Tokenizer::from_dir(&dir, tower.config().max_position_embeddings)?;
                    let token_ids = tokenizer.encode_batch(&texts)?;
                    let embeddings = if let Some(d) = dump_dir.as_deref() {
                        fs::create_dir_all(d)?;
                        tower.encode_ids_with_trace(
                            &token_ids,
                            texts.len(),
                            |name, values, shape| write_trace_file(d, name, values, shape),
                        )?
                    } else {
                        tower.encode_ids(&token_ids, texts.len())?
                    };
                    ("siglip2", embeddings, tower.config().projection_size)
                }
                "embeddinggemma2_text" => {
                    let tower = EmbeddingGemma2TextModel::from_dir(&dir)?;
                    let tokenizer = EmbeddingGemma2Tokenizer::from_dir(&dir)?;
                    let batch = tokenizer.encode_batch(&texts)?;
                    if batch.seq_len > tower.config().max_length {
                        return Err(Error::new(format!(
                            "input has {} tokens; EmbeddingGemma 2 context limit is {}",
                            batch.seq_len,
                            tower.config().max_length
                        )));
                    }
                    let embeddings = if let Some(d) = dump_dir.as_deref() {
                        fs::create_dir_all(d)?;
                        tower.encode_ids_with_trace(
                            &batch.input_ids,
                            &batch.attention_mask,
                            batch.batch,
                            batch.seq_len,
                            |name, values, shape| write_trace_file(d, name, values, shape),
                        )?
                    } else {
                        tower.encode_ids(
                            &batch.input_ids,
                            &batch.attention_mask,
                            batch.batch,
                            batch.seq_len,
                        )?
                    };
                    ("embeddinggemma-2", embeddings, tower.config().embedding_dim)
                }
                other => return Err(Error::new(format!("unsupported model {other:?}"))),
            };
            if normalize {
                l2_normalize_rows(&mut embeddings, dimensions);
            }
            if let Some(path) = output {
                write_raw_f32(&path, &embeddings)?;
            } else {
                let rows: Vec<&[f32]> = embeddings.chunks_exact(dimensions).collect();
                write_json(
                    None,
                    &json!({
                        "model": model_name,
                        "dimensions": dimensions,
                        "normalized": normalize,
                        "embeddings": rows,
                    }),
                )?;
            }
        }
        Command::Preprocess {
            model_dir,
            images,
            audios,
            max_soft_tokens,
            seq_len,
            dump_dir,
            isa,
        } => {
            init_isa(isa)?;
            if images.is_empty() && audios.is_empty() {
                return Err(Error::new(
                    "preprocess requires at least one --image or --audio",
                ));
            }
            if !images.is_empty() && !audios.is_empty() {
                return Err(Error::new(
                    "preprocess takes either --image or --audio in a single invocation, not both",
                ));
            }
            let dir = ModelDir::open(&model_dir)?;
            match dir.metadata().model.as_str() {
                "embeddinggemma2" | "embeddinggemma2_text" => {
                    if !audios.is_empty() {
                        write_preprocess_gemma_audio(&dir, &audios, &dump_dir)?;
                    } else {
                        write_preprocess_gemma(&images, max_soft_tokens.unwrap_or(280), &dump_dir)?;
                    }
                }
                "siglip2" | "siglip2_text" => {
                    if !audios.is_empty() {
                        return Err(Error::new("SigLIP2 does not support audio preprocessing"));
                    }
                    write_preprocess_siglip(
                        &images,
                        seq_len.unwrap_or(DEFAULT_SIGLIP_SEQ_LEN),
                        &dump_dir,
                    )?;
                }
                other => return Err(Error::new(format!("unsupported model {other:?}"))),
            }
        }
        Command::Serve {
            embeddinggemma_dir,
            siglip2_dir,
            tagger_dir,
            host,
            port,
            unix_socket,
            siglip_seq_len,
            threads,
            worker_groups,
            decode_threads,
            isa,
            max_batch_size,
            batch_window_ms,
            max_body_bytes,
            max_ingress_bytes,
            max_decode_buffer_bytes,
            max_connections,
            max_image_pixels,
            max_audio_seconds,
            max_queue_depth,
            max_queued_bytes,
            max_samples_per_request,
            queue_wait_ms,
            request_timeout_ms,
            drain_timeout_ms,
            log_format,
            log_level,
            log_timestamps,
            slow_request_ms,
            stats_interval_secs,
        } => {
            serve(ServerConfig {
                embeddinggemma_dir,
                siglip2_dir,
                tagger_dir,
                host,
                port,
                unix_socket,
                siglip_seq_len,
                threads,
                worker_groups,
                decode_threads,
                isa,
                max_batch_size,
                batch_window_ms,
                max_body_bytes,
                max_ingress_bytes,
                max_decode_buffer_bytes,
                max_connections,
                max_image_pixels,
                max_audio_seconds,
                max_queue_depth,
                max_queued_bytes,
                max_samples_per_request,
                queue_wait_ms,
                request_timeout_ms,
                drain_timeout_ms,
                log_format,
                log_level,
                log_timestamps,
                slow_request_ms,
                stats_interval_secs,
            })?;
        }
        Command::Bench {
            model_dir,
            workloads,
            isa,
            threads,
            worker_groups,
            batch_size,
            backing,
            text_tokens,
            seq_len,
            soft_tokens,
            audio_seconds,
            image_dir,
            max_images,
            concurrency,
            warmup,
            iters,
            min_seconds,
            format,
        } => {
            run_bench(BenchConfig {
                model_dir,
                workloads,
                isas: isa,
                threads,
                worker_groups,
                batch_sizes: batch_size,
                backings: backing,
                text_tokens,
                seq_lens: seq_len,
                soft_tokens,
                audio_seconds,
                image_dir,
                max_images,
                concurrency,
                warmup,
                iters,
                min_seconds,
                format,
            })?;
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    picurate_cpu::profile::start();
    let code = match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{ENGINE_NAME}: {error}");
            ExitCode::FAILURE
        }
    };
    picurate_cpu::profile::report();
    code
}
