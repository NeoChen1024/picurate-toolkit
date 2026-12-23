use clap::{Parser, Subcommand};
use picurate_cpu::engine::{InputPart, InputSample, encode_gemma_samples, encode_siglip_samples};
use picurate_cpu::image::{
    DEFAULT_SIGLIP_SEQ_LEN, GEMMA_PATCH, GEMMA_POOLING, SIGLIP_PATCH, decode_image,
    preprocess_gemma_image, preprocess_siglip_image,
};
use picurate_cpu::ops::l2_normalize_rows;
use picurate_cpu::{
    Blob, ENGINE_NAME, EmbeddingGemma2TextModel, EmbeddingGemma2Tokenizer, Error, Result,
    ServerConfig, Siglip2TextConfig, Siglip2TextModel, Siglip2Tokenizer, VERSION, serve,
};
use serde_json::{Value, json};
use std::fs;
use std::fs::File;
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
    /// Tokenize text with the model blob's embedded tokenizer and print input IDs (and attention mask if used)
    Tokenize {
        #[arg(long)]
        blob: PathBuf,
        #[arg(long)]
        input_file: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Encode text or image inputs with the model blob's embedded weights and tokenizer
    Encode {
        #[arg(long)]
        blob: PathBuf,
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
        /// Load the blob into RAM and repack linear weights once (server memory layout)
        #[arg(long)]
        ram: bool,
        /// Worker threads for the process pool; 0 selects one per physical core
        #[arg(long, default_value_t = 0)]
        threads: usize,
    },
    /// Run official image preprocessing and dump the processed tensors for golden checks
    Preprocess {
        #[arg(long)]
        blob: PathBuf,
        #[arg(long = "image", required = true)]
        images: Vec<PathBuf>,
        #[arg(long)]
        max_soft_tokens: Option<usize>,
        #[arg(long)]
        seq_len: Option<usize>,
        #[arg(long)]
        dump_dir: PathBuf,
    },
    /// Serve the OpenAI-compatible embeddings API for the loaded model blobs
    Serve {
        #[arg(long)]
        embeddinggemma_blob: PathBuf,
        #[arg(long)]
        siglip2_blob: PathBuf,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8000)]
        port: u16,
        /// Fixed SigLIP2 patch budget for image requests served by this deployment
        #[arg(long, default_value_t = DEFAULT_SIGLIP_SEQ_LEN)]
        siglip_seq_len: usize,
        /// Worker threads for the process pool; 0 selects one per physical core
        #[arg(long, default_value_t = 0)]
        threads: usize,
        /// Maximum text samples coalesced into one CPU micro-batch (1-16)
        #[arg(long, default_value_t = 8, value_parser = parse_max_batch_size)]
        max_batch_size: usize,
        /// Milliseconds to wait for peer text requests before dispatching a batch
        #[arg(long, default_value_t = 2)]
        batch_window_ms: u64,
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

fn write_raw_u8(path: &Path, values: &[u8]) -> Result<()> {
    fs::write(path, values)?;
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
    let expected = shape.iter().product::<usize>();
    if values.len() != expected {
        return Err(Error::new(format!(
            "trace {name}: {} values do not match shape {shape:?}",
            values.len()
        )));
    }
    write_raw_f32(&dir.join(format!("{name}.f32")), values)
}

fn read_json(path: &Path) -> Result<Value> {
    let bytes = fs::read(path)?;
    Ok(serde_json::from_slice(&bytes)?)
}

fn read_texts(path: &Path) -> Result<Vec<String>> {
    let value = read_json(path)?;
    let array = value
        .as_array()
        .ok_or_else(|| Error::new("input file must contain a JSON array of strings"))?;
    let mut texts = Vec::with_capacity(array.len());
    for item in array {
        let text = item
            .as_str()
            .ok_or_else(|| Error::new("text input array must contain only strings"))?;
        texts.push(text.to_owned());
    }
    Ok(texts)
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
        max_soft_tokens: Option<usize>,
        seq_len: Option<usize>,
    },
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
                    Some(Value::String(text)) => Some(text.clone()),
                    Some(_) => return Err(Error::new("record `text` must be a string")),
                };
                let mut images = Vec::new();
                match object.get("images") {
                    None | Some(Value::Null) => {}
                    Some(Value::String(path)) => images.push(PathBuf::from(path)),
                    Some(Value::Array(items)) => {
                        for image in items {
                            let path = image
                                .as_str()
                                .ok_or_else(|| Error::new("record `images` must contain paths"))?;
                            images.push(PathBuf::from(path));
                        }
                    }
                    Some(_) => return Err(Error::new("record `images` must be a string or array")),
                }
                let max_soft_tokens = match object.get("max_soft_tokens") {
                    None | Some(Value::Null) => None,
                    Some(value) => Some(
                        value
                            .as_u64()
                            .and_then(|n| usize::try_from(n).ok())
                            .ok_or_else(|| {
                                Error::new("record `max_soft_tokens` must be positive")
                            })?,
                    ),
                };
                let seq_len = match object.get("seq_len") {
                    None | Some(Value::Null) => None,
                    Some(value) => Some(
                        value
                            .as_u64()
                            .and_then(|n| usize::try_from(n).ok())
                            .ok_or_else(|| Error::new("record `seq_len` must be positive"))?,
                    ),
                };
                records.push(CliRecord::Object {
                    text,
                    images,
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

fn split_interleaved_text(text: &str, images: Vec<Vec<u8>>) -> Result<Vec<InputPart>> {
    let segments: Vec<&str> = text.split("<|image|>").collect();
    if segments.len() - 1 != images.len() {
        return Err(Error::new(format!(
            "record text has {} `<|image|>` placeholder(s) but {} image(s) were supplied",
            segments.len() - 1,
            images.len()
        )));
    }
    let mut parts = Vec::new();
    for (index, segment) in segments.iter().enumerate() {
        if !segment.is_empty() {
            parts.push(InputPart::Text((*segment).to_owned()));
        }
        if index < images.len() {
            parts.push(InputPart::Image(images[index].clone()));
        }
    }
    if parts.is_empty() {
        return Err(Error::new("record has neither text nor images"));
    }
    Ok(parts)
}

fn gemma_samples_from_record(record: &CliRecord) -> Result<(Vec<InputSample>, usize)> {
    match record {
        CliRecord::Text(text) => Ok((vec![InputSample::text(text.clone())], 280)),
        CliRecord::Object {
            text,
            images,
            max_soft_tokens,
            seq_len: _,
        } => {
            let budget = max_soft_tokens.unwrap_or(280);
            let image_bytes = images
                .iter()
                .map(|path| read_image_bytes(path))
                .collect::<Result<Vec<_>>>()?;
            let parts = if let Some(text) = text {
                split_interleaved_text(text, image_bytes)?
            } else if image_bytes.is_empty() {
                return Err(Error::new("record has neither text nor images"));
            } else {
                image_bytes.into_iter().map(InputPart::Image).collect()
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
            max_soft_tokens: _,
            seq_len,
        } => {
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
                .map(|path| {
                    Ok(InputSample {
                        parts: vec![InputPart::Image(read_image_bytes(path)?)],
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            Ok((samples, seq))
        }
    }
}

fn write_preprocess_gemma(
    blob: &Blob,
    images: &[PathBuf],
    budget: usize,
    dump_dir: &Path,
) -> Result<()> {
    if blob.metadata().model != "embeddinggemma2" && blob.metadata().model != "embeddinggemma2_text"
    {
        return Err(Error::new(
            "preprocess for EmbeddingGemma 2 requires an embeddinggemma2 blob",
        ));
    }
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
        let bytes = read_image_bytes(path)?;
        let image = decode_image(&bytes, picurate_cpu::engine::MAX_IMAGE_PIXELS)?;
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

fn write_preprocess_siglip(
    blob: &Blob,
    images: &[PathBuf],
    seq_len: usize,
    dump_dir: &Path,
) -> Result<()> {
    if blob.metadata().model != "siglip2" && blob.metadata().model != "siglip2_text" {
        return Err(Error::new("preprocess for SigLIP2 requires a siglip2 blob"));
    }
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
        let bytes = read_image_bytes(path)?;
        let image = decode_image(&bytes, picurate_cpu::engine::MAX_IMAGE_PIXELS)?;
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
    write_raw_u8(&dump_dir.join("patch_valid.u8"), &valid)?;
    write_raw_u8(&dump_dir.join("raw_patches.u8"), &raw_patches)?;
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

fn encode_full_model(
    blob: &Blob,
    input_file: &Path,
    dump_dir: Option<&Path>,
    normalize: bool,
) -> Result<(String, Vec<f32>, usize, usize)> {
    let model = blob.metadata().model.clone();
    if model == "embeddinggemma2" {
        let records = parse_records(input_file)?;
        if records.is_empty() {
            return Err(Error::new("input batch is empty"));
        }
        if dump_dir.is_some() && records.len() != 1 {
            return Err(Error::new("--dump-dir requires exactly one record"));
        }
        let tokenizer = EmbeddingGemma2Tokenizer::from_blob(blob)?;
        let mut vectors = Vec::new();
        for record in &records {
            let (samples, budget) = gemma_samples_from_record(record)?;
            let encoded = if let Some(dir) = dump_dir {
                fs::create_dir_all(dir)?;
                let mut trace = |name: &str, values: &[f32], shape: &[usize]| -> Result<()> {
                    write_trace_file(dir, name, values, shape)
                };
                encode_gemma_samples(blob, &tokenizer, &samples, None, budget, Some(&mut trace))?
            } else {
                encode_gemma_samples(blob, &tokenizer, &samples, None, budget, None)?
            };
            vectors.extend_from_slice(&encoded.vectors);
        }
        let dimensions = 768usize;
        if normalize {
            l2_normalize_rows(&mut vectors, dimensions);
        }
        Ok((model, vectors, records.len(), dimensions))
    } else if model == "siglip2" {
        let records = parse_records(input_file)?;
        if records.is_empty() {
            return Err(Error::new("input batch is empty"));
        }
        if dump_dir.is_some() && records.len() != 1 {
            return Err(Error::new("--dump-dir requires exactly one record"));
        }
        let tokenizer = Siglip2Tokenizer::from_blob(blob, 64)?;
        let mut vectors = Vec::new();
        let mut count = 0usize;
        for record in &records {
            let (samples, seq_len) = siglip_samples_from_record(record, DEFAULT_SIGLIP_SEQ_LEN)?;
            let encoded = if let Some(dir) = dump_dir {
                fs::create_dir_all(dir)?;
                let mut trace = |name: &str, values: &[f32], shape: &[usize]| -> Result<()> {
                    write_trace_file(dir, name, values, shape)
                };
                encode_siglip_samples(blob, &tokenizer, &samples, seq_len, Some(&mut trace))?
            } else {
                encode_siglip_samples(blob, &tokenizer, &samples, seq_len, None)?
            };
            count += encoded.count;
            vectors.extend_from_slice(&encoded.vectors);
        }
        let dimensions = 1152usize;
        if normalize {
            l2_normalize_rows(&mut vectors, dimensions);
        }
        Ok((model, vectors, count, dimensions))
    } else {
        Err(Error::new(format!("unsupported full model {model:?}")))
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Tokenize {
            blob,
            input_file,
            output,
        } => {
            let blob = Blob::open(&blob)?;
            let texts = read_texts(&input_file)?;
            let value = match blob.metadata().model.as_str() {
                "siglip2_text" | "siglip2" => {
                    let config: Siglip2TextConfig = match blob.metadata().model.as_str() {
                        "siglip2_text" => serde_json::from_value(blob.metadata().config.clone())?,
                        _ => serde_json::from_value(
                            blob.metadata().config.get("text").cloned().ok_or_else(|| {
                                Error::new("SigLIP2 full config is missing `text`")
                            })?,
                        )?,
                    };
                    let tokenizer =
                        Siglip2Tokenizer::from_blob(&blob, config.max_position_embeddings)?;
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
                    let tokenizer = EmbeddingGemma2Tokenizer::from_blob(&blob)?;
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
                        "blob model {other:?} has no supported tokenizer"
                    )));
                }
            };
            write_json(output.as_deref(), &value)?;
        }
        Command::Encode {
            blob,
            input_file,
            text,
            output,
            dump_dir,
            normalize,
            ram,
            threads,
        } => {
            picurate_cpu::runtime::init(threads)?;
            let blob = if ram {
                Blob::load_ram(&blob)?
            } else {
                Blob::open(&blob)?
            };
            let model = blob.metadata().model.clone();
            if model == "embeddinggemma2" || model == "siglip2" {
                let mut created_temp = None;
                let input_file = match (input_file, text.is_empty()) {
                    (Some(path), true) => path,
                    (None, false) => {
                        let temp = std::env::temp_dir().join(format!(
                            "picurate-cpu-cli-{}-{}.json",
                            std::process::id(),
                            text.len()
                        ));
                        fs::write(&temp, serde_json::to_vec(&text)?)?;
                        created_temp = Some(temp.clone());
                        temp
                    }
                    (Some(_), false) => {
                        return Err(Error::new("--input-file and --text cannot be combined"));
                    }
                    (None, true) => {
                        return Err(Error::new(
                            "encode needs --input-file or at least one --text",
                        ));
                    }
                };
                let result = encode_full_model(&blob, &input_file, dump_dir.as_deref(), normalize);
                if let Some(temp) = created_temp {
                    let _ = fs::remove_file(temp);
                }
                let (model_name, embeddings, count, dimensions) = result?;
                if let Some(dir) = dump_dir.as_deref() {
                    write_raw_f32(&dir.join("final_raw.f32"), &embeddings)?;
                }
                if let Some(path) = output {
                    write_raw_f32(&path, &embeddings)?;
                } else {
                    let rows: Vec<&[f32]> = embeddings.chunks_exact(dimensions).collect();
                    let response = json!({
                        "model": model_name,
                        "dimensions": dimensions,
                        "normalized": normalize,
                        "embeddings": rows,
                    });
                    write_json(None, &response)?;
                }
                let _ = count;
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
            let (model_name, mut embeddings, dimensions) = match blob.metadata().model.as_str() {
                "siglip2_text" => {
                    let tower = Siglip2TextModel::from_blob(&blob)?;
                    let tokenizer =
                        Siglip2Tokenizer::from_blob(&blob, tower.config().max_position_embeddings)?;
                    let token_ids = tokenizer.encode_batch(&texts)?;
                    let embeddings = if let Some(dir) = dump_dir.as_deref() {
                        fs::create_dir_all(dir)?;
                        tower.encode_ids_with_trace(
                            &token_ids,
                            texts.len(),
                            |name, values, shape| write_trace_file(dir, name, values, shape),
                        )?
                    } else {
                        tower.encode_ids(&token_ids, texts.len())?
                    };
                    ("siglip2", embeddings, tower.config().projection_size)
                }
                "embeddinggemma2_text" => {
                    let tower = EmbeddingGemma2TextModel::from_blob(&blob)?;
                    let tokenizer = EmbeddingGemma2Tokenizer::from_blob(&blob)?;
                    let batch = tokenizer.encode_batch(&texts)?;
                    if batch.seq_len > tower.config().max_length {
                        return Err(Error::new(format!(
                            "input has {} tokens; EmbeddingGemma 2 context limit is {}",
                            batch.seq_len,
                            tower.config().max_length
                        )));
                    }
                    let embeddings = if let Some(dir) = dump_dir.as_deref() {
                        fs::create_dir_all(dir)?;
                        tower.encode_ids_with_trace(
                            &batch.input_ids,
                            &batch.attention_mask,
                            batch.batch,
                            batch.seq_len,
                            |name, values, shape| write_trace_file(dir, name, values, shape),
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
                other => {
                    return Err(Error::new(format!("unsupported blob model {other:?}")));
                }
            };

            if normalize {
                l2_normalize_rows(&mut embeddings, dimensions);
            }
            if let Some(path) = output {
                write_raw_f32(&path, &embeddings)?;
            } else {
                let rows: Vec<&[f32]> = embeddings.chunks_exact(dimensions).collect();
                let response = json!({
                    "model": model_name,
                    "dimensions": dimensions,
                    "normalized": normalize,
                    "embeddings": rows,
                });
                write_json(None, &response)?;
            }
        }
        Command::Preprocess {
            blob,
            images,
            max_soft_tokens,
            seq_len,
            dump_dir,
        } => {
            let blob = Blob::open(&blob)?;
            match blob.metadata().model.as_str() {
                "embeddinggemma2" | "embeddinggemma2_text" => {
                    let budget = max_soft_tokens.unwrap_or(280);
                    write_preprocess_gemma(&blob, &images, budget, &dump_dir)?;
                }
                "siglip2" | "siglip2_text" => {
                    let seq = seq_len.unwrap_or(DEFAULT_SIGLIP_SEQ_LEN);
                    write_preprocess_siglip(&blob, &images, seq, &dump_dir)?;
                }
                other => return Err(Error::new(format!("unsupported blob model {other:?}"))),
            }
        }
        Command::Serve {
            embeddinggemma_blob,
            siglip2_blob,
            host,
            port,
            siglip_seq_len,
            threads,
            max_batch_size,
            batch_window_ms,
        } => {
            serve(ServerConfig {
                embeddinggemma_blob,
                siglip2_blob,
                host,
                port,
                siglip_seq_len,
                threads,
                max_batch_size,
                batch_window_ms,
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
