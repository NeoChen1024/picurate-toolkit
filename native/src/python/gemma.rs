//! PyO3 bindings for `NativeEmbeddingGemma2`.

use super::{load_numa_model_dirs, lock_engine_isa_arg, to_py_err};
use crate::embeddinggemma2::EmbeddingGemma2TextModel;
use crate::embeddinggemma2_model::EmbeddingGemma2Model;
use crate::engine::{InputPart, InputSample, encode_gemma_samples};
use crate::error::Error;
use crate::image::GEMMA_SOFT_TOKEN_BUDGETS;
use crate::ops::l2_normalize_prefix_rows;
use crate::runtime::{WorkerGroup, build_worker_groups};
use crate::simd::active_isa;
use crate::tokenizer::EmbeddingGemma2Tokenizer;
use numpy::{PyArray1, PyArray2, PyArrayMethods};
use pyo3::exceptions::{PyIOError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

const GEMMA_DIMENSIONS: [usize; 4] = [128, 256, 512, 768];

fn format_gemma_task_prompt(task: Option<&str>, title: Option<&str>) -> PyResult<Option<String>> {
    if task.is_none() && title.is_some() {
        return Err(PyValueError::new_err(
            "`title` is only valid when `task='document'`",
        ));
    }
    let Some(raw) = task else {
        return Ok(None);
    };
    let normalized = raw
        .trim()
        .to_lowercase()
        .replace(['_', '-'], " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let prompt = match normalized.as_str() {
        "query" | "search query" => {
            if title.is_some() {
                return Err(PyValueError::new_err(
                    "`title` is only valid when `task='document'`",
                ));
            }
            "task: search result | query: ".to_owned()
        }
        "document" => format!("title: {} | text: ", title.unwrap_or("none")),
        "question answering" => {
            if title.is_some() {
                return Err(PyValueError::new_err(
                    "`title` is only valid when `task='document'`",
                ));
            }
            "task: question answering | query: ".to_owned()
        }
        "fact checking" => {
            if title.is_some() {
                return Err(PyValueError::new_err(
                    "`title` is only valid when `task='document'`",
                ));
            }
            "task: fact checking | query: ".to_owned()
        }
        "code retrieval" => {
            if title.is_some() {
                return Err(PyValueError::new_err(
                    "`title` is only valid when `task='document'`",
                ));
            }
            "task: code retrieval | query: ".to_owned()
        }
        "classification" => {
            if title.is_some() {
                return Err(PyValueError::new_err(
                    "`title` is only valid when `task='document'`",
                ));
            }
            "task: classification | query: ".to_owned()
        }
        "clustering" => {
            if title.is_some() {
                return Err(PyValueError::new_err(
                    "`title` is only valid when `task='document'`",
                ));
            }
            "task: clustering | query: ".to_owned()
        }
        "sentence similarity" => {
            if title.is_some() {
                return Err(PyValueError::new_err(
                    "`title` is only valid when `task='document'`",
                ));
            }
            "task: sentence similarity | query: ".to_owned()
        }
        _ => {
            return Err(PyValueError::new_err(format!(
                "unsupported EmbeddingGemma 2 task {raw:?}"
            )));
        }
    };
    Ok(Some(prompt))
}

fn slice_and_normalize_gemma<'py>(
    py: Python<'py>,
    vectors: Vec<f32>,
    count: usize,
    full_dim: usize,
    out_dim: usize,
    normalize: bool,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let out = if normalize {
        l2_normalize_prefix_rows(&vectors, full_dim, out_dim)
    } else if out_dim == full_dim {
        vectors
    } else {
        let mut sliced = Vec::with_capacity(count * out_dim);
        for row in vectors.chunks_exact(full_dim) {
            sliced.extend_from_slice(&row[..out_dim]);
        }
        sliced
    };
    PyArray1::from_vec(py, out)
        .reshape([count, out_dim])
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

fn parse_gemma_part(part: &Bound<'_, PyAny>) -> PyResult<InputPart> {
    if let Ok(dict) = part.cast::<PyDict>() {
        let kind: String = dict
            .get_item("type")?
            .ok_or_else(|| PyValueError::new_err("part dict is missing 'type'"))?
            .extract()?;
        return match kind.as_str() {
            "text" => {
                let text: String = dict
                    .get_item("text")?
                    .ok_or_else(|| PyValueError::new_err("text part missing 'text'"))?
                    .extract()?;
                Ok(InputPart::Text(text))
            }
            "image" => {
                let bytes: Vec<u8> = dict
                    .get_item("data")?
                    .ok_or_else(|| PyValueError::new_err("image part missing 'data'"))?
                    .extract()?;
                Ok(InputPart::Image(bytes))
            }
            "image_path" => {
                let path: String = dict
                    .get_item("path")?
                    .ok_or_else(|| PyValueError::new_err("image_path part missing 'path'"))?
                    .extract()?;
                let bytes =
                    fs::read(&path).map_err(|e| PyIOError::new_err(format!("{path}: {e}")))?;
                Ok(InputPart::Image(bytes))
            }
            "audio" => {
                let bytes: Vec<u8> = dict
                    .get_item("data")?
                    .ok_or_else(|| PyValueError::new_err("audio part missing 'data'"))?
                    .extract()?;
                let hint: Option<String> = match dict.get_item("format")? {
                    Some(v) if !v.is_none() => Some(v.extract()?),
                    _ => None,
                };
                Ok(InputPart::Audio {
                    bytes,
                    format_hint: hint,
                })
            }
            "audio_path" => {
                let path: String = dict
                    .get_item("path")?
                    .ok_or_else(|| PyValueError::new_err("audio_path part missing 'path'"))?
                    .extract()?;
                let hint = Path::new(&path)
                    .extension()
                    .and_then(|s| s.to_str())
                    .map(str::to_owned);
                let bytes =
                    fs::read(&path).map_err(|e| PyIOError::new_err(format!("{path}: {e}")))?;
                Ok(InputPart::Audio {
                    bytes,
                    format_hint: hint,
                })
            }
            other => Err(PyValueError::new_err(format!(
                "unsupported multimodal part type {other:?}"
            ))),
        };
    }

    let tup = part.cast::<PyTuple>().map_err(|_| {
        PyValueError::new_err("each multimodal part must be a (kind, value) tuple or a dict")
    })?;
    if tup.len() < 2 || tup.len() > 3 {
        return Err(PyValueError::new_err(
            "multimodal part tuple must have 2 or 3 elements",
        ));
    }
    let kind: String = tup.get_item(0)?.extract()?;
    let payload = tup.get_item(1)?;
    match kind.as_str() {
        "text" => Ok(InputPart::Text(payload.extract::<String>()?)),
        "image" => Ok(InputPart::Image(payload.extract::<Vec<u8>>()?)),
        "image_path" => {
            let path: PathBuf = payload.extract()?;
            let bytes = fs::read(&path)
                .map_err(|e| PyIOError::new_err(format!("{}: {e}", path.display())))?;
            Ok(InputPart::Image(bytes))
        }
        "audio" => {
            let bytes: Vec<u8> = payload.extract()?;
            let hint: Option<String> = if tup.len() == 3 {
                let third = tup.get_item(2)?;
                if third.is_none() {
                    None
                } else {
                    Some(third.extract()?)
                }
            } else {
                None
            };
            Ok(InputPart::Audio {
                bytes,
                format_hint: hint,
            })
        }
        "audio_hint" => {
            let (bytes, hint): (Vec<u8>, Option<String>) = payload.extract()?;
            Ok(InputPart::Audio {
                bytes,
                format_hint: hint,
            })
        }
        "audio_path" => {
            let path: PathBuf = payload.extract()?;
            let hint = path.extension().and_then(|s| s.to_str()).map(str::to_owned);
            let bytes = fs::read(&path)
                .map_err(|e| PyIOError::new_err(format!("{}: {e}", path.display())))?;
            Ok(InputPart::Audio {
                bytes,
                format_hint: hint,
            })
        }
        other => Err(PyValueError::new_err(format!(
            "unsupported multimodal part kind {other:?}"
        ))),
    }
}

#[pyclass(module = "picurate_native")]
pub(super) struct NativeEmbeddingGemma2 {
    model_dir_str: String,
    precision_str: String,
    full_dimensions: usize,
    groups: Vec<Arc<WorkerGroup>>,
    replica_for_group: Vec<usize>,
    text_replicas: Vec<Arc<EmbeddingGemma2TextModel>>,
    full_replicas: Option<Vec<Arc<EmbeddingGemma2Model>>>,
    tokenizer: Arc<EmbeddingGemma2Tokenizer>,
    rr_group: AtomicUsize,
}

#[pymethods]
impl NativeEmbeddingGemma2 {
    #[new]
    #[pyo3(signature = (model_dir, *, ram = true, threads = 0, worker_groups = 0, isa = "auto"))]
    fn new(
        py: Python<'_>,
        model_dir: PathBuf,
        ram: bool,
        threads: usize,
        worker_groups: usize,
        isa: &str,
    ) -> PyResult<Self> {
        let isa_hold = lock_engine_isa_arg(isa)?;
        let req_groups = if !ram && worker_groups == 0 {
            1
        } else {
            worker_groups
        };
        let engine = py.detach(|| {
            let groups = build_worker_groups(threads, req_groups).map_err(to_py_err)?;
            let (dirs, replica_for_group) = load_numa_model_dirs(&model_dir, ram, &groups)?;
            let meta = dirs[0].metadata().clone();
            if meta.model != "embeddinggemma2" && meta.model != "embeddinggemma2_text" {
                return Err(PyValueError::new_err(format!(
                    "{} holds model {:?}, expected 'embeddinggemma2' or 'embeddinggemma2_text'",
                    model_dir.display(),
                    meta.model
                )));
            }
            let tokenizer =
                Arc::new(EmbeddingGemma2Tokenizer::from_dir(&dirs[0]).map_err(to_py_err)?);
            let mut text_replicas = Vec::with_capacity(dirs.len());
            let mut full_replicas = if meta.model == "embeddinggemma2" {
                Some(Vec::with_capacity(dirs.len()))
            } else {
                None
            };
            for dir in &dirs {
                let text = Arc::new(EmbeddingGemma2TextModel::from_dir(dir).map_err(to_py_err)?);
                text_replicas.push(text);
                if let Some(ref mut full_vec) = full_replicas {
                    full_vec.push(Arc::new(
                        EmbeddingGemma2Model::from_dir(dir).map_err(to_py_err)?,
                    ));
                }
            }
            let full_dimensions = text_replicas[0].config().embedding_dim;
            Ok(Self {
                model_dir_str: model_dir.to_string_lossy().into_owned(),
                precision_str: meta.precision,
                full_dimensions,
                groups,
                replica_for_group,
                text_replicas,
                full_replicas,
                tokenizer,
                rr_group: AtomicUsize::new(0),
            })
        })?;
        isa_hold.commit();
        Ok(engine)
    }

    #[getter]
    fn model_dir(&self) -> &str {
        &self.model_dir_str
    }

    #[getter]
    fn precision(&self) -> &str {
        &self.precision_str
    }

    #[getter]
    fn dimensions(&self) -> usize {
        self.full_dimensions
    }

    #[getter]
    fn supported_dimensions(&self) -> Vec<usize> {
        GEMMA_DIMENSIONS.to_vec()
    }

    #[getter]
    fn image_supported(&self) -> bool {
        self.full_replicas.is_some()
    }

    #[getter]
    fn audio_supported(&self) -> bool {
        self.full_replicas.is_some()
    }

    #[getter]
    fn isa(&self) -> &'static str {
        active_isa().as_str()
    }

    #[getter]
    fn num_threads(&self) -> usize {
        self.groups.iter().map(|g| g.num_threads()).sum()
    }

    #[getter]
    fn num_worker_groups(&self) -> usize {
        self.groups.len()
    }

    #[getter]
    fn numa_replicas(&self) -> usize {
        self.text_replicas.len()
    }

    #[pyo3(signature = (texts, *, task = None, title = None, dimensions = 768, normalize = true))]
    fn encode_texts<'py>(
        &self,
        py: Python<'py>,
        texts: Vec<String>,
        task: Option<&str>,
        title: Option<&str>,
        dimensions: usize,
        normalize: bool,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        if !GEMMA_DIMENSIONS.contains(&dimensions) {
            return Err(PyValueError::new_err(format!(
                "dimensions must be one of {GEMMA_DIMENSIONS:?}, got {dimensions}"
            )));
        }
        let prompt = format_gemma_task_prompt(task, title)?;
        let count = texts.len();
        if count == 0 {
            return PyArray1::from_vec(py, Vec::<f32>::new())
                .reshape([0, dimensions])
                .map_err(|e| PyRuntimeError::new_err(e.to_string()));
        }
        let formatted: Vec<String> = match prompt {
            Some(ref prefix) => texts.into_iter().map(|t| format!("{prefix}{t}")).collect(),
            None => texts,
        };
        let gid = self.rr_group.fetch_add(1, Ordering::Relaxed) % self.groups.len();
        let wg = Arc::clone(&self.groups[gid]);
        let text_model = Arc::clone(&self.text_replicas[self.replica_for_group[gid]]);
        let tokenizer = Arc::clone(&self.tokenizer);
        let vectors = py
            .detach(move || -> crate::error::Result<Vec<f32>> {
                let packed = tokenizer.encode_batch_packed(&formatted)?;
                let max_seq = packed
                    .cu_seqlens
                    .windows(2)
                    .map(|pair| pair[1] - pair[0])
                    .max()
                    .unwrap_or(0);
                if max_seq > text_model.config().max_length {
                    return Err(Error::new(format!(
                        "input has {max_seq} tokens; EmbeddingGemma 2 context limit is {}",
                        text_model.config().max_length
                    )));
                }
                wg.install(|| text_model.encode_packed(&packed.input_ids, &packed.cu_seqlens))
            })
            .map_err(to_py_err)?;
        slice_and_normalize_gemma(
            py,
            vectors,
            count,
            self.full_dimensions,
            dimensions,
            normalize,
        )
    }

    #[pyo3(signature = (images, *, task = None, title = None, dimensions = 768, max_soft_tokens = 280, normalize = true))]
    fn encode_images<'py>(
        &self,
        py: Python<'py>,
        images: &Bound<'py, PyAny>,
        task: Option<&str>,
        title: Option<&str>,
        dimensions: usize,
        max_soft_tokens: usize,
        normalize: bool,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        if !GEMMA_DIMENSIONS.contains(&dimensions) {
            return Err(PyValueError::new_err(format!(
                "dimensions must be one of {GEMMA_DIMENSIONS:?}, got {dimensions}"
            )));
        }
        if !GEMMA_SOFT_TOKEN_BUDGETS.contains(&max_soft_tokens) {
            return Err(PyValueError::new_err(format!(
                "max_soft_tokens must be one of {GEMMA_SOFT_TOKEN_BUDGETS:?}, got {max_soft_tokens}"
            )));
        }
        let full_vec = self.full_replicas.as_ref().ok_or_else(|| {
            PyValueError::new_err("EmbeddingGemma 2 directory is text-only; vision weights missing")
        })?;
        let prompt = format_gemma_task_prompt(task, title)?;
        let mut samples = Vec::new();
        for item in images.try_iter()? {
            let item = item?;
            let bytes = if let Ok(b) = item.extract::<Vec<u8>>() {
                b
            } else {
                let path: PathBuf = item.extract()?;
                fs::read(&path)
                    .map_err(|e| PyIOError::new_err(format!("{}: {e}", path.display())))?
            };
            samples.push(InputSample {
                parts: vec![InputPart::Image(bytes)],
            });
        }
        let count = samples.len();
        if count == 0 {
            return PyArray1::from_vec(py, Vec::<f32>::new())
                .reshape([0, dimensions])
                .map_err(|e| PyRuntimeError::new_err(e.to_string()));
        }
        let gid = self.rr_group.fetch_add(1, Ordering::Relaxed) % self.groups.len();
        let wg = Arc::clone(&self.groups[gid]);
        let full_model = Arc::clone(&full_vec[self.replica_for_group[gid]]);
        let tokenizer = Arc::clone(&self.tokenizer);
        let encoded = py
            .detach(move || {
                wg.install(|| {
                    encode_gemma_samples(
                        &full_model,
                        &tokenizer,
                        &samples,
                        prompt.as_deref(),
                        max_soft_tokens,
                        None,
                    )
                })
            })
            .map_err(to_py_err)?;
        slice_and_normalize_gemma(
            py,
            encoded.vectors,
            count,
            self.full_dimensions,
            dimensions,
            normalize,
        )
    }

    #[pyo3(signature = (audios, *, task = None, title = None, dimensions = 768, normalize = true))]
    fn encode_audios<'py>(
        &self,
        py: Python<'py>,
        audios: &Bound<'py, PyAny>,
        task: Option<&str>,
        title: Option<&str>,
        dimensions: usize,
        normalize: bool,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        if !GEMMA_DIMENSIONS.contains(&dimensions) {
            return Err(PyValueError::new_err(format!(
                "dimensions must be one of {GEMMA_DIMENSIONS:?}, got {dimensions}"
            )));
        }
        let full_vec = self.full_replicas.as_ref().ok_or_else(|| {
            PyValueError::new_err("EmbeddingGemma 2 directory is text-only; audio weights missing")
        })?;
        let prompt = format_gemma_task_prompt(task, title)?;
        let mut samples = Vec::new();
        for item in audios.try_iter()? {
            let item = item?;
            let (bytes, format_hint) = if let Ok(b) = item.extract::<Vec<u8>>() {
                (b, None)
            } else if let Ok((b, hint)) = item.extract::<(Vec<u8>, Option<String>)>() {
                (b, hint)
            } else {
                let path: PathBuf = item.extract()?;
                let hint = path.extension().and_then(|s| s.to_str()).map(str::to_owned);
                let b = fs::read(&path)
                    .map_err(|e| PyIOError::new_err(format!("{}: {e}", path.display())))?;
                (b, hint)
            };
            samples.push(InputSample {
                parts: vec![InputPart::Audio { bytes, format_hint }],
            });
        }
        let count = samples.len();
        if count == 0 {
            return PyArray1::from_vec(py, Vec::<f32>::new())
                .reshape([0, dimensions])
                .map_err(|e| PyRuntimeError::new_err(e.to_string()));
        }
        let gid = self.rr_group.fetch_add(1, Ordering::Relaxed) % self.groups.len();
        let wg = Arc::clone(&self.groups[gid]);
        let full_model = Arc::clone(&full_vec[self.replica_for_group[gid]]);
        let tokenizer = Arc::clone(&self.tokenizer);
        let encoded = py
            .detach(move || {
                wg.install(|| {
                    encode_gemma_samples(
                        &full_model,
                        &tokenizer,
                        &samples,
                        prompt.as_deref(),
                        280,
                        None,
                    )
                })
            })
            .map_err(to_py_err)?;
        slice_and_normalize_gemma(
            py,
            encoded.vectors,
            count,
            self.full_dimensions,
            dimensions,
            normalize,
        )
    }

    #[pyo3(signature = (samples, *, task = None, title = None, dimensions = 768, max_soft_tokens = 280, normalize = true))]
    fn encode_multimodal<'py>(
        &self,
        py: Python<'py>,
        samples: &Bound<'py, PyAny>,
        task: Option<&str>,
        title: Option<&str>,
        dimensions: usize,
        max_soft_tokens: usize,
        normalize: bool,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        if !GEMMA_DIMENSIONS.contains(&dimensions) {
            return Err(PyValueError::new_err(format!(
                "dimensions must be one of {GEMMA_DIMENSIONS:?}, got {dimensions}"
            )));
        }
        if !GEMMA_SOFT_TOKEN_BUDGETS.contains(&max_soft_tokens) {
            return Err(PyValueError::new_err(format!(
                "max_soft_tokens must be one of {GEMMA_SOFT_TOKEN_BUDGETS:?}, got {max_soft_tokens}"
            )));
        }
        let full_vec = self.full_replicas.as_ref().ok_or_else(|| {
            PyValueError::new_err(
                "EmbeddingGemma 2 directory is text-only; multimodal weights missing",
            )
        })?;
        let prompt = format_gemma_task_prompt(task, title)?;
        let mut parsed_samples = Vec::new();
        for sample_obj in samples.try_iter()? {
            let sample_obj = sample_obj?;
            let mut parts = Vec::new();
            for part_obj in sample_obj.try_iter()? {
                let part_obj = part_obj?;
                parts.push(parse_gemma_part(&part_obj)?);
            }
            if parts.is_empty() {
                return Err(PyValueError::new_err("multimodal sample cannot be empty"));
            }
            parsed_samples.push(InputSample { parts });
        }
        let count = parsed_samples.len();
        if count == 0 {
            return PyArray1::from_vec(py, Vec::<f32>::new())
                .reshape([0, dimensions])
                .map_err(|e| PyRuntimeError::new_err(e.to_string()));
        }
        let gid = self.rr_group.fetch_add(1, Ordering::Relaxed) % self.groups.len();
        let wg = Arc::clone(&self.groups[gid]);
        let full_model = Arc::clone(&full_vec[self.replica_for_group[gid]]);
        let tokenizer = Arc::clone(&self.tokenizer);
        let encoded = py
            .detach(move || {
                wg.install(|| {
                    encode_gemma_samples(
                        &full_model,
                        &tokenizer,
                        &parsed_samples,
                        prompt.as_deref(),
                        max_soft_tokens,
                        None,
                    )
                })
            })
            .map_err(to_py_err)?;
        slice_and_normalize_gemma(
            py,
            encoded.vectors,
            count,
            self.full_dimensions,
            dimensions,
            normalize,
        )
    }
}
