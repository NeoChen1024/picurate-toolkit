//! PyO3 in-process bindings (`import picurate_native`) for `picurate-toolkit`.
//!
//! Exposes `NativeSiglip2`, `NativeEmbeddingGemma2`, multi-threaded Rust image batch prefetchers
//! for GPU PyTorch pipelines, `check_pixel_pairs`, and `F16C` + AVX2/AVX512 distance/cosine kernels.

use crate::batch_io::{
    DecodedFileMeta, FileFailure, NativeSiglipFileStreamer, NativeTaggerFileStreamer, RecvPoll,
    SiglipBatchPrefetcher, TaggerBatchPrefetcher,
};
use crate::distance::{
    f16_cosine_scores as rust_f16_cosine_scores, f16_row_norms as rust_f16_row_norms,
    filter_close_pairs, l2_distance_block_f16 as rust_l2_distance_block_f16,
    l2_distance_block_f32 as rust_l2_distance_block_f32,
};
use crate::embeddinggemma2::EmbeddingGemma2TextModel;
use crate::embeddinggemma2_model::EmbeddingGemma2Model;
use crate::engine::{InputPart, InputSample, encode_gemma_samples};
use crate::error::{Error, ErrorKind};
use crate::image::{
    AlphaPolicy, BATCH_MAX_IMAGE_PIXELS, DEFAULT_SIGLIP_SEQ_LEN, GEMMA_SOFT_TOKEN_BUDGETS,
    RgbImage, SIGLIP_PATCH, decode_image, decode_image_with_policy, preprocess_siglip_image,
    preprocess_siglip_u8_compact, preprocess_tagger_u8_chw,
};
use crate::model_dir::ModelDir;
use crate::ops::{l2_normalize_prefix_rows, l2_normalize_rows};
use crate::pixel_check::{RustPixelVerdict, check_pixel_pairs_parallel};
use crate::runtime::{WorkerGroup, build_worker_groups};
use crate::siglip2::Siglip2TextModel;
use crate::siglip2_image::Siglip2Model;
use crate::simd::{IsaChoice, active_isa, init_isa};
use crate::tagger::PixaiTaggerModel;
use crate::tagger_caption::{
    CATEGORIES as CAPTION_CATEGORIES, CaptionOptions as RustCaptionOptions, CaptionStyle, MetaMode,
    ResolutionMode, TaggerVocabulary as RustTaggerVocabulary, render_caption,
};
use crate::tokenizer::{EmbeddingGemma2Tokenizer, Siglip2Tokenizer};
use numpy::{
    PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray4, PyReadwriteArray2, PyReadwriteArray3, PyReadwriteArray4,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyIOError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

const SIGLIP_DATABASE_MODEL_ID: &str = "naflexvit_so400m_patch16_siglip.v2_webli";
const GEMMA_DIMENSIONS: [usize; 4] = [128, 256, 512, 768];

fn to_py_err(err: Error) -> PyErr {
    match err.kind() {
        ErrorKind::InvalidInput => PyValueError::new_err(err.to_string()),
        ErrorKind::TooLarge | ErrorKind::Cancelled | ErrorKind::Internal => {
            PyRuntimeError::new_err(err.to_string())
        }
    }
}

fn apply_isa_arg(isa: &str) -> PyResult<String> {
    let trimmed = isa.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        let _ = active_isa();
        return Ok(active_isa().as_str().to_owned());
    }
    let choice = IsaChoice::from_str(trimmed).map_err(PyValueError::new_err)?;
    let resolved = init_isa(choice).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(resolved.as_str().to_owned())
}

fn load_numa_model_dirs(
    path: &Path,
    ram: bool,
    groups: &[Arc<WorkerGroup>],
) -> PyResult<(Vec<ModelDir>, Vec<usize>)> {
    if !ram {
        let dir = ModelDir::open(path).map_err(to_py_err)?;
        let mapping = vec![0usize; groups.len()];
        return Ok((vec![dir], mapping));
    }
    let mut node_to_replica: BTreeMap<u32, usize> = BTreeMap::new();
    let mut dirs: Vec<ModelDir> = Vec::new();
    let mut mapping = Vec::with_capacity(groups.len());
    for wg in groups {
        let node = wg.numa_node();
        if let Some(&idx) = node_to_replica.get(&node) {
            mapping.push(idx);
        } else {
            // Allocate and populate 2 MiB THP pages inside `wg` for NUMA first-touch locality.
            let loaded = wg.install(|| ModelDir::load_ram(path)).map_err(to_py_err)?;
            let idx = dirs.len();
            dirs.push(loaded);
            node_to_replica.insert(node, idx);
            mapping.push(idx);
        }
    }
    Ok((dirs, mapping))
}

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

fn meta_to_py<'py>(py: Python<'py>, meta: &DecodedFileMeta) -> PyResult<Bound<'py, PyTuple>> {
    let b3 = PyBytes::new(py, &meta.blake3);
    (
        meta.index,
        meta.mtime,
        meta.size,
        meta.width,
        meta.height,
        meta.format,
        b3,
    )
        .into_pyobject(py)
}

fn failure_to_py<'py>(py: Python<'py>, fail: &FileFailure) -> PyResult<Bound<'py, PyTuple>> {
    match fail {
        FileFailure::IoError { index, message } => {
            let empty = PyBytes::new(py, &[]);
            ("io", *index, 0.0f64, 0u64, empty, message.as_str()).into_pyobject(py)
        }
        FileFailure::DecodeFallback { meta, message } => {
            let b3 = PyBytes::new(py, &meta.blake3);
            (
                "fallback",
                meta.index,
                meta.mtime,
                meta.size,
                b3,
                message.as_str(),
            )
                .into_pyobject(py)
        }
    }
}

#[pyfunction]
#[pyo3(signature = (isa = "auto"))]
fn configure_isa(isa: &str) -> PyResult<String> {
    apply_isa_arg(isa)
}

#[pyfunction]
fn get_active_isa() -> &'static str {
    active_isa().as_str()
}

// ============================================================================
// NativeSiglip2
// ============================================================================

#[pyclass(module = "picurate_native")]
pub struct SiglipFileStreamer {
    inner: NativeSiglipFileStreamer,
}

#[pymethods]
impl SiglipFileStreamer {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        let poll_dur = std::time::Duration::from_millis(50);
        let res = loop {
            match py.detach(|| self.inner.poll_next_batch(poll_dur)) {
                RecvPoll::Item(res) => break res,
                RecvPoll::Eof => return Ok(None),
                RecvPoll::Timeout => {
                    if let Err(sig) = py.check_signals() {
                        py.detach(|| self.inner.shutdown());
                        return Err(sig);
                    }
                }
            }
        };
        if let Err(sig) = py.check_signals() {
            py.detach(|| self.inner.shutdown());
            return Err(sig);
        }
        let batch = res.map_err(to_py_err)?;
        let count = batch.metas.len();
        let dims = batch.dimensions;
        let py_metas = PyList::empty(py);
        for m in &batch.metas {
            py_metas.append(meta_to_py(py, m)?)?;
        }
        let py_fails = PyList::empty(py);
        for f in &batch.failures {
            py_fails.append(failure_to_py(py, f)?)?;
        }
        let arr = PyArray1::from_vec(py, batch.embeddings)
            .reshape([count, dims])
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Some((py_metas, arr, py_fails).into_pyobject(py)?))
    }

    fn close(&self, py: Python<'_>) {
        py.detach(|| self.inner.shutdown());
    }
}

#[pyclass(module = "picurate_native")]
pub struct NativeSiglip2 {
    model_dir_str: String,
    precision_str: String,
    seq_len: usize,
    dimensions: usize,
    logit_scale: Option<f64>,
    logit_bias: Option<f64>,
    groups: Vec<Arc<WorkerGroup>>,
    replica_for_group: Vec<usize>,
    text_replicas: Vec<Arc<Siglip2TextModel>>,
    full_replicas: Option<Vec<Arc<Siglip2Model>>>,
    tokenizer: Arc<Siglip2Tokenizer>,
    rr_group: AtomicUsize,
}

#[pymethods]
impl NativeSiglip2 {
    #[new]
    #[pyo3(signature = (model_dir, *, seq_len = DEFAULT_SIGLIP_SEQ_LEN, ram = true, threads = 0, worker_groups = 0, isa = "auto"))]
    fn new(
        py: Python<'_>,
        model_dir: PathBuf,
        seq_len: usize,
        ram: bool,
        threads: usize,
        worker_groups: usize,
        isa: &str,
    ) -> PyResult<Self> {
        if seq_len == 0 {
            return Err(PyValueError::new_err("seq_len must be positive"));
        }
        let _ = apply_isa_arg(isa)?;
        // Interactive mmap callers (`ram=False`, e.g. `curate`) default to 1 worker group unless asked.
        let req_groups = if !ram && worker_groups == 0 {
            1
        } else {
            worker_groups
        };

        py.detach(|| {
            let groups = build_worker_groups(threads, req_groups).map_err(to_py_err)?;
            let (dirs, replica_for_group) = load_numa_model_dirs(&model_dir, ram, &groups)?;
            let meta = dirs[0].metadata().clone();
            if meta.model != "siglip2" && meta.model != "siglip2_text" {
                return Err(PyValueError::new_err(format!(
                    "{} holds model {:?}, expected 'siglip2' or 'siglip2_text'",
                    model_dir.display(),
                    meta.model
                )));
            }
            let mut text_replicas = Vec::with_capacity(dirs.len());
            let mut full_replicas = if meta.model == "siglip2" {
                Some(Vec::with_capacity(dirs.len()))
            } else {
                None
            };
            for dir in &dirs {
                let text = Arc::new(Siglip2TextModel::from_dir(dir).map_err(to_py_err)?);
                text_replicas.push(text);
                if let Some(ref mut full_vec) = full_replicas {
                    full_vec.push(Arc::new(Siglip2Model::from_dir(dir).map_err(to_py_err)?));
                }
            }
            let context = text_replicas[0].config().max_position_embeddings;
            let tokenizer =
                Arc::new(Siglip2Tokenizer::from_dir(&dirs[0], context).map_err(to_py_err)?);
            let dimensions = text_replicas[0].config().projection_size;
            let logit_scale = meta.extra.get("logit_scale").and_then(|v| v.as_f64());
            let logit_bias = meta.extra.get("logit_bias").and_then(|v| v.as_f64());

            Ok(Self {
                model_dir_str: model_dir.to_string_lossy().into_owned(),
                precision_str: meta.precision,
                seq_len,
                dimensions,
                logit_scale,
                logit_bias,
                groups,
                replica_for_group,
                text_replicas,
                full_replicas,
                tokenizer,
                rr_group: AtomicUsize::new(0),
            })
        })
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
    fn seq_len(&self) -> usize {
        self.seq_len
    }

    #[getter]
    fn dimensions(&self) -> usize {
        self.dimensions
    }

    #[getter]
    fn database_model_id(&self) -> &'static str {
        SIGLIP_DATABASE_MODEL_ID
    }

    #[getter]
    fn model_id(&self) -> String {
        format!(
            "{SIGLIP_DATABASE_MODEL_ID}:native-{}@{}",
            self.precision_str, self.seq_len
        )
    }

    #[getter]
    fn image_supported(&self) -> bool {
        self.full_replicas.is_some()
    }

    #[getter]
    fn logit_scale(&self) -> Option<f64> {
        self.logit_scale
    }

    #[getter]
    fn logit_bias(&self) -> Option<f64> {
        self.logit_bias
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

    #[pyo3(signature = (texts, *, normalize = false))]
    fn encode_texts<'py>(
        &self,
        py: Python<'py>,
        texts: Vec<String>,
        normalize: bool,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let count = texts.len();
        let dims = self.dimensions;
        if count == 0 {
            return PyArray1::from_vec(py, Vec::<f32>::new())
                .reshape([0, dims])
                .map_err(|e| PyRuntimeError::new_err(e.to_string()));
        }
        let gid = self.rr_group.fetch_add(1, Ordering::Relaxed) % self.groups.len();
        let wg = Arc::clone(&self.groups[gid]);
        let text_model = Arc::clone(&self.text_replicas[self.replica_for_group[gid]]);
        let tokenizer = Arc::clone(&self.tokenizer);
        let vectors = py
            .detach(move || -> crate::error::Result<Vec<f32>> {
                let ids = tokenizer.encode_batch(&texts)?;
                let mut vecs = wg.install(|| text_model.encode_ids(&ids, count))?;
                if normalize {
                    l2_normalize_rows(&mut vecs, dims);
                }
                Ok(vecs)
            })
            .map_err(to_py_err)?;
        PyArray1::from_vec(py, vectors)
            .reshape([count, dims])
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    #[pyo3(signature = (images, *, normalize = false))]
    fn encode_image_bytes<'py>(
        &self,
        py: Python<'py>,
        images: Vec<Vec<u8>>,
        normalize: bool,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let full_vec = self.full_replicas.as_ref().ok_or_else(|| {
            PyValueError::new_err("SigLIP2 model directory is text-only; vision weights missing")
        })?;
        let count = images.len();
        let dims = self.dimensions;
        if count == 0 {
            return PyArray1::from_vec(py, Vec::<f32>::new())
                .reshape([0, dims])
                .map_err(|e| PyRuntimeError::new_err(e.to_string()));
        }
        let gid = self.rr_group.fetch_add(1, Ordering::Relaxed) % self.groups.len();
        let wg = Arc::clone(&self.groups[gid]);
        let full_model = Arc::clone(&full_vec[self.replica_for_group[gid]]);
        let seq_len = self.seq_len;
        let vectors = py
            .detach(move || -> crate::error::Result<Vec<f32>> {
                let preprocessed: Vec<_> = wg.install(|| {
                    images
                        .par_iter()
                        .enumerate()
                        .map(|(idx, bytes)| {
                            let img = decode_image(bytes, BATCH_MAX_IMAGE_PIXELS).map_err(|e| {
                                e.with_context(format!("image {idx} decode failed"))
                            })?;
                            preprocess_siglip_image(&img, seq_len).map_err(|e| {
                                e.with_context(format!("image {idx} preprocess failed"))
                            })
                        })
                        .collect::<crate::error::Result<Vec<_>>>()
                })?;
                let mut patches = Vec::with_capacity(count * seq_len * 768);
                let mut coords = Vec::with_capacity(count * seq_len * 2);
                let mut valid = Vec::with_capacity(count * seq_len);
                for pre in preprocessed {
                    patches.extend_from_slice(&pre.patches);
                    coords.extend_from_slice(&pre.patch_coord);
                    valid.extend_from_slice(&pre.patch_valid);
                }
                let mut vecs = wg.install(|| {
                    full_model.image.encode_with_trace(
                        &patches,
                        &coords,
                        &valid,
                        count,
                        seq_len,
                        |_, _, _| Ok(()),
                    )
                })?;
                if normalize {
                    l2_normalize_rows(&mut vecs, dims);
                }
                Ok(vecs)
            })
            .map_err(to_py_err)?;
        PyArray1::from_vec(py, vectors)
            .reshape([count, dims])
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    #[pyo3(signature = (images, *, normalize = false))]
    fn encode_rgb_images<'py>(
        &self,
        py: Python<'py>,
        images: Vec<(usize, usize, Vec<u8>)>,
        normalize: bool,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let full_vec = self.full_replicas.as_ref().ok_or_else(|| {
            PyValueError::new_err("SigLIP2 model directory is text-only; vision weights missing")
        })?;
        let count = images.len();
        let dims = self.dimensions;
        if count == 0 {
            return PyArray1::from_vec(py, Vec::<f32>::new())
                .reshape([0, dims])
                .map_err(|e| PyRuntimeError::new_err(e.to_string()));
        }
        let gid = self.rr_group.fetch_add(1, Ordering::Relaxed) % self.groups.len();
        let wg = Arc::clone(&self.groups[gid]);
        let full_model = Arc::clone(&full_vec[self.replica_for_group[gid]]);
        let seq_len = self.seq_len;
        let vectors = py
            .detach(move || -> crate::error::Result<Vec<f32>> {
                let preprocessed: Vec<_> = wg.install(|| {
                    images
                        .into_par_iter()
                        .enumerate()
                        .map(|(idx, (w, h, rgb))| {
                            let img = RgbImage::new(w, h, rgb)
                                .map_err(|e| Error::new(format!("image {idx}: {e}")))?;
                            preprocess_siglip_image(&img, seq_len).map_err(|e| {
                                Error::new(format!("image {idx} preprocess failed: {e}"))
                            })
                        })
                        .collect::<crate::error::Result<Vec<_>>>()
                })?;
                let mut patches = Vec::with_capacity(count * seq_len * 768);
                let mut coords = Vec::with_capacity(count * seq_len * 2);
                let mut valid = Vec::with_capacity(count * seq_len);
                for pre in preprocessed {
                    patches.extend_from_slice(&pre.patches);
                    coords.extend_from_slice(&pre.patch_coord);
                    valid.extend_from_slice(&pre.patch_valid);
                }
                let mut vecs = wg.install(|| {
                    full_model.image.encode_with_trace(
                        &patches,
                        &coords,
                        &valid,
                        count,
                        seq_len,
                        |_, _, _| Ok(()),
                    )
                })?;
                if normalize {
                    l2_normalize_rows(&mut vecs, dims);
                }
                Ok(vecs)
            })
            .map_err(to_py_err)?;
        PyArray1::from_vec(py, vectors)
            .reshape([count, dims])
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    #[pyo3(signature = (paths, *, batch_size = 4, io_threads = 1))]
    fn stream_files(
        &self,
        paths: Vec<String>,
        batch_size: usize,
        io_threads: usize,
    ) -> PyResult<SiglipFileStreamer> {
        let full_vec = self.full_replicas.as_ref().ok_or_else(|| {
            PyValueError::new_err("SigLIP2 model directory is text-only; vision weights missing")
        })?;
        let streamer = NativeSiglipFileStreamer::new(
            paths,
            self.groups.clone(),
            full_vec.clone(),
            self.replica_for_group.clone(),
            self.seq_len,
            batch_size,
            io_threads,
        )
        .map_err(to_py_err)?;
        Ok(SiglipFileStreamer { inner: streamer })
    }
}

// ============================================================================
// NativeEmbeddingGemma2
// ============================================================================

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
pub struct NativeEmbeddingGemma2 {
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
        let _ = apply_isa_arg(isa)?;
        let req_groups = if !ram && worker_groups == 0 {
            1
        } else {
            worker_groups
        };
        py.detach(|| {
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
        })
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

// ============================================================================
// GPU / CPU Background Batch Prefetchers (SigLIP2 & ViTDetTagger)
// ============================================================================

#[pyclass(name = "SiglipBatchPrefetcher", module = "picurate_native")]
pub struct PySiglipBatchPrefetcher {
    inner: SiglipBatchPrefetcher,
}

#[pymethods]
impl PySiglipBatchPrefetcher {
    #[new]
    #[pyo3(signature = (paths, *, seq_len = DEFAULT_SIGLIP_SEQ_LEN, batch_size = 16, decode_threads = 0, io_threads = 1, prefetch_batches = 2))]
    fn new(
        paths: Vec<String>,
        seq_len: usize,
        batch_size: usize,
        decode_threads: usize,
        io_threads: usize,
        prefetch_batches: usize,
    ) -> PyResult<Self> {
        let inner = SiglipBatchPrefetcher::new(
            paths,
            seq_len,
            batch_size,
            decode_threads,
            io_threads,
            prefetch_batches,
        )
        .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    /// Pop the next background-decoded batch and copy compact `uint8` patches, `int32` coordinates,
    /// and `uint8` validity masks directly into caller-allocated (pinned) staging buffers.
    fn next_into<'py>(
        &self,
        py: Python<'py>,
        mut patches_u8: PyReadwriteArray3<'py, u8>,
        mut coords_i32: PyReadwriteArray3<'py, i32>,
        mut valid_u8: PyReadwriteArray2<'py, u8>,
    ) -> PyResult<Option<Bound<'py, PyTuple>>> {
        let seq_len = self.inner.seq_len();
        let patch_bytes = SIGLIP_PATCH * SIGLIP_PATCH * 3;
        let p_shape = patches_u8.shape().to_vec();
        let c_shape = coords_i32.shape().to_vec();
        let v_shape = valid_u8.shape().to_vec();
        if p_shape.len() != 3 || p_shape[1] != seq_len || p_shape[2] != patch_bytes {
            return Err(PyValueError::new_err(format!(
                "patches_u8 must have shape (>=batch_size, {seq_len}, {patch_bytes}), got {p_shape:?}"
            )));
        }
        if c_shape != [p_shape[0], seq_len, 2] || v_shape != [p_shape[0], seq_len] {
            return Err(PyValueError::new_err(
                "coords_i32 / valid_u8 shape mismatch with patches_u8",
            ));
        }

        let p_slice = patches_u8
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("patches_u8 must be C-contiguous"))?;
        let c_slice = coords_i32
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("coords_i32 must be C-contiguous"))?;
        let v_slice = valid_u8
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("valid_u8 must be C-contiguous"))?;
        let max_slots = p_shape[0];

        let poll_dur = std::time::Duration::from_millis(50);
        let batch = loop {
            match py.detach(|| self.inner.poll_next_batch(poll_dur)) {
                RecvPoll::Item(Ok(b)) => break b,
                RecvPoll::Item(Err(e)) => return Err(to_py_err(e)),
                RecvPoll::Eof => return Ok(None),
                RecvPoll::Timeout => {
                    if let Err(sig) = py.check_signals() {
                        py.detach(|| self.inner.shutdown());
                        return Err(sig);
                    }
                }
            }
        };
        if let Err(sig) = py.check_signals() {
            py.detach(|| self.inner.shutdown());
            return Err(sig);
        }
        if batch.items.len() > max_slots {
            return Err(PyRuntimeError::new_err(format!(
                "staging buffer holds {max_slots} items, but batch has {}",
                batch.items.len()
            )));
        }
        py.detach(|| {
            for (slot, item) in batch.items.iter().enumerate() {
                let n_valid = item.valid_patches;
                let p_dst =
                    &mut p_slice[slot * seq_len * patch_bytes..(slot + 1) * seq_len * patch_bytes];
                p_dst[..n_valid * patch_bytes].copy_from_slice(&item.patches);

                let c_dst = &mut c_slice[slot * seq_len * 2..(slot + 1) * seq_len * 2];
                c_dst[..n_valid * 2].copy_from_slice(&item.coords);
                if n_valid < seq_len {
                    c_dst[n_valid * 2..].fill(0);
                }

                let v_dst = &mut v_slice[slot * seq_len..(slot + 1) * seq_len];
                v_dst[..n_valid].fill(1);
                if n_valid < seq_len {
                    v_dst[n_valid..].fill(0);
                }
            }
        });
        let py_metas = PyList::empty(py);
        let py_grids = PyList::empty(py);
        let py_lengths = PyList::empty(py);
        for (m, item) in batch.metas.iter().zip(batch.items.iter()) {
            py_metas.append(meta_to_py(py, m)?)?;
            py_grids.append((item.rows, item.cols))?;
            py_lengths.append(item.valid_patches)?;
        }
        let py_fails = PyList::empty(py);
        for f in &batch.failures {
            py_fails.append(failure_to_py(py, f)?)?;
        }
        Ok(Some(
            (py_metas, py_grids, py_lengths, py_fails).into_pyobject(py)?,
        ))
    }

    fn close(&self, py: Python<'_>) {
        py.detach(|| self.inner.shutdown());
    }
}

/// Preprocess a single RGB8 image (`width`, `height`, `rgb_bytes`) into one slot of a SigLIP2
/// `uint8` staging buffer (used for Pillow fallback images on the GPU pipeline).
#[pyfunction]
fn preprocess_siglip_rgb_into(
    py: Python<'_>,
    width: usize,
    height: usize,
    rgb_bytes: &[u8],
    seq_len: usize,
    mut patch_slot_u8: PyReadwriteArray2<'_, u8>,
    mut coord_slot_i32: PyReadwriteArray2<'_, i32>,
    mut valid_slot_u8: numpy::PyReadwriteArray1<'_, u8>,
) -> PyResult<(usize, usize, usize)> {
    let patch_bytes = SIGLIP_PATCH * SIGLIP_PATCH * 3;
    if patch_slot_u8.shape() != [seq_len, patch_bytes]
        || coord_slot_i32.shape() != [seq_len, 2]
        || valid_slot_u8.shape() != [seq_len]
    {
        return Err(PyValueError::new_err("slot buffer shape mismatch"));
    }
    let img = RgbImage::new(width, height, rgb_bytes.to_vec())
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let p_dst = patch_slot_u8
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err("patch_slot_u8 must be C-contiguous"))?;
    let c_dst = coord_slot_i32
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err("coord_slot_i32 must be C-contiguous"))?;
    let v_dst = valid_slot_u8
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err("valid_slot_u8 must be C-contiguous"))?;

    py.detach(|| {
        let compact = preprocess_siglip_u8_compact(&img, seq_len)?;
        let n_valid = compact.valid_patches;
        p_dst[..n_valid * patch_bytes].copy_from_slice(&compact.patches);
        c_dst[..n_valid * 2].copy_from_slice(&compact.coords);
        if n_valid < seq_len {
            c_dst[n_valid * 2..].fill(0);
        }
        v_dst[..n_valid].fill(1);
        if n_valid < seq_len {
            v_dst[n_valid..].fill(0);
        }
        Ok((compact.rows, compact.cols, n_valid))
    })
    .map_err(to_py_err)
}

#[pyclass(name = "TaggerBatchPrefetcher", module = "picurate_native")]
pub struct PyTaggerBatchPrefetcher {
    inner: TaggerBatchPrefetcher,
}

#[pymethods]
impl PyTaggerBatchPrefetcher {
    #[new]
    #[pyo3(signature = (paths, *, image_size = 448, batch_size = 16, decode_threads = 0, io_threads = 1, prefetch_batches = 2))]
    fn new(
        paths: Vec<String>,
        image_size: usize,
        batch_size: usize,
        decode_threads: usize,
        io_threads: usize,
        prefetch_batches: usize,
    ) -> PyResult<Self> {
        let inner = TaggerBatchPrefetcher::new(
            paths,
            image_size,
            batch_size,
            decode_threads,
            io_threads,
            prefetch_batches,
        )
        .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn next_into<'py>(
        &self,
        py: Python<'py>,
        mut chw_u8: PyReadwriteArray4<'py, u8>,
    ) -> PyResult<Option<Bound<'py, PyTuple>>> {
        let s = self.inner.image_size();
        let shape = chw_u8.shape().to_vec();
        if shape.len() != 4 || shape[1] != 3 || shape[2] != s || shape[3] != s {
            return Err(PyValueError::new_err(format!(
                "chw_u8 must have shape (>=batch_size, 3, {s}, {s}), got {shape:?}"
            )));
        }
        let max_slots = shape[0];
        let dst = chw_u8
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("chw_u8 must be C-contiguous"))?;
        let item_bytes = 3 * s * s;

        let poll_dur = std::time::Duration::from_millis(50);
        let batch = loop {
            match py.detach(|| self.inner.poll_next_batch(poll_dur)) {
                RecvPoll::Item(Ok(b)) => break b,
                RecvPoll::Item(Err(e)) => return Err(to_py_err(e)),
                RecvPoll::Eof => return Ok(None),
                RecvPoll::Timeout => {
                    if let Err(sig) = py.check_signals() {
                        py.detach(|| self.inner.shutdown());
                        return Err(sig);
                    }
                }
            }
        };
        if let Err(sig) = py.check_signals() {
            py.detach(|| self.inner.shutdown());
            return Err(sig);
        }
        if batch.chw_images.len() > max_slots {
            return Err(PyRuntimeError::new_err(format!(
                "staging buffer holds {max_slots} items, but batch has {}",
                batch.chw_images.len()
            )));
        }
        py.detach(|| {
            for (slot, chw) in batch.chw_images.iter().enumerate() {
                dst[slot * item_bytes..(slot + 1) * item_bytes].copy_from_slice(chw);
            }
        });
        let count = batch.chw_images.len();
        let py_metas = PyList::empty(py);
        for m in &batch.metas {
            py_metas.append(meta_to_py(py, m)?)?;
        }
        let py_fails = PyList::empty(py);
        for f in &batch.failures {
            py_fails.append(failure_to_py(py, f)?)?;
        }
        Ok(Some((py_metas, count, py_fails).into_pyobject(py)?))
    }

    fn close(&self, py: Python<'_>) {
        py.detach(|| self.inner.shutdown());
    }
}

#[pyfunction]
fn preprocess_tagger_rgb_u8<'py>(
    py: Python<'py>,
    width: usize,
    height: usize,
    rgb_bytes: &[u8],
    image_size: usize,
) -> PyResult<Bound<'py, PyArray3<u8>>> {
    let img = RgbImage::new(width, height, rgb_bytes.to_vec())
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let chw = py
        .detach(|| preprocess_tagger_u8_chw(&img, image_size))
        .map_err(to_py_err)?;
    PyArray1::from_vec(py, chw)
        .reshape([3, image_size, image_size])
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

// ============================================================================
// Pixel Check
// ============================================================================

#[pyfunction]
#[pyo3(signature = (pairs, *, workers = 0, buffer_bytes = 2_147_483_648, progress = None))]
fn check_pixel_pairs<'py>(
    py: Python<'py>,
    pairs: Vec<(String, String)>,
    workers: usize,
    buffer_bytes: usize,
    progress: Option<Bound<'py, PyAny>>,
) -> PyResult<Vec<(String, Option<f64>, Option<f64>, String)>> {
    let eff_workers = if workers == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        workers
    };
    let progress_unbound = progress.map(Bound::unbind);
    let mut cb_err: Option<PyErr> = None;
    let cancel = AtomicBool::new(false);

    let verdicts: Vec<RustPixelVerdict> = py.detach(|| {
        check_pixel_pairs_parallel(&pairs, eff_workers, buffer_bytes, &cancel, |done_count| {
            if cb_err.is_some() {
                cancel.store(true, Ordering::Relaxed);
                return;
            }
            Python::attach(|py_inner| {
                if let Err(sig) = py_inner.check_signals() {
                    cb_err = Some(sig);
                    cancel.store(true, Ordering::Relaxed);
                    return;
                }
                if done_count > 0
                    && let Some(ref cb) = progress_unbound
                    && let Err(err) = cb.bind(py_inner).call1((done_count,))
                {
                    cb_err = Some(err);
                    cancel.store(true, Ordering::Relaxed);
                }
            });
        })
    });

    if let Some(err) = cb_err {
        return Err(err);
    }
    py.check_signals()?;

    Ok(verdicts
        .into_iter()
        .map(|v| (v.status.as_str().to_owned(), v.peak, v.mean, v.message))
        .collect())
}

// ============================================================================
// F16C Cosine & Euclidean Distance Kernels
// ============================================================================

#[pyfunction]
fn f16_row_norms<'py>(
    py: Python<'py>,
    matrix_u16: PyReadonlyArray2<'py, u16>,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let shape = matrix_u16.shape();
    let (n, dim) = (shape[0], shape[1]);
    let slice = matrix_u16
        .as_slice()
        .map_err(|_| PyValueError::new_err("matrix_u16 must be C-contiguous"))?;
    let norms = py
        .detach(|| rust_f16_row_norms(slice, n, dim))
        .map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, norms))
}

#[pyfunction]
fn f16_cosine_scores<'py>(
    py: Python<'py>,
    matrix_u16: PyReadonlyArray2<'py, u16>,
    norms_f32: PyReadonlyArray1<'py, f32>,
    queries_f32: PyReadonlyArray2<'py, f32>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let m_shape = matrix_u16.shape();
    let q_shape = queries_f32.shape();
    let (n, dim) = (m_shape[0], m_shape[1]);
    let k = q_shape[0];
    if q_shape[1] != dim || norms_f32.shape()[0] != n {
        return Err(PyValueError::new_err("f16_cosine_scores shape mismatch"));
    }
    let m_slice = matrix_u16
        .as_slice()
        .map_err(|_| PyValueError::new_err("matrix_u16 must be C-contiguous"))?;
    let n_slice = norms_f32
        .as_slice()
        .map_err(|_| PyValueError::new_err("norms_f32 must be C-contiguous"))?;
    let q_slice = queries_f32
        .as_slice()
        .map_err(|_| PyValueError::new_err("queries_f32 must be C-contiguous"))?;
    let scores = py
        .detach(|| rust_f16_cosine_scores(m_slice, n_slice, q_slice, n, dim, k))
        .map_err(to_py_err)?;
    PyArray1::from_vec(py, scores)
        .reshape([n, k])
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pyfunction]
fn l2_distance_block_f32<'py>(
    py: Python<'py>,
    queries: PyReadonlyArray2<'py, f32>,
    base: PyReadonlyArray2<'py, f32>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let q_shape = queries.shape();
    let b_shape = base.shape();
    if q_shape[1] != b_shape[1] {
        return Err(PyValueError::new_err("embedding dimension mismatch"));
    }
    let (n_q, dim, n_b) = (q_shape[0], q_shape[1], b_shape[0]);
    let q_slice = queries
        .as_slice()
        .map_err(|_| PyValueError::new_err("queries must be C-contiguous"))?;
    let b_slice = base
        .as_slice()
        .map_err(|_| PyValueError::new_err("base must be C-contiguous"))?;
    let out = py
        .detach(|| rust_l2_distance_block_f32(q_slice, b_slice, n_q, n_b, dim))
        .map_err(to_py_err)?;
    PyArray1::from_vec(py, out)
        .reshape([n_q, n_b])
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pyfunction]
fn l2_distance_block_f16<'py>(
    py: Python<'py>,
    queries_u16: PyReadonlyArray2<'py, u16>,
    base_u16: PyReadonlyArray2<'py, u16>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let q_shape = queries_u16.shape();
    let b_shape = base_u16.shape();
    if q_shape[1] != b_shape[1] {
        return Err(PyValueError::new_err("embedding dimension mismatch"));
    }
    let (n_q, dim, n_b) = (q_shape[0], q_shape[1], b_shape[0]);
    let q_slice = queries_u16
        .as_slice()
        .map_err(|_| PyValueError::new_err("queries_u16 must be C-contiguous"))?;
    let b_slice = base_u16
        .as_slice()
        .map_err(|_| PyValueError::new_err("base_u16 must be C-contiguous"))?;
    let out = py
        .detach(|| rust_l2_distance_block_f16(q_slice, b_slice, n_q, n_b, dim))
        .map_err(to_py_err)?;
    PyArray1::from_vec(py, out)
        .reshape([n_q, n_b])
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pyfunction]
fn find_close_pairs_f32<'py>(
    py: Python<'py>,
    queries: PyReadonlyArray2<'py, f32>,
    base: PyReadonlyArray2<'py, f32>,
    threshold: f32,
    query_offset: usize,
    base_offset: usize,
    upper_only: bool,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f32>>,
)> {
    let q_shape = queries.shape();
    let b_shape = base.shape();
    if q_shape[1] != b_shape[1] {
        return Err(PyValueError::new_err("embedding dimension mismatch"));
    }
    let (n_q, dim, n_b) = (q_shape[0], q_shape[1], b_shape[0]);
    let q_slice = queries
        .as_slice()
        .map_err(|_| PyValueError::new_err("queries must be C-contiguous"))?;
    let b_slice = base
        .as_slice()
        .map_err(|_| PyValueError::new_err("base must be C-contiguous"))?;
    let (ii, jj, dd) = py
        .detach(|| -> crate::error::Result<_> {
            let block = rust_l2_distance_block_f32(q_slice, b_slice, n_q, n_b, dim)?;
            Ok(filter_close_pairs(
                &block,
                n_q,
                n_b,
                query_offset,
                base_offset,
                threshold,
                upper_only,
            ))
        })
        .map_err(to_py_err)?;
    Ok((
        PyArray1::from_vec(py, ii),
        PyArray1::from_vec(py, jj),
        PyArray1::from_vec(py, dd),
    ))
}

#[pyfunction]
fn find_close_pairs_f16<'py>(
    py: Python<'py>,
    queries_u16: PyReadonlyArray2<'py, u16>,
    base_u16: PyReadonlyArray2<'py, u16>,
    threshold: f32,
    query_offset: usize,
    base_offset: usize,
    upper_only: bool,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f32>>,
)> {
    let q_shape = queries_u16.shape();
    let b_shape = base_u16.shape();
    if q_shape[1] != b_shape[1] {
        return Err(PyValueError::new_err("embedding dimension mismatch"));
    }
    let (n_q, dim, n_b) = (q_shape[0], q_shape[1], b_shape[0]);
    let q_slice = queries_u16
        .as_slice()
        .map_err(|_| PyValueError::new_err("queries_u16 must be C-contiguous"))?;
    let b_slice = base_u16
        .as_slice()
        .map_err(|_| PyValueError::new_err("base_u16 must be C-contiguous"))?;
    let (ii, jj, dd) = py
        .detach(|| -> crate::error::Result<_> {
            let block = rust_l2_distance_block_f16(q_slice, b_slice, n_q, n_b, dim)?;
            Ok(filter_close_pairs(
                &block,
                n_q,
                n_b,
                query_offset,
                base_offset,
                threshold,
                upper_only,
            ))
        })
        .map_err(to_py_err)?;
    Ok((
        PyArray1::from_vec(py, ii),
        PyArray1::from_vec(py, jj),
        PyArray1::from_vec(py, dd),
    ))
}

#[pyclass]
struct TaggerFileStreamer {
    inner: NativeTaggerFileStreamer,
}

#[pymethods]
impl TaggerFileStreamer {
    fn next_batch<'py>(&self, py: Python<'py>) -> PyResult<Option<Py<PyAny>>> {
        let poll_dur = std::time::Duration::from_millis(50);
        let batch_res = loop {
            match py.detach(|| self.inner.poll_next_batch(poll_dur)) {
                RecvPoll::Item(res) => break res,
                RecvPoll::Eof => return Ok(None),
                RecvPoll::Timeout => {
                    if let Err(sig) = py.check_signals() {
                        py.detach(|| self.inner.shutdown());
                        return Err(sig);
                    }
                }
            }
        };
        if let Err(sig) = py.check_signals() {
            py.detach(|| self.inner.shutdown());
            return Err(sig);
        }
        let batch = batch_res.map_err(to_py_err)?;
        let n = batch.metas.len();
        let num_classes = batch.num_classes;
        let probs_arr = if n > 0 {
            PyArray2::from_vec2(
                py,
                &batch
                    .probs
                    .chunks_exact(num_classes)
                    .map(|row| row.to_vec())
                    .collect::<Vec<_>>(),
            )
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        } else {
            PyArray2::<f32>::zeros(py, [0, num_classes], false)
        };
        let metas_list = PyList::empty(py);
        for m in &batch.metas {
            metas_list.append(meta_to_py(py, m)?)?;
        }
        let failures_list = PyList::empty(py);
        for f in &batch.failures {
            failures_list.append(failure_to_py(py, f)?)?;
        }
        Ok(Some(
            PyTuple::new(
                py,
                [
                    metas_list.into_any(),
                    probs_arr.into_any(),
                    failures_list.into_any(),
                ],
            )?
            .into_any()
            .unbind(),
        ))
    }

    fn close(&self, py: Python<'_>) {
        py.detach(|| self.inner.shutdown());
    }
}

#[pyclass]
struct NativeTagger {
    replicas: Vec<Arc<PixaiTaggerModel>>,
    groups: Vec<Arc<WorkerGroup>>,
    replica_for_group: Vec<usize>,
    next_group: AtomicUsize,
    model_id: String,
    precision: String,
    config_json: String,
    image_size: usize,
    num_classes: usize,
    total_threads: usize,
}

#[pymethods]
impl NativeTagger {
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
        let choice = IsaChoice::from_str(isa).map_err(PyValueError::new_err)?;
        py.detach(|| -> crate::error::Result<Self> {
            init_isa(choice)?;
            let groups = build_worker_groups(threads, worker_groups)?;
            let total_threads: usize = groups.iter().map(|g| g.num_threads()).sum();

            let mut numa_to_idx: BTreeMap<u32, usize> = BTreeMap::new();
            let mut replicas: Vec<Arc<PixaiTaggerModel>> = Vec::new();
            let mut replica_for_group: Vec<usize> = Vec::with_capacity(groups.len());

            if ram {
                for wg in &groups {
                    let node = wg.numa_node();
                    let r_idx = if let Some(&idx) = numa_to_idx.get(&node) {
                        idx
                    } else {
                        let path = model_dir.clone();
                        let model = wg.install(|| -> crate::error::Result<PixaiTaggerModel> {
                            let dir = ModelDir::load_ram(&path)?;
                            PixaiTaggerModel::from_dir(&dir)
                        })?;
                        let idx = replicas.len();
                        replicas.push(Arc::new(model));
                        numa_to_idx.insert(node, idx);
                        idx
                    };
                    replica_for_group.push(r_idx);
                }
            } else {
                let dir = ModelDir::open(&model_dir)?;
                let model = Arc::new(PixaiTaggerModel::from_dir(&dir)?);
                replicas.push(model);
                replica_for_group.resize(groups.len(), 0);
            }

            let first = &replicas[0];
            let meta = first.dir().metadata();
            let precision = if first.dir().is_w8a8_quantized() {
                "w8a8".to_owned()
            } else {
                meta.precision.clone()
            };
            let repo = meta
                .repo
                .as_deref()
                .unwrap_or("pixai-labs/pixai-tagger-v1.0");
            let rev = meta.revision.as_deref().unwrap_or("main");
            let model_id = format!("{repo}@{rev}");
            let config_json = serde_json::to_string(&meta.extra)
                .map_err(|e| Error::new(format!("serialize tagger config extra: {e}")))?;
            let image_size = first.config().img_size;
            let num_classes = first.config().num_classes;

            Ok(Self {
                replicas,
                groups,
                replica_for_group,
                next_group: AtomicUsize::new(0),
                model_id,
                precision,
                config_json,
                image_size,
                num_classes,
                total_threads,
            })
        })
        .map_err(to_py_err)
    }

    #[getter]
    fn model_id(&self) -> &str {
        &self.model_id
    }

    #[getter]
    fn precision(&self) -> &str {
        &self.precision
    }

    #[getter]
    fn config_json(&self) -> &str {
        &self.config_json
    }

    #[getter]
    fn image_size(&self) -> usize {
        self.image_size
    }

    #[getter]
    fn num_classes(&self) -> usize {
        self.num_classes
    }

    #[getter]
    fn isa(&self) -> &'static str {
        active_isa().as_str()
    }

    #[getter]
    fn worker_groups(&self) -> usize {
        self.groups.len()
    }

    #[getter]
    fn threads(&self) -> usize {
        self.total_threads
    }

    #[getter]
    fn numa_replicas(&self) -> usize {
        self.replicas.len()
    }

    /// Predict sigmoid probabilities `[B, num_classes]` from `[B, 3, S, S]` `u8` CHW batch.
    fn predict_u8_chw<'py>(
        &self,
        py: Python<'py>,
        chw: PyReadonlyArray4<'py, u8>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let shape = chw.shape();
        if shape[1] != 3 || shape[2] != self.image_size || shape[3] != self.image_size {
            return Err(PyValueError::new_err(format!(
                "expected CHW shape [B, 3, {}, {}], got {shape:?}",
                self.image_size, self.image_size
            )));
        }
        let batch = shape[0];
        if batch == 0 {
            return Ok(PyArray2::<f32>::zeros(py, [0, self.num_classes], false));
        }
        let slice = chw
            .as_slice()
            .map_err(|_| PyValueError::new_err("chw array must be C-contiguous"))?;
        let gid = self.next_group.fetch_add(1, Ordering::Relaxed) % self.groups.len();
        let wg = &self.groups[gid];
        let model = &self.replicas[self.replica_for_group[gid]];
        let probs = py
            .detach(|| wg.install(|| model.encode_u8_chw_probs(slice, batch)))
            .map_err(to_py_err)?;
        let rows: Vec<Vec<f32>> = probs
            .chunks_exact(self.num_classes)
            .map(|r| r.to_vec())
            .collect();
        PyArray2::from_vec2(py, &rows).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    /// Decode raw encoded image bytes (white-composited) and predict sigmoid probabilities `[B, num_classes]`.
    fn predict_image_bytes<'py>(
        &self,
        py: Python<'py>,
        blobs: Vec<Vec<u8>>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        if blobs.is_empty() {
            return Ok(PyArray2::<f32>::zeros(py, [0, self.num_classes], false));
        }
        let gid = self.next_group.fetch_add(1, Ordering::Relaxed) % self.groups.len();
        let wg = &self.groups[gid];
        let model = &self.replicas[self.replica_for_group[gid]];
        let img_size = self.image_size;
        let probs = py
            .detach(|| -> crate::error::Result<Vec<f32>> {
                wg.install(|| {
                    let chws: crate::error::Result<Vec<Vec<u8>>> = blobs
                        .par_iter()
                        .map(|b| {
                            let dec = decode_image_with_policy(
                                b,
                                BATCH_MAX_IMAGE_PIXELS,
                                AlphaPolicy::CompositeWhite255,
                            )?;
                            preprocess_tagger_u8_chw(&dec.image, img_size)
                        })
                        .collect();
                    let chws = chws?;
                    let mut flat = Vec::with_capacity(blobs.len() * 3 * img_size * img_size);
                    for c in chws {
                        flat.extend_from_slice(&c);
                    }
                    model.encode_u8_chw_probs(&flat, blobs.len())
                })
            })
            .map_err(to_py_err)?;
        let rows: Vec<Vec<f32>> = probs
            .chunks_exact(self.num_classes)
            .map(|r| r.to_vec())
            .collect();
        PyArray2::from_vec2(py, &rows).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    /// Stream image file paths through sequential disk reads + Rayon decode/resize + NUMA WorkerGroups.
    #[pyo3(signature = (paths, *, batch_size = 4, io_threads = 1, prefetch_batches = 2))]
    fn stream_files(
        &self,
        paths: Vec<String>,
        batch_size: usize,
        io_threads: usize,
        prefetch_batches: usize,
    ) -> PyResult<TaggerFileStreamer> {
        let streamer = NativeTaggerFileStreamer::start(
            paths,
            self.replicas.clone(),
            self.groups.clone(),
            self.replica_for_group.clone(),
            batch_size,
            io_threads,
            prefetch_batches,
        )
        .map_err(to_py_err)?;
        Ok(TaggerFileStreamer { inner: streamer })
    }
}

fn metadata_size_mtime_ns(meta: &fs::Metadata) -> (u64, i64) {
    let size = meta.len();
    #[cfg(unix)]
    let mtime_ns = {
        use std::os::unix::fs::MetadataExt;
        meta.mtime()
            .saturating_mul(1_000_000_000)
            .saturating_add(meta.mtime_nsec())
    };
    #[cfg(not(unix))]
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0i64, |d| d.as_nanos().min(i64::MAX as u128) as i64);
    (size, mtime_ns)
}

/// Decode an encoded image buffer into EXIF-oriented RGB8 `(width, height, format, rgb_hwc_u8)`
/// with canonical alpha compositing (`"grey128"` or `"white255"`).
#[pyfunction]
#[pyo3(signature = (data, *, alpha = "grey128", max_pixels = BATCH_MAX_IMAGE_PIXELS))]
fn decode_rgb_u8<'py>(
    py: Python<'py>,
    data: &[u8],
    alpha: &str,
    max_pixels: usize,
) -> PyResult<(usize, usize, &'static str, Bound<'py, PyArray3<u8>>)> {
    let policy = match alpha {
        "grey128" => AlphaPolicy::CompositeGrey128,
        "white255" => AlphaPolicy::CompositeWhite255,
        "drop" => AlphaPolicy::Drop,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown alpha policy {other:?}; expected 'grey128' or 'white255'"
            )));
        }
    };
    let dec = py
        .detach(|| decode_image_with_policy(data, max_pixels, policy))
        .map_err(to_py_err)?;
    let w = dec.image.width;
    let h = dec.image.height;
    let arr = PyArray1::from_vec(py, dec.image.rgb)
        .reshape([h, w, 3])
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok((w, h, dec.format, arr))
}

/// Stat a list of file paths without holding the GIL, returning `(size, mtime_ns)` or `None` on OSError.
#[pyfunction]
fn stat_paths(py: Python<'_>, paths: Vec<String>) -> Vec<Option<(u64, i64)>> {
    py.detach(|| {
        paths
            .into_iter()
            .map(|p| fs::metadata(&p).ok().map(|m| metadata_size_mtime_ns(&m)))
            .collect()
    })
}

/// Walk `directory` in Rust (without GIL), skipping dot-entries unless `include_hidden`, filtering by
/// lowercase extensions (e.g. `".jpg"`), and returning sorted `(relative_posix_path, size, mtime_ns)`.
#[pyfunction]
#[pyo3(signature = (directory, *, recursive = false, include_hidden = false, extensions = Vec::new()))]
fn list_image_files(
    py: Python<'_>,
    directory: String,
    recursive: bool,
    include_hidden: bool,
    extensions: Vec<String>,
) -> PyResult<Vec<(String, u64, i64)>> {
    let ext_set: std::collections::HashSet<String> = extensions
        .into_iter()
        .map(|e| e.to_ascii_lowercase())
        .collect();
    let (results, skipped_non_utf8) = py
        .detach(
            || -> std::io::Result<(Vec<(String, u64, i64)>, Vec<String>)> {
                let root = PathBuf::from(&directory);
                let mut results: Vec<(String, u64, i64)> = Vec::new();
                let mut skipped_non_utf8: Vec<String> = Vec::new();
                let mut stack: Vec<(PathBuf, String)> = vec![(root, String::new())];
                while let Some((dir, prefix)) = stack.pop() {
                    let entries = match fs::read_dir(&dir) {
                        Ok(rd) => rd,
                        Err(_) if !prefix.is_empty() => continue,
                        Err(e) => return Err(e),
                    };
                    let mut subdirs: Vec<(PathBuf, String)> = Vec::new();
                    for entry in entries.flatten() {
                        let name_os = entry.file_name();
                        let Some(name) = name_os.to_str() else {
                            let lossy = name_os.to_string_lossy();
                            if include_hidden || !lossy.starts_with('.') {
                                let bad_rel = if prefix.is_empty() {
                                    lossy.into_owned()
                                } else {
                                    format!("{prefix}/{lossy}")
                                };
                                skipped_non_utf8.push(bad_rel);
                            }
                            continue;
                        };
                        if !include_hidden && name.starts_with('.') {
                            continue;
                        }
                        let Ok(ft) = entry.file_type() else {
                            continue;
                        };
                        let rel = if prefix.is_empty() {
                            name.to_owned()
                        } else {
                            format!("{prefix}/{name}")
                        };
                        // Match `os.walk(..., followlinks=False)` (`IO-09`): recurse only into real
                        // directories, never symlinked directories; follow symlinks only for files.
                        if ft.is_dir() {
                            if recursive {
                                subdirs.push((entry.path(), rel));
                            }
                            continue;
                        }
                        let meta = if ft.is_file() {
                            match entry.metadata() {
                                Ok(m) => m,
                                Err(_) => continue,
                            }
                        } else if ft.is_symlink() {
                            match fs::metadata(entry.path()) {
                                Ok(m) if m.is_file() => m,
                                _ => continue,
                            }
                        } else {
                            continue;
                        };
                        if !ext_set.is_empty() {
                            // Match Python `os.path.splitext(name)[1]` (`RI-13`): leading dots
                            // belong to the stem, so `..png` and `.png` have no extension.
                            let trimmed = name.trim_start_matches('.');
                            let matched = trimmed.rsplit_once('.').is_some_and(|(_, e)| {
                                !e.is_empty()
                                    && ext_set.contains(&format!(".{}", e.to_ascii_lowercase()))
                            });
                            if !matched {
                                continue;
                            }
                        }
                        let (size, mtime_ns) = metadata_size_mtime_ns(&meta);
                        results.push((rel, size, mtime_ns));
                    }
                    subdirs.sort_by(|a, b| a.1.cmp(&b.1));
                    for sub in subdirs.into_iter().rev() {
                        stack.push(sub);
                    }
                }
                results.sort_by(|a, b| a.0.cmp(&b.0));
                skipped_non_utf8.sort();
                Ok((results, skipped_non_utf8))
            },
        )
        .map_err(|e| PyIOError::new_err(e.to_string()))?;

    if !skipped_non_utf8.is_empty()
        && let Ok(logging) = py.import("logging")
        && let Ok(logger) = logging.call_method1("getLogger", ("picurate.common.images",))
    {
        for bad in &skipped_non_utf8 {
            let _ = logger.call_method1(
                "warning",
                ("Skipping non-UTF-8 path in %s: %s", &directory, bad),
            );
        }
    }
    Ok(results)
}

#[pyclass(module = "picurate_native")]
struct NativeCaptioner {
    vocab: RustTaggerVocabulary,
    options: RustCaptionOptions,
}

#[pymethods]
impl NativeCaptioner {
    #[new]
    #[pyo3(signature = (
        tags,
        slices,
        vocab_thresholds,
        *,
        style = "anima",
        thresholds = HashMap::new(),
        rating = true,
        meta = "filtered",
        resolution = "size",
        prefix = Vec::new(),
        always_first = Vec::new(),
        override_artists = None,
        undesired = Vec::new(),
        replacements = HashMap::new(),
        separator = ", ".to_owned(),
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        tags: Vec<String>,
        slices: HashMap<String, (usize, usize)>,
        vocab_thresholds: HashMap<String, f64>,
        style: &str,
        thresholds: HashMap<String, f64>,
        rating: bool,
        meta: &str,
        resolution: &str,
        prefix: Vec<String>,
        always_first: Vec<String>,
        override_artists: Option<Vec<String>>,
        undesired: Vec<String>,
        replacements: HashMap<String, String>,
        separator: String,
    ) -> PyResult<Self> {
        let style = CaptionStyle::parse(style).map_err(PyValueError::new_err)?;
        let meta = MetaMode::parse(meta).map_err(PyValueError::new_err)?;
        let resolution = ResolutionMode::parse(resolution).map_err(PyValueError::new_err)?;
        let mut range_slices = HashMap::with_capacity(slices.len());
        for (cat, (start, stop)) in slices {
            if start > stop || stop > tags.len() {
                return Err(PyValueError::new_err(format!(
                    "invalid slice ({start}, {stop}) for category {cat:?} (vocab len {})",
                    tags.len()
                )));
            }
            range_slices.insert(cat, start..stop);
        }
        for &cat in &CAPTION_CATEGORIES {
            if !range_slices.contains_key(cat) {
                return Err(PyValueError::new_err(format!(
                    "vocabulary lacks required tag category {cat:?}"
                )));
            }
        }
        let mut order = HashMap::with_capacity(tags.len());
        for (i, t) in tags.iter().enumerate() {
            order.insert(t.clone(), i);
        }
        let vocab = RustTaggerVocabulary {
            tags,
            slices: range_slices,
            thresholds: vocab_thresholds,
            order,
        };
        let options = RustCaptionOptions {
            style,
            thresholds,
            rating,
            meta,
            resolution,
            prefix,
            always_first,
            override_artists,
            undesired: undesired.into_iter().collect::<HashSet<_>>(),
            replacements,
            separator,
        };
        Ok(Self { vocab, options })
    }

    /// Render a single `(num_classes,)` float32 probability vector into `(entries, scored_dict)`.
    fn caption<'py>(
        &self,
        py: Python<'py>,
        probs: PyReadonlyArray1<'py, f32>,
        width: usize,
        height: usize,
    ) -> PyResult<(Vec<String>, HashMap<String, Vec<(String, f32)>>)> {
        let slice = probs
            .as_slice()
            .map_err(|_| PyValueError::new_err("probs must be a contiguous 1-D float32 array"))?;
        if slice.len() < self.vocab.tags.len() {
            return Err(PyValueError::new_err(format!(
                "probs length {} < vocabulary length {}",
                slice.len(),
                self.vocab.tags.len()
            )));
        }
        let rendered =
            py.detach(|| render_caption(&self.vocab, slice, width, height, &self.options));
        let scored = CAPTION_CATEGORIES
            .iter()
            .map(|&cat| {
                (
                    cat.to_owned(),
                    rendered.scored.get(cat).cloned().unwrap_or_default(),
                )
            })
            .collect();
        Ok((rendered.entries, scored))
    }

    /// Render a `(B, num_classes)` float32 probability matrix in parallel without holding the GIL.
    fn caption_batch<'py>(
        &self,
        py: Python<'py>,
        probs: PyReadonlyArray2<'py, f32>,
        widths: Vec<usize>,
        heights: Vec<usize>,
    ) -> PyResult<Vec<(Vec<String>, HashMap<String, Vec<(String, f32)>>)>> {
        let shape = probs.shape();
        let batch = shape[0];
        let cols = shape[1];
        if widths.len() != batch || heights.len() != batch {
            return Err(PyValueError::new_err(format!(
                "widths ({}) and heights ({}) must match batch size ({batch})",
                widths.len(),
                heights.len()
            )));
        }
        if cols < self.vocab.tags.len() {
            return Err(PyValueError::new_err(format!(
                "probs columns {cols} < vocabulary length {}",
                self.vocab.tags.len()
            )));
        }
        let flat = probs
            .as_slice()
            .map_err(|_| PyValueError::new_err("probs must be a C-contiguous 2-D float32 array"))?;
        let rendered = py.detach(|| {
            if batch >= 4 {
                (0..batch)
                    .into_par_iter()
                    .map(|i| {
                        let row = &flat[i * cols..(i + 1) * cols];
                        render_caption(&self.vocab, row, widths[i], heights[i], &self.options)
                    })
                    .collect::<Vec<_>>()
            } else {
                (0..batch)
                    .map(|i| {
                        let row = &flat[i * cols..(i + 1) * cols];
                        render_caption(&self.vocab, row, widths[i], heights[i], &self.options)
                    })
                    .collect::<Vec<_>>()
            }
        });
        Ok(rendered
            .into_iter()
            .map(|r| {
                let scored = CAPTION_CATEGORIES
                    .iter()
                    .map(|&cat| {
                        (
                            cat.to_owned(),
                            r.scored.get(cat).cloned().unwrap_or_default(),
                        )
                    })
                    .collect();
                (r.entries, scored)
            })
            .collect())
    }
}

#[pymodule]
fn picurate_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Eagerly initialize the `numpy` C-API capsule at module import time (`RI-04`) so a pending
    // `SIGINT` before the first array return never trips `rust-numpy`'s lazy `.expect(...)`.
    let _ = PyArray1::<f32>::zeros(m.py(), [0], false);
    m.add("__version__", crate::VERSION)?;
    m.add_function(wrap_pyfunction!(configure_isa, m)?)?;
    m.add_function(wrap_pyfunction!(get_active_isa, m)?)?;
    m.add_class::<NativeSiglip2>()?;
    m.add_class::<SiglipFileStreamer>()?;
    m.add_class::<NativeEmbeddingGemma2>()?;
    m.add_class::<NativeTagger>()?;
    m.add_class::<TaggerFileStreamer>()?;
    m.add_class::<NativeCaptioner>()?;
    m.add_class::<PySiglipBatchPrefetcher>()?;
    m.add_class::<PyTaggerBatchPrefetcher>()?;
    m.add_function(wrap_pyfunction!(preprocess_siglip_rgb_into, m)?)?;
    m.add_function(wrap_pyfunction!(preprocess_tagger_rgb_u8, m)?)?;
    m.add_function(wrap_pyfunction!(decode_rgb_u8, m)?)?;
    m.add_function(wrap_pyfunction!(check_pixel_pairs, m)?)?;
    m.add_function(wrap_pyfunction!(f16_row_norms, m)?)?;
    m.add_function(wrap_pyfunction!(f16_cosine_scores, m)?)?;
    m.add_function(wrap_pyfunction!(l2_distance_block_f32, m)?)?;
    m.add_function(wrap_pyfunction!(l2_distance_block_f16, m)?)?;
    m.add_function(wrap_pyfunction!(find_close_pairs_f32, m)?)?;
    m.add_function(wrap_pyfunction!(find_close_pairs_f16, m)?)?;
    m.add_function(wrap_pyfunction!(stat_paths, m)?)?;
    m.add_function(wrap_pyfunction!(list_image_files, m)?)?;
    Ok(())
}
