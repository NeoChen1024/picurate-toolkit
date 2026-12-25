//! PyO3 bindings for `NativeSiglip2` and `SiglipFileStreamer`.

use super::{failure_to_py, load_numa_model_dirs, lock_engine_isa_arg, meta_to_py, to_py_err};
use crate::batch_io::{NativeSiglipFileStreamer, RecvPoll};
use crate::error::Error;
use crate::image::{
    BATCH_MAX_IMAGE_PIXELS, DEFAULT_SIGLIP_SEQ_LEN, RgbImage, decode_image, preprocess_siglip_image,
};
use crate::model_dir::native_dtype_name;
use crate::ops::l2_normalize_rows;
use crate::runtime::{WorkerGroup, build_worker_groups};
use crate::siglip2::Siglip2TextModel;
use crate::siglip2_image::Siglip2Model;
use crate::simd::active_isa;
use crate::tokenizer::Siglip2Tokenizer;
use numpy::{PyArray1, PyArray2, PyArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};
use rayon::prelude::*;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

const SIGLIP_DATABASE_MODEL_ID: &str = "naflexvit_so400m_patch16_siglip.v2_webli";

#[pyclass(module = "picurate_native")]
pub(super) struct SiglipFileStreamer {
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
pub(super) struct NativeSiglip2 {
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
        let isa_hold = lock_engine_isa_arg(isa)?;
        // Interactive mmap callers (`ram=False`, e.g. `curate`) default to 1 worker group unless asked.
        let req_groups = if !ram && worker_groups == 0 {
            1
        } else {
            worker_groups
        };

        let engine = py.detach(|| {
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

    /// Precision token of the database binding; a W8A8 model names the ISA tier that is active now.
    #[getter]
    fn dtype_name(&self) -> String {
        native_dtype_name(&self.precision_str, active_isa())
    }

    #[getter]
    fn model_id(&self) -> String {
        format!(
            "{SIGLIP_DATABASE_MODEL_ID}:{}@{}",
            self.dtype_name(),
            self.seq_len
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
