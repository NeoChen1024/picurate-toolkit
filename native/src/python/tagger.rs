//! PyO3 bindings for `NativeTagger`, `TaggerFileStreamer`, and `NativeCaptioner`.

use super::{failure_to_py, lock_engine_isa_arg, meta_to_py, to_py_err};
use crate::batch_io::{NativeTaggerFileStreamer, RecvPoll};
use crate::error::Error;
use crate::image::{
    AlphaPolicy, BATCH_MAX_IMAGE_PIXELS, decode_image_with_policy, preprocess_tagger_u8_chw,
};
use crate::model_dir::ModelDir;
use crate::runtime::{WorkerGroup, build_worker_groups};
use crate::simd::active_isa;
use crate::tagger::PixaiTaggerModel;
use crate::tagger_caption::{
    CATEGORIES as CAPTION_CATEGORIES, CaptionOptions as RustCaptionOptions, CaptionStyle, MetaMode,
    ResolutionMode, TaggerVocabulary as RustTaggerVocabulary, render_caption,
};
use numpy::{
    PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray4, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

#[pyclass(module = "picurate_native")]
pub(super) struct TaggerFileStreamer {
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

#[pyclass(module = "picurate_native")]
pub(super) struct NativeTagger {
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
        let isa_hold = lock_engine_isa_arg(isa)?;
        let engine = py
            .detach(|| -> crate::error::Result<Self> {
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
                            let model =
                                wg.install(|| -> crate::error::Result<PixaiTaggerModel> {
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
            .map_err(to_py_err)?;
        isa_hold.commit();
        Ok(engine)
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

#[pyclass(module = "picurate_native")]
pub(super) struct NativeCaptioner {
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
