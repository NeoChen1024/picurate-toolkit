//! PyO3 bindings for GPU/CPU background image batch prefetchers (`SigLIP2` & `PixaiTagger`).

use super::{failure_to_py, meta_to_py, to_py_err};
use crate::batch_io::{RecvPoll, SiglipBatchPrefetcher, TaggerBatchPrefetcher};
use crate::image::{
    DEFAULT_SIGLIP_SEQ_LEN, RgbImage, SIGLIP_PATCH, preprocess_siglip_u8_compact,
    preprocess_tagger_u8_chw,
};
use numpy::{
    PyArray1, PyArray3, PyArrayMethods, PyReadwriteArray1, PyReadwriteArray2, PyReadwriteArray3,
    PyReadwriteArray4, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};

#[pyclass(name = "SiglipBatchPrefetcher", module = "picurate_native")]
pub(super) struct PySiglipBatchPrefetcher {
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
pub(super) fn preprocess_siglip_rgb_into(
    py: Python<'_>,
    width: usize,
    height: usize,
    rgb_bytes: &[u8],
    seq_len: usize,
    mut patch_slot_u8: PyReadwriteArray2<'_, u8>,
    mut coord_slot_i32: PyReadwriteArray2<'_, i32>,
    mut valid_slot_u8: PyReadwriteArray1<'_, u8>,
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
pub(super) struct PyTaggerBatchPrefetcher {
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
pub(super) fn preprocess_tagger_rgb_u8<'py>(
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
