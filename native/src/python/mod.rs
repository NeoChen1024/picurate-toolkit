//! PyO3 in-process bindings (`import picurate_native`) for `picurate-toolkit`.
//!
//! Exposes `NativeSiglip2`, `NativeEmbeddingGemma2`, `NativeTagger`, `NativeCaptioner`,
//! multi-threaded Rust image batch prefetchers for GPU PyTorch pipelines, `check_pixel_pairs`,
//! and `F16C` + AVX2/AVX512 distance/cosine kernels.

mod gemma;
mod prefetch;
mod siglip;
mod tagger;
mod utils;

use crate::batch_io::{DecodedFileMeta, FileFailure};
use crate::error::{Error, ErrorKind};
use crate::model_dir::ModelDir;
use crate::runtime::WorkerGroup;
use crate::simd::{IsaChoice, IsaHold, active_isa, configure_isa_keep_auto, lock_isa};
use numpy::PyArray1;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyTuple};
use std::collections::BTreeMap;
use std::path::Path;
use std::str::FromStr;
use std::sync::Arc;

use gemma::NativeEmbeddingGemma2;
use prefetch::{
    PySiglipBatchPrefetcher, PyTaggerBatchPrefetcher, preprocess_siglip_rgb_into,
    preprocess_tagger_rgb_u8,
};
use siglip::{NativeSiglip2, SiglipFileStreamer};
use tagger::{NativeCaptioner, NativeTagger, TaggerFileStreamer};
use utils::{
    check_pixel_pairs, decode_rgb_u8, f16_cosine_scores, f16_row_norms, find_close_pairs_f16,
    find_close_pairs_f32, l2_distance_block_f16, l2_distance_block_f32, list_image_files,
    stat_paths,
};

pub(super) fn to_py_err(err: Error) -> PyErr {
    match err.kind() {
        ErrorKind::InvalidInput => PyValueError::new_err(err.to_string()),
        ErrorKind::TooLarge | ErrorKind::Cancelled | ErrorKind::Internal => {
            PyRuntimeError::new_err(err.to_string())
        }
    }
}

fn parse_isa_arg(isa: &str) -> PyResult<IsaChoice> {
    let trimmed = isa.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        Ok(IsaChoice::Auto)
    } else {
        IsaChoice::from_str(trimmed).map_err(PyValueError::new_err)
    }
}

pub(super) fn apply_isa_arg(isa: &str) -> PyResult<String> {
    let choice = parse_isa_arg(isa)?;
    let resolved =
        configure_isa_keep_auto(choice).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(resolved.as_str().to_owned())
}

/// Hold the process-wide ISA tier for an engine constructor. The constructor commits the hold
/// when the engine exists; if it returns an error first, the dropped hold releases the tier.
pub(super) fn lock_engine_isa_arg(isa: &str) -> PyResult<IsaHold> {
    let choice = parse_isa_arg(isa)?;
    lock_isa(choice).map_err(|e| PyValueError::new_err(e.to_string()))
}

pub(super) fn load_numa_model_dirs(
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

pub(super) fn meta_to_py<'py>(
    py: Python<'py>,
    meta: &DecodedFileMeta,
) -> PyResult<Bound<'py, PyTuple>> {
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

pub(super) fn failure_to_py<'py>(
    py: Python<'py>,
    fail: &FileFailure,
) -> PyResult<Bound<'py, PyTuple>> {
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

#[pymodule]
fn picurate_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Eagerly initialize the `numpy` C-API capsule at module import time so a pending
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
