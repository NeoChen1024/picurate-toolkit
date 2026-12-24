//! Standalone PyO3 utilities: pixel verification, F16C/AVX distance kernels, image decode,
//! and GIL-free filesystem walking / stat helpers.

use super::to_py_err;
use crate::distance::{
    f16_cosine_scores as rust_f16_cosine_scores, f16_row_norms as rust_f16_row_norms,
    filter_close_pairs, l2_distance_block_f16 as rust_l2_distance_block_f16,
    l2_distance_block_f32 as rust_l2_distance_block_f32,
};
use crate::image::{AlphaPolicy, BATCH_MAX_IMAGE_PIXELS, decode_image_with_policy};
use crate::pixel_check::{RustPixelVerdict, check_pixel_pairs_parallel};
use numpy::{
    PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyIOError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

// ============================================================================
// Pixel Check
// ============================================================================

#[pyfunction]
#[pyo3(signature = (pairs, *, workers = 0, buffer_bytes = 2_147_483_648, progress = None))]
pub(super) fn check_pixel_pairs<'py>(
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
pub(super) fn f16_row_norms<'py>(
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
pub(super) fn f16_cosine_scores<'py>(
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
pub(super) fn l2_distance_block_f32<'py>(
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
pub(super) fn l2_distance_block_f16<'py>(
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
pub(super) fn find_close_pairs_f32<'py>(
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
pub(super) fn find_close_pairs_f16<'py>(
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

// ============================================================================
// Image Decode & Filesystem Helpers
// ============================================================================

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
pub(super) fn decode_rgb_u8<'py>(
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
pub(super) fn stat_paths(py: Python<'_>, paths: Vec<String>) -> Vec<Option<(u64, i64)>> {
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
pub(super) fn list_image_files(
    py: Python<'_>,
    directory: String,
    recursive: bool,
    include_hidden: bool,
    extensions: Vec<String>,
) -> PyResult<Vec<(String, u64, i64)>> {
    let ext_set: HashSet<String> = extensions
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
