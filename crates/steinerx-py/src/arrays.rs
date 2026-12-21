use numpy::{Element, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::IntoPyDict;
use steinerx::experimental::ProblemError;

use crate::errors::map_problem_err;

fn mark_readonly<'py, T: Element>(
    py: Python<'py>,
    array: Bound<'py, PyArray1<T>>,
) -> PyResult<Bound<'py, PyArray1<T>>> {
    let kwargs = [("write", false)].into_py_dict(py)?;
    array.call_method("setflags", (), Some(&kwargs))?;
    Ok(array)
}

pub(crate) fn readonly_f64_array<'py>(
    py: Python<'py>,
    values: &[f64],
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    mark_readonly(py, PyArray1::from_slice(py, values))
}

pub(crate) fn readonly_i64_array<'py>(
    py: Python<'py>,
    values: &[usize],
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let mut out = Vec::with_capacity(values.len());
    for &v in values {
        let converted = i64::try_from(v).map_err(|_| {
            PyOverflowError::new_err(format!("index {v} exceeds signed 64-bit integer range"))
        })?;
        out.push(converted);
    }
    mark_readonly(py, PyArray1::from_vec(py, out))
}

pub(crate) fn readonly_optional_i64_array<'py>(
    py: Python<'py>,
    values: &[usize],
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let mut out = Vec::with_capacity(values.len());
    for &v in values {
        if v == usize::MAX {
            out.push(-1);
        } else {
            let converted = i64::try_from(v).map_err(|_| {
                PyOverflowError::new_err(format!("index {v} exceeds signed 64-bit integer range"))
            })?;
            out.push(converted);
        }
    }
    mark_readonly(py, PyArray1::from_vec(py, out))
}

fn checked_nonneg_usize(value: i64, negative_msg: impl FnOnce() -> String) -> PyResult<usize> {
    if value < 0 {
        return Err(PyValueError::new_err(negative_msg()));
    }
    usize::try_from(value).map_err(|_| {
        PyOverflowError::new_err(format!("index {value} exceeds platform usize range"))
    })
}

fn checked_edge_pair(edge_idx: usize, u: i64, v: i64) -> PyResult<[usize; 2]> {
    if u < 0 || v < 0 {
        return Err(PyValueError::new_err(format!(
            "edge {edge_idx} has negative endpoint ({u}, {v})"
        )));
    }
    let u = usize::try_from(u)
        .map_err(|_| PyOverflowError::new_err(format!("index {u} exceeds platform usize range")))?;
    let v = usize::try_from(v)
        .map_err(|_| PyOverflowError::new_err(format!("index {v} exceeds platform usize range")))?;
    Ok([u, v])
}

pub(crate) fn copy_f64_vec(array: PyReadonlyArray1<'_, f64>) -> Vec<f64> {
    let view = array.as_array();
    if view.is_standard_layout() {
        if let Some(slice) = view.as_slice() {
            return slice.to_vec();
        }
    }
    view.iter().copied().collect()
}

pub(crate) fn copy_usize_vec(array: PyReadonlyArray1<'_, i64>, name: &str) -> PyResult<Vec<usize>> {
    let view = array.as_array();
    if view.is_standard_layout() {
        if let Some(slice) = view.as_slice() {
            let mut out = Vec::with_capacity(slice.len());
            for (i, &v) in slice.iter().enumerate() {
                out.push(checked_nonneg_usize(v, || {
                    format!("{name}[{i}] must be nonnegative, got {v}")
                })?);
            }
            return Ok(out);
        }
    }
    let mut out = Vec::with_capacity(view.len());
    for (i, &v) in view.iter().enumerate() {
        out.push(checked_nonneg_usize(v, || {
            format!("{name}[{i}] must be nonnegative, got {v}")
        })?);
    }
    Ok(out)
}

pub(crate) fn copy_edges_vec(edges: PyReadonlyArray2<'_, i64>) -> PyResult<Vec<[usize; 2]>> {
    let view = edges.as_array();
    let (rows, cols) = view.dim();
    if cols != 2 {
        return Err(PyValueError::new_err(format!(
            "edges must have shape (m, 2), got ({rows}, {cols})"
        )));
    }
    if rows == 0 {
        return Ok(Vec::new());
    }
    if view.is_standard_layout() {
        if let Some(slice) = view.as_slice() {
            let mut out = Vec::with_capacity(rows);
            for (i, pair) in slice.chunks_exact(2).enumerate() {
                out.push(checked_edge_pair(i, pair[0], pair[1])?);
            }
            return Ok(out);
        }
    }
    let mut out = Vec::with_capacity(rows);
    for (i, row) in view.rows().into_iter().enumerate() {
        out.push(checked_edge_pair(i, row[0], row[1])?);
    }
    Ok(out)
}

pub(crate) fn copy_f64_2d_flat(array: PyReadonlyArray2<'_, f64>) -> (usize, usize, Vec<f64>) {
    let view = array.as_array();
    let (rows, cols) = view.dim();
    if rows == 0 || cols == 0 {
        return (rows, cols, Vec::new());
    }
    if view.is_standard_layout() {
        if let Some(slice) = view.as_slice() {
            return (rows, cols, slice.to_vec());
        }
    }
    let mut flat = Vec::with_capacity(rows.saturating_mul(cols));
    for row in view.rows() {
        if let Some(row_slice) = row.as_slice() {
            flat.extend_from_slice(row_slice);
        } else {
            flat.extend(row.iter().copied());
        }
    }
    (rows, cols, flat)
}

pub(crate) enum ExtractedPrizes {
    Dense(Vec<f64>),
    Sparse(Vec<(usize, f64)>),
}

pub(crate) fn extract_dense_or_sparse_prizes(
    array: PyReadonlyArray1<'_, f64>,
    num_nodes: usize,
) -> PyResult<ExtractedPrizes> {
    const SIGN_MASK: u64 = 0x7FFF_FFFF_FFFF_FFFF;

    let view = array.as_array();
    if view.is_standard_layout() {
        if let Some(slice) = view.as_slice() {
            if slice.len() != num_nodes {
                return Err(map_problem_err(ProblemError::PrizeLengthMismatch {
                    num_nodes,
                    num_prizes: slice.len(),
                }));
            }
            let sparse_limit = num_nodes / 4;
            let mut sparse = Vec::new();
            let chunks = slice.chunks_exact(8);
            let rem_start = chunks.len() * 8;
            for (chunk_idx, chunk) in chunks.enumerate() {
                let any_nonzero = (chunk[0].to_bits()
                    | chunk[1].to_bits()
                    | chunk[2].to_bits()
                    | chunk[3].to_bits()
                    | chunk[4].to_bits()
                    | chunk[5].to_bits()
                    | chunk[6].to_bits()
                    | chunk[7].to_bits())
                    & SIGN_MASK;
                if any_nonzero == 0 {
                    continue;
                }
                let base = chunk_idx * 8;
                for (offset, &val) in chunk.iter().enumerate() {
                    if val == 0.0 {
                        continue;
                    }
                    let node_index = base + offset;
                    if !val.is_finite() || val < 0.0 {
                        return Err(map_problem_err(ProblemError::InvalidPrize {
                            node_index,
                            prize: val,
                        }));
                    }
                    if sparse.len() >= sparse_limit {
                        return Ok(ExtractedPrizes::Dense(slice.to_vec()));
                    }
                    sparse.push((node_index, val));
                }
            }
            for (offset, &val) in slice[rem_start..].iter().enumerate() {
                if val == 0.0 {
                    continue;
                }
                let node_index = rem_start + offset;
                if !val.is_finite() || val < 0.0 {
                    return Err(map_problem_err(ProblemError::InvalidPrize {
                        node_index,
                        prize: val,
                    }));
                }
                if sparse.len() >= sparse_limit {
                    return Ok(ExtractedPrizes::Dense(slice.to_vec()));
                }
                sparse.push((node_index, val));
            }
            return Ok(ExtractedPrizes::Sparse(sparse));
        }
    }
    Ok(ExtractedPrizes::Dense(view.iter().copied().collect()))
}
