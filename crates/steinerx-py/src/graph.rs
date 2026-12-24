use std::sync::Arc;

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyTuple};
use steinerx::Graph;

use crate::arrays::{copy_edges_vec, copy_f64_vec, readonly_i64_array};
use crate::errors::map_graph_err;

/// Native immutable weighted undirected multigraph.
#[pyclass(frozen, name = "Graph", module = "steinerx._core")]
pub(crate) struct CoreGraph {
    inner: Arc<Graph>,
}

impl CoreGraph {
    pub(crate) fn inner_arc(&self) -> Arc<Graph> {
        Arc::clone(&self.inner)
    }
}

pub(crate) fn extract_nonneg_finite_cost<'py>(
    py: Python<'py>,
    raw: &Bound<'py, PyAny>,
    edge_idx: usize,
    real_abc_cache: &mut Option<Bound<'py, PyAny>>,
) -> PyResult<f64> {
    let cost = if let Ok(f) = raw.downcast::<PyFloat>() {
        f.value()
    } else if raw.is_instance_of::<PyBool>() {
        return Err(PyValueError::new_err(format!(
            "edge {edge_idx} cost must be a real number, got {raw:?}"
        )));
    } else if raw.is_instance_of::<PyInt>() {
        raw.extract::<f64>().map_err(|_| {
            PyValueError::new_err(format!(
                "edge {edge_idx} cost must be finite and nonnegative, got {raw:?}"
            ))
        })?
    } else {
        let real_abc = match real_abc_cache {
            Some(abc) => abc,
            None => {
                let abc = py.import("numbers")?.getattr("Real")?;
                real_abc_cache.insert(abc)
            }
        };
        if !raw.is_instance(real_abc)? {
            return Err(PyValueError::new_err(format!(
                "edge {edge_idx} cost must be a real number, got {raw:?}"
            )));
        }
        raw.extract::<f64>().map_err(|_| {
            PyValueError::new_err(format!(
                "edge {edge_idx} cost must be a real number, got {raw:?}"
            ))
        })?
    };
    if !cost.is_finite() || cost < 0.0 {
        return Err(PyValueError::new_err(format!(
            "edge {edge_idx} cost must be finite and nonnegative, got {cost}"
        )));
    }
    Ok(cost)
}

pub(crate) fn intern_label<'py>(
    label: Bound<'py, PyAny>,
    label_to_index: &Bound<'py, PyDict>,
    labels: &mut Vec<Py<PyAny>>,
) -> PyResult<usize> {
    match label_to_index.get_item(&label)? {
        Some(existing) => existing.extract::<usize>(),
        None => {
            let idx = labels.len();
            label_to_index.set_item(&label, idx)?;
            labels.push(label.unbind());
            Ok(idx)
        }
    }
}

#[pymethods]
impl CoreGraph {
    #[staticmethod]
    fn from_arrays(
        edges: PyReadonlyArray2<'_, i64>,
        edge_costs: PyReadonlyArray1<'_, f64>,
        num_nodes: usize,
    ) -> PyResult<Self> {
        let endpoints = copy_edges_vec(edges)?;
        let costs = copy_f64_vec(edge_costs);
        let graph = Graph::new(num_nodes, endpoints, costs).map_err(map_graph_err)?;
        Ok(Self {
            inner: Arc::new(graph),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (edges, nodes=None))]
    fn from_labeled_edges<'py>(
        py: Python<'py>,
        edges: &Bound<'py, PyAny>,
        nodes: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(Self, Py<PyTuple>, Py<PyDict>)> {
        let label_to_index = PyDict::new(py);
        let initial_nodes = nodes.and_then(|n| n.len().ok()).unwrap_or(0);
        let mut labels: Vec<Py<PyAny>> = Vec::with_capacity(initial_nodes);

        if let Some(nodes_iter) = nodes {
            for item in nodes_iter.try_iter()? {
                let label = item?;
                if label.is_none() {
                    return Err(PyValueError::new_err("None cannot be a vertex label"));
                }
                let _ = intern_label(label, &label_to_index, &mut labels)?;
            }
        }

        let initial_edges = edges.len().unwrap_or(0);
        let mut endpoints: Vec<[usize; 2]> = Vec::with_capacity(initial_edges);
        let mut costs: Vec<f64> = Vec::with_capacity(initial_edges);
        let mut real_abc_cache: Option<Bound<'py, PyAny>> = None;

        for (edge_idx, item_res) in edges.try_iter()?.enumerate() {
            let item = item_res?;
            let (u_label, v_label, raw_cost) = if let Ok(tup) = item.downcast::<PyTuple>() {
                if tup.len() != 3 {
                    return Err(PyValueError::new_err(format!(
                        "edge {edge_idx} must be a (u, v, cost) triple, got {item:?}"
                    )));
                }
                (tup.get_item(0)?, tup.get_item(1)?, tup.get_item(2)?)
            } else if let Ok(lst) = item.downcast::<PyList>() {
                if lst.len() != 3 {
                    return Err(PyValueError::new_err(format!(
                        "edge {edge_idx} must be a (u, v, cost) triple, got {item:?}"
                    )));
                }
                (lst.get_item(0)?, lst.get_item(1)?, lst.get_item(2)?)
            } else {
                return Err(PyValueError::new_err(format!(
                    "edge {edge_idx} must be a (u, v, cost) triple, got {item:?}"
                )));
            };

            if u_label.is_none() || v_label.is_none() {
                return Err(PyValueError::new_err("None cannot be a vertex label"));
            }

            let cost = extract_nonneg_finite_cost(py, &raw_cost, edge_idx, &mut real_abc_cache)?;
            let u_idx = intern_label(u_label, &label_to_index, &mut labels)?;
            let v_idx = intern_label(v_label, &label_to_index, &mut labels)?;

            endpoints.push([u_idx, v_idx]);
            costs.push(cost);
        }

        let graph = Graph::new(labels.len(), endpoints, costs).map_err(map_graph_err)?;
        let node_labels = PyTuple::new(py, &labels)?.unbind();
        Ok((
            Self {
                inner: Arc::new(graph),
            },
            node_labels,
            label_to_index.unbind(),
        ))
    }

    #[getter]
    pub(crate) fn num_nodes(&self) -> usize {
        self.inner.num_nodes()
    }

    #[getter]
    fn num_edges(&self) -> usize {
        self.inner.num_edges()
    }

    fn endpoint(&self, edge_index: usize) -> PyResult<(usize, usize)> {
        let &[u, v] = self.inner.endpoints().get(edge_index).ok_or_else(|| {
            PyIndexError::new_err(format!("edge index {edge_index} out of range"))
        })?;
        Ok((u, v))
    }

    fn edge_cost(&self, edge_index: usize) -> PyResult<f64> {
        self.inner
            .edge_costs()
            .get(edge_index)
            .copied()
            .ok_or_else(|| PyIndexError::new_err(format!("edge index {edge_index} out of range")))
    }

    fn edge_triple(&self, edge_index: usize) -> PyResult<(usize, usize, f64)> {
        let &[u, v] = self.inner.endpoints().get(edge_index).ok_or_else(|| {
            PyIndexError::new_err(format!("edge index {edge_index} out of range"))
        })?;
        let cost = self.inner.edge_costs()[edge_index];
        Ok((u, v, cost))
    }

    fn degree(&self, node: usize) -> PyResult<usize> {
        if node >= self.inner.num_nodes() {
            return Err(PyIndexError::new_err(format!(
                "node index {node} out of range"
            )));
        }
        Ok(self.inner.degree(node))
    }

    #[getter]
    fn degrees<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let degs = self.inner.degrees();
        readonly_i64_array(py, &degs)
    }
}
