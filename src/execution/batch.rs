//! Zero-dependency dynamic-chunked parallel executor and CSR batch container.
//!
//! Each worker thread owns one dedicated mutable workspace `W` while sharing
//! read-only problem data across threads via `std::thread::scope`. Output
//! ordering and lowest-index error reporting are deterministic across all
//! worker counts.

use std::{
    sync::atomic::{AtomicUsize, Ordering},
    thread,
};

/// Validation error for [`SparseBatch::new`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SparseBatchError {
    LengthMismatch {
        num_indices: usize,
        num_values: usize,
    },
    InvalidOffsets(&'static str),
}

/// Generic CSR-encoded sparse query batch: query `q` occupies
/// `indices[offsets[q]..offsets[q + 1]]` and `values[offsets[q]..offsets[q + 1]]`.
#[derive(Debug)]
pub(crate) struct SparseBatch<'a, V> {
    offsets: &'a [usize],
    indices: &'a [usize],
    values: &'a [V],
}

impl<V> Clone for SparseBatch<'_, V> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<V> Copy for SparseBatch<'_, V> {}

impl<'a, V> SparseBatch<'a, V> {
    pub(crate) fn new(
        offsets: &'a [usize],
        indices: &'a [usize],
        values: &'a [V],
    ) -> Result<Self, SparseBatchError> {
        if indices.len() != values.len() {
            return Err(SparseBatchError::LengthMismatch {
                num_indices: indices.len(),
                num_values: values.len(),
            });
        }
        if offsets.is_empty() {
            return Err(SparseBatchError::InvalidOffsets(
                "offsets must contain at least one element (length num_queries + 1)",
            ));
        }
        if offsets[0] != 0 {
            return Err(SparseBatchError::InvalidOffsets("offsets[0] must be 0"));
        }
        for pair in offsets.windows(2) {
            if pair[1] < pair[0] {
                return Err(SparseBatchError::InvalidOffsets(
                    "offsets must be monotonically nondecreasing",
                ));
            }
        }
        let expected_nnz = *offsets.last().unwrap();
        if expected_nnz != indices.len() {
            return Err(SparseBatchError::InvalidOffsets(
                "offsets.last() must equal nodes.len()",
            ));
        }
        Ok(Self {
            offsets,
            indices,
            values,
        })
    }

    #[inline]
    pub(crate) fn num_queries(&self) -> usize {
        self.offsets.len() - 1
    }

    #[inline]
    pub(crate) fn query_slices(&self, q: usize) -> (&'a [usize], &'a [V]) {
        let start = self.offsets[q];
        let end = self.offsets[q + 1];
        (&self.indices[start..end], &self.values[start..end])
    }
}

/// Reusable multi-worker executor owning `workers` independent workspaces `W`.
///
/// With `workers == 1`, runs directly on the calling thread with zero threading
/// overhead. With `workers > 1`, dynamically distributes small chunks via an
/// atomic cursor and guarantees deterministic input ordering and lowest-index
/// error reporting.
#[derive(Debug)]
pub(crate) struct BatchExecutor<W> {
    workspaces: Vec<W>,
}

impl<W> BatchExecutor<W> {
    /// Creates an executor with `workers` workspaces, returning `None` if `workers == 0`.
    pub(crate) fn new(workers: usize, mut make_workspace: impl FnMut() -> W) -> Option<Self> {
        if workers == 0 {
            return None;
        }
        let mut workspaces = Vec::with_capacity(workers);
        for _ in 0..workers {
            workspaces.push(make_workspace());
        }
        Some(Self { workspaces })
    }

    #[inline]
    pub(crate) fn workers(&self) -> usize {
        self.workspaces.len()
    }
}

impl<W: Send> BatchExecutor<W> {
    /// Runs `f(workspace, query_index)` for `query_index in 0..num_queries`.
    ///
    /// Returns results in exact input order, or `Err((lowest_failing_index, error))`.
    pub(crate) fn run<T, E, F>(&mut self, num_queries: usize, f: F) -> Result<Vec<T>, (usize, E)>
    where
        T: Send,
        E: Send,
        F: Fn(&mut W, usize) -> Result<T, E> + Sync,
    {
        if num_queries == 0 {
            return Ok(Vec::new());
        }

        let active_workers = self.workspaces.len().min(num_queries);
        if active_workers == 1 {
            let workspace = &mut self.workspaces[0];
            let mut out = Vec::with_capacity(num_queries);
            for q in 0..num_queries {
                let item = f(workspace, q).map_err(|err| (q, err))?;
                out.push(item);
            }
            return Ok(out);
        }

        // Dynamic chunking: small chunks balance heterogeneous query runtimes
        // while keeping atomic contention negligible on microsecond queries.
        // Track the lowest failing query index so workers skip queries >=
        // `first_failure` while guaranteeing that every query < `first_failure`
        // is still evaluated for deterministic error reporting.
        let chunk = (num_queries / (active_workers * 16)).clamp(1, 16);
        let next_idx = AtomicUsize::new(0);
        let first_failure = AtomicUsize::new(num_queries);
        let f_ref = &f;

        type WorkerOutcome<T, E> = Result<Vec<(usize, T)>, (usize, E)>;
        let worker_results: Vec<WorkerOutcome<T, E>> = thread::scope(|scope| {
            let mut handles = Vec::with_capacity(active_workers);
            for workspace in &mut self.workspaces[..active_workers] {
                let next_ref = &next_idx;
                let first_failure_ref = &first_failure;
                handles.push(scope.spawn(move || {
                    let mut local = Vec::new();
                    loop {
                        if next_ref.load(Ordering::Relaxed)
                            >= first_failure_ref.load(Ordering::Relaxed)
                        {
                            break;
                        }
                        let start = next_ref.fetch_add(chunk, Ordering::Relaxed);
                        if start >= first_failure_ref.load(Ordering::Relaxed) {
                            break;
                        }
                        let end = (start + chunk).min(num_queries);
                        for q in start..end {
                            if q >= first_failure_ref.load(Ordering::Relaxed) {
                                return Ok(local);
                            }
                            match f_ref(workspace, q) {
                                Ok(item) => local.push((q, item)),
                                Err(err) => {
                                    first_failure_ref.fetch_min(q, Ordering::Relaxed);
                                    return Err((q, err));
                                }
                            }
                        }
                    }
                    Ok(local)
                }));
            }

            handles
                .into_iter()
                .map(|h| h.join().expect("batch executor worker panicked"))
                .collect()
        });

        // Deterministic error selection: lowest failing query index wins.
        let mut first_err: Option<(usize, E)> = None;
        let mut slots: Vec<Option<T>> = Vec::with_capacity(num_queries);
        slots.resize_with(num_queries, || None);

        for res in worker_results {
            match res {
                Ok(items) => {
                    for (q, item) in items {
                        slots[q] = Some(item);
                    }
                }
                Err((q, err)) => {
                    if first_err.as_ref().is_none_or(|(best_q, _)| q < *best_q) {
                        first_err = Some((q, err));
                    }
                }
            }
        }

        if let Some(err) = first_err {
            return Err(err);
        }

        Ok(slots
            .into_iter()
            .map(|slot| slot.expect("every query slot must be populated"))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::BatchExecutor;

    #[test]
    fn executes_deterministically_and_reports_lowest_error() {
        assert!(BatchExecutor::new(0, || 0usize).is_none());

        for workers in [1, 2, 4] {
            let mut exec = BatchExecutor::new(workers, || 0usize).unwrap();
            assert_eq!(exec.workers(), workers);

            let out: Vec<usize> = exec
                .run(64, |ws, q| -> Result<usize, usize> {
                    *ws += 1;
                    Ok(q * q)
                })
                .unwrap();
            assert_eq!(out, (0..64).map(|q| q * q).collect::<Vec<_>>());

            let err = exec
                .run(32, |_, q| {
                    if q == 5 || q == 12 {
                        Err(q * 10)
                    } else {
                        Ok(q)
                    }
                })
                .unwrap_err();
            assert_eq!(err, (5, 50));
        }
    }
}
