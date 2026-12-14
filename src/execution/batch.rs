//! Zero-dependency dynamic-chunked parallel executor and CSR batch container.
//!
//! Each worker thread owns one dedicated mutable workspace `W` while sharing
//! read-only problem data across threads via `std::thread::scope`. Output
//! ordering and lowest-index error reporting are deterministic across all
//! worker counts.

use std::{
    fmt,
    panic::{self, AssertUnwindSafe},
    sync::atomic::{AtomicUsize, Ordering},
    thread,
};

/// Validates CSR-style query offsets for a flat data slice of length `data_len`.
pub(crate) fn validate_csr_offsets(
    offsets: &[usize],
    data_len: usize,
    tail_mismatch_msg: &'static str,
) -> Result<(), &'static str> {
    if offsets.is_empty() {
        return Err("offsets must contain at least one element (length num_queries + 1)");
    }
    if offsets[0] != 0 {
        return Err("offsets[0] must be 0");
    }
    for pair in offsets.windows(2) {
        if pair[1] < pair[0] {
            return Err("offsets must be monotonically nondecreasing");
        }
    }
    if *offsets.last().unwrap() != data_len {
        return Err(tail_mismatch_msg);
    }
    Ok(())
}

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
        validate_csr_offsets(
            offsets,
            indices.len(),
            "offsets.last() must equal nodes.len()",
        )
        .map_err(SparseBatchError::InvalidOffsets)?;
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

/// Error returned by [`BatchExecutor::run`].
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum BatchRunError<E> {
    Query { query_index: usize, source: E },
    WorkerPanicked { query_index: usize },
}

impl<E> BatchRunError<E> {
    #[inline]
    fn query_index(&self) -> usize {
        match self {
            Self::Query { query_index, .. } | Self::WorkerPanicked { query_index } => *query_index,
        }
    }
}

/// Reusable multi-worker executor owning `workers` independent workspaces `W`.
///
/// With `workers == 1`, runs directly on the calling thread with zero threading
/// overhead. With `workers > 1`, dynamically distributes small chunks via an
/// atomic cursor and guarantees deterministic input ordering and lowest-index
/// error reporting. If thread spawning fails for some workers, execution
/// gracefully completes on the already-spawned workers and the calling thread.
/// If a query panics, the panic is caught and the affected workspace is
/// freshly recreated before returning [`BatchRunError::WorkerPanicked`].
pub(crate) struct BatchExecutor<W> {
    workspaces: Vec<W>,
    make_workspace: Box<dyn Fn() -> W + Send + Sync>,
}

impl<W: fmt::Debug> fmt::Debug for BatchExecutor<W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BatchExecutor")
            .field("workspaces", &self.workspaces)
            .finish_non_exhaustive()
    }
}

impl<W> BatchExecutor<W> {
    /// Creates an executor with `workers` workspaces, returning `None` if `workers == 0`.
    pub(crate) fn new(
        workers: usize,
        make_workspace: impl Fn() -> W + Send + Sync + 'static,
    ) -> Option<Self> {
        if workers == 0 {
            return None;
        }
        let mut workspaces = Vec::with_capacity(workers);
        for _ in 0..workers {
            workspaces.push(make_workspace());
        }
        Some(Self {
            workspaces,
            make_workspace: Box::new(make_workspace),
        })
    }

    #[inline]
    pub(crate) fn workers(&self) -> usize {
        self.workspaces.len()
    }
}

type WorkerOutcome<T, E> = Result<Vec<(usize, T)>, BatchRunError<E>>;

fn run_worker_chunks<W, T, E, F>(
    workspace: &mut W,
    num_queries: usize,
    chunk: usize,
    next_idx: &AtomicUsize,
    first_failure: &AtomicUsize,
    f: &F,
) -> WorkerOutcome<T, E>
where
    F: Fn(&mut W, usize) -> Result<T, E> + Sync,
{
    let mut local = Vec::new();
    loop {
        if next_idx.load(Ordering::Relaxed) >= first_failure.load(Ordering::Relaxed) {
            break;
        }
        let start = next_idx.fetch_add(chunk, Ordering::Relaxed);
        if start >= first_failure.load(Ordering::Relaxed) {
            break;
        }
        let end = (start + chunk).min(num_queries);
        for q in start..end {
            if q >= first_failure.load(Ordering::Relaxed) {
                return Ok(local);
            }
            match panic::catch_unwind(AssertUnwindSafe(|| f(workspace, q))) {
                Ok(Ok(item)) => local.push((q, item)),
                Ok(Err(source)) => {
                    first_failure.fetch_min(q, Ordering::Relaxed);
                    return Err(BatchRunError::Query {
                        query_index: q,
                        source,
                    });
                }
                Err(_) => {
                    first_failure.fetch_min(q, Ordering::Relaxed);
                    return Err(BatchRunError::WorkerPanicked { query_index: q });
                }
            }
        }
    }
    Ok(local)
}

impl<W: Send> BatchExecutor<W> {
    /// Runs `f(workspace, query_index)` for `query_index in 0..num_queries`.
    ///
    /// Returns results in exact input order, or the lowest-index [`BatchRunError`].
    pub(crate) fn run<T, E, F>(
        &mut self,
        num_queries: usize,
        f: F,
    ) -> Result<Vec<T>, BatchRunError<E>>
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
            let mut out = Vec::with_capacity(num_queries);
            for q in 0..num_queries {
                let workspace = &mut self.workspaces[0];
                match panic::catch_unwind(AssertUnwindSafe(|| f(workspace, q))) {
                    Ok(Ok(item)) => out.push(item),
                    Ok(Err(source)) => {
                        return Err(BatchRunError::Query {
                            query_index: q,
                            source,
                        });
                    }
                    Err(_) => {
                        self.workspaces[0] = (self.make_workspace)();
                        return Err(BatchRunError::WorkerPanicked { query_index: q });
                    }
                }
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

        let worker_results: Vec<(usize, WorkerOutcome<T, E>)> = thread::scope(|scope| {
            let (main_ws, rest_ws) = self.workspaces[..active_workers]
                .split_first_mut()
                .expect("active_workers > 1");
            let mut handles = Vec::with_capacity(rest_ws.len());
            for (offset, workspace) in rest_ws.iter_mut().enumerate() {
                let worker_idx = offset + 1;
                let next_ref = &next_idx;
                let first_failure_ref = &first_failure;
                match thread::Builder::new().spawn_scoped(scope, move || {
                    run_worker_chunks(
                        workspace,
                        num_queries,
                        chunk,
                        next_ref,
                        first_failure_ref,
                        f_ref,
                    )
                }) {
                    Ok(handle) => handles.push((worker_idx, handle)),
                    Err(_) => {
                        // Gracefully finish remaining chunks on already-spawned
                        // workers plus the calling thread.
                        break;
                    }
                }
            }

            let mut outcomes = Vec::with_capacity(handles.len() + 1);
            outcomes.push((
                0,
                run_worker_chunks(
                    main_ws,
                    num_queries,
                    chunk,
                    &next_idx,
                    &first_failure,
                    f_ref,
                ),
            ));

            for (worker_idx, handle) in handles {
                let outcome = match handle.join() {
                    Ok(res) => res,
                    Err(_) => Err(BatchRunError::WorkerPanicked {
                        query_index: first_failure.load(Ordering::Relaxed).min(num_queries - 1),
                    }),
                };
                outcomes.push((worker_idx, outcome));
            }
            outcomes
        });

        // Deterministic error selection: lowest failing query index wins.
        // Replace any workspace whose worker panicked before returning so
        // subsequent calls never observe a half-mutated workspace.
        let mut first_err: Option<BatchRunError<E>> = None;
        let mut slots: Vec<Option<T>> = Vec::with_capacity(num_queries);
        slots.resize_with(num_queries, || None);

        for (worker_idx, res) in worker_results {
            match res {
                Ok(items) => {
                    for (q, item) in items {
                        slots[q] = Some(item);
                    }
                }
                Err(err) => {
                    if matches!(err, BatchRunError::WorkerPanicked { .. }) {
                        self.workspaces[worker_idx] = (self.make_workspace)();
                    }
                    if first_err
                        .as_ref()
                        .is_none_or(|best| err.query_index() < best.query_index())
                    {
                        first_err = Some(err);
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
    use super::{BatchExecutor, BatchRunError};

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
            assert_eq!(
                err,
                BatchRunError::Query {
                    query_index: 5,
                    source: 50
                }
            );
        }
    }

    #[test]
    fn worker_panic_is_caught_and_resets_tainted_workspace() {
        for workers in [1, 2, 4] {
            let mut exec = BatchExecutor::new(workers, || 0usize).unwrap();
            let err = exec
                .run(16, |ws, q| -> Result<usize, ()> {
                    if q == 3 {
                        *ws = 999;
                        panic!("simulated worker failure");
                    }
                    Ok(q)
                })
                .unwrap_err();
            assert_eq!(err, BatchRunError::WorkerPanicked { query_index: 3 });

            // Subsequent run must never observe the tainted value 999.
            let observed = exec
                .run(16, |ws, _q| -> Result<usize, ()> { Ok(*ws) })
                .unwrap();
            assert!(
                observed.iter().all(|&v| v == 0),
                "workers={workers} observed tainted workspace state: {observed:?}"
            );
        }
    }

    #[test]
    fn panic_and_query_error_report_lowest_index_and_reset_panicked_workspace() {
        for workers in [1, 2, 4] {
            let mut exec = BatchExecutor::new(workers, || 0usize).unwrap();
            let err = exec
                .run(16, |ws, q| -> Result<usize, usize> {
                    if q == 2 {
                        return Err(200);
                    }
                    if q == 5 {
                        *ws = 777;
                        panic!("later worker panic");
                    }
                    Ok(q)
                })
                .unwrap_err();
            assert_eq!(
                err,
                BatchRunError::Query {
                    query_index: 2,
                    source: 200
                }
            );
            let observed = exec
                .run(16, |ws, _q| -> Result<usize, ()> { Ok(*ws) })
                .unwrap();
            assert!(observed.iter().all(|&v| v == 0));
        }
    }
}
