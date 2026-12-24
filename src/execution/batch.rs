//! Zero-dependency dynamic-chunked parallel executor and CSR batch container.
//!
//! Each worker thread owns one dedicated mutable workspace `W` while sharing
//! read-only problem data across threads via `std::thread::scope`. Output
//! ordering and lowest-index error reporting are deterministic across all
//! worker counts.

use std::{
    fmt,
    panic::{self, AssertUnwindSafe},
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    },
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

    /// Executes `f(workspace, query_index, node_row, edge_row, scalar_slot)` for
    /// `query_index in 0..num_queries`, writing directly into preallocated
    /// row-major dense output buffers without intermediate per-query heap
    /// allocations.
    ///
    /// Handles `num_nodes == 0` or `num_edges == 0` cleanly, uses zero threading
    /// overhead when `workers == 1`, catches worker panics (resetting tainted
    /// workspaces), and reports the lowest failing `query_index` deterministically.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_into_masks<S, E, F>(
        &mut self,
        num_queries: usize,
        node_mask: &mut [u8],
        num_nodes: usize,
        edge_mask: &mut [u8],
        num_edges: usize,
        scalars: &mut [S],
        f: F,
    ) -> Result<(), BatchRunError<E>>
    where
        S: Send,
        E: Send,
        F: Fn(&mut W, usize, &mut [u8], &mut [u8], &mut S) -> Result<(), E> + Sync,
    {
        debug_assert_eq!(node_mask.len(), num_queries * num_nodes);
        debug_assert_eq!(edge_mask.len(), num_queries * num_edges);
        debug_assert_eq!(scalars.len(), num_queries);

        if num_queries == 0 {
            return Ok(());
        }

        let active_workers = self.workspaces.len().min(num_queries);
        if active_workers == 1 {
            for (q, scalar) in scalars.iter_mut().enumerate() {
                let n_row = &mut node_mask[q * num_nodes..(q + 1) * num_nodes];
                let e_row = &mut edge_mask[q * num_edges..(q + 1) * num_edges];
                let workspace = &mut self.workspaces[0];
                match panic::catch_unwind(AssertUnwindSafe(|| {
                    f(workspace, q, n_row, e_row, scalar)
                })) {
                    Ok(Ok(())) => {}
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
            return Ok(());
        }

        struct MaskQueue<'a, S> {
            next_row: usize,
            num_rows: usize,
            num_nodes: usize,
            num_edges: usize,
            node_rem: &'a mut [u8],
            edge_rem: &'a mut [u8],
            scalar_rem: &'a mut [S],
        }

        let chunk = (num_queries / (active_workers * 16)).clamp(1, 16);
        let first_failure = AtomicUsize::new(num_queries);
        let queue = Mutex::new(MaskQueue {
            next_row: 0,
            num_rows: num_queries,
            num_nodes,
            num_edges,
            node_rem: node_mask,
            edge_rem: edge_mask,
            scalar_rem: scalars,
        });
        let f_ref = &f;

        let run_worker = |workspace: &mut W,
                          queue_ref: &Mutex<MaskQueue<'_, S>>,
                          first_failure_ref: &AtomicUsize|
         -> Result<(), BatchRunError<E>> {
            loop {
                let (start, take, n_chunk, e_chunk, s_chunk) = {
                    let mut guard = queue_ref.lock().unwrap_or_else(|e| e.into_inner());
                    let limit = first_failure_ref.load(Ordering::Relaxed);
                    if guard.next_row >= limit || guard.next_row >= guard.num_rows {
                        return Ok(());
                    }
                    let start = guard.next_row;
                    let take = chunk.min(guard.num_rows - start).min(limit - start);
                    let n_split = take * guard.num_nodes;
                    let e_split = take * guard.num_edges;
                    let n_all = std::mem::take(&mut guard.node_rem);
                    let (n_head, n_tail) = n_all.split_at_mut(n_split);
                    guard.node_rem = n_tail;
                    let e_all = std::mem::take(&mut guard.edge_rem);
                    let (e_head, e_tail) = e_all.split_at_mut(e_split);
                    guard.edge_rem = e_tail;
                    let s_all = std::mem::take(&mut guard.scalar_rem);
                    let (s_head, s_tail) = s_all.split_at_mut(take);
                    guard.scalar_rem = s_tail;
                    guard.next_row = start + take;
                    (start, take, n_head, e_head, s_head)
                };

                for (offset, scalar) in s_chunk.iter_mut().enumerate().take(take) {
                    let q = start + offset;
                    if q >= first_failure_ref.load(Ordering::Relaxed) {
                        return Ok(());
                    }
                    let n_row = &mut n_chunk[offset * num_nodes..(offset + 1) * num_nodes];
                    let e_row = &mut e_chunk[offset * num_edges..(offset + 1) * num_edges];
                    match panic::catch_unwind(AssertUnwindSafe(|| {
                        f_ref(workspace, q, n_row, e_row, scalar)
                    })) {
                        Ok(Ok(())) => {}
                        Ok(Err(source)) => {
                            first_failure_ref.fetch_min(q, Ordering::Relaxed);
                            return Err(BatchRunError::Query {
                                query_index: q,
                                source,
                            });
                        }
                        Err(_) => {
                            first_failure_ref.fetch_min(q, Ordering::Relaxed);
                            return Err(BatchRunError::WorkerPanicked { query_index: q });
                        }
                    }
                }
            }
        };

        let worker_results: Vec<(usize, Result<(), BatchRunError<E>>)> = thread::scope(|scope| {
            let (main_ws, rest_ws) = self.workspaces[..active_workers]
                .split_first_mut()
                .expect("active_workers > 1");
            let mut handles = Vec::with_capacity(rest_ws.len());
            for (offset, workspace) in rest_ws.iter_mut().enumerate() {
                let worker_idx = offset + 1;
                let queue_ref = &queue;
                let first_failure_ref = &first_failure;
                match thread::Builder::new().spawn_scoped(scope, move || {
                    run_worker(workspace, queue_ref, first_failure_ref)
                }) {
                    Ok(handle) => handles.push((worker_idx, handle)),
                    Err(_) => break,
                }
            }

            let mut outcomes = Vec::with_capacity(handles.len() + 1);
            outcomes.push((0, run_worker(main_ws, &queue, &first_failure)));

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

        let mut first_err: Option<BatchRunError<E>> = None;
        for (worker_idx, res) in worker_results {
            if let Err(err) = res {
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

        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(())
    }

    /// Runs an associative worker-local reduction over `0..num_queries`,
    /// merging worker accumulators in deterministic worker order (`0..workers`).
    ///
    /// Intended for associative exact reductions (such as `u32` selection-count
    /// histograms) that produce bit-identical results across all worker counts.
    pub(crate) fn run_reduce<A, E, Init, Step, Merge>(
        &mut self,
        num_queries: usize,
        init: Init,
        step: Step,
        mut merge: Merge,
    ) -> Result<A, BatchRunError<E>>
    where
        A: Send,
        E: Send,
        Init: Fn() -> A + Sync,
        Step: Fn(&mut W, usize, &mut A) -> Result<(), E> + Sync,
        Merge: FnMut(&mut A, A),
    {
        if num_queries == 0 {
            return Ok(init());
        }

        let active_workers = self.workspaces.len().min(num_queries);
        if active_workers == 1 {
            let mut acc = init();
            for q in 0..num_queries {
                let workspace = &mut self.workspaces[0];
                match panic::catch_unwind(AssertUnwindSafe(|| step(workspace, q, &mut acc))) {
                    Ok(Ok(())) => {}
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
            return Ok(acc);
        }

        let chunk = (num_queries / (active_workers * 16)).clamp(1, 16);
        let next_idx = AtomicUsize::new(0);
        let first_failure = AtomicUsize::new(num_queries);
        let init_ref = &init;
        let step_ref = &step;

        let run_worker = |workspace: &mut W,
                          next_ref: &AtomicUsize,
                          first_failure_ref: &AtomicUsize|
         -> Result<A, BatchRunError<E>> {
            let mut acc = init_ref();
            loop {
                if next_ref.load(Ordering::Relaxed) >= first_failure_ref.load(Ordering::Relaxed) {
                    break;
                }
                let start = next_ref.fetch_add(chunk, Ordering::Relaxed);
                if start >= first_failure_ref.load(Ordering::Relaxed) {
                    break;
                }
                let end = (start + chunk).min(num_queries);
                for q in start..end {
                    if q >= first_failure_ref.load(Ordering::Relaxed) {
                        return Ok(acc);
                    }
                    match panic::catch_unwind(AssertUnwindSafe(|| step_ref(workspace, q, &mut acc)))
                    {
                        Ok(Ok(())) => {}
                        Ok(Err(source)) => {
                            first_failure_ref.fetch_min(q, Ordering::Relaxed);
                            return Err(BatchRunError::Query {
                                query_index: q,
                                source,
                            });
                        }
                        Err(_) => {
                            first_failure_ref.fetch_min(q, Ordering::Relaxed);
                            return Err(BatchRunError::WorkerPanicked { query_index: q });
                        }
                    }
                }
            }
            Ok(acc)
        };

        let worker_results: Vec<(usize, Result<A, BatchRunError<E>>)> = thread::scope(|scope| {
            let (main_ws, rest_ws) = self.workspaces[..active_workers]
                .split_first_mut()
                .expect("active_workers > 1");
            let mut handles = Vec::with_capacity(rest_ws.len());
            for (offset, workspace) in rest_ws.iter_mut().enumerate() {
                let worker_idx = offset + 1;
                let next_ref = &next_idx;
                let first_failure_ref = &first_failure;
                match thread::Builder::new().spawn_scoped(scope, move || {
                    run_worker(workspace, next_ref, first_failure_ref)
                }) {
                    Ok(handle) => handles.push((worker_idx, handle)),
                    Err(_) => break,
                }
            }

            let mut outcomes = Vec::with_capacity(handles.len() + 1);
            outcomes.push((0, run_worker(main_ws, &next_idx, &first_failure)));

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

        let mut first_err: Option<BatchRunError<E>> = None;
        let mut total: Option<A> = None;
        for (worker_idx, res) in worker_results {
            match res {
                Ok(local) => {
                    if first_err.is_none() {
                        match &mut total {
                            Some(acc) => merge(acc, local),
                            None => total = Some(local),
                        }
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
        Ok(total.unwrap_or_else(init))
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

    #[test]
    fn run_into_masks_and_run_reduce_are_deterministic_and_panic_safe() {
        for workers in [1, 2, 4] {
            let mut exec = BatchExecutor::new(workers, || 0usize).unwrap();
            let b = 37usize;
            let n = 8usize;
            let mut node_mask = vec![0u8; b * n];
            let mut edge_mask = Vec::new(); // E = 0 edge case
            let mut scalars = vec![0usize; b];

            exec.run_into_masks(
                b,
                &mut node_mask,
                n,
                &mut edge_mask,
                0,
                &mut scalars,
                |ws, q, n_row, e_row, slot| -> Result<(), usize> {
                    assert!(e_row.is_empty());
                    *ws += 1;
                    n_row[q % n] = 1;
                    *slot = q * 3;
                    Ok(())
                },
            )
            .unwrap();

            for q in 0..b {
                assert_eq!(scalars[q], q * 3);
                for j in 0..n {
                    assert_eq!(node_mask[q * n + j], u8::from(j == q % n));
                }
            }

            // Associative u32 histogram reduction must match identically across worker counts.
            let counts: Vec<u32> = exec
                .run_reduce(
                    b,
                    || vec![0u32; n],
                    |_ws, q, acc| -> Result<(), ()> {
                        acc[q % n] += 1;
                        Ok(())
                    },
                    |total, local| {
                        for (t, l) in total.iter_mut().zip(local) {
                            *t += l;
                        }
                    },
                )
                .unwrap();
            let mut expected = vec![0u32; n];
            for q in 0..b {
                expected[q % n] += 1;
            }
            assert_eq!(counts, expected);

            // Panic in run_into_masks resets tainted workspace and reports lowest index.
            let mut dummy_n = vec![0u8; 16 * 2];
            let mut dummy_e = vec![0u8; 16 * 2];
            let mut dummy_s = vec![0usize; 16];
            let err = exec
                .run_into_masks(
                    16,
                    &mut dummy_n,
                    2,
                    &mut dummy_e,
                    2,
                    &mut dummy_s,
                    |ws, q, _, _, _| -> Result<(), ()> {
                        if q == 4 {
                            *ws = 999;
                            panic!("mask worker panic");
                        }
                        Ok(())
                    },
                )
                .unwrap_err();
            assert_eq!(err, BatchRunError::WorkerPanicked { query_index: 4 });
            let observed = exec
                .run(16, |ws, _| -> Result<usize, ()> { Ok(*ws) })
                .unwrap();
            assert!(observed.iter().all(|&v| v != 999));
        }
    }
}
