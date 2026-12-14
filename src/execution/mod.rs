//! Reusable parallel batch execution over per-worker workspaces.

mod batch;

pub(crate) use batch::{
    BatchExecutor, BatchRunError, SparseBatch, SparseBatchError, validate_csr_offsets,
};
