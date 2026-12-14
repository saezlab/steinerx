//! Reusable parallel batch execution over per-worker workspaces.

mod batch;

pub(crate) use batch::{BatchExecutor, SparseBatch, SparseBatchError};
