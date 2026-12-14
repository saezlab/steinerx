//! Reusable generation-stamped sparse storage primitives.
//!
//! All structures back their dense index arrays with zero-initialized `Vec`s so
//! OS `calloc` zero-pages remain unfaulted on sparse queries, and reset in
//! $O(1)$ (or $O(|\text{materialized}|)$) by advancing a `u32` generation stamp.

mod epoch_array;
mod epoch_set;
mod sparse_pool;

pub(crate) use epoch_array::EpochArray;
pub(crate) use epoch_set::EpochSet;
pub(crate) use sparse_pool::SparsePool;
