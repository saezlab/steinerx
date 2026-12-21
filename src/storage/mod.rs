//! Reusable generation-stamped sparse storage primitives.
//!
//! Large workspaces start in compact open-addressing sparse tables (allocating
//! zero bytes until first write) and transparently promote to direct-indexed
//! dense arrays once a query touches a substantial fraction of the domain.
//! Both modes reset in $O(1)$ by advancing a `u32` generation stamp.

mod epoch_array;
mod epoch_set;
mod sparse_pool;

pub(crate) use epoch_array::EpochArray;
pub(crate) use epoch_set::EpochSet;
pub(crate) use sparse_pool::SparsePool;

/// Multiplicative Fibonacci hash mapping `key` into `0..(1 << (64 - shift))`.
#[inline(always)]
pub(crate) const fn fib_hash(key: usize, shift: u32) -> usize {
    ((key as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> shift) as usize
}
