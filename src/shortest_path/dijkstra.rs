//! Generation-stamped multi-source Dijkstra workspace over [`Graph`].

use std::{cmp::Ordering, fmt};

use crate::{
    DiGraph, Graph, Orientation,
    collections::NONE,
    forest::{ExactPayoff, NonnegExactSum, next_down_f64, next_up_f64, signed_halve, two_sum},
    graph::Adjacency,
    storage::{EpochArray, EpochSet},
};

/// Normalized nonnegative double-double distance `(hi, lo)` with a rigorous
/// upper bound `err >= |exact - (hi + lo)|`.
///
/// Invariant:
/// - `hi` and `lo` are finite `f64` with `hi >= 0.0`, `hi + lo == hi` in `f64`,
///   and `|lo| <= 0.5 * ulp(hi)` (direct output of `two_sum`).
/// - Whenever `err == 0.0`, `hi + lo` is the exact mathematical path length.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Dist {
    hi: f64,
    lo: f64,
    err: f64,
}

/// Outcome of adding finite nonnegative terms to a [`Dist`] with rigorous error bounds.
#[derive(Clone, Copy, Debug)]
pub(crate) enum DistAdd {
    /// Nominal sum stayed within `f64::MAX` (if [`Dist::may_overflow`] holds,
    /// the caller must still verify via exact path reconstruction).
    Finite(Dist),
    /// Nominal sum crossed `f64::MAX + 0.5 ULP`, but accumulated error bounds do
    /// not rule out an exact mathematical sum that rounds to `f64::MAX`.
    UncertainOverflow,
    /// Exact mathematical sum provably exceeds the finite `f64` rounding threshold.
    CertifiedOverflow,
}

impl Dist {
    pub(crate) const ZERO: Self = Self {
        hi: 0.0,
        lo: 0.0,
        err: 0.0,
    };

    #[inline]
    pub(crate) fn from_f64(value: f64) -> Self {
        debug_assert!(value.is_finite() && value >= 0.0);
        Self {
            hi: if value == 0.0 { 0.0 } else { value },
            lo: 0.0,
            err: 0.0,
        }
    }

    /// Constructs a [`Dist`] directly from an exact [`NonnegExactSum`],
    /// returning `None` iff the exact sum exceeds the finite `f64` threshold.
    #[inline]
    pub(crate) fn from_exact_sum(sum: &NonnegExactSum) -> Option<Self> {
        let (hi, lo, err) = sum.top_two_rounded_and_error()?;
        Some(Self { hi, lo, err })
    }

    #[inline]
    pub(crate) fn is_positive(self) -> bool {
        self.hi > 0.0 || self.lo > 0.0
    }

    /// Returns `true` if `self`'s rigorous upper bound `hi + lo + err` can reach
    /// or exceed the finite `f64` overflow threshold (`f64::MAX + 0.5 ULP`).
    #[inline]
    pub(crate) fn may_overflow(self) -> bool {
        const FAST_SAFE_LIMIT: f64 = 0.25 * f64::MAX;
        if self.err == 0.0 || (self.hi < FAST_SAFE_LIMIT && self.err < FAST_SAFE_LIMIT) {
            return false;
        }
        let upper_margin = next_up_f64(self.lo + self.err);
        !upper_margin.is_finite() || !(self.hi + upper_margin).is_finite()
    }

    /// Returns `true` when `self` is provably strictly less than `limit`,
    /// accounting for its rigorous rounding error bound.
    #[inline]
    pub(crate) fn is_certified_lt_f64(self, limit: f64) -> bool {
        if self.err == 0.0 {
            self.hi < limit || (self.hi == limit && self.lo < 0.0)
        } else {
            match self.add_f64_checked(self.err) {
                DistAdd::Finite(upper) => upper.hi < limit || (upper.hi == limit && upper.lo < 0.0),
                DistAdd::UncertainOverflow | DistAdd::CertifiedOverflow => false,
            }
        }
    }

    /// Returns `true` if `self`'s error interval `[hi + lo - err, hi + lo + err]`
    /// can reach or cross either binary64 rounding midpoint adjacent to `hi`.
    ///
    /// When this returns `false`, `self.hi` is guaranteed to equal the exact
    /// IEEE-754 round-to-nearest-even `f64` value of the underlying path sum.
    #[inline]
    pub(crate) fn may_cross_rounding_midpoint(self) -> bool {
        if self.err == 0.0 {
            return false;
        }
        if self.hi == 0.0 {
            return true;
        }
        let half_ulp_below = 0.5 * (self.hi - next_down_f64(self.hi));
        let half_ulp_above = if self.hi == f64::MAX {
            2.0_f64.powi(970)
        } else {
            0.5 * (next_up_f64(self.hi) - self.hi)
        };
        let up = next_up_f64(self.lo + self.err);
        let down = next_up_f64(self.err - self.lo);
        !up.is_finite() || !down.is_finite() || up >= half_ulp_above || down >= half_ulp_below
    }

    /// Exact ordering of the represented values `hi + lo`.
    #[inline]
    pub(crate) fn cmp_approx(&self, other: &Self) -> Ordering {
        self.hi
            .total_cmp(&other.hi)
            .then_with(|| self.lo.total_cmp(&other.lo))
    }

    /// Returns `Some(ord)` when `self` and `other` are provably ordered even
    /// accounting for their rigorous rounding error bounds, or `None` when
    /// their error intervals overlap and an exact path comparison is required.
    #[inline]
    pub(crate) fn cmp_certified(&self, other: &Self) -> Option<Ordering> {
        if self.err == 0.0 && other.err == 0.0 {
            return Some(self.cmp_approx(other));
        }
        let ord = self.cmp_approx(other);
        if ord == Ordering::Equal {
            return None;
        }
        let err_sum = next_up_f64(self.err + other.err);
        if !err_sum.is_finite() {
            return None;
        }
        let (big, small) = if ord == Ordering::Greater {
            (*self, *other)
        } else {
            (*other, *self)
        };
        let (s_hi, s_lo) = two_sum(big.hi, -small.hi);
        let lo_diff = next_down_f64(big.lo - small.lo);
        let gap = next_down_f64(s_hi + next_down_f64(s_lo + lo_diff));
        if gap > err_sum { Some(ord) } else { None }
    }

    /// Computes `self + w`, distinguishing certified overflow from uncertain
    /// overflow caused by accumulated double-double error bounds.
    #[inline]
    pub(crate) fn add_f64_checked(self, w: f64) -> DistAdd {
        debug_assert!(w.is_finite() && w >= 0.0);
        if w == 0.0 {
            return DistAdd::Finite(self);
        }
        if self.hi == 0.0 && self.lo == 0.0 && self.err == 0.0 {
            return DistAdd::Finite(Self::from_f64(w));
        }
        let (s, e) = two_sum(self.hi, w);
        if s.is_finite() {
            let (lo_sum, lo_err) = two_sum(self.lo, e);
            let (hi, lo) = two_sum(s, lo_sum);
            if hi.is_finite() {
                let err = combine_err(self.err, lo_err.abs());
                return DistAdd::Finite(Self { hi, lo, err });
            }
        }
        Self::add_scaled_terms_checked(&[self.hi, self.lo, w], self.err)
    }

    /// Computes `self + other`, distinguishing certified overflow from uncertain
    /// overflow caused by accumulated double-double error bounds.
    #[inline]
    pub(crate) fn add_dist_checked(self, other: Self) -> DistAdd {
        if other.hi == 0.0 && other.lo == 0.0 && other.err == 0.0 {
            return DistAdd::Finite(self);
        }
        if self.hi == 0.0 && self.lo == 0.0 && self.err == 0.0 {
            return DistAdd::Finite(other);
        }
        let (s, e) = two_sum(self.hi, other.hi);
        if s.is_finite() {
            let (l1, le1) = two_sum(self.lo, other.lo);
            let (l2, le2) = two_sum(l1, e);
            let (hi, lo) = two_sum(s, l2);
            if hi.is_finite() {
                let err = combine_err(
                    combine_err(self.err, other.err),
                    combine_err(le1.abs(), le2.abs()),
                );
                return DistAdd::Finite(Self { hi, lo, err });
            }
        }
        Self::add_scaled_terms_checked(
            &[self.hi, self.lo, other.hi, other.lo],
            combine_err(self.err, other.err),
        )
    }

    /// Conservative lower bound on `2 * exact(self)` as an `f64` threshold
    /// (may be `f64::INFINITY` when `2 * exact(self)` exceeds `f64::MAX`).
    #[inline]
    fn double_lower_bound_f64(&self) -> f64 {
        if self.lo >= 0.0 && self.err == 0.0 {
            2.0 * self.hi
        } else {
            let neg_margin = next_up_f64((self.err - self.lo).max(0.0));
            let lower = next_down_f64((self.hi - neg_margin).max(0.0));
            2.0 * lower
        }
    }

    #[cold]
    #[inline(never)]
    fn add_scaled_terms_checked(terms: &[f64], base_err: f64) -> DistAdd {
        let mut half = ExactPayoff::from_nonneg_f64(0.0);
        let mut odd_lsb_count = 0i128;
        for &t in terms {
            if t == 0.0 {
                continue;
            }
            let (h, bit) = signed_halve(t);
            odd_lsb_count += bit;
            if half.add_f64(h).is_err() {
                return if base_err == 0.0 {
                    DistAdd::CertifiedOverflow
                } else {
                    DistAdd::UncertainOverflow
                };
            }
        }
        let carry_units = odd_lsb_count / 2;
        let rem_bit = (odd_lsb_count % 2) as i8;
        if carry_units != 0 {
            let term = f64::from_bits(carry_units.unsigned_abs() as u64)
                * if carry_units < 0 { -1.0 } else { 1.0 };
            if half.add_f64(term).is_err() {
                return if base_err == 0.0 {
                    DistAdd::CertifiedOverflow
                } else {
                    DistAdd::UncertainOverflow
                };
            }
        }

        let half_rounded = half.to_rounded_nonneg_f64_with_tiny_sign(rem_bit);
        let hi = half_rounded * 2.0;
        if !hi.is_finite() {
            if base_err == 0.0 {
                return DistAdd::CertifiedOverflow;
            }
            if !base_err.is_finite() {
                return DistAdd::UncertainOverflow;
            }
            // Check whether the rigorous lower bound `nominal - base_err` still
            // overflows `f64::MAX`; if not, exact path reconstruction is needed.
            let (eb_h, eb_bit) = signed_halve(-base_err);
            let mut lower_half = half;
            if lower_half.add_f64(eb_h).is_err() {
                return DistAdd::UncertainOverflow;
            }
            let lower_bits = i128::from(rem_bit) + eb_bit;
            let lower_carry = lower_bits / 2;
            let lower_rem = (lower_bits % 2) as i8;
            if lower_carry != 0 {
                let term = f64::from_bits(lower_carry.unsigned_abs() as u64)
                    * if lower_carry < 0 { -1.0 } else { 1.0 };
                if lower_half.add_f64(term).is_err() {
                    return DistAdd::UncertainOverflow;
                }
            }
            if lower_half.leading_limb() <= 0.0 {
                return DistAdd::UncertainOverflow;
            }
            let lower_rounded = lower_half.to_rounded_nonneg_f64_with_tiny_sign(lower_rem);
            return if !(lower_rounded * 2.0).is_finite() {
                DistAdd::CertifiedOverflow
            } else {
                DistAdd::UncertainOverflow
            };
        }
        let (half_hi, half_lo, tail_err) = half.top_two_and_error();
        let adj_half_lo = if half_hi != half_rounded {
            (half_hi - half_rounded) + half_lo
        } else {
            half_lo
        };
        let lo = adj_half_lo * 2.0;
        let extra_err = if tail_err == 0.0 && rem_bit == 0 {
            0.0
        } else {
            let scaled_tail = next_up_f64(tail_err * 2.0);
            if rem_bit != 0 {
                combine_err(scaled_tail, f64::from_bits(1))
            } else {
                scaled_tail
            }
        };
        let err = combine_err(base_err, extra_err);
        DistAdd::Finite(Self { hi, lo, err })
    }
}

#[inline]
fn combine_err(base_err: f64, added_err: f64) -> f64 {
    if base_err == 0.0 && added_err == 0.0 {
        0.0
    } else {
        next_up_f64(base_err + added_err)
    }
}

/// Returns `true` when `err` cannot be proven strictly smaller than `0.25 * ulp(hi)`
/// (and `0.5 * ulp_below(hi)`).
///
/// Whenever this returns `false` for every reached vertex in a search:
/// - `|exact(v) - v.hi| < 0.75 * ulp(v.hi)` above `v.hi` and `< ulp_below(v.hi)` below `v.hi`,
/// - two heap keys with `a.hi_bits.abs_diff(b.hi_bits) >= 2` are provably ordered
///   by `a.hi_bits < b.hi_bits` without reading auxiliary `(lo, err)` state, and
/// - any neighbor relaxation with finite `approx = u.hi + w` satisfying
///   `approx.to_bits() > v.hi.to_bits().saturating_add(3)` is provably non-improving.
#[inline(always)]
fn is_large_err(hi: f64, err: f64) -> bool {
    if err == 0.0 {
        return false;
    }
    let hi_exp = hi.to_bits() >> 52;
    let err_exp = err.to_bits() >> 52;
    err_exp + 55 > hi_exp
}

/// Cold per-vertex auxiliary distance terms `(lo, err)` stored separately from
/// the hot `dist_hi` array so fast-path heap comparisons and non-improving edge
/// rejections never touch these cache lines.
#[derive(Clone, Copy, Debug, Default)]
struct DistAux {
    lo: f64,
    err: f64,
}

/// Compact 16-byte heap entry keeping the hot IEEE-754 `hi` bit pattern,
/// tie-breaking propagated source ID, and `u32` vertex ID L1-resident.
#[derive(Clone, Copy, Debug)]
struct HeapEntry {
    hi_bits: u64,
    src: u32,
    node: u32,
}

const _: () = assert!(std::mem::size_of::<HeapEntry>() == 16);

#[derive(Debug)]
struct CachedExactEntry {
    sum: NonnegExactSum,
    /// Memoized `sum.finish()` (`Some(Some(val))` when finite, `Some(None)` on overflow).
    rounded: Option<Option<f64>>,
}

/// Lazily allocated prefix memoization table for settled `NonnegExactSum` paths.
///
/// Allocates nothing on ordinary queries where `Dist` error bounds do not cross
/// rounding midpoints or overlap competing distances. When the exact fallback is
/// needed, caches every settled ancestor once in root-to-leaf order (sharing slots
/// across zero-cost extensions without cloning) so shared prefixes and dense exports
/// run in `O(n)` total work rather than `O(n^2)`.
#[derive(Debug, Default)]
struct ExactPrefixCache {
    slots: Option<EpochArray<u32>>,
    pool: Vec<CachedExactEntry>,
    walk_stack: Vec<(usize, f64)>,
    #[cfg(test)]
    predecessor_steps: usize,
}

impl ExactPrefixCache {
    #[inline(always)]
    fn reset(&mut self) {
        if !self.pool.is_empty() {
            if let Some(slots) = &mut self.slots {
                slots.reset();
            }
            self.pool.clear();
        }
        #[cfg(test)]
        {
            self.predecessor_steps = 0;
        }
    }

    #[inline]
    fn push_entry(&mut self, sum: NonnegExactSum, rounded: Option<Option<f64>>) -> u32 {
        let idx = self.pool.len();
        debug_assert!(idx <= u32::MAX as usize);
        self.pool.push(CachedExactEntry { sum, rounded });
        idx as u32
    }

    fn ensure_settled_slot(
        &mut self,
        num_nodes: usize,
        predecessor: &EpochArray<(usize, usize)>,
        settled: &EpochSet,
        costs: &[f64],
        settled_node: usize,
    ) -> u32 {
        debug_assert!(settled.contains(settled_node));
        if self.slots.is_none() {
            self.slots = Some(EpochArray::new(num_nodes));
        }
        if let Some(&slot) = self.slots.as_ref().unwrap().get(settled_node) {
            return slot;
        }

        self.walk_stack.clear();
        let mut cur = settled_node;
        let base_slot = loop {
            if let Some(&slot) = self.slots.as_ref().unwrap().get(cur) {
                break slot;
            }
            match predecessor.get(cur) {
                Some(&(parent, pred_edge)) => {
                    debug_assert!(settled.contains(parent));
                    #[cfg(test)]
                    {
                        self.predecessor_steps += 1;
                    }
                    self.walk_stack.push((cur, costs[pred_edge]));
                    cur = parent;
                }
                None => {
                    let zero_slot = self.push_entry(NonnegExactSum::new(), Some(Some(0.0)));
                    self.slots.as_mut().unwrap().set(cur, zero_slot);
                    break zero_slot;
                }
            }
        };

        let mut cur_slot = base_slot;
        while let Some((v, w)) = self.walk_stack.pop() {
            if w != 0.0 {
                let mut next_sum = self.pool[cur_slot as usize].sum.clone();
                next_sum.add(w);
                cur_slot = self.push_entry(next_sum, None);
            }
            self.slots.as_mut().unwrap().set(v, cur_slot);
        }
        cur_slot
    }

    fn settled_rounded(
        &mut self,
        num_nodes: usize,
        predecessor: &EpochArray<(usize, usize)>,
        settled: &EpochSet,
        costs: &[f64],
        settled_node: usize,
    ) -> Option<f64> {
        let slot = self.ensure_settled_slot(num_nodes, predecessor, settled, costs, settled_node);
        let entry = &mut self.pool[slot as usize];
        match entry.rounded {
            Some(res) => res,
            None => {
                let res = entry.sum.clone().finish();
                entry.rounded = Some(res);
                res
            }
        }
    }

    fn exact_sum_for_node(
        &mut self,
        num_nodes: usize,
        predecessor: &EpochArray<(usize, usize)>,
        settled: &EpochSet,
        costs: &[f64],
        node: usize,
    ) -> NonnegExactSum {
        if settled.contains(node) {
            let slot = self.ensure_settled_slot(num_nodes, predecessor, settled, costs, node);
            return self.pool[slot as usize].sum.clone();
        }
        match predecessor.get(node) {
            None => NonnegExactSum::new(),
            Some(&(parent, pred_edge)) => {
                #[cfg(test)]
                {
                    self.predecessor_steps += 1;
                }
                let p_slot =
                    self.ensure_settled_slot(num_nodes, predecessor, settled, costs, parent);
                let mut sum = self.pool[p_slot as usize].sum.clone();
                sum.add(costs[pred_edge]);
                sum
            }
        }
    }

    fn cmp_nodes_exact(
        &mut self,
        num_nodes: usize,
        predecessor: &EpochArray<(usize, usize)>,
        settled: &EpochSet,
        costs: &[f64],
        node_a: usize,
        node_b: usize,
    ) -> Ordering {
        let sum_a = self.exact_sum_for_node(num_nodes, predecessor, settled, costs, node_a);
        let sum_b = self.exact_sum_for_node(num_nodes, predecessor, settled, costs, node_b);
        sum_a.cmp_exact(&sum_b)
    }
}

/// Borrowed workspace context for resolving heap comparisons within 1 ULP (or
/// when `has_large_err` is set) via certified bounds and memoized exact sums.
struct HeapCmpCtx<'a> {
    num_nodes: usize,
    has_large_err: bool,
    dist_aux: &'a [DistAux],
    predecessor: &'a EpochArray<(usize, usize)>,
    settled: &'a EpochSet,
    costs: &'a [f64],
    exact_cache: &'a mut ExactPrefixCache,
}

/// Compact indexed binary min-heap keyed by exact path distance with
/// deterministic `(ExactPathCost(node), src, node)` total ordering.
///
/// Uses `0` as the absent sentinel in `positions` (`idx + 1` when present) so
/// untouched pages remain OS zero-pages and `clear` is `O(|heap|)`.
const HEAP_ABSENT: u32 = 0;

#[inline(always)]
fn heap_entry_less(a: HeapEntry, b: HeapEntry, ctx: &mut HeapCmpCtx<'_>) -> bool {
    if !ctx.has_large_err && a.hi_bits.abs_diff(b.hi_bits) >= 2 {
        return a.hi_bits < b.hi_bits;
    }
    heap_entry_less_slow(a, b, ctx)
}

#[cold]
#[inline(never)]
fn heap_entry_less_slow(a: HeapEntry, b: HeapEntry, ctx: &mut HeapCmpCtx<'_>) -> bool {
    let aux_a = ctx.dist_aux[a.node as usize];
    let aux_b = ctx.dist_aux[b.node as usize];
    let dist_a = Dist {
        hi: f64::from_bits(a.hi_bits),
        lo: aux_a.lo,
        err: aux_a.err,
    };
    let dist_b = Dist {
        hi: f64::from_bits(b.hi_bits),
        lo: aux_b.lo,
        err: aux_b.err,
    };
    let ord = match dist_a.cmp_certified(&dist_b) {
        Some(ord) => ord,
        None => ctx.exact_cache.cmp_nodes_exact(
            ctx.num_nodes,
            ctx.predecessor,
            ctx.settled,
            ctx.costs,
            a.node as usize,
            b.node as usize,
        ),
    };
    match ord {
        Ordering::Less => true,
        Ordering::Greater => false,
        Ordering::Equal => (a.src, a.node) < (b.src, b.node),
    }
}

#[derive(Debug)]
struct DistMinHeap {
    heap: Vec<HeapEntry>,
    positions: Vec<u32>,
}

impl DistMinHeap {
    /// Maximum number of vertices supported by 1-based `u32` heap positions and
    /// `u32` vertex IDs (`0..MAX_LEN`).
    pub(crate) const MAX_LEN: usize = u32::MAX as usize;

    #[inline]
    pub(crate) const fn check_capacity(num_nodes: usize) -> bool {
        num_nodes <= Self::MAX_LEN
    }

    fn with_capacities(heap_capacity: usize, id_capacity: usize) -> Self {
        Self {
            heap: Vec::with_capacity(heap_capacity),
            positions: vec![HEAP_ABSENT; id_capacity],
        }
    }

    #[inline]
    fn clear(&mut self) {
        for entry in &self.heap {
            self.positions[entry.node as usize] = HEAP_ABSENT;
        }
        self.heap.clear();
    }

    #[inline]
    fn pop_min(&mut self, ctx: &mut HeapCmpCtx<'_>) -> Option<(f64, usize)> {
        let min = self.heap.first().copied()?;
        self.positions[min.node as usize] = HEAP_ABSENT;
        let last = self.heap.pop().unwrap();
        if !self.heap.is_empty() {
            self.heap[0] = last;
            self.positions[last.node as usize] = 1;
            self.sift_down(0, ctx);
        }
        Some((f64::from_bits(min.hi_bits), min.node as usize))
    }

    #[inline]
    fn insert(&mut self, hi: f64, src: u32, id: usize, ctx: &mut HeapCmpCtx<'_>) {
        debug_assert!(id < self.positions.len(), "id {id} out of bounds");
        debug_assert!(id < Self::MAX_LEN, "id {id} exceeds u32 heap limit");
        debug_assert_eq!(self.positions[id], HEAP_ABSENT, "id {id} already in heap");
        let idx = self.heap.len();
        debug_assert!(idx < Self::MAX_LEN, "heap length exceeds u32 limit");
        let entry = HeapEntry {
            hi_bits: hi.to_bits(),
            src,
            node: id as u32,
        };
        self.heap.push(entry);
        self.positions[id] = (idx + 1) as u32;
        self.sift_up(idx, ctx);
    }

    /// Decreases the key of `id` (whose `dist_aux`, `src`, and/or `predecessor`
    /// must already reflect a strictly smaller `(ExactPathCost, src, node)` key)
    /// and restores the heap.
    #[inline]
    fn decrease_key(&mut self, new_hi: f64, new_src: u32, id: usize, ctx: &mut HeapCmpCtx<'_>) {
        let pos = self.positions[id];
        debug_assert_ne!(pos, HEAP_ABSENT, "id {id} not in heap");
        let idx = (pos - 1) as usize;
        self.heap[idx].hi_bits = new_hi.to_bits();
        self.heap[idx].src = new_src;
        self.sift_up(idx, ctx);
    }

    #[inline]
    fn sift_up(&mut self, mut idx: usize, ctx: &mut HeapCmpCtx<'_>) {
        let entry = self.heap[idx];
        while idx > 0 {
            let parent = (idx - 1) >> 1;
            let parent_entry = self.heap[parent];
            if heap_entry_less(entry, parent_entry, ctx) {
                self.heap[idx] = parent_entry;
                self.positions[parent_entry.node as usize] = (idx + 1) as u32;
                idx = parent;
            } else {
                break;
            }
        }
        self.heap[idx] = entry;
        self.positions[entry.node as usize] = (idx + 1) as u32;
    }

    #[inline]
    fn sift_down(&mut self, mut idx: usize, ctx: &mut HeapCmpCtx<'_>) {
        let len = self.heap.len();
        let entry = self.heap[idx];
        loop {
            let left = (idx << 1) + 1;
            if left >= len {
                break;
            }
            let right = left + 1;
            let best_child =
                if right < len && heap_entry_less(self.heap[right], self.heap[left], ctx) {
                    right
                } else {
                    left
                };
            let child_entry = self.heap[best_child];
            if heap_entry_less(child_entry, entry, ctx) {
                self.heap[idx] = child_entry;
                self.positions[child_entry.node as usize] = (idx + 1) as u32;
                idx = best_child;
            } else {
                break;
            }
        }
        self.heap[idx] = entry;
        self.positions[entry.node as usize] = (idx + 1) as u32;
    }
}

/// Validates that `num_nodes` fits within the `u32`-indexed Dijkstra heap limit
/// before allocating workspace buffers.
#[inline]
pub(crate) const fn validate_dijkstra_capacity(num_nodes: usize) -> Result<(), ShortestPathError> {
    if DistMinHeap::check_capacity(num_nodes) {
        Ok(())
    } else {
        Err(ShortestPathError::CapacityExceeded {
            requested: num_nodes,
            limit: DistMinHeap::MAX_LEN,
        })
    }
}

/// Error returned by shortest-path queries such as [`multi_source_distances`].
#[non_exhaustive]
#[derive(Debug, PartialEq)]
pub enum ShortestPathError {
    /// The graph has zero vertices.
    EmptyGraph,
    /// The `sources` slice was empty.
    EmptySources,
    /// A source vertex ID was outside `0..num_nodes`.
    SourceOutOfRange {
        /// Out-of-range source vertex ID.
        node: usize,
        /// Total number of vertices in the graph.
        num_nodes: usize,
    },
    /// A target vertex ID was outside `0..num_nodes`.
    TargetOutOfRange {
        /// Out-of-range target vertex ID.
        node: usize,
        /// Total number of vertices in the graph.
        num_nodes: usize,
    },
    /// The distance `cutoff` was negative, `NaN`, or infinite.
    InvalidCutoff {
        /// Invalid cutoff value.
        cutoff: f64,
    },
    /// A requested vertex is reachable only via paths whose exact length exceeds
    /// the finite `f64` rounding threshold (`> f64::MAX`).
    DistanceOverflow {
        /// Vertex whose shortest path overflowed `f64`.
        node: usize,
        /// Original graph edge index on which overflow was detected.
        edge_index: usize,
    },
    /// Graph vertex count exceeded the `u32`-indexed Dijkstra heap capacity limit.
    CapacityExceeded {
        /// Requested vertex count that exceeded `limit`.
        requested: usize,
        /// Maximum supported vertex count.
        limit: usize,
    },
    /// An edge-cost override slice length did not match `graph.num_edges()`.
    EdgeCostLengthMismatch {
        /// Expected edge count in the graph.
        num_edges: usize,
        /// Length of the provided edge-cost slice.
        num_costs: usize,
    },
    /// An overridden edge cost was negative, `NaN`, or infinite.
    InvalidEdgeCost {
        /// Edge index carrying the invalid cost.
        edge_index: usize,
        /// Invalid edge cost value.
        cost: f64,
    },
}

impl fmt::Display for ShortestPathError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyGraph => write!(formatter, "graph must contain at least one vertex"),
            Self::EmptySources => write!(formatter, "sources must contain at least one vertex"),
            Self::SourceOutOfRange { node, num_nodes } => {
                write!(
                    formatter,
                    "source vertex {node} is outside the range 0..{num_nodes}"
                )
            }
            Self::TargetOutOfRange { node, num_nodes } => {
                write!(
                    formatter,
                    "target vertex {node} is outside the range 0..{num_nodes}"
                )
            }
            Self::InvalidCutoff { cutoff } => write!(
                formatter,
                "distance cutoff {cutoff} must be finite and nonnegative"
            ),
            Self::DistanceOverflow { node, edge_index } => write!(
                formatter,
                "shortest-path distance to vertex {node} via edge {edge_index} exceeded finite f64 range"
            ),
            Self::CapacityExceeded { requested, limit } => write!(
                formatter,
                "dijkstra heap requested capacity {requested} exceeds supported limit {limit}"
            ),
            Self::EdgeCostLengthMismatch {
                num_edges,
                num_costs,
            } => write!(
                formatter,
                "received {num_costs} edge costs for {num_edges} edges"
            ),
            Self::InvalidEdgeCost { edge_index, cost } => write!(
                formatter,
                "edge {edge_index} has cost {cost}, which must be finite and nonnegative"
            ),
        }
    }
}

impl std::error::Error for ShortestPathError {}

/// Result of a multi-source shortest-path traversal over a [`Graph`].
///
/// # Behavioral Contracts
///
/// - **Indexing**: When queried without `targets`, entries correspond to
///   vertices `0..num_nodes`. When queried with `targets`, entries correspond
///   positionally to `targets`.
/// - **Unreachable sentinel**: Vertices that are unreachable (or strictly
///   beyond `cutoff`) have distance `f64::INFINITY`, `nearest_source(i) == None`,
///   and raw Voronoi label `usize::MAX` in [`Self::nearest_sources_raw`].
///   Reachable entries always have raw Voronoi labels in `0..num_nodes`.
#[derive(Debug, PartialEq)]
pub struct MultiSourceDistances {
    distances: Vec<f64>,
    nearest_sources: Vec<usize>,
}

impl MultiSourceDistances {
    /// Returns the number of distance entries (`num_nodes` or `targets.len()`).
    pub fn len(&self) -> usize {
        self.distances.len()
    }

    /// Returns `true` if there are no entries (for example, an empty `targets` slice).
    pub fn is_empty(&self) -> bool {
        self.distances.is_empty()
    }

    /// Shortest distances from the nearest source (`f64::INFINITY` if unreachable or beyond cutoff).
    pub fn distances(&self) -> &[f64] {
        &self.distances
    }

    /// Nearest source vertex ID (Voronoi center in `0..num_nodes`) for entry `index`,
    /// or `None` if unreachable or beyond `cutoff`.
    #[inline]
    pub fn nearest_source(&self, index: usize) -> Option<usize> {
        let src = self.nearest_sources[index];
        if src == NONE { None } else { Some(src) }
    }

    /// Raw slice of nearest-source vertex IDs (`0..num_nodes`), using `usize::MAX`
    /// as the sentinel for unreachable or cutoff-excluded entries.
    pub fn nearest_sources_raw(&self) -> &[usize] {
        &self.nearest_sources
    }
}

/// Computes shortest distances and nearest-source (Voronoi) labels from `sources`
/// across `graph`.
///
/// # Behavioral Contracts
///
/// - **Targets & early exit**: When `targets` is `Some(targets)`, exploration
///   terminates as soon as every distinct target is settled and returns entries
///   aligned with `targets` without allocating an `O(num_nodes)` result array.
/// - **Rounded-`f64` cutoff contract**: When `cutoff` is `Some(limit)` (finite
///   and `>= 0.0`), a vertex is included iff its correctly rounded IEEE-754
///   `f64` shortest-path distance is `<= limit`. Vertices whose correctly
///   rounded distance exceeds `limit` report `f64::INFINITY` and `None` (and
///   never trigger [`ShortestPathError::DistanceOverflow`]). Because
///   round-to-nearest-even is monotone on nonnegative sums, passing a returned
///   finite distance back as `cutoff` always includes that vertex without
///   requiring an arbitrary tolerance.
/// - **Exact ordering, rounding & overflow**: Tentative path lengths use
///   normalized double-double arithmetic with certified error bounds and exact
///   predecessor-chain comparison whenever intervals overlap, ensuring exact
///   shortest-path ordering and nearest-source selection across arbitrary
///   weight scale separations. Exported `f64` distances are correctly rounded
///   to nearest-even. Equal-distance ties break deterministically by smaller
///   source ID (never overwriting an original source's own `0.0` ownership).
///   Finite shortest paths up to `f64::MAX` succeed;
///   [`ShortestPathError::DistanceOverflow`] is returned when `cutoff` is
///   `None` and a requested vertex is reachable only via paths exceeding the
///   finite `f64` rounding threshold.
///
/// # Examples
///
/// ```
/// use steinerx::{Graph, multi_source_distances};
///
/// let graph = Graph::new(
///     4,
///     vec![[0, 1], [1, 2], [2, 3]],
///     vec![1.0, 2.0, 1.0],
/// )?;
/// let res = multi_source_distances(&graph, &[0, 3], None, None)?;
/// assert_eq!(res.distances(), &[0.0, 1.0, 1.0, 0.0]);
/// assert_eq!(res.nearest_source(1), Some(0));
/// assert_eq!(res.nearest_source(2), Some(3));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn multi_source_distances(
    graph: &Graph,
    sources: &[usize],
    targets: Option<&[usize]>,
    cutoff: Option<f64>,
) -> Result<MultiSourceDistances, ShortestPathError> {
    multi_source_distances_with_adjacency(graph, sources, targets, cutoff)
}

/// Computes multi-source shortest-path distances and Voronoi nearest-source
/// labels on a directed [`DiGraph`].
///
/// - With [`Orientation::Out`], computes shortest directed path distances
///   `dist(sources -> v)` and assigns each reachable vertex `v` to the closest
///   source `s in sources` that can reach `v`.
/// - With [`Orientation::In`], traverses arcs in reverse to compute shortest
///   directed path distances `dist(v -> sources)` and assigns each vertex `v`
///   to the closest target/sink `s in sources` reachable from `v`.
///
/// Shares the exact same `targets`, `cutoff`, overflow, and deterministic
/// tie-breaking contracts as [`multi_source_distances`].
///
/// # Examples
///
/// ```
/// use steinerx::{DiGraph, Orientation, directed_multi_source_distances};
///
/// let digraph = DiGraph::new(
///     4,
///     vec![[0, 1], [1, 2], [2, 3]],
///     vec![1.0, 2.0, 1.5],
/// )?;
/// let out = directed_multi_source_distances(&digraph, &[0], None, None, Orientation::Out)?;
/// assert_eq!(out.distances(), &[0.0, 1.0, 3.0, 4.5]);
///
/// let rev = directed_multi_source_distances(&digraph, &[3], None, None, Orientation::In)?;
/// assert_eq!(rev.distances(), &[4.5, 3.5, 1.5, 0.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn directed_multi_source_distances(
    graph: &DiGraph,
    sources: &[usize],
    targets: Option<&[usize]>,
    cutoff: Option<f64>,
    orientation: Orientation,
) -> Result<MultiSourceDistances, ShortestPathError> {
    match orientation {
        Orientation::Out => {
            multi_source_distances_with_adjacency(&graph.out_view(), sources, targets, cutoff)
        }
        Orientation::In => {
            multi_source_distances_with_adjacency(&graph.in_view(), sources, targets, cutoff)
        }
    }
}

fn multi_source_distances_with_adjacency<A: Adjacency>(
    graph: &A,
    sources: &[usize],
    targets: Option<&[usize]>,
    cutoff: Option<f64>,
) -> Result<MultiSourceDistances, ShortestPathError> {
    let mut workspace = DijkstraWorkspace::try_new(graph.num_nodes())?;
    workspace.search(graph, sources, targets, cutoff, true)?;
    let costs = graph.edge_costs();
    Ok(match targets {
        Some(tgts) => workspace.export_for_targets(tgts, costs),
        None => workspace.export_dense(costs),
    })
}

/// Static-dispatch observer for incremental settled-to-settled Voronoi boundary
/// discovery and early termination in [`DijkstraWorkspace::search_voronoi_early`].
pub(crate) trait VoronoiEarlyObserver {
    /// Invoked with a conservative lower bound `threshold <= 2 * dist_u` before
    /// settling the next heap vertex (and with `0.0` after expanding all sources).
    /// Return `true` to stop exploration immediately.
    fn on_threshold(&mut self, threshold: f64) -> bool;

    /// Invoked once for each finite settled-to-settled edge crossing two
    /// distinct Voronoi regions `(src_u, src_v)`.
    fn on_settled_bridge(&mut self, weight: Dist, edge_index: usize, src_u: usize, src_v: usize);
}

/// Result of a targeted bidirectional Voronoi search between two distinct terminals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TwoTerminalSearch {
    /// Optimal bridge edge connecting the two settled Voronoi trees.
    Connected { edge_index: usize },
    /// No finite path connects the two terminals. If `saw_overflow` is `true`,
    /// an overflowing edge was encountered and the caller should check unweighted
    /// connectivity to distinguish overflow from true disconnection.
    NoFinitePath { saw_overflow: bool },
}

struct TwoTerminalState {
    b: usize,
    /// Number of vertices currently in the heap owned by `a` (`[0]`) and `b` (`[1]`).
    in_queue: [usize; 2],
    best: Option<(Dist, usize)>,
    saw_cross_frontier: bool,
    saw_overflow: bool,
}

impl TwoTerminalState {
    /// Returns `true` when either side has exhausted its entire finite-reachable
    /// component without encountering an overflow or meeting the opposite frontier.
    #[inline]
    fn can_stop_disconnected(&self) -> bool {
        self.best.is_none()
            && !self.saw_cross_frontier
            && !self.saw_overflow
            && (self.in_queue[0] == 0 || self.in_queue[1] == 0)
    }
}

/// Result of evaluating a candidate relaxation `u --edge_index--> v` against
/// `v`'s current tentative distance and optional cutoff.
#[derive(Clone, Copy, Debug)]
enum CandidateEval {
    /// `v` had no finite tentative path yet; insert `cand`.
    New(Dist),
    /// `cand` strictly improves `v`'s exact tentative distance.
    Improved(Dist),
    /// `cand` equals `v`'s exact tentative distance (with `cur_hi`).
    Tied { cur_hi: f64 },
    /// Candidate is strictly worse than `v`'s current path or exceeds `cutoff`.
    Worse,
    /// Candidate path exact length exceeds the finite `f64` rounding threshold.
    Overflow,
}

/// Reusable generation-stamped workspace for repeated multi-source Dijkstra queries.
///
/// Preserves OS `calloc` zero-pages for untouched vertices so bounded or
/// early-stopped queries scale with the explored neighborhood rather than `O(n)`.
#[derive(Debug)]
pub(crate) struct DijkstraWorkspace {
    num_nodes: usize,
    dist_hi: EpochArray<f64>,
    dist_aux: Vec<DistAux>,
    prop_source: Vec<u32>,
    has_large_err: bool,
    nearest_source: EpochArray<usize>,
    predecessor: EpochArray<(usize, usize)>,
    settled: EpochSet,
    targets_remaining: EpochSet,
    overflow_reached: EpochSet,
    overflow_nodes: Vec<(usize, usize)>,
    overflow_visited: EpochSet,
    overflow_queue: Vec<(usize, usize)>,
    queue: DistMinHeap,
    settled_nodes: Vec<usize>,
    exact_cache: ExactPrefixCache,
}

impl DijkstraWorkspace {
    pub(crate) fn try_new(num_nodes: usize) -> Result<Self, ShortestPathError> {
        validate_dijkstra_capacity(num_nodes)?;
        Ok(Self {
            num_nodes,
            dist_hi: EpochArray::new(num_nodes),
            dist_aux: vec![DistAux::default(); num_nodes],
            prop_source: vec![0; num_nodes],
            has_large_err: false,
            nearest_source: EpochArray::new(num_nodes),
            predecessor: EpochArray::new(num_nodes),
            settled: EpochSet::new(num_nodes),
            targets_remaining: EpochSet::new(num_nodes),
            overflow_reached: EpochSet::new(num_nodes),
            overflow_nodes: Vec::new(),
            overflow_visited: EpochSet::new(num_nodes),
            overflow_queue: Vec::new(),
            queue: DistMinHeap::with_capacities(0, num_nodes),
            settled_nodes: Vec::new(),
            exact_cache: ExactPrefixCache::default(),
        })
    }

    #[cfg(test)]
    pub(crate) fn new(num_nodes: usize) -> Self {
        Self::try_new(num_nodes).expect("test graph fits Dijkstra workspace capacity")
    }

    #[inline]
    fn reset_core(&mut self) {
        self.dist_hi.reset();
        self.has_large_err = false;
        self.nearest_source.reset();
        self.predecessor.reset();
        self.settled.reset();
        self.queue.clear();
        self.settled_nodes.clear();
        self.exact_cache.reset();
    }

    #[inline(always)]
    fn get_dist(&self, node: usize) -> Dist {
        let hi = self.dist_hi.get_or_default(node);
        let aux = self.dist_aux[node];
        Dist {
            hi,
            lo: aux.lo,
            err: aux.err,
        }
    }

    #[inline(always)]
    fn set_dist(&mut self, node: usize, dist: Dist) {
        self.dist_hi.set(node, dist.hi);
        self.dist_aux[node] = DistAux {
            lo: dist.lo,
            err: dist.err,
        };
        if is_large_err(dist.hi, dist.err) {
            self.has_large_err = true;
        }
    }

    #[inline(always)]
    fn queue_pop_min(&mut self, costs: &[f64]) -> Option<(Dist, usize)> {
        let mut ctx = HeapCmpCtx {
            num_nodes: self.num_nodes,
            has_large_err: self.has_large_err,
            dist_aux: &self.dist_aux,
            predecessor: &self.predecessor,
            settled: &self.settled,
            costs,
            exact_cache: &mut self.exact_cache,
        };
        let (hi, node) = self.queue.pop_min(&mut ctx)?;
        let aux = self.dist_aux[node];
        Some((
            Dist {
                hi,
                lo: aux.lo,
                err: aux.err,
            },
            node,
        ))
    }

    #[inline(always)]
    fn queue_insert(&mut self, hi: f64, src: u32, node: usize, costs: &[f64]) {
        let mut ctx = HeapCmpCtx {
            num_nodes: self.num_nodes,
            has_large_err: self.has_large_err,
            dist_aux: &self.dist_aux,
            predecessor: &self.predecessor,
            settled: &self.settled,
            costs,
            exact_cache: &mut self.exact_cache,
        };
        self.queue.insert(hi, src, node, &mut ctx);
    }

    #[inline(always)]
    fn queue_decrease_key(&mut self, new_hi: f64, new_src: u32, node: usize, costs: &[f64]) {
        let mut ctx = HeapCmpCtx {
            num_nodes: self.num_nodes,
            has_large_err: self.has_large_err,
            dist_aux: &self.dist_aux,
            predecessor: &self.predecessor,
            settled: &self.settled,
            costs,
            exact_cache: &mut self.exact_cache,
        };
        self.queue.decrease_key(new_hi, new_src, node, &mut ctx);
    }

    fn validate_search_inputs(
        &self,
        sources: &[usize],
        targets: Option<&[usize]>,
        cutoff: Option<f64>,
    ) -> Result<(), ShortestPathError> {
        let num_nodes = self.num_nodes;
        validate_dijkstra_capacity(num_nodes)?;
        if num_nodes == 0 {
            return Err(ShortestPathError::EmptyGraph);
        }
        if sources.is_empty() {
            return Err(ShortestPathError::EmptySources);
        }
        if let Some(limit) = cutoff.filter(|limit| !limit.is_finite() || *limit < 0.0) {
            return Err(ShortestPathError::InvalidCutoff { cutoff: limit });
        }
        for &s in sources {
            if s >= num_nodes {
                return Err(ShortestPathError::SourceOutOfRange { node: s, num_nodes });
            }
        }
        if let Some(tgts) = targets {
            for &t in tgts {
                if t >= num_nodes {
                    return Err(ShortestPathError::TargetOutOfRange { node: t, num_nodes });
                }
            }
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn compute_bridge_weight(
        &self,
        graph: &Graph,
        costs: &[f64],
        u: usize,
        dist_u: Dist,
        v: usize,
        edge_index: usize,
    ) -> Option<Dist> {
        let edge_cost = costs[edge_index];
        let dist_v = self.get_dist(v);
        let (d_lo, d_hi) = if u < v {
            (dist_u, dist_v)
        } else {
            (dist_v, dist_u)
        };
        match d_lo.add_f64_checked(edge_cost) {
            DistAdd::Finite(mid) => match mid.add_dist_checked(d_hi) {
                DistAdd::Finite(total) if !total.may_overflow() => Some(total),
                DistAdd::Finite(_) | DistAdd::UncertainOverflow => {
                    self.exact_bridge_dist(graph, costs, edge_index)
                }
                DistAdd::CertifiedOverflow => None,
            },
            DistAdd::UncertainOverflow => self.exact_bridge_dist(graph, costs, edge_index),
            DistAdd::CertifiedOverflow => None,
        }
    }

    #[cold]
    #[inline(never)]
    fn exact_bridge_dist(&self, graph: &Graph, costs: &[f64], bridge_edge: usize) -> Option<Dist> {
        let sum = self.exact_bridge_sum(graph, costs, bridge_edge);
        Dist::from_exact_sum(&sum)
    }

    /// Evaluates `dist_u + costs[edge_index]`, falling back to exact path
    /// reconstruction whenever error bounds leave finiteness near `f64::MAX`
    /// uncertain (in either direction).
    #[inline]
    fn eval_candidate_dist(
        &mut self,
        costs: &[f64],
        u: usize,
        dist_u: Dist,
        edge_index: usize,
    ) -> Option<Dist> {
        match dist_u.add_f64_checked(costs[edge_index]) {
            DistAdd::Finite(cand) if !cand.may_overflow() => Some(cand),
            DistAdd::Finite(_) | DistAdd::UncertainOverflow => {
                self.exact_candidate_dist(costs, u, edge_index)
            }
            DistAdd::CertifiedOverflow => None,
        }
    }

    #[cold]
    #[inline(never)]
    fn exact_candidate_dist(&mut self, costs: &[f64], u: usize, edge_index: usize) -> Option<Dist> {
        let mut sum = self.exact_path_sum(costs, u);
        sum.add(costs[edge_index]);
        Dist::from_exact_sum(&sum)
    }

    /// Shared candidate relaxation decision for `u --edge_index--> v` across
    /// `search`, `relax_voronoi_early_settled`, and `relax_two_terminal_settled`.
    #[inline(always)]
    fn evaluate_relaxation(
        &mut self,
        costs: &[f64],
        u: usize,
        dist_u: Dist,
        v: usize,
        edge_index: usize,
        cutoff: Option<f64>,
    ) -> CandidateEval {
        let w = costs[edge_index];
        let existing_v_hi = self.dist_hi.get(v).copied();
        if let Some(v_hi) = existing_v_hi {
            if !self.has_large_err {
                let approx = dist_u.hi + w;
                if approx.is_finite() && approx.to_bits() > v_hi.to_bits().saturating_add(3) {
                    return CandidateEval::Worse;
                }
            }
        }

        let Some(cand) = self.eval_candidate_dist(costs, u, dist_u, edge_index) else {
            return CandidateEval::Overflow;
        };
        if let Some(limit) = cutoff {
            if self.rounded_cand_exceeds_cutoff(costs, u, edge_index, cand, limit) {
                return CandidateEval::Worse;
            }
        }

        match existing_v_hi {
            None => CandidateEval::New(cand),
            Some(v_hi) => {
                let v_aux = self.dist_aux[v];
                let cur_dist = Dist {
                    hi: v_hi,
                    lo: v_aux.lo,
                    err: v_aux.err,
                };
                match self.compare_candidate_dist(costs, u, edge_index, cand, v, cur_dist) {
                    Ordering::Less => CandidateEval::Improved(cand),
                    Ordering::Equal => CandidateEval::Tied { cur_hi: v_hi },
                    Ordering::Greater => CandidateEval::Worse,
                }
            }
        }
    }

    #[inline]
    fn is_better_tie(&self, v: usize, src_u: usize, cur_src: usize, edge_index: usize) -> bool {
        if src_u != cur_src {
            src_u < cur_src
        } else {
            edge_index < self.predecessor.get_or_default(v).1
        }
    }

    #[inline]
    fn compare_candidate_dist(
        &mut self,
        costs: &[f64],
        u: usize,
        edge_index: usize,
        cand: Dist,
        v: usize,
        cur_dist: Dist,
    ) -> Ordering {
        if let Some(ord) = cand.cmp_certified(&cur_dist) {
            return ord;
        }
        self.compare_candidate_exact(costs, u, edge_index, v)
    }

    #[cold]
    #[inline(never)]
    fn compare_candidate_exact(
        &mut self,
        costs: &[f64],
        u: usize,
        edge_index: usize,
        v: usize,
    ) -> Ordering {
        let mut cand_sum = self.exact_path_sum(costs, u);
        cand_sum.add(costs[edge_index]);
        let cur_sum = self.exact_path_sum(costs, v);
        cand_sum.cmp_exact(&cur_sum)
    }

    #[cold]
    #[inline(never)]
    fn exact_path_sum(&mut self, costs: &[f64], node: usize) -> NonnegExactSum {
        self.exact_cache.exact_sum_for_node(
            self.num_nodes,
            &self.predecessor,
            &self.settled,
            costs,
            node,
        )
    }

    /// Evaluates whether the correctly rounded `f64` distance of settled/popped
    /// vertex `u` strictly exceeds `limit`.
    #[inline]
    fn rounded_dist_exceeds_cutoff(
        &mut self,
        costs: &[f64],
        u: usize,
        dist_u: Dist,
        limit: f64,
    ) -> bool {
        if !dist_u.may_cross_rounding_midpoint() {
            return dist_u.hi > limit;
        }
        self.rounded_dist_exceeds_cutoff_exact(costs, u, limit)
    }

    #[cold]
    #[inline(never)]
    fn rounded_dist_exceeds_cutoff_exact(&mut self, costs: &[f64], u: usize, limit: f64) -> bool {
        self.exact_path_sum(costs, u)
            .finish()
            .is_none_or(|rounded| rounded > limit)
    }

    /// Evaluates whether the correctly rounded `f64` distance of candidate path
    /// `u --edge_index--> v` strictly exceeds `limit`.
    #[inline]
    fn rounded_cand_exceeds_cutoff(
        &mut self,
        costs: &[f64],
        u: usize,
        edge_index: usize,
        cand: Dist,
        limit: f64,
    ) -> bool {
        if !cand.may_cross_rounding_midpoint() {
            return cand.hi > limit;
        }
        self.rounded_cand_exceeds_cutoff_exact(costs, u, edge_index, limit)
    }

    #[cold]
    #[inline(never)]
    fn rounded_cand_exceeds_cutoff_exact(
        &mut self,
        costs: &[f64],
        u: usize,
        edge_index: usize,
        limit: f64,
    ) -> bool {
        let mut sum = self.exact_path_sum(costs, u);
        sum.add(costs[edge_index]);
        sum.finish().is_none_or(|rounded| rounded > limit)
    }

    #[cold]
    #[inline(never)]
    fn exact_bridge_sum(&self, graph: &Graph, costs: &[f64], bridge_edge: usize) -> NonnegExactSum {
        let [u, v] = graph.endpoints()[bridge_edge];
        let mut sum = NonnegExactSum::new();
        sum.add(costs[bridge_edge]);
        for mut cur in [u, v] {
            while let Some(&(parent, pred_edge)) = self.predecessor.get(cur) {
                sum.add(costs[pred_edge]);
                cur = parent;
            }
        }
        sum
    }

    #[inline]
    fn compare_two_terminal_bridge(
        &self,
        graph: &Graph,
        costs: &[f64],
        weight: Dist,
        edge_index: usize,
        best_w: Dist,
        best_e: usize,
    ) -> Ordering {
        let ord = match weight.cmp_certified(&best_w) {
            Some(ord) => ord,
            None => {
                let cand_sum = self.exact_bridge_sum(graph, costs, edge_index);
                let best_sum = self.exact_bridge_sum(graph, costs, best_e);
                cand_sum.cmp_exact(&best_sum)
            }
        };
        ord.then_with(|| edge_index.cmp(&best_e))
    }

    /// Returns `true` iff `2 * exact(u) >= exact(best_bridge)` is guaranteed
    /// (either certifiably from double-double bounds or via exact predecessor sums).
    #[inline]
    fn can_stop_two_terminal(
        &self,
        graph: &Graph,
        costs: &[f64],
        dist_u: Dist,
        u: usize,
        best_w: Dist,
        best_e: usize,
    ) -> bool {
        match dist_u.add_dist_checked(dist_u) {
            DistAdd::Finite(doubled) => match doubled.cmp_certified(&best_w) {
                Some(Ordering::Greater | Ordering::Equal) => true,
                Some(Ordering::Less) => false,
                None => self.double_exact_ge_bridge(graph, costs, u, best_e),
            },
            DistAdd::CertifiedOverflow => true,
            DistAdd::UncertainOverflow => self.double_exact_ge_bridge(graph, costs, u, best_e),
        }
    }

    #[cold]
    #[inline(never)]
    fn double_exact_ge_bridge(
        &self,
        graph: &Graph,
        costs: &[f64],
        u: usize,
        best_e: usize,
    ) -> bool {
        let mut doubled = NonnegExactSum::new();
        let mut cur = u;
        while let Some(&(parent, pred_edge)) = self.predecessor.get(cur) {
            let c = costs[pred_edge];
            doubled.add(c);
            doubled.add(c);
            cur = parent;
        }
        let best_sum = self.exact_bridge_sum(graph, costs, best_e);
        doubled.cmp_exact(&best_sum) != Ordering::Less
    }

    /// Runs multi-source Dijkstra from `sources`.
    ///
    /// - Always records generation-stamped `(parent_node, edge_index)` predecessors
    ///   so uncertain relaxations, heap comparisons, rounded cutoff checks, and
    ///   near-midpoint `f64` exports resolve via exact path sums.
    /// - When `targets` is `Some`, terminates as soon as every distinct target is settled.
    /// - When `cutoff` is `Some(limit)`, ignores paths whose correctly rounded `f64`
    ///   length exceeds `limit` (including overflowing paths).
    /// - When `fail_on_unsettled_overflow` is `true` and `cutoff` is `None`, returns
    ///   [`ShortestPathError::DistanceOverflow`] if any requested vertex (any reachable
    ///   vertex when `targets` is `None`, or any target when `targets` is `Some`) is
    ///   reachable exclusively via overflowing paths. Overflowing alternative paths to
    ///   vertices that have a finite shortest path are ignored.
    pub(crate) fn search<A: Adjacency>(
        &mut self,
        graph: &A,
        sources: &[usize],
        targets: Option<&[usize]>,
        cutoff: Option<f64>,
        fail_on_unsettled_overflow: bool,
    ) -> Result<(), ShortestPathError> {
        self.search_with_source_tie_break(
            graph,
            sources,
            targets,
            cutoff,
            fail_on_unsettled_overflow,
            fail_on_unsettled_overflow,
        )
    }

    /// Variant of [`Self::search`] that separates overflow error reporting
    /// (`fail_on_unsettled_overflow`) from cross-source zero-cost tie-breaking
    /// (`tie_break_sources`).
    pub(crate) fn search_with_source_tie_break<A: Adjacency>(
        &mut self,
        graph: &A,
        sources: &[usize],
        targets: Option<&[usize]>,
        cutoff: Option<f64>,
        fail_on_unsettled_overflow: bool,
        tie_break_sources: bool,
    ) -> Result<(), ShortestPathError> {
        debug_assert_eq!(graph.num_nodes(), self.num_nodes);
        self.validate_search_inputs(sources, targets, cutoff)?;

        self.reset_core();
        self.overflow_reached.reset();
        self.overflow_nodes.clear();

        let mut remaining_targets = 0usize;
        if let Some(tgts) = targets {
            self.targets_remaining.reset();
            for &t in tgts {
                if self.targets_remaining.insert(t) {
                    remaining_targets += 1;
                }
            }
            if remaining_targets == 0 {
                return Ok(());
            }
        }

        let costs = graph.edge_costs();

        let heap_src_mask = if tie_break_sources { u32::MAX } else { 0 };

        for &s in sources {
            if self.dist_hi.try_insert(s, 0.0) {
                self.dist_aux[s] = DistAux::default();
                self.nearest_source.set(s, s);
                self.prop_source[s] = s as u32;
                self.queue_insert(0.0, (s as u32) & heap_src_mask, s, costs);
            }
        }

        while let Some((dist_u, u)) = self.queue_pop_min(costs) {
            if let Some(limit) = cutoff {
                if self.rounded_dist_exceeds_cutoff(costs, u, dist_u, limit) {
                    break;
                }
            }
            self.settled.mark(u);
            self.settled_nodes.push(u);

            if targets.is_some() && self.targets_remaining.contains(u) {
                remaining_targets -= 1;
                if remaining_targets == 0 {
                    break;
                }
            }

            let prop_src_u = self.prop_source[u] as usize;
            let prop_src_u32 = prop_src_u as u32;
            let heap_src_u32 = prop_src_u32 & heap_src_mask;
            graph.for_each_incident(u, |edge_index, v| {
                if self.settled.contains(v) {
                    return;
                }
                match self.evaluate_relaxation(costs, u, dist_u, v, edge_index, cutoff) {
                    CandidateEval::New(cand) => {
                        self.set_dist(v, cand);
                        self.nearest_source.set(v, prop_src_u);
                        self.prop_source[v] = prop_src_u32;
                        self.predecessor.set(v, (u, edge_index));
                        self.queue_insert(cand.hi, heap_src_u32, v, costs);
                    }
                    CandidateEval::Improved(cand) => {
                        self.set_dist(v, cand);
                        self.nearest_source.set(v, prop_src_u);
                        self.prop_source[v] = prop_src_u32;
                        self.predecessor.set(v, (u, edge_index));
                        self.queue_decrease_key(cand.hi, heap_src_u32, v, costs);
                    }
                    CandidateEval::Tied { cur_hi } => {
                        let cur_prop = self.prop_source[v] as usize;
                        let cur_nearest = self.nearest_source.get_or_default(v);
                        let is_original_source = cur_nearest == v;
                        if prop_src_u < cur_prop && (!is_original_source || tie_break_sources) {
                            self.prop_source[v] = prop_src_u32;
                            if !is_original_source {
                                self.nearest_source.set(v, prop_src_u);
                                self.predecessor.set(v, (u, edge_index));
                            }
                            if heap_src_mask != 0 {
                                self.queue_decrease_key(cur_hi, heap_src_u32, v, costs);
                            }
                        } else if prop_src_u == cur_prop
                            && !is_original_source
                            && edge_index < self.predecessor.get_or_default(v).1
                        {
                            self.predecessor.set(v, (u, edge_index));
                        }
                    }
                    CandidateEval::Overflow => {
                        // An overflowing path always exceeds any finite cutoff; when unbounded,
                        // defer reporting unless `v` (or a downstream target) has no finite path.
                        if cutoff.is_none() && self.overflow_reached.insert(v) {
                            self.overflow_nodes.push((v, edge_index));
                        }
                    }
                    CandidateEval::Worse => {}
                }
            });
        }

        if fail_on_unsettled_overflow && cutoff.is_none() && !self.overflow_nodes.is_empty() {
            if targets.is_none() {
                for &(node, edge_index) in &self.overflow_nodes {
                    if !self.settled.contains(node) {
                        return Err(ShortestPathError::DistanceOverflow { node, edge_index });
                    }
                }
            } else if remaining_targets > 0 {
                self.check_overflow_reaches_target(graph)?;
            }
        }

        Ok(())
    }

    /// Runs balanced bidirectional Voronoi Dijkstra between two distinct vertices
    /// `s` and `t`, terminating early once `2 * dist_u >= best_weight` or once
    /// either side exhausts its finite-reachable component without meeting the
    /// other frontier.
    ///
    /// Canonicalizes `(min(s, t), max(s, t))` so results are deterministic and
    /// independent of terminal ordering. Only boundary edges whose endpoints are
    /// both settled are accepted, guaranteeing finalized, vertex-disjoint
    /// predecessor trees for path reconstruction.
    pub(crate) fn search_two_terminal(
        &mut self,
        graph: &Graph,
        costs: &[f64],
        s: usize,
        t: usize,
    ) -> TwoTerminalSearch {
        debug_assert_eq!(graph.num_nodes(), self.num_nodes);
        debug_assert_eq!(costs.len(), graph.num_edges());
        debug_assert!(s < self.num_nodes && t < self.num_nodes && s != t);

        let (a, b) = if s < t { (s, t) } else { (t, s) };

        self.reset_core();

        for src in [a, b] {
            self.set_dist(src, Dist::ZERO);
            self.nearest_source.set(src, src);
            self.settled.mark(src);
            self.settled_nodes.push(src);
        }

        let mut state = TwoTerminalState {
            b,
            in_queue: [0, 0],
            best: None,
            saw_cross_frontier: false,
            saw_overflow: false,
        };

        // Expand both sources at distance 0 before entering the heap loop so
        // zero-cost neighbors of `a` with smaller IDs cannot starve `b`, and
        // direct (a, b) bridges are discovered immediately.
        self.relax_two_terminal_settled(graph, costs, a, Dist::ZERO, a, &mut state);
        self.relax_two_terminal_settled(graph, costs, b, Dist::ZERO, b, &mut state);

        if !state.can_stop_disconnected() {
            while let Some((dist_u, u)) = self.queue_pop_min(costs) {
                // Proof of soundness: any simple a-to-b path not already containing a
                // settled-to-settled cross-Voronoi edge has two edge-disjoint subpaths
                // from `a` and `b` reaching unsettled frontier vertices whose tentative
                // exact distances are at least `exact(u)`, so its total length is >= 2 * exact(u).
                if state.best.is_some_and(|(best_w, best_e)| {
                    self.can_stop_two_terminal(graph, costs, dist_u, u, best_w, best_e)
                }) {
                    break;
                }

                self.settled.mark(u);
                self.settled_nodes.push(u);

                let src_u = self.nearest_source.get_or_default(u);
                let side_u = usize::from(src_u == b);
                state.in_queue[side_u] -= 1;

                self.relax_two_terminal_settled(graph, costs, u, dist_u, src_u, &mut state);

                if state.can_stop_disconnected() {
                    break;
                }
            }
        }

        match state.best {
            Some((_, edge_index)) => TwoTerminalSearch::Connected { edge_index },
            None => TwoTerminalSearch::NoFinitePath {
                saw_overflow: state.saw_overflow,
            },
        }
    }

    /// Runs multi-source Voronoi Dijkstra from `unique_sources` (non-empty,
    /// distinct, sorted ascending, in range) with incremental settled-to-settled
    /// cross-Voronoi boundary discovery and observer-controlled early termination.
    ///
    /// - Expands all sources at distance `0.0` before entering the heap loop,
    ///   then invokes `observer.on_threshold(0.0)`.
    /// - Before settling each subsequent `(dist_u, u)`, invokes
    ///   `observer.on_threshold(threshold)` with a conservative lower bound
    ///   `threshold <= 2 * dist_u`. Because every undiscovered cross-Voronoi
    ///   boundary edge has contracted weight `>= 2 * dist_u`, returning `true`
    ///   stops exploration immediately once the caller's MST is provably complete.
    /// - Returns `true` if any relaxation or boundary weight overflowed `f64`.
    pub(crate) fn search_voronoi_early<O: VoronoiEarlyObserver>(
        &mut self,
        graph: &Graph,
        costs: &[f64],
        unique_sources: &[usize],
        observer: &mut O,
    ) -> bool {
        debug_assert_eq!(graph.num_nodes(), self.num_nodes);
        debug_assert_eq!(costs.len(), graph.num_edges());
        debug_assert!(!unique_sources.is_empty());
        debug_assert!(unique_sources.windows(2).all(|w| w[0] < w[1]));

        self.reset_core();

        for &s in unique_sources {
            self.set_dist(s, Dist::ZERO);
            self.nearest_source.set(s, s);
            self.settled.mark(s);
            self.settled_nodes.push(s);
        }

        let mut saw_overflow = false;
        for &s in unique_sources {
            self.relax_voronoi_early_settled(
                graph,
                costs,
                s,
                Dist::ZERO,
                s,
                true,
                &mut saw_overflow,
                observer,
            );
        }

        if observer.on_threshold(0.0) {
            return saw_overflow;
        }

        while let Some((dist_u, u)) = self.queue_pop_min(costs) {
            if observer.on_threshold(dist_u.double_lower_bound_f64()) {
                break;
            }

            self.settled.mark(u);
            self.settled_nodes.push(u);

            let src_u = self.nearest_source.get_or_default(u);
            self.relax_voronoi_early_settled(
                graph,
                costs,
                u,
                dist_u,
                src_u,
                false,
                &mut saw_overflow,
                observer,
            );
        }

        saw_overflow
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn relax_voronoi_early_settled<O: VoronoiEarlyObserver>(
        &mut self,
        graph: &Graph,
        costs: &[f64],
        u: usize,
        dist_u: Dist,
        src_u: usize,
        is_initial_source: bool,
        saw_overflow: &mut bool,
        observer: &mut O,
    ) {
        graph.for_each_incident(u, |edge_index, v| {
            if self.settled.contains(v) {
                let src_v = self.nearest_source.get_or_default(v);
                if src_v != src_u {
                    // During the initial distance-0 batch all sources are pre-marked
                    // settled; emit each direct terminal-terminal edge only once.
                    if is_initial_source && u >= v {
                        return;
                    }
                    let Some(weight) =
                        self.compute_bridge_weight(graph, costs, u, dist_u, v, edge_index)
                    else {
                        *saw_overflow = true;
                        return;
                    };
                    observer.on_settled_bridge(weight, edge_index, src_u, src_v);
                }
                return;
            }

            match self.evaluate_relaxation(costs, u, dist_u, v, edge_index, None) {
                CandidateEval::New(cand) => {
                    self.set_dist(v, cand);
                    self.nearest_source.set(v, src_u);
                    self.predecessor.set(v, (u, edge_index));
                    self.queue_insert(cand.hi, 0, v, costs);
                }
                CandidateEval::Improved(cand) => {
                    self.set_dist(v, cand);
                    self.nearest_source.set(v, src_u);
                    self.predecessor.set(v, (u, edge_index));
                    self.queue_decrease_key(cand.hi, 0, v, costs);
                }
                CandidateEval::Tied { .. } => {
                    let cur_src = self.nearest_source.get_or_default(v);
                    if self.is_better_tie(v, src_u, cur_src, edge_index) {
                        self.nearest_source.set(v, src_u);
                        self.predecessor.set(v, (u, edge_index));
                    }
                }
                CandidateEval::Overflow => {
                    *saw_overflow = true;
                }
                CandidateEval::Worse => {}
            }
        });
    }

    #[inline]
    fn relax_two_terminal_settled(
        &mut self,
        graph: &Graph,
        costs: &[f64],
        u: usize,
        dist_u: Dist,
        src_u: usize,
        state: &mut TwoTerminalState,
    ) {
        let side_u = usize::from(src_u == state.b);

        graph.for_each_incident(u, |edge_index, v| {
            if self.settled.contains(v) {
                let src_v = self.nearest_source.get_or_default(v);
                if src_v != src_u {
                    let Some(weight) =
                        self.compute_bridge_weight(graph, costs, u, dist_u, v, edge_index)
                    else {
                        state.saw_overflow = true;
                        return;
                    };
                    let replace = match state.best {
                        None => true,
                        Some((best_w, best_e)) => self
                            .compare_two_terminal_bridge(
                                graph, costs, weight, edge_index, best_w, best_e,
                            )
                            .is_lt(),
                    };
                    if replace {
                        state.best = Some((weight, edge_index));
                    }
                }
                return;
            }

            if !state.saw_cross_frontier
                && self.dist_hi.get(v).is_some()
                && self.nearest_source.get_or_default(v) != src_u
            {
                state.saw_cross_frontier = true;
            }

            match self.evaluate_relaxation(costs, u, dist_u, v, edge_index, None) {
                CandidateEval::New(cand) => {
                    self.set_dist(v, cand);
                    self.nearest_source.set(v, src_u);
                    self.predecessor.set(v, (u, edge_index));
                    self.queue_insert(cand.hi, 0, v, costs);
                    state.in_queue[side_u] += 1;
                }
                CandidateEval::Improved(cand) => {
                    let cur_src = self.nearest_source.get_or_default(v);
                    self.set_dist(v, cand);
                    if cur_src != src_u {
                        let old_side = usize::from(cur_src == state.b);
                        state.in_queue[old_side] -= 1;
                        state.in_queue[side_u] += 1;
                        self.nearest_source.set(v, src_u);
                    }
                    self.predecessor.set(v, (u, edge_index));
                    self.queue_decrease_key(cand.hi, 0, v, costs);
                }
                CandidateEval::Tied { .. } => {
                    let cur_src = self.nearest_source.get_or_default(v);
                    if self.is_better_tie(v, src_u, cur_src, edge_index) {
                        if cur_src != src_u {
                            let old_side = usize::from(cur_src == state.b);
                            state.in_queue[old_side] -= 1;
                            state.in_queue[side_u] += 1;
                            self.nearest_source.set(v, src_u);
                        }
                        self.predecessor.set(v, (u, edge_index));
                    }
                }
                CandidateEval::Overflow => {
                    state.saw_overflow = true;
                }
                CandidateEval::Worse => {}
            }
        });
    }

    #[cold]
    #[inline(never)]
    fn check_overflow_reaches_target<A: Adjacency>(
        &mut self,
        graph: &A,
    ) -> Result<(), ShortestPathError> {
        self.overflow_visited.reset();
        self.overflow_queue.clear();
        for &(node, edge_index) in &self.overflow_nodes {
            if !self.settled.contains(node) && self.overflow_visited.insert(node) {
                if self.targets_remaining.contains(node) {
                    return Err(ShortestPathError::DistanceOverflow { node, edge_index });
                }
                self.overflow_queue.push((node, edge_index));
            }
        }
        let mut cursor = 0;
        while cursor < self.overflow_queue.len() {
            let (u, _) = self.overflow_queue[cursor];
            cursor += 1;
            let mut hit: Option<(usize, usize)> = None;
            graph.for_each_incident(u, |edge_index, v| {
                if hit.is_some() || self.settled.contains(v) || !self.overflow_visited.insert(v) {
                    return;
                }
                if self.targets_remaining.contains(v) {
                    hit = Some((v, edge_index));
                } else {
                    self.overflow_queue.push((v, edge_index));
                }
            });
            if let Some((node, edge_index)) = hit {
                return Err(ShortestPathError::DistanceOverflow { node, edge_index });
            }
        }
        Ok(())
    }

    /// Vertices settled during the last search in nondecreasing distance order.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn settled_nodes(&self) -> &[usize] {
        &self.settled_nodes
    }

    /// Returns whether any unsettled vertex was reached via an overflowing edge.
    #[cfg(test)]
    #[inline]
    pub(crate) fn has_unsettled_overflow(&self) -> bool {
        self.overflow_nodes
            .iter()
            .any(|&(node, _)| !self.settled.contains(node))
    }

    #[inline(always)]
    pub(crate) fn is_settled(&self, node: usize) -> bool {
        self.settled.contains(node)
    }

    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn distance(&self, node: usize) -> Option<f64> {
        if self.settled.contains(node) {
            Some(self.dist_hi.get_or_default(node))
        } else {
            None
        }
    }

    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn dist(&self, node: usize) -> Option<Dist> {
        if self.settled.contains(node) {
            Some(self.get_dist(node))
        } else {
            None
        }
    }

    /// Returns the exact [`NonnegExactSum`] shortest-path length to a settled
    /// vertex `node`, or `None` if `node` was not settled.
    #[inline]
    pub(crate) fn exact_node_sum(&mut self, costs: &[f64], node: usize) -> Option<NonnegExactSum> {
        if !self.settled.contains(node) {
            return None;
        }
        let d = self.get_dist(node);
        if d.err == 0.0 && d.lo == 0.0 {
            return Some(NonnegExactSum::from_f64(d.hi));
        }
        Some(
            self.exact_cache
                .exact_sum_for_node(
                    self.num_nodes,
                    &self.predecessor,
                    &self.settled,
                    costs,
                    node,
                )
                .clone(),
        )
    }

    #[inline(always)]
    #[allow(dead_code)]
    pub(crate) fn nearest_source(&self, node: usize) -> Option<usize> {
        if self.settled.contains(node) {
            Some(self.nearest_source.get_or_default(node))
        } else {
            None
        }
    }

    /// Returns the smallest source index reaching `node` at its shortest
    /// distance (propagated across zero-cost source ties when
    /// `tie_break_sources` is enabled, even when `node` itself is a source).
    #[inline(always)]
    pub(crate) fn smallest_tied_source(&self, node: usize) -> Option<usize> {
        if self.settled.contains(node) {
            Some(self.prop_source[node] as usize)
        } else {
            None
        }
    }

    #[inline(always)]
    pub(crate) fn predecessor(&self, node: usize) -> Option<(usize, usize)> {
        self.predecessor.get(node).copied()
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn exact_predecessor_steps(&self) -> usize {
        self.exact_cache.predecessor_steps
    }

    /// Returns the exact IEEE-754 round-to-nearest-even `f64` shortest-path
    /// distance for a settled vertex `node`, falling back to memoized prefix
    /// exact summation only when `(lo, err)` can reach a rounding midpoint.
    #[inline]
    fn export_node_distance(&mut self, costs: &[f64], node: usize) -> f64 {
        let dist = self.get_dist(node);
        if !dist.may_cross_rounding_midpoint() {
            return dist.hi;
        }
        self.export_node_distance_exact(costs, node)
    }

    #[cold]
    #[inline(never)]
    fn export_node_distance_exact(&mut self, costs: &[f64], node: usize) -> f64 {
        self.exact_cache
            .settled_rounded(
                self.num_nodes,
                &self.predecessor,
                &self.settled,
                costs,
                node,
            )
            .unwrap_or(f64::INFINITY)
    }

    /// Materializes dense `distances` and `nearest_sources` arrays for all `0..num_nodes`.
    pub(crate) fn export_dense(&mut self, costs: &[f64]) -> MultiSourceDistances {
        let mut distances = vec![f64::INFINITY; self.num_nodes];
        let mut nearest_sources = vec![NONE; self.num_nodes];
        for i in 0..self.settled_nodes.len() {
            let node = self.settled_nodes[i];
            distances[node] = self.export_node_distance(costs, node);
            nearest_sources[node] = self.nearest_source.get_or_default(node);
        }
        MultiSourceDistances {
            distances,
            nearest_sources,
        }
    }

    /// Materializes sparse `distances` and `nearest_sources` aligned with `targets`.
    pub(crate) fn export_for_targets(
        &mut self,
        targets: &[usize],
        costs: &[f64],
    ) -> MultiSourceDistances {
        let mut distances = Vec::with_capacity(targets.len());
        let mut nearest_sources = Vec::with_capacity(targets.len());
        for &node in targets {
            if self.settled.contains(node) {
                distances.push(self.export_node_distance(costs, node));
                nearest_sources.push(self.nearest_source.get_or_default(node));
            } else {
                distances.push(f64::INFINITY);
                nearest_sources.push(NONE);
            }
        }
        MultiSourceDistances {
            distances,
            nearest_sources,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{DijkstraWorkspace, ShortestPathError, multi_source_distances};
    use crate::Graph;

    #[test]
    fn computes_voronoi_distances_cutoff_early_stop_and_predecessors() {
        // 0 --1-- 1 --2-- 2 --1-- 3    4 (isolated)
        //          \--0-- 5 (zero-cost edge between source 5 and node 1)
        let graph = Graph::new(
            6,
            vec![[0, 1], [1, 2], [2, 3], [1, 5], [0, 1]],
            vec![1.0, 2.0, 1.0, 0.0, 5.0],
        )
        .unwrap();

        let res = multi_source_distances(&graph, &[0, 3], None, None).unwrap();
        assert_eq!(res.distances(), &[0.0, 1.0, 1.0, 0.0, f64::INFINITY, 1.0]);
        assert_eq!(res.nearest_source(0), Some(0));
        assert_eq!(res.nearest_source(1), Some(0));
        assert_eq!(res.nearest_source(2), Some(3));
        assert_eq!(res.nearest_source(3), Some(3));
        assert_eq!(res.nearest_source(4), None);
        assert_eq!(res.nearest_source(5), Some(0));

        // Target-limited query returns compact aligned output.
        let targeted = multi_source_distances(&graph, &[0, 3], Some(&[4, 2, 1, 2]), None).unwrap();
        assert_eq!(targeted.distances(), &[f64::INFINITY, 1.0, 1.0, 1.0]);
        assert_eq!(targeted.nearest_source(0), None);
        assert_eq!(targeted.nearest_source(1), Some(3));
        assert_eq!(targeted.nearest_source(2), Some(0));
        assert_eq!(targeted.nearest_source(3), Some(3));

        // Empty targets returns empty output cleanly.
        let empty_t = multi_source_distances(&graph, &[0], Some(&[]), None).unwrap();
        assert!(empty_t.is_empty());

        // Cutoff stops beyond distance 1.0.
        let mut ws = DijkstraWorkspace::new(graph.num_nodes());
        ws.search(&graph, &[0], None, Some(1.0), true).unwrap();
        assert_eq!(ws.distance(0), Some(0.0));
        assert_eq!(ws.distance(1), Some(1.0));
        assert_eq!(ws.distance(5), Some(1.0));
        assert_eq!(ws.distance(2), None);
        assert_eq!(ws.predecessor(0), None);
        assert_eq!(ws.predecessor(1), Some((0, 0)));
        assert_eq!(ws.predecessor(5), Some((1, 3)));

        // Early target termination stops without settling farther nodes.
        ws.search(&graph, &[0], Some(&[1]), None, true).unwrap();
        assert_eq!(ws.distance(1), Some(1.0));
        assert!(!ws.is_settled(3));

        // Zero-cost tie between two sources preserves each source's own Voronoi ownership,
        // while propagating the smaller source ID (0) across the zero-cost component to non-sources.
        let zero_graph = Graph::new(3, vec![[0, 1], [1, 2]], vec![0.0, 1.0]).unwrap();
        let mut ws2 = DijkstraWorkspace::new(3);
        ws2.search(&zero_graph, &[0, 1], None, None, true).unwrap();
        assert_eq!(ws2.nearest_source(0), Some(0));
        assert_eq!(ws2.nearest_source(1), Some(1));
        assert_eq!(ws2.nearest_source(2), Some(0));
        assert_eq!(ws2.predecessor(1), None);
    }

    #[test]
    fn ignores_overflowing_irrelevant_paths_and_reports_true_overflows() {
        // Audit regression: 0-1 (1e308), 0-2 (1.1e308), 1-2 (1e308).
        // Alternative path 0->1->2 overflows, but direct edge 0->2 is finite.
        let triangle = Graph::new(
            3,
            vec![[0, 1], [0, 2], [1, 2]],
            vec![1.0e308, 1.1e308, 1.0e308],
        )
        .unwrap();
        let res = multi_source_distances(&triangle, &[0], None, None).unwrap();
        assert_eq!(res.distances(), &[0.0, 1.0e308, 1.1e308]);
        assert_eq!(res.nearest_source(2), Some(0));

        let cut = multi_source_distances(&triangle, &[0], None, Some(1.0e308)).unwrap();
        assert_eq!(cut.distances(), &[0.0, 1.0e308, f64::INFINITY]);

        // Chain where node 3 is only reachable through an overflowing intermediate path.
        // Node 4 is isolated.
        let chain =
            Graph::new(5, vec![[0, 1], [1, 2], [2, 3]], vec![1.0e308, 1.0e308, 1.0]).unwrap();
        // Querying target=1 (finite) or target=4 (truly unreachable) succeeds.
        let ok_t1 = multi_source_distances(&chain, &[0], Some(&[1, 4]), None).unwrap();
        assert_eq!(ok_t1.distances(), &[1.0e308, f64::INFINITY]);
        // Querying with finite cutoff succeeds cleanly.
        let ok_cut = multi_source_distances(&chain, &[0], None, Some(1.5e308)).unwrap();
        assert_eq!(
            ok_cut.distances(),
            &[0.0, 1.0e308, f64::INFINITY, f64::INFINITY, f64::INFINITY]
        );
        // Querying target=3 (reachable only via overflow) or unbounded full graph fails.
        assert!(matches!(
            multi_source_distances(&chain, &[0], Some(&[3]), None),
            Err(ShortestPathError::DistanceOverflow { node: 3, .. })
        ));
        assert!(matches!(
            multi_source_distances(&chain, &[0], None, None),
            Err(ShortestPathError::DistanceOverflow { node: 2, .. })
        ));
    }

    #[test]
    fn rejects_invalid_inputs_and_overflow() {
        let empty = Graph::new(0, vec![], vec![]).unwrap();
        assert_eq!(
            multi_source_distances(&empty, &[0], None, None),
            Err(ShortestPathError::EmptyGraph)
        );

        let graph = Graph::new(3, vec![[0, 1], [1, 2]], vec![f64::MAX, f64::MAX]).unwrap();
        assert_eq!(
            multi_source_distances(&graph, &[], None, None),
            Err(ShortestPathError::EmptySources)
        );
        assert_eq!(
            multi_source_distances(&graph, &[3], None, None),
            Err(ShortestPathError::SourceOutOfRange {
                node: 3,
                num_nodes: 3
            })
        );
        assert_eq!(
            multi_source_distances(&graph, &[0], Some(&[3]), None),
            Err(ShortestPathError::TargetOutOfRange {
                node: 3,
                num_nodes: 3
            })
        );
        assert_eq!(
            multi_source_distances(&graph, &[0], None, Some(-1.0)),
            Err(ShortestPathError::InvalidCutoff { cutoff: -1.0 })
        );
        assert_eq!(
            multi_source_distances(&graph, &[0], None, None),
            Err(ShortestPathError::DistanceOverflow {
                node: 2,
                edge_index: 1
            })
        );
    }

    #[test]
    fn near_f64_max_path_succeeds_across_all_permutations_and_rejects_true_overflow() {
        let w = [
            5.26997861866169e307,
            5.014558995967927e307,
            7.69239373399354e307,
        ];
        for perm in [
            [w[0], w[1], w[2]],
            [w[0], w[2], w[1]],
            [w[1], w[0], w[2]],
            [w[1], w[2], w[0]],
            [w[2], w[0], w[1]],
            [w[2], w[1], w[0]],
        ] {
            let graph = Graph::new(4, vec![[0, 1], [1, 2], [2, 3]], perm.to_vec()).unwrap();
            let dense = multi_source_distances(&graph, &[0], None, None).unwrap();
            assert_eq!(dense.distances()[3], f64::MAX);
            let targeted = multi_source_distances(&graph, &[0], Some(&[3]), None).unwrap();
            assert_eq!(targeted.distances(), &[f64::MAX]);
        }

        // Genuinely overflowing path (> f64::MAX + 0.5 ULP) still returns DistanceOverflow.
        let overflow_graph = Graph::new(
            4,
            vec![[0, 1], [1, 2], [2, 3]],
            vec![w[1], w[2], w[0] + 2.0_f64.powi(971)],
        )
        .unwrap();
        assert!(matches!(
            multi_source_distances(&overflow_graph, &[0], Some(&[3]), None),
            Err(ShortestPathError::DistanceOverflow { node: 3, .. })
        ));
    }

    #[test]
    fn mixed_scale_chain_vs_direct_edge_selects_cheaper_route_and_exact_fallback() {
        // 11-node chain: 1e16 + 8 * 1.0 + 1e16 = 20_000_000_000_000_008
        // vs direct edge (0, 10) = 20_000_000_000_000_004.
        let mut edges: Vec<[usize; 2]> = (0..10).map(|i| [i, i + 1]).collect();
        let mut costs = vec![1e16, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1e16];
        edges.push([0, 10]);
        costs.push(20_000_000_000_000_004.0);
        let graph = Graph::new(11, edges, costs).unwrap();

        let res = multi_source_distances(&graph, &[0], Some(&[10]), None).unwrap();
        assert_eq!(res.distances(), &[20_000_000_000_000_004.0]);

        // Without direct edge, exact chain length is reported accurately.
        let chain_only = Graph::new(
            11,
            (0..10).map(|i| [i, i + 1]).collect(),
            vec![1e16, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1e16],
        )
        .unwrap();
        let chain_res = multi_source_distances(&chain_only, &[0], Some(&[10]), None).unwrap();
        assert_eq!(chain_res.distances(), &[20_000_000_000_000_008.0]);

        // Triple-scale exact fallback: path A = 1e40 + 1e20 + 3.0 vs path B = 1e40 + 1e20 + 2.0.
        // Double-double loses the 1.0 terms against 1e40 + 1e20, triggering exact predecessor comparison.
        let tri_graph = Graph::new(
            7,
            vec![
                [0, 1], // 0: 1e40
                [1, 2], // 1: 1e20
                [2, 3], // 2: 1.0
                [3, 4], // 3: 1.0
                [4, 6], // 4: 1.0  (total via 0-1-2-3-4-6 = 1e40 + 1e20 + 3.0)
                [2, 5], // 5: 1.0
                [5, 6], // 6: 1.0  (total via 0-1-2-5-6   = 1e40 + 1e20 + 2.0)
            ],
            vec![1e40, 1e20, 1.0, 1.0, 1.0, 1.0, 1.0],
        )
        .unwrap();
        let mut ws = DijkstraWorkspace::new(7);
        ws.search(&tri_graph, &[0], Some(&[6]), None, true).unwrap();
        assert_eq!(ws.predecessor(6), Some((5, 6)));
    }

    #[test]
    fn wave1_exact_rounded_distance_nearest_source_and_cutoff_contract() {
        use std::sync::Arc;

        use crate::Solver;
        use crate::forest::{next_down_f64, next_up_f64};

        let a = 2.0_f64.powi(-53);
        let b = 2.0_f64.powi(-110);

        // 1. Midpoint-crossing path [1.0, 2^-53, 2^-110] must round to 1.0 + 2^-52
        //    across dense, targeted, and reused Solver queries.
        let path_graph =
            Arc::new(Graph::new(4, vec![[0, 1], [1, 2], [2, 3]], vec![1.0, a, b]).unwrap());
        let expected_rounded = next_up_f64(1.0);
        assert_eq!(expected_rounded, 1.0000000000000002);

        let dense = multi_source_distances(&path_graph, &[0], None, None).unwrap();
        assert_eq!(dense.distances()[3], expected_rounded);
        let targeted = multi_source_distances(&path_graph, &[0], Some(&[3]), None).unwrap();
        assert_eq!(targeted.distances(), &[expected_rounded]);

        let mut solver = Solver::new(Arc::clone(&path_graph));
        assert_eq!(
            solver
                .multi_source_distances(&[0], Some(&[3]), None)
                .unwrap()
                .distances(),
            &[expected_rounded]
        );
        assert_eq!(
            solver.steiner_tree(&[0, 3]).unwrap().objective(),
            expected_rounded
        );
        // Cutoff at 1.0 excludes node 3 (rounded distance is next_up(1.0) > 1.0);
        // cutoff at next_up(1.0) includes node 3.
        let cut_below = solver
            .multi_source_distances(&[0], Some(&[3]), Some(1.0))
            .unwrap();
        assert_eq!(cut_below.distances(), &[f64::INFINITY]);
        assert_eq!(cut_below.nearest_source(0), None);
        let cut_exact = solver
            .multi_source_distances(&[0], Some(&[3]), Some(expected_rounded))
            .unwrap();
        assert_eq!(cut_exact.distances(), &[expected_rounded]);
        assert_eq!(cut_exact.nearest_source(0), Some(0));

        // 2. Nearest-source competition: 1+a+b from source 0 vs 1+a from source 1.
        //    Source 1 is strictly nearer despite identical double-double (hi, lo).
        let race_graph = Arc::new(
            Graph::new(
                6,
                vec![[0, 2], [2, 3], [3, 4], [1, 5], [5, 4]],
                vec![1.0, a, b, 1.0, a],
            )
            .unwrap(),
        );
        let race_dense = multi_source_distances(&race_graph, &[0, 1], None, None).unwrap();
        assert_eq!(race_dense.nearest_source(4), Some(1));
        assert_eq!(race_dense.distances()[4], 1.0);
        let race_targeted = multi_source_distances(&race_graph, &[0, 1], Some(&[4]), None).unwrap();
        assert_eq!(race_targeted.nearest_source(0), Some(1));
        assert_eq!(race_targeted.distances(), &[1.0]);
        let race_rev = multi_source_distances(&race_graph, &[1, 0], Some(&[4]), None).unwrap();
        assert_eq!(race_rev.nearest_source(0), Some(1));
        let mut race_solver = Solver::new(race_graph);
        assert_eq!(
            race_solver
                .multi_source_distances(&[0, 1], Some(&[4]), None)
                .unwrap()
                .nearest_source(0),
            Some(1)
        );

        // 3. Explicit rounded-f64 cutoff contract on [0.1, 0.4]:
        //    unbounded -> 0.5, cutoff = 0.5 -> 0.5, cutoff = next_up(0.5) -> 0.5,
        //    cutoff = next_down(0.5) -> infinity (unreachable).
        let cutoff_graph = Arc::new(Graph::new(3, vec![[0, 1], [1, 2]], vec![0.1, 0.4]).unwrap());
        let unbounded = multi_source_distances(&cutoff_graph, &[0], Some(&[2]), None).unwrap();
        assert_eq!(unbounded.distances(), &[0.5]);
        assert_eq!(unbounded.nearest_source(0), Some(0));

        let at_exact = multi_source_distances(&cutoff_graph, &[0], Some(&[2]), Some(0.5)).unwrap();
        assert_eq!(at_exact.distances(), &[0.5]);
        assert_eq!(at_exact.nearest_source(0), Some(0));

        let at_up = multi_source_distances(&cutoff_graph, &[0], Some(&[2]), Some(next_up_f64(0.5)))
            .unwrap();
        assert_eq!(at_up.distances(), &[0.5]);
        assert_eq!(at_up.nearest_source(0), Some(0));

        let at_down =
            multi_source_distances(&cutoff_graph, &[0], Some(&[2]), Some(next_down_f64(0.5)))
                .unwrap();
        assert_eq!(at_down.distances(), &[f64::INFINITY]);
        assert_eq!(at_down.nearest_source(0), None);

        let mut cutoff_solver = Solver::new(cutoff_graph);
        assert_eq!(
            cutoff_solver
                .multi_source_distances(&[0], None, Some(0.5))
                .unwrap()
                .distances(),
            &[0.0, 0.1, 0.5]
        );
        assert_eq!(
            cutoff_solver
                .multi_source_distances(&[0], None, Some(next_down_f64(0.5)))
                .unwrap()
                .distances(),
            &[0.0, 0.1, f64::INFINITY]
        );
    }

    #[test]
    fn dijkstra_capacity_guard_checks_u32_thresholds_without_allocating() {
        use super::{DistMinHeap, validate_dijkstra_capacity};

        assert!(DistMinHeap::check_capacity(0));
        assert!(DistMinHeap::check_capacity(1));
        assert!(DistMinHeap::check_capacity(DistMinHeap::MAX_LEN));
        assert_eq!(validate_dijkstra_capacity(0), Ok(()));
        assert_eq!(validate_dijkstra_capacity(DistMinHeap::MAX_LEN), Ok(()));

        if let Some(over) = DistMinHeap::MAX_LEN.checked_add(1) {
            assert!(!DistMinHeap::check_capacity(over));
            assert_eq!(
                validate_dijkstra_capacity(over),
                Err(ShortestPathError::CapacityExceeded {
                    requested: over,
                    limit: DistMinHeap::MAX_LEN,
                })
            );
            assert_eq!(
                DijkstraWorkspace::try_new(over).unwrap_err(),
                ShortestPathError::CapacityExceeded {
                    requested: over,
                    limit: DistMinHeap::MAX_LEN,
                }
            );
        }
    }

    #[test]
    fn wave2_zero_cost_source_tie_and_multi_source_zero_component() {
        // Wave-2 audit reproducer: 0 --1-- 3 --0-- 1 --1-- 2, sources [0, 2].
        // Vertex 1 is at exact distance 1.0 from both 0 and 2; smaller source 0 must win
        // in both dense and targeted queries regardless of input source ordering.
        let g = Graph::new(4, vec![[0, 3], [3, 1], [2, 1]], vec![1.0, 0.0, 1.0]).unwrap();
        for sources in [&[0, 2][..], &[2, 0][..]] {
            let dense = multi_source_distances(&g, sources, None, None).unwrap();
            assert_eq!(dense.distances(), &[0.0, 1.0, 0.0, 1.0]);
            assert_eq!(dense.nearest_source(0), Some(0));
            assert_eq!(dense.nearest_source(1), Some(0));
            assert_eq!(dense.nearest_source(2), Some(2));
            assert_eq!(dense.nearest_source(3), Some(0));

            let targeted = multi_source_distances(&g, sources, Some(&[1]), None).unwrap();
            assert_eq!(targeted.distances(), &[1.0]);
            assert_eq!(targeted.nearest_source(0), Some(0));
        }

        // Zero-cost component containing multiple sources: 0 --0-- 4 --0-- 2 --0-- 5 --2-- 3
        // with sources [4, 2, 0]. Original sources keep self-ownership; non-sources 5 and 3
        // inherit smallest source 0.
        let z = Graph::new(
            6,
            vec![[0, 4], [4, 2], [2, 5], [5, 3]],
            vec![0.0, 0.0, 0.0, 2.0],
        )
        .unwrap();
        for sources in [&[0, 2, 4][..], &[4, 2, 0][..]] {
            let dense = multi_source_distances(&z, sources, None, None).unwrap();
            assert_eq!(dense.nearest_source(0), Some(0));
            assert_eq!(dense.nearest_source(2), Some(2));
            assert_eq!(dense.nearest_source(4), Some(4));
            assert_eq!(dense.nearest_source(5), Some(0));
            assert_eq!(dense.nearest_source(3), Some(0));

            for tgt in [5usize, 3usize] {
                let targeted = multi_source_distances(&z, sources, Some(&[tgt]), None).unwrap();
                assert_eq!(targeted.nearest_source(0), Some(0));
            }
        }
    }

    #[test]
    fn wave2_randomized_1000_subnormal_multigraphs_match_global_smallest_source_oracle() {
        let unit = f64::from_bits(1);
        let mut state = 0x5EED_2026_1214_u64;
        let mut next_u64 = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        let n = 8usize;
        for _ in 0..1000 {
            let m = 6 + (next_u64() as usize % 15);
            let mut endpoints = Vec::with_capacity(m);
            let mut int_weights = Vec::with_capacity(m);
            let mut costs = Vec::with_capacity(m);
            for _ in 0..m {
                let u = next_u64() as usize % n;
                let v = next_u64() as usize % n;
                // Skew toward 0 and small integers to heavily exercise zero-cost components & ties.
                let raw = next_u64() % 10;
                let w_int: u64 = if raw < 3 { 0 } else { raw - 2 };
                endpoints.push([u, v]);
                int_weights.push(w_int);
                costs.push((w_int as f64) * unit);
            }
            let s0 = next_u64() as usize % n;
            let mut s1 = next_u64() as usize % (n - 1);
            if s1 >= s0 {
                s1 += 1;
            }
            let sources = [s0, s1];

            // Exact integer all-pairs shortest paths via Floyd-Warshall.
            let mut dist_mat = [[u64::MAX; 8]; 8];
            for (i, row) in dist_mat.iter_mut().enumerate() {
                row[i] = 0;
            }
            for (&[u, v], &w) in endpoints.iter().zip(&int_weights) {
                if w < dist_mat[u][v] {
                    dist_mat[u][v] = w;
                    dist_mat[v][u] = w;
                }
            }
            for k in 0..n {
                for i in 0..n {
                    if dist_mat[i][k] == u64::MAX {
                        continue;
                    }
                    for j in 0..n {
                        if dist_mat[k][j] == u64::MAX {
                            continue;
                        }
                        let cand = dist_mat[i][k] + dist_mat[k][j];
                        if cand < dist_mat[i][j] {
                            dist_mat[i][j] = cand;
                        }
                    }
                }
            }

            let graph = Graph::new(n, endpoints, costs).unwrap();
            let dense = multi_source_distances(&graph, &sources, None, None).unwrap();

            for v in 0..n {
                let d0 = dist_mat[s0][v];
                let d1 = dist_mat[s1][v];
                let min_d = d0.min(d1);
                let (exp_dist, exp_src) = if min_d == u64::MAX {
                    (f64::INFINITY, None)
                } else if v == s0 || v == s1 {
                    (0.0, Some(v))
                } else {
                    let best_s = match d0.cmp(&d1) {
                        std::cmp::Ordering::Less => s0,
                        std::cmp::Ordering::Greater => s1,
                        std::cmp::Ordering::Equal => s0.min(s1),
                    };
                    ((min_d as f64) * unit, Some(best_s))
                };

                assert_eq!(dense.distances()[v].to_bits(), exp_dist.to_bits());
                assert_eq!(dense.nearest_source(v), exp_src);

                let single = multi_source_distances(&graph, &sources, Some(&[v]), None).unwrap();
                assert_eq!(single.distances()[0].to_bits(), exp_dist.to_bits());
                assert_eq!(single.nearest_source(0), exp_src);
            }
        }
    }

    #[test]
    fn wave2_ambiguous_midpoint_chain_export_runs_in_linear_predecessor_steps() {
        use crate::forest::next_up_f64;

        let a = 2.0_f64.powi(-53);
        let b = 2.0_f64.powi(-110);
        let c = 2.0_f64.powi(-120);
        let expected = next_up_f64(1.0);

        // 1. 4,000-node zero-cost tail after [1.0, 2^-53, 2^-110] (wave2_probes.py fixture).
        let n = 4000usize;
        let mut endpoints: Vec<[usize; 2]> = (0..n - 1).map(|i| [i, i + 1]).collect();
        let mut costs = vec![0.0; n - 1];
        costs[0] = 1.0;
        costs[1] = a;
        costs[2] = b;
        let zero_tail = Graph::new(n, endpoints.clone(), costs).unwrap();

        let mut ws = DijkstraWorkspace::new(n);
        ws.search(&zero_tail, &[0], None, None, true).unwrap();
        let res = ws.export_dense(zero_tail.edge_costs());
        assert_eq!(res.distances()[n - 1], expected);
        assert_eq!(res.distances()[3], expected);
        // Deterministic linear complexity check: each edge in the tree is walked at most once!
        assert!(
            ws.exact_predecessor_steps() < n,
            "expected < {} predecessor steps, got {}",
            n,
            ws.exact_predecessor_steps()
        );

        // Repeated targets on the same workspace hit the memoized cache with 0 extra steps.
        let steps_before = ws.exact_predecessor_steps();
        let rep = ws.export_for_targets(&[n - 1, n - 1, n / 2, 3], zero_tail.edge_costs());
        assert_eq!(rep.distances(), &[expected, expected, expected, expected]);
        assert_eq!(ws.exact_predecessor_steps(), steps_before);

        // 2. Nonzero tiny-residual tail (where reusing a rounded prefix would be invalid,
        //    requiring cached exact prefix expansions).
        let n2 = 2000usize;
        endpoints.truncate(n2 - 1);
        let mut nonzero_costs = vec![c; n2 - 1];
        nonzero_costs[0] = 1.0;
        nonzero_costs[1] = a;
        nonzero_costs[2] = b;
        let nonzero_tail = Graph::new(n2, endpoints, nonzero_costs).unwrap();

        let mut ws2 = DijkstraWorkspace::new(n2);
        ws2.search(&nonzero_tail, &[0], None, None, true).unwrap();
        let res2 = ws2.export_dense(nonzero_tail.edge_costs());
        assert_eq!(res2.distances()[n2 - 1], expected);
        assert!(
            ws2.exact_predecessor_steps() < n2,
            "expected < {} predecessor steps on nonzero tail, got {}",
            n2,
            ws2.exact_predecessor_steps()
        );
    }

    #[test]
    fn four_edge_near_f64_max_chain_all_permutations_extensions_and_boundary() {
        use std::sync::Arc;

        use crate::{
            BatchSolver, Forest, Problem, Solver, SteinerTreeError, TerminalBatch,
            forest::next_down_f64, score, steiner_tree,
        };

        fn all_4_perms(w: [f64; 4]) -> Vec<[f64; 4]> {
            let mut out = Vec::with_capacity(24);
            for a in 0..4 {
                for b in 0..4 {
                    if b == a {
                        continue;
                    }
                    for c in 0..4 {
                        if c == a || c == b {
                            continue;
                        }
                        let d = 6 - a - b - c;
                        out.push([w[a], w[b], w[c], w[d]]);
                    }
                }
            }
            out
        }

        let x = 2.0_f64.powi(968);
        let y = next_down_f64(x); // x - 2^915
        // Exact sum: f64::MAX + 2^970 - 2^915 < f64::MAX + 2^970 => rounds to f64::MAX.
        let finite_w = [f64::MAX, x, y, 2.0 * x];
        let chain_edges = vec![[0, 1], [1, 2], [2, 3], [3, 4]];

        for perm in all_4_perms(finite_w) {
            let g = Arc::new(Graph::new(5, chain_edges.clone(), perm.to_vec()).unwrap());

            // Independent exact forest scoring cross-check.
            let forest =
                Forest::new(Arc::clone(&g), vec![0, 1, 2, 3, 4], vec![0, 1, 2, 3]).unwrap();
            let problem = Problem::tree(Arc::clone(&g), vec![0.0; 5], None).unwrap();
            assert_eq!(score(&forest, &problem).unwrap(), f64::MAX);

            // Unbounded & cutoff = f64::MAX shortest paths in both directions.
            for (src, tgt) in [(0usize, 4usize), (4, 0)] {
                let unb = multi_source_distances(&g, &[src], Some(&[tgt]), None).unwrap();
                assert_eq!(unb.distances(), &[f64::MAX]);
                assert_eq!(unb.nearest_source(0), Some(src));

                let dense = multi_source_distances(&g, &[src], None, None).unwrap();
                assert_eq!(dense.distances()[tgt], f64::MAX);

                let cut = multi_source_distances(&g, &[src], Some(&[tgt]), Some(f64::MAX)).unwrap();
                assert_eq!(cut.distances(), &[f64::MAX]);
                assert_eq!(cut.nearest_source(0), Some(src));
            }

            // Two-terminal Steiner tree, reusable Solver, parallel BatchSolver, and k=3 Mehlhorn.
            assert_eq!(
                steiner_tree(Arc::clone(&g), &[0, 4]).unwrap().objective(),
                f64::MAX
            );
            assert_eq!(
                steiner_tree(Arc::clone(&g), &[0, 2, 4])
                    .unwrap()
                    .objective(),
                f64::MAX
            );

            let mut solver = Solver::new(Arc::clone(&g));
            assert_eq!(solver.steiner_tree(&[0, 4]).unwrap().objective(), f64::MAX);
            assert_eq!(
                solver
                    .multi_source_distances(&[0], Some(&[4]), Some(f64::MAX))
                    .unwrap()
                    .distances(),
                &[f64::MAX]
            );

            let mut batch_solver = BatchSolver::new(Arc::clone(&g), 2).unwrap();
            let tbatch = TerminalBatch::new(&[0, 2, 4], &[0, 4, 4, 0]).unwrap();
            let summary = batch_solver.summarize_steiner_trees(tbatch).unwrap();
            assert_eq!(summary.objectives(), &[f64::MAX, f64::MAX]);
        }

        // Exact overflow boundary: f64::MAX + 2^970 rounds to +inf across all 24 permutations.
        let boundary_w = [f64::MAX, x, x, 2.0 * x];
        for perm in all_4_perms(boundary_w) {
            let g = Arc::new(Graph::new(5, chain_edges.clone(), perm.to_vec()).unwrap());
            assert!(matches!(
                multi_source_distances(&g, &[0], Some(&[4]), None),
                Err(ShortestPathError::DistanceOverflow { node: 4, .. })
            ));
            let cut = multi_source_distances(&g, &[0], Some(&[4]), Some(f64::MAX)).unwrap();
            assert_eq!(cut.distances(), &[f64::INFINITY]);
            assert_eq!(cut.nearest_source(0), None);
            assert_eq!(
                steiner_tree(Arc::clone(&g), &[0, 4]).unwrap_err(),
                SteinerTreeError::CostOverflow
            );
            assert_eq!(
                steiner_tree(Arc::clone(&g), &[0, 2, 4]).unwrap_err(),
                SteinerTreeError::CostOverflow
            );
        }

        // 5-edge continuation after an uncertain-overflow recovery:
        // adding 2^914 stays strictly below f64::MAX + 2^970; adding 2^915 hits the boundary.
        let ext_edges = vec![[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]];
        for order in [
            [f64::MAX, x, y, 2.0 * x, 2.0_f64.powi(914)],
            [2.0_f64.powi(914), 2.0 * x, y, x, f64::MAX],
            [x, y, 2.0 * x, f64::MAX, 2.0_f64.powi(914)],
        ] {
            let g_ok = Arc::new(Graph::new(6, ext_edges.clone(), order.to_vec()).unwrap());
            assert_eq!(
                multi_source_distances(&g_ok, &[0], Some(&[5]), None)
                    .unwrap()
                    .distances(),
                &[f64::MAX]
            );
            assert_eq!(
                steiner_tree(Arc::clone(&g_ok), &[0, 5])
                    .unwrap()
                    .objective(),
                f64::MAX
            );
        }
        for order in [
            [f64::MAX, x, y, 2.0 * x, 2.0_f64.powi(915)],
            [2.0_f64.powi(915), 2.0 * x, y, x, f64::MAX],
        ] {
            let g_ov = Arc::new(Graph::new(6, ext_edges.clone(), order.to_vec()).unwrap());
            assert!(matches!(
                multi_source_distances(&g_ov, &[0], Some(&[5]), None),
                Err(ShortestPathError::DistanceOverflow { node: 5, .. })
            ));
            assert_eq!(
                steiner_tree(Arc::clone(&g_ov), &[0, 5]).unwrap_err(),
                SteinerTreeError::CostOverflow
            );
        }

        // Competing paths near f64::MAX: source 1's path (M + 2^970 - 2*2^915) is strictly
        // shorter than source 0's path (M + 2^970 - 2^915), even though both round to f64::MAX.
        let y2 = next_down_f64(y);
        let race = Graph::new(
            9,
            vec![
                // Source 0 -> 2 -> 3 -> 4 -> 8: [M, x, y, 2x]
                [0, 2],
                [2, 3],
                [3, 4],
                [4, 8],
                // Source 1 -> 5 -> 6 -> 7 -> 8: [M, x, y2, 2x]
                [1, 5],
                [5, 6],
                [6, 7],
                [7, 8],
            ],
            vec![f64::MAX, x, y, 2.0 * x, f64::MAX, x, y2, 2.0 * x],
        )
        .unwrap();
        let race_res = multi_source_distances(&race, &[0, 1], Some(&[8]), None).unwrap();
        assert_eq!(race_res.distances(), &[f64::MAX]);
        assert_eq!(race_res.nearest_source(0), Some(1));

        // Overflowing alternative path alongside a representable near-f64::MAX path must not fail.
        let alt = Arc::new(
            Graph::new(
                8,
                vec![
                    [0, 1],
                    [1, 2],
                    [2, 3],
                    [3, 7], // overflows: [M, x, x, 2x]
                    [0, 4],
                    [4, 5],
                    [5, 6],
                    [6, 7], // finite: [M, x, y, 2x]
                ],
                vec![f64::MAX, x, x, 2.0 * x, f64::MAX, x, y, 2.0 * x],
            )
            .unwrap(),
        );
        assert_eq!(
            multi_source_distances(&alt, &[0], Some(&[7]), None)
                .unwrap()
                .distances(),
            &[f64::MAX]
        );
        assert_eq!(steiner_tree(alt, &[0, 7]).unwrap().objective(), f64::MAX);
    }
}
