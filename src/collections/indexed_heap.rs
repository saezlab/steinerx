//! Indexed binary min-heap with deterministic `(value, id)` tie-breaking.
//!
//! Uses `0` as the absent sentinel (`idx + 1` when present). For large ID
//! domains with sparse heap occupancy, tracks `id -> position` in a compact
//! backward-shift open-addressed table (allocating zero bytes until first
//! insert) and transparently promotes to a dense `Vec<u32>` if heap occupancy
//! grows large.

use crate::storage::fib_hash;

const ABSENT: u32 = 0;
/// ID capacities up to this size start directly in dense `Vec<u32>` mode (<= 8 KiB).
const DENSE_DIRECT_THRESHOLD: usize = 2048;
/// Initial power-of-two capacity in sparse position mode (32 * 16 B = 512 B).
const SPARSE_INIT_CAP: usize = 32;
/// Maximum power-of-two slot capacity kept in sparse position mode (2,048 * 16 B = 32 KiB,
/// holding up to 1,024 live heap items in L1/L2 cache before promoting to dense indexing).
const SPARSE_MAX_CAP: usize = 2048;

#[inline]
fn entry_less(a: (f64, usize), b: (f64, usize)) -> bool {
    if a.0 == b.0 {
        a.1 < b.1
    } else {
        a.0.total_cmp(&b.0).is_lt()
    }
}

#[derive(Clone, Copy, Debug)]
struct PosSlot {
    id: usize,
    pos: u32,
}

impl Default for PosSlot {
    fn default() -> Self {
        Self { id: 0, pos: ABSENT }
    }
}

#[derive(Debug)]
enum Positions {
    Sparse {
        slots: Vec<PosSlot>,
        shift: u32,
        id_capacity: usize,
    },
    Dense(Vec<u32>),
}

#[inline(always)]
fn insert_fresh_sparse(slots: &mut [PosSlot], shift: u32, id: usize, pos: u32) {
    let mask = slots.len() - 1;
    let mut idx = fib_hash(id, shift);
    while slots[idx].pos != ABSENT {
        idx = (idx + 1) & mask;
    }
    slots[idx] = PosSlot { id, pos };
}

#[inline]
fn remove_sparse(slots: &mut [PosSlot], shift: u32, id: usize) {
    let mask = slots.len() - 1;
    let mut idx = fib_hash(id, shift);
    while slots[idx].pos != ABSENT {
        if slots[idx].id == id {
            let mut hole = idx;
            let mut cur = (hole + 1) & mask;
            while slots[cur].pos != ABSENT {
                let ideal = fib_hash(slots[cur].id, shift);
                let dist_cur = cur.wrapping_sub(ideal) & mask;
                let dist_hole = hole.wrapping_sub(ideal) & mask;
                if dist_hole < dist_cur {
                    slots[hole] = slots[cur];
                    hole = cur;
                }
                cur = (cur + 1) & mask;
            }
            slots[hole].pos = ABSENT;
            return;
        }
        idx = (idx + 1) & mask;
    }
    debug_assert!(false, "id {id} not in sparse position table");
}

/// An indexed binary min-heap keyed by finite `f64` values with `usize` IDs.
///
/// Ties are broken deterministically by smaller `id`. After warmup, operations
/// perform no heap allocations.
#[derive(Debug)]
pub(crate) struct IndexedMinHeap {
    heap: Vec<(f64, usize)>,
    positions: Positions,
}

impl IndexedMinHeap {
    /// Maximum number of elements representable with 1-based `u32` positions.
    pub(crate) const MAX_LEN: usize = u32::MAX as usize;

    #[inline]
    pub(crate) const fn check_capacity(max_items: usize) -> bool {
        max_items <= Self::MAX_LEN
    }

    #[inline]
    pub(crate) const fn checked_position(idx: usize) -> Option<u32> {
        if idx < Self::MAX_LEN {
            Some((idx + 1) as u32)
        } else {
            None
        }
    }

    #[cfg(test)]
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self::with_capacities(capacity, capacity)
    }

    pub(crate) fn with_capacities(heap_capacity: usize, id_capacity: usize) -> Self {
        let positions = if id_capacity <= DENSE_DIRECT_THRESHOLD
            || heap_capacity.saturating_mul(4) >= id_capacity
        {
            Positions::Dense(vec![ABSENT; id_capacity])
        } else {
            Positions::Sparse {
                slots: Vec::new(),
                shift: 0,
                id_capacity,
            }
        };
        Self {
            heap: Vec::with_capacity(heap_capacity),
            positions,
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        match &mut self.positions {
            Positions::Dense(positions) => {
                for &(_, id) in &self.heap {
                    positions[id] = ABSENT;
                }
            }
            Positions::Sparse { slots, shift, .. } => {
                if !slots.is_empty() {
                    if slots.len() <= self.heap.len().saturating_mul(8) {
                        for s in slots.iter_mut() {
                            s.pos = ABSENT;
                        }
                    } else {
                        for &(_, id) in &self.heap {
                            remove_sparse(slots, *shift, id);
                        }
                    }
                }
            }
        }
        self.heap.clear();
    }

    #[inline]
    pub(crate) fn iter_ids(&self) -> impl Iterator<Item = usize> + '_ {
        self.heap.iter().map(|&(_, id)| id)
    }

    #[inline(always)]
    fn get_pos(&self, id: usize) -> u32 {
        match &self.positions {
            Positions::Dense(positions) => {
                if id < positions.len() {
                    positions[id]
                } else {
                    ABSENT
                }
            }
            Positions::Sparse { slots, shift, .. } => {
                if slots.is_empty() {
                    return ABSENT;
                }
                let mask = slots.len() - 1;
                let mut idx = fib_hash(id, *shift);
                while slots[idx].pos != ABSENT {
                    if slots[idx].id == id {
                        return slots[idx].pos;
                    }
                    idx = (idx + 1) & mask;
                }
                ABSENT
            }
        }
    }

    #[inline(always)]
    fn set_existing_pos(&mut self, id: usize, pos: u32) {
        debug_assert_ne!(pos, ABSENT);
        match &mut self.positions {
            Positions::Dense(positions) => {
                positions[id] = pos;
            }
            Positions::Sparse { slots, shift, .. } => {
                let mask = slots.len() - 1;
                let mut idx = fib_hash(id, *shift);
                while slots[idx].pos != ABSENT {
                    if slots[idx].id == id {
                        slots[idx].pos = pos;
                        return;
                    }
                    idx = (idx + 1) & mask;
                }
                debug_assert!(false, "id {id} missing from sparse position table");
            }
        }
    }

    #[inline]
    fn remove_pos(&mut self, id: usize) {
        match &mut self.positions {
            Positions::Dense(positions) => {
                positions[id] = ABSENT;
            }
            Positions::Sparse { slots, shift, .. } => {
                remove_sparse(slots, *shift, id);
            }
        }
    }

    #[inline]
    fn insert_pos_for_pushed(&mut self, id: usize, pos: u32) {
        match &mut self.positions {
            Positions::Dense(positions) => {
                if id >= positions.len() {
                    positions.resize(id + 1, ABSENT);
                }
                debug_assert_eq!(positions[id], ABSENT, "id {id} already in heap");
                positions[id] = pos;
            }
            Positions::Sparse { slots, shift, .. } => {
                if slots.is_empty() || self.heap.len() * 2 > slots.len() {
                    self.grow_or_promote_positions();
                } else {
                    debug_assert!(
                        {
                            let mask = slots.len() - 1;
                            let mut idx = fib_hash(id, *shift);
                            let mut found = false;
                            while slots[idx].pos != ABSENT {
                                if slots[idx].id == id {
                                    found = true;
                                    break;
                                }
                                idx = (idx + 1) & mask;
                            }
                            !found
                        },
                        "id {id} already in heap"
                    );
                    insert_fresh_sparse(slots, *shift, id, pos);
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn grow_or_promote_positions(&mut self) {
        let Positions::Sparse {
            slots,
            shift,
            id_capacity,
        } = &mut self.positions
        else {
            return;
        };

        let next_cap = if slots.is_empty() {
            SPARSE_INIT_CAP
        } else {
            slots.len() * 2
        };

        let max_live_id = self.heap.iter().map(|&(_, id)| id).max().unwrap_or(0);
        let dense_len = (*id_capacity).max(max_live_id.saturating_add(1));

        // Promote to dense once sparse slots would exceed the L1/L2 cap or
        // match dense storage (4 B/id).
        if next_cap > SPARSE_MAX_CAP || next_cap.saturating_mul(4) >= dense_len {
            let mut dense = vec![ABSENT; dense_len];
            for (i, &(_, id)) in self.heap.iter().enumerate() {
                dense[id] = (i + 1) as u32;
            }
            self.positions = Positions::Dense(dense);
            return;
        }

        let new_shift = 64 - next_cap.trailing_zeros();
        let mut new_slots = vec![PosSlot::default(); next_cap];
        for (i, &(_, id)) in self.heap.iter().enumerate() {
            insert_fresh_sparse(&mut new_slots, new_shift, id, (i + 1) as u32);
        }
        *slots = new_slots;
        *shift = new_shift;
    }

    #[inline]
    pub(crate) fn contains(&self, id: usize) -> bool {
        self.get_pos(id) != ABSENT
    }

    #[inline]
    pub(crate) fn peek_min(&self) -> Option<(f64, usize)> {
        self.heap.first().copied()
    }

    pub(crate) fn pop_min(&mut self) -> Option<(f64, usize)> {
        let min = self.heap.first().copied()?;
        self.remove_pos(min.1);
        let last = self.heap.pop().unwrap();
        if !self.heap.is_empty() {
            self.heap[0] = last;
            self.set_existing_pos(last.1, 1);
            self.sift_down(0);
        }
        Some(min)
    }

    pub(crate) fn insert(&mut self, value: f64, id: usize) {
        debug_assert!(!value.is_nan());
        let idx = self.heap.len();
        let pos = Self::checked_position(idx).expect("indexed heap capacity exceeds u32::MAX");
        self.heap.push((value, id));
        self.insert_pos_for_pushed(id, pos);
        self.sift_up(idx);
    }

    #[cfg(test)]
    pub(crate) fn decrease_key(&mut self, new_value: f64, id: usize) {
        debug_assert!(!new_value.is_nan());
        let pos = self.get_pos(id);
        debug_assert_ne!(pos, ABSENT, "id {id} not in heap");
        let idx = (pos - 1) as usize;
        debug_assert!(
            new_value <= self.heap[idx].0,
            "decrease_key increased key for id {id}"
        );
        self.heap[idx].0 = new_value;
        self.sift_up(idx);
    }

    /// Inserts `(value, id)` if absent, or decreases its key if `value` is
    /// strictly smaller than the current key. Returns `true` if inserted or improved.
    pub(crate) fn push_or_decrease_key(&mut self, value: f64, id: usize) -> bool {
        debug_assert!(!value.is_nan());
        let pos = self.get_pos(id);
        if pos != ABSENT {
            let idx = (pos - 1) as usize;
            if value < self.heap[idx].0 {
                self.heap[idx].0 = value;
                self.sift_up(idx);
                return true;
            }
            return false;
        }
        self.insert(value, id);
        true
    }

    pub(crate) fn delete_if_present(&mut self, id: usize) {
        if self.contains(id) {
            self.delete(id);
        }
    }

    pub(crate) fn delete(&mut self, id: usize) {
        let pos = self.get_pos(id);
        debug_assert_ne!(pos, ABSENT, "id {id} not in heap");
        let idx = (pos - 1) as usize;
        self.remove_pos(id);
        let last_idx = self.heap.len() - 1;
        let last = self.heap.pop().unwrap();
        if idx < last_idx {
            self.heap[idx] = last;
            self.set_existing_pos(last.1, (idx + 1) as u32);
            if self.sift_up(idx) == idx {
                self.sift_down(idx);
            }
        }
    }

    fn sift_up(&mut self, mut idx: usize) -> usize {
        let entry = self.heap[idx];
        while idx > 0 {
            let parent = (idx - 1) / 2;
            let parent_entry = self.heap[parent];
            if entry_less(entry, parent_entry) {
                self.heap[idx] = parent_entry;
                self.set_existing_pos(parent_entry.1, (idx + 1) as u32);
                idx = parent;
            } else {
                break;
            }
        }
        self.heap[idx] = entry;
        self.set_existing_pos(entry.1, (idx + 1) as u32);
        idx
    }

    fn sift_down(&mut self, mut idx: usize) {
        let len = self.heap.len();
        let entry = self.heap[idx];
        loop {
            let left = 2 * idx + 1;
            if left >= len {
                break;
            }
            let right = left + 1;
            let best_child = if right < len && entry_less(self.heap[right], self.heap[left]) {
                right
            } else {
                left
            };
            let child_entry = self.heap[best_child];
            if entry_less(child_entry, entry) {
                self.heap[idx] = child_entry;
                self.set_existing_pos(child_entry.1, (idx + 1) as u32);
                idx = best_child;
            } else {
                break;
            }
        }
        self.heap[idx] = entry;
        self.set_existing_pos(entry.1, (idx + 1) as u32);
    }
}

#[cfg(test)]
mod tests {
    use super::{DENSE_DIRECT_THRESHOLD, IndexedMinHeap, Positions};

    #[test]
    fn maintains_order_and_breaks_ties_by_id() {
        let mut heap = IndexedMinHeap::with_capacity(6);
        heap.insert(2.0, 3);
        heap.insert(2.0, 1);
        heap.insert(1.0, 4);
        heap.insert(2.0, 0);
        heap.decrease_key(0.5, 3);
        heap.delete(4);
        heap.insert(-0.0, 5);
        heap.insert(0.0, 2);

        assert_eq!(heap.peek_min(), Some((0.0, 2)));
        let mut out = Vec::new();
        while let Some((v, id)) = heap.pop_min() {
            out.push((v, id));
        }
        assert_eq!(out, vec![(0.0, 2), (0.0, 5), (0.5, 3), (2.0, 0), (2.0, 1)]);
        assert!(heap.is_empty());
    }

    #[test]
    fn delete_supports_both_sift_directions() {
        let mut heap = IndexedMinHeap::with_capacity(8);
        for (val, id) in [
            (1.0, 0),
            (5.0, 1),
            (2.0, 2),
            (10.0, 3),
            (11.0, 4),
            (3.0, 5),
            (4.0, 6),
        ] {
            heap.insert(val, id);
        }
        heap.delete(3); // replaced with 4.0, which sifts up past 5.0
        heap.delete(2); // replaced with 3.0, checks sift down/up
        let mut out = Vec::new();
        while let Some(item) = heap.pop_min() {
            out.push(item);
        }
        assert_eq!(out, vec![(1.0, 0), (3.0, 5), (4.0, 6), (5.0, 1), (11.0, 4)]);
    }

    #[test]
    fn push_or_decrease_key_inserts_and_only_improves() {
        let mut heap = IndexedMinHeap::with_capacity(4);
        assert!(heap.push_or_decrease_key(5.0, 2));
        assert!(!heap.push_or_decrease_key(6.0, 2));
        assert!(!heap.push_or_decrease_key(5.0, 2));
        assert!(heap.push_or_decrease_key(1.5, 2));
        assert!(heap.push_or_decrease_key(3.0, 0));
        assert_eq!(heap.pop_min(), Some((1.5, 2)));
        assert_eq!(heap.pop_min(), Some((3.0, 0)));
        assert!(heap.is_empty());
    }

    #[test]
    fn sparse_mode_handles_churn_merged_ids_clear_and_promotion() {
        let n = DENSE_DIRECT_THRESHOLD * 4; // 8192 -> starts sparse
        let mut heap = IndexedMinHeap::with_capacities(0, n);
        assert!(matches!(
            heap.positions,
            Positions::Sparse { ref slots, .. } if slots.is_empty()
        ));

        // Heavy churn with merged IDs >= n must stay sparse and never resize to 2*n.
        for round in 0..200 {
            let id_a = n + round * 2;
            let id_b = n + round * 2 + 1;
            heap.insert((200 - round) as f64, id_a);
            heap.insert((round as f64) * 0.5, id_b);
            assert!(heap.contains(id_a));
            assert!(heap.contains(id_b));
            if round % 3 == 0 {
                heap.delete(id_a);
                assert!(!heap.contains(id_a));
            } else {
                let _ = heap.pop_min();
            }
        }
        assert!(matches!(heap.positions, Positions::Sparse { .. }));

        // Verify remaining items pop in exact sorted order.
        let mut prev = (-f64::INFINITY, 0usize);
        while let Some(item) = heap.pop_min() {
            assert!(item.0 > prev.0 || (item.0 == prev.0 && item.1 > prev.1));
            prev = item;
        }
        assert!(heap.is_empty());

        // Clear with a few live entries leaves the sparse table clean.
        for i in 0..10 {
            heap.insert((10 - i) as f64, i * 100);
        }
        heap.clear();
        assert!(heap.is_empty());
        assert!(!heap.contains(0));
        assert!(!heap.contains(900));

        // Inserting enough simultaneous items promotes to Dense cleanly.
        for i in 0..(n / 2) {
            heap.insert(((i * 7919) % n) as f64, i * 2);
        }
        assert!(matches!(heap.positions, Positions::Dense(_)));
        let mut count = 0;
        let mut prev_val = -f64::INFINITY;
        while let Some((v, id)) = heap.pop_min() {
            assert!(v >= prev_val);
            assert!(!heap.contains(id));
            prev_val = v;
            count += 1;
        }
        assert_eq!(count, n / 2);

        // On a large domain, promotes at the L1/L2 cap (SPARSE_MAX_CAP / 2) well below 25%.
        let big = 100_000usize;
        let mut big_heap = IndexedMinHeap::with_capacities(0, big);
        let limit = super::SPARSE_MAX_CAP / 2;
        for i in 0..=limit {
            big_heap.insert((limit - i) as f64, i * 13);
        }
        assert!(matches!(big_heap.positions, Positions::Dense(_)));
        assert_eq!(big_heap.pop_min(), Some((0.0, limit * 13)));
    }

    #[test]
    fn checked_capacity_and_position_boundaries_match_u32_limits() {
        let max_len = IndexedMinHeap::MAX_LEN;
        assert!(IndexedMinHeap::check_capacity(0));
        assert!(IndexedMinHeap::check_capacity(max_len));
        assert_eq!(IndexedMinHeap::checked_position(0), Some(1));
        assert_eq!(
            IndexedMinHeap::checked_position(max_len - 1),
            Some(u32::MAX)
        );
        assert_eq!(IndexedMinHeap::checked_position(max_len), None);
        assert_eq!(IndexedMinHeap::checked_position(usize::MAX), None);
        if max_len < usize::MAX {
            assert!(!IndexedMinHeap::check_capacity(max_len + 1));
        }
    }
}
