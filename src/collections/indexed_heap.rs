//! Indexed binary min-heap with deterministic `(value, id)` tie-breaking.
//!
//! Uses `0` as the absent sentinel in `positions` (`idx + 1` when present) so
//! large sparse workspaces stay zero-initialized (`calloc`) without faulting
//! untouched pages and reset in O(|heap|) via [`IndexedMinHeap::clear`].

const ABSENT: u32 = 0;

#[inline]
fn entry_less(a: (f64, usize), b: (f64, usize)) -> bool {
    if a.0 == b.0 {
        a.1 < b.1
    } else {
        a.0.total_cmp(&b.0).is_lt()
    }
}

/// An indexed binary min-heap keyed by finite `f64` values with `usize` IDs.
///
/// Ties are broken deterministically by smaller `id`. After warmup, operations
/// perform no heap allocations.
#[derive(Debug)]
pub(crate) struct IndexedMinHeap {
    heap: Vec<(f64, usize)>,
    positions: Vec<u32>,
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
        Self {
            heap: Vec::with_capacity(heap_capacity),
            positions: vec![ABSENT; id_capacity],
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        for &(_, id) in &self.heap {
            self.positions[id] = ABSENT;
        }
        self.heap.clear();
    }

    #[inline]
    pub(crate) fn iter_ids(&self) -> impl Iterator<Item = usize> + '_ {
        self.heap.iter().map(|&(_, id)| id)
    }

    #[inline]
    pub(crate) fn contains(&self, id: usize) -> bool {
        id < self.positions.len() && self.positions[id] != ABSENT
    }

    #[inline]
    pub(crate) fn peek_min(&self) -> Option<(f64, usize)> {
        self.heap.first().copied()
    }

    pub(crate) fn pop_min(&mut self) -> Option<(f64, usize)> {
        let min = self.heap.first().copied()?;
        self.positions[min.1] = ABSENT;
        let last = self.heap.pop().unwrap();
        if !self.heap.is_empty() {
            self.heap[0] = last;
            self.positions[last.1] = 1;
            self.sift_down(0);
        }
        Some(min)
    }

    pub(crate) fn insert(&mut self, value: f64, id: usize) {
        debug_assert!(!value.is_nan());
        if id >= self.positions.len() {
            self.positions.resize(id + 1, ABSENT);
        }
        debug_assert_eq!(self.positions[id], ABSENT, "id {id} already in heap");
        let idx = self.heap.len();
        let pos = Self::checked_position(idx).expect("indexed heap capacity exceeds u32::MAX");
        self.heap.push((value, id));
        self.positions[id] = pos;
        self.sift_up(idx);
    }

    #[cfg(test)]
    pub(crate) fn decrease_key(&mut self, new_value: f64, id: usize) {
        debug_assert!(!new_value.is_nan());
        let pos = self.positions[id];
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
    #[cfg(test)]
    pub(crate) fn push_or_decrease_key(&mut self, value: f64, id: usize) -> bool {
        debug_assert!(!value.is_nan());
        if id < self.positions.len() {
            let pos = self.positions[id];
            if pos != ABSENT {
                let idx = (pos - 1) as usize;
                if value < self.heap[idx].0 {
                    self.heap[idx].0 = value;
                    self.sift_up(idx);
                    return true;
                }
                return false;
            }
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
        let pos = self.positions[id];
        debug_assert_ne!(pos, ABSENT, "id {id} not in heap");
        let idx = (pos - 1) as usize;
        self.positions[id] = ABSENT;
        let last_idx = self.heap.len() - 1;
        let last = self.heap.pop().unwrap();
        if idx < last_idx {
            self.heap[idx] = last;
            self.positions[last.1] = (idx + 1) as u32;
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
                self.positions[parent_entry.1] = (idx + 1) as u32;
                idx = parent;
            } else {
                break;
            }
        }
        self.heap[idx] = entry;
        self.positions[entry.1] = (idx + 1) as u32;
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
                self.positions[child_entry.1] = (idx + 1) as u32;
                idx = best_child;
            } else {
                break;
            }
        }
        self.heap[idx] = entry;
        self.positions[entry.1] = (idx + 1) as u32;
    }
}

#[cfg(test)]
mod tests {
    use super::IndexedMinHeap;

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
