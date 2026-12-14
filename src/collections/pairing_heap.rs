//! Two-tier index-based pairing-heap arena for adaptive Goemans-Williamson growth.
//!
//! Adapted from the reference pairing heap in `pcst_fast` (`src/pairing_heap.h`,
//! commit `25ab31a245b2278848b5a8814924cdb3039b4279`, MIT License).
//! Uses a non-reallocating contiguous primary slab for single-indirection hot-path
//! indexing, backed by fixed-size 128 KiB overflow chunks and an intrusive
//! free-list so stale-node bursts never trigger multi-MiB `Vec` reallocations.

pub(crate) const NONE: usize = usize::MAX;
const NONE_U32: u32 = u32::MAX;

// 4,096 nodes * 32 bytes = 128 KiB per overflow chunk: well below multi-MiB
// allocator large-cache thresholds so pathological stale bursts never cause
// multi-MiB `Vec::realloc` churn across repeated solves.
const OVERFLOW_SHIFT: usize = 12;
const OVERFLOW_LEN: usize = 1 << OVERFLOW_SHIFT;
const OVERFLOW_MASK: usize = OVERFLOW_LEN - 1;

#[derive(Clone, Copy, Debug)]
struct HeapNode {
    value: f64,
    child_offset: f64,
    sibling: u32,
    child: u32,
    payload: u32,
}

const _: () = assert!(std::mem::size_of::<HeapNode>() == 32);

/// Maximum valid `u32` arena handle (`u32::MAX - 1`, reserving `u32::MAX` as sentinel).
pub(crate) const MAX_HANDLE: usize = (NONE_U32 as usize) - 1;

#[inline]
pub(crate) const fn checked_handle(handle: usize) -> Option<u32> {
    if handle <= MAX_HANDLE {
        Some(handle as u32)
    } else {
        None
    }
}

#[inline]
pub(crate) const fn checked_primary_capacity(capacity: usize) -> Option<usize> {
    if capacity == 0 {
        return Some(0);
    }
    let eighth = capacity / 8;
    let headroom = if eighth > 64 { eighth } else { 64 };
    match capacity.checked_add(headroom) {
        Some(primary_cap) if primary_cap < NONE_U32 as usize => Some(primary_cap),
        _ => None,
    }
}

#[inline]
fn handle_to_u32(handle: usize) -> u32 {
    checked_handle(handle).expect("pairing heap handle exceeds u32::MAX - 1")
}

/// Shared arena holding all pairing-heap nodes and scratch storage for a solve.
#[derive(Debug)]
pub(crate) struct PairingHeapArena {
    primary: Vec<HeapNode>,
    primary_cap: usize,
    overflow: Vec<Vec<HeapNode>>,
    free_head: u32,
    scratch: Vec<u32>,
}

impl PairingHeapArena {
    pub(crate) const MAX_HANDLE: usize = MAX_HANDLE;

    #[inline]
    pub(crate) const fn checked_primary_capacity(capacity: usize) -> Option<usize> {
        checked_primary_capacity(capacity)
    }

    pub(crate) fn try_with_capacity(capacity: usize) -> Option<Self> {
        let primary_cap = Self::checked_primary_capacity(capacity)?;
        Some(Self {
            primary: Vec::with_capacity(primary_cap),
            primary_cap,
            overflow: Vec::new(),
            free_head: NONE_U32,
            scratch: Vec::new(),
        })
    }

    #[cfg(test)]
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self::try_with_capacity(capacity)
            .expect("pairing heap primary capacity exceeds u32::MAX - 1")
    }

    pub(crate) fn clear(&mut self) {
        self.primary.clear();
        self.overflow.clear();
        self.free_head = NONE_U32;
        self.scratch.clear();
    }

    #[cold]
    #[inline(never)]
    fn overflow_node(&self, handle: usize) -> &HeapNode {
        debug_assert!(handle >= self.primary_cap);
        let idx = handle - self.primary_cap;
        &self.overflow[idx >> OVERFLOW_SHIFT][idx & OVERFLOW_MASK]
    }

    #[cold]
    #[inline(never)]
    fn overflow_node_mut(&mut self, handle: usize) -> &mut HeapNode {
        debug_assert!(handle >= self.primary_cap);
        let idx = handle - self.primary_cap;
        &mut self.overflow[idx >> OVERFLOW_SHIFT][idx & OVERFLOW_MASK]
    }

    #[inline(always)]
    fn node(&self, handle: u32) -> &HeapNode {
        let h = handle as usize;
        match self.primary.get(h) {
            Some(node) => node,
            None => self.overflow_node(h),
        }
    }

    #[inline(always)]
    fn node_mut(&mut self, handle: u32) -> &mut HeapNode {
        let h = handle as usize;
        if h < self.primary.len() {
            &mut self.primary[h]
        } else {
            self.overflow_node_mut(h)
        }
    }

    #[cold]
    #[inline(never)]
    fn alloc_overflow(&mut self, node: HeapNode) -> u32 {
        debug_assert_eq!(self.primary.len(), self.primary_cap);
        if self.overflow.last().is_none_or(|c| c.len() == OVERFLOW_LEN) {
            self.overflow.push(Vec::with_capacity(OVERFLOW_LEN));
        }
        let chunk_idx = self.overflow.len() - 1;
        let chunk = &mut self.overflow[chunk_idx];
        let offset = chunk.len();
        chunk.push(node);
        let handle = self.primary_cap + ((chunk_idx << OVERFLOW_SHIFT) | offset);
        handle_to_u32(handle)
    }

    fn alloc(&mut self, value: f64, payload: usize) -> u32 {
        let payload_u32 = handle_to_u32(payload);
        let node = HeapNode {
            value,
            child_offset: 0.0,
            sibling: NONE_U32,
            child: NONE_U32,
            payload: payload_u32,
        };
        if self.free_head != NONE_U32 {
            let handle = self.free_head;
            let slot = self.node_mut(handle);
            let next = slot.sibling;
            *slot = node;
            self.free_head = next;
            handle
        } else if self.primary.len() < self.primary_cap {
            let handle = self.primary.len() as u32;
            self.primary.push(node);
            handle
        } else {
            self.alloc_overflow(node)
        }
    }

    #[inline]
    fn free(&mut self, handle: u32) {
        let next = self.free_head;
        let slot = self.node_mut(handle);
        slot.sibling = next;
        slot.payload = NONE_U32;
        self.free_head = handle;
    }

    #[inline]
    pub(crate) fn mark_stale(&mut self, handle: usize) {
        if handle != NONE {
            self.node_mut(handle as u32).payload = NONE_U32;
        }
    }

    fn link(&mut self, a: u32, b: u32) -> u32 {
        if a == NONE_U32 {
            return b;
        }
        if b == NONE_U32 {
            return a;
        }
        let (smaller, larger) = if self.node(a).value < self.node(b).value {
            (a, b)
        } else {
            (b, a)
        };
        let (smaller_child, smaller_offset) = {
            let smaller_node = self.node(smaller);
            (smaller_node.child, smaller_node.child_offset)
        };

        let larger_node = self.node_mut(larger);
        larger_node.sibling = smaller_child;
        larger_node.value -= smaller_offset;
        larger_node.child_offset -= smaller_offset;
        self.node_mut(smaller).child = larger;
        smaller
    }
}

/// A meldable min-heap handle referencing nodes inside a [`PairingHeapArena`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct PairingHeap {
    root: u32,
}

impl PairingHeap {
    pub(crate) const fn new() -> Self {
        Self { root: NONE_U32 }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) const fn is_empty(&self) -> bool {
        self.root == NONE_U32
    }

    #[inline]
    pub(crate) fn get_min(&self, arena: &PairingHeapArena) -> Option<(f64, usize)> {
        if self.root == NONE_U32 {
            None
        } else {
            let node = arena.node(self.root);
            let payload = if node.payload == NONE_U32 {
                NONE
            } else {
                node.payload as usize
            };
            Some((node.value, payload))
        }
    }

    pub(crate) fn insert(
        &mut self,
        arena: &mut PairingHeapArena,
        value: f64,
        payload: usize,
    ) -> usize {
        let handle = arena.alloc(value, payload);
        self.root = arena.link(self.root, handle);
        handle as usize
    }

    #[inline]
    pub(crate) fn add_to_heap(&mut self, arena: &mut PairingHeapArena, delta: f64) {
        if self.root != NONE_U32 {
            let node = arena.node_mut(self.root);
            node.value += delta;
            node.child_offset += delta;
        }
    }

    /// Lazily pops stale (`payload == NONE`) or otherwise dead root nodes
    /// until the heap is empty or its root satisfies `is_live(payload)`,
    /// returning the live minimum `(value, payload)` if any.
    pub(crate) fn clean_min<F>(
        &mut self,
        arena: &mut PairingHeapArena,
        mut is_live: F,
    ) -> Option<(f64, usize)>
    where
        F: FnMut(usize) -> bool,
    {
        while let Some((val, payload)) = self.get_min(arena) {
            if payload != NONE && is_live(payload) {
                return Some((val, payload));
            }
            let _ = self.delete_min(arena);
        }
        None
    }

    pub(crate) fn delete_min(&mut self, arena: &mut PairingHeapArena) -> Option<(f64, usize)> {
        if self.root == NONE_U32 {
            return None;
        }
        let result = self.root;
        let (result_value, result_payload_u32, result_offset, mut cur_child) = {
            let root = arena.node(result);
            (root.value, root.payload, root.child_offset, root.child)
        };
        let result_payload = if result_payload_u32 == NONE_U32 {
            NONE
        } else {
            result_payload_u32 as usize
        };

        arena.scratch.clear();
        while cur_child != NONE_U32 {
            arena.scratch.push(cur_child);
            let child = arena.node_mut(cur_child);
            let next_child = child.sibling;
            child.sibling = NONE_U32;
            child.value += result_offset;
            child.child_offset += result_offset;
            cur_child = next_child;
        }

        let len = arena.scratch.len();
        let mut i = 0;
        while i + 2 <= len {
            let a = arena.scratch[i];
            let b = arena.scratch[i + 1];
            let linked = arena.link(a, b);
            arena.scratch[i / 2] = linked;
            i += 2;
        }
        let new_len = if i != len {
            let last = arena.scratch[i];
            arena.scratch[i / 2] = last;
            i / 2 + 1
        } else {
            i / 2
        };
        arena.scratch.truncate(new_len);

        if new_len > 0 {
            let mut new_root = arena.scratch[new_len - 1];
            for idx in (0..new_len - 1).rev() {
                let next = arena.scratch[idx];
                new_root = arena.link(new_root, next);
            }
            self.root = new_root;
        } else {
            self.root = NONE_U32;
        }

        arena.free(result);
        Some((result_value, result_payload))
    }

    pub(crate) fn meld(
        arena: &mut PairingHeapArena,
        a: &mut PairingHeap,
        b: &mut PairingHeap,
    ) -> PairingHeap {
        let root = arena.link(a.root, b.root);
        a.root = NONE_U32;
        b.root = NONE_U32;
        PairingHeap { root }
    }
}

#[cfg(test)]
mod tests {
    use super::{OVERFLOW_LEN, PairingHeap, PairingHeapArena};

    #[test]
    fn insert_add_meld_and_pop_in_sorted_order() {
        let mut arena = PairingHeapArena::with_capacity(8);
        let mut h1 = PairingHeap::new();
        let mut h2 = PairingHeap::new();

        h1.insert(&mut arena, 5.0, 0);
        let handle = h1.insert(&mut arena, 10.0, 1);
        h1.add_to_heap(&mut arena, 2.0); // now {7, 12}
        arena.mark_stale(handle);
        h1.insert(&mut arena, 3.0, 1); // now {3, 7} (plus stale 12)

        h2.insert(&mut arena, 4.0, 2);
        h2.insert(&mut arena, 8.0, 3);
        h2.add_to_heap(&mut arena, 1.0); // now {5, 9}

        let mut merged = PairingHeap::meld(&mut arena, &mut h1, &mut h2);
        assert!(h1.is_empty());
        assert!(h2.is_empty());

        let mut popped = Vec::new();
        loop {
            merged.clean_min(&mut arena, |_| true);
            match merged.delete_min(&mut arena) {
                Some(item) => popped.push(item),
                None => break,
            }
        }
        assert_eq!(popped, vec![(3.0, 1), (5.0, 2), (7.0, 0), (9.0, 3)]);
    }

    #[test]
    fn clean_min_discards_invalidated_root_and_preserves_descendant_offsets() {
        let mut arena = PairingHeapArena::with_capacity(4);
        let mut heap = PairingHeap::new();
        let root_handle = heap.insert(&mut arena, 10.0, 0);
        heap.insert(&mut arena, 20.0, 1);
        heap.add_to_heap(&mut arena, 5.0); // {15 (0), 25 (1)}
        arena.mark_stale(root_handle);
        heap.insert(&mut arena, 30.0, 0); // new key larger than stale root

        assert_eq!(heap.clean_min(&mut arena, |_| true), Some((25.0, 1)));
        assert_eq!(heap.delete_min(&mut arena), Some((25.0, 1)));
        assert_eq!(heap.clean_min(&mut arena, |_| true), Some((30.0, 0)));
        assert_eq!(heap.delete_min(&mut arena), Some((30.0, 0)));
        assert_eq!(heap.clean_min(&mut arena, |_| true), None);
        assert!(heap.is_empty());
    }

    #[test]
    fn spills_from_primary_into_overflow_chunks_and_recycles_via_free_head() {
        // Small primary slab spilling across >2 overflow chunks without ever
        // reallocating `primary`, exercising boundary handles and cross-tier
        // intrusive free-list recycling.
        let mut arena = PairingHeapArena::with_capacity(16);
        let primary_cap = arena.primary_cap;
        let primary_ptr = arena.primary.as_ptr();
        let total = primary_cap + OVERFLOW_LEN * 2 + 17;
        let mut heap = PairingHeap::new();
        let mut handles = Vec::with_capacity(total);

        for i in 0..total {
            let key = ((i * 7919) % total) as f64;
            handles.push(heap.insert(&mut arena, key, i));
        }
        // Primary slab must never reallocate.
        assert_eq!(arena.primary.len(), primary_cap);
        assert_eq!(arena.primary.capacity(), primary_cap);
        assert_eq!(arena.primary.as_ptr(), primary_ptr);
        assert_eq!(arena.overflow.len(), 3);
        assert_eq!(arena.overflow[0].len(), OVERFLOW_LEN);
        assert_eq!(arena.overflow[1].len(), OVERFLOW_LEN);
        assert_eq!(arena.overflow[2].len(), 17);

        let boundary_indices = [
            0,
            primary_cap - 1,
            primary_cap,
            primary_cap + OVERFLOW_LEN - 1,
            primary_cap + OVERFLOW_LEN,
            primary_cap + OVERFLOW_LEN + 1,
            total - 1,
        ];
        for &idx in &boundary_indices {
            arena.mark_stale(handles[idx]);
        }
        heap.add_to_heap(&mut arena, 3.5);

        let mut popped = Vec::with_capacity(total);
        while heap.clean_min(&mut arena, |_| true).is_some() {
            popped.push(heap.delete_min(&mut arena).unwrap());
        }
        assert_eq!(popped.len(), total - boundary_indices.len());
        assert!(popped.windows(2).all(|w| w[0].0 <= w[1].0));
        assert!(heap.is_empty());

        // Re-inserting `total` nodes must reuse both primary and overflow via free_head.
        let overflow_chunks_before = arena.overflow.len();
        let tail_len_before = arena.overflow[overflow_chunks_before - 1].len();
        for i in 0..total {
            heap.insert(&mut arena, (total - i) as f64, i);
        }
        assert_eq!(arena.primary.as_ptr(), primary_ptr);
        assert_eq!(arena.overflow.len(), overflow_chunks_before);
        assert_eq!(
            arena.overflow[overflow_chunks_before - 1].len(),
            tail_len_before
        );
        assert_eq!(heap.get_min(&arena), Some((1.0, total - 1)));
    }

    #[test]
    fn zero_capacity_arena_allocates_directly_in_overflow() {
        let mut arena = PairingHeapArena::with_capacity(0);
        assert_eq!(arena.primary_cap, 0);
        let mut heap = PairingHeap::new();
        for i in 0..32 {
            heap.insert(&mut arena, (32 - i) as f64, i);
        }
        assert!(arena.primary.is_empty());
        assert_eq!(arena.overflow.len(), 1);
        assert_eq!(heap.delete_min(&mut arena), Some((1.0, 31)));
    }

    #[test]
    fn checked_capacity_and_handle_boundaries_match_u32_limits() {
        use super::{HeapNode, MAX_HANDLE, checked_handle, checked_primary_capacity};

        assert_eq!(std::mem::size_of::<HeapNode>(), 32);
        assert_eq!(std::mem::size_of::<HeapNode>() * OVERFLOW_LEN, 128 * 1024);

        assert_eq!(checked_handle(0), Some(0));
        assert_eq!(checked_handle(MAX_HANDLE), Some(u32::MAX - 1));
        assert_eq!(checked_handle(MAX_HANDLE + 1), None);
        assert_eq!(checked_handle(usize::MAX), None);

        assert_eq!(checked_primary_capacity(0), Some(0));
        assert_eq!(checked_primary_capacity(1), Some(65));
        assert_eq!(checked_primary_capacity(512), Some(576));
        assert_eq!(checked_primary_capacity(520), Some(585));

        // Exact upper threshold: largest `c` with `c + c / 8 <= u32::MAX - 1`.
        let max_valid = (MAX_HANDLE as u64 * 8 / 9) as usize;
        // Adjust to the exact boundary where primary_cap <= MAX_HANDLE.
        let mut boundary = max_valid;
        while checked_primary_capacity(boundary + 1).is_some() {
            boundary += 1;
        }
        assert!(checked_primary_capacity(boundary).is_some());
        assert_eq!(checked_primary_capacity(boundary + 1), None);
        assert_eq!(checked_primary_capacity(u32::MAX as usize), None);
        assert_eq!(checked_primary_capacity(usize::MAX), None);
    }
}
