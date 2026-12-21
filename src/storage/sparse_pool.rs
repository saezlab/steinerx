//! Generation-stamped sparse object pool backed by an adaptive sparse-to-dense index.

use super::fib_hash;

const SLOT_MASK: u64 = 0xFFFF_FFFF;
/// Domains up to this size start directly in dense `Vec<u64>` mode (<= 16 KiB).
const DENSE_DIRECT_THRESHOLD: usize = 2048;
/// Initial power-of-two capacity when the first entry is inserted in sparse mode (1 KiB).
const SPARSE_INIT_CAP: usize = 64;
/// Maximum power-of-two slot capacity kept in sparse hash mode (4,096 * 16 B = 64 KiB,
/// holding up to 2,048 entries in L1/L2 cache before promoting to dense indexing).
const SPARSE_MAX_CAP: usize = 4096;

#[inline(always)]
const fn pack_index(generation: u32, slot: u32) -> u64 {
    ((generation as u64) << 32) | (slot as u64)
}

#[derive(Clone, Copy, Debug, Default)]
struct SparseSlot {
    key: u32,
    /// Packed `[generation:32 | slot:32]`.
    meta: u64,
}

#[derive(Debug)]
enum PoolIndex {
    Sparse { slots: Vec<SparseSlot>, shift: u32 },
    Dense(Vec<u64>),
}

/// Maps sparse integer keys `0..len` to densely packed `entries: Vec<T>` with
/// O(1) lookup and O(1) reset (amortized over generation wraparound).
///
/// For large domains (`len > 2048`), allocates zero index bytes up front and
/// uses a compact open-addressed hash table while sparse, promoting
/// transparently to a dense `Vec<u64>` when a query materializes >= 25% of `len`.
#[derive(Debug)]
pub(crate) struct SparsePool<T> {
    capacity: usize,
    index: PoolIndex,
    entries: Vec<T>,
    generation: u32,
}

impl<T> SparsePool<T> {
    /// Maximum number of entries representable with 32-bit slot indices (`0..u32::MAX`).
    pub(crate) const MAX_LEN: usize = u32::MAX as usize;

    #[inline]
    pub(crate) const fn check_capacity(len: usize) -> bool {
        len <= Self::MAX_LEN
    }

    #[inline]
    pub(crate) const fn checked_slot(slot: usize) -> Option<u32> {
        if slot < Self::MAX_LEN {
            Some(slot as u32)
        } else {
            None
        }
    }

    pub(crate) fn new(len: usize) -> Self {
        let index = if len <= DENSE_DIRECT_THRESHOLD || len > u32::MAX as usize {
            PoolIndex::Dense(vec![0u64; len])
        } else {
            PoolIndex::Sparse {
                slots: Vec::new(),
                shift: 0,
            }
        };
        Self {
            capacity: len,
            index,
            entries: Vec::new(),
            generation: 1,
        }
    }

    #[inline]
    pub(crate) fn reset(&mut self) {
        self.entries.clear();
        if self.generation == u32::MAX {
            match &mut self.index {
                PoolIndex::Sparse { slots, .. } => {
                    for s in slots.iter_mut() {
                        s.meta = 0;
                    }
                }
                PoolIndex::Dense(index) => index.fill(0),
            }
            self.generation = 1;
        } else {
            self.generation += 1;
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub(crate) fn reserve(&mut self, additional: usize) {
        self.entries.reserve(additional);
        if matches!(self.index, PoolIndex::Sparse { .. }) {
            let projected = self.entries.len().saturating_add(additional);
            if projected.saturating_mul(2) > SPARSE_MAX_CAP || projected >= self.capacity / 4 {
                self.promote_to_dense();
            }
        }
    }

    #[inline(always)]
    pub(crate) fn slot(&self, id: usize) -> Option<usize> {
        debug_assert!(id < self.capacity);
        match &self.index {
            PoolIndex::Dense(index) => {
                let raw = index[id];
                if (raw >> 32) as u32 == self.generation {
                    Some((raw & SLOT_MASK) as usize)
                } else {
                    None
                }
            }
            PoolIndex::Sparse { slots, shift } => {
                if slots.is_empty() {
                    return None;
                }
                let target = id as u32;
                let mask = slots.len() - 1;
                let mut idx = fib_hash(id, *shift);
                loop {
                    let s = slots[idx];
                    if (s.meta >> 32) as u32 != self.generation {
                        return None;
                    }
                    if s.key == target {
                        return Some((s.meta & SLOT_MASK) as usize);
                    }
                    idx = (idx + 1) & mask;
                }
            }
        }
    }

    #[inline(always)]
    pub(crate) fn contains(&self, id: usize) -> bool {
        self.slot(id).is_some()
    }

    #[inline(always)]
    pub(crate) fn get(&self, id: usize) -> Option<&T> {
        self.slot(id).map(|slot| &self.entries[slot])
    }

    /// Returns a reference to an entry already materialized in the current generation.
    #[inline(always)]
    pub(crate) fn get_stamped(&self, id: usize) -> &T {
        let slot = self
            .slot(id)
            .expect("get_stamped called on unmaterialized key");
        &self.entries[slot]
    }

    /// Returns a mutable reference to an entry already materialized in the current generation.
    #[inline(always)]
    pub(crate) fn get_stamped_mut(&mut self, id: usize) -> &mut T {
        let slot = self
            .slot(id)
            .expect("get_stamped_mut called on unmaterialized key");
        &mut self.entries[slot]
    }

    #[inline]
    pub(crate) fn insert(&mut self, id: usize, value: T) -> usize {
        debug_assert!(id < self.capacity);
        match &mut self.index {
            PoolIndex::Dense(index) => {
                let raw = index[id];
                if (raw >> 32) as u32 == self.generation {
                    let slot = (raw & SLOT_MASK) as usize;
                    self.entries[slot] = value;
                    slot
                } else {
                    let slot = self.entries.len();
                    let slot_u32 = Self::checked_slot(slot).expect("sparse pool exceeds u32::MAX");
                    self.entries.push(value);
                    index[id] = pack_index(self.generation, slot_u32);
                    slot
                }
            }
            PoolIndex::Sparse { .. } => self.insert_sparse(id, value),
        }
    }

    #[inline]
    pub(crate) fn get_or_insert_with(&mut self, id: usize, f: impl FnOnce() -> T) -> &mut T {
        debug_assert!(id < self.capacity);
        match &mut self.index {
            PoolIndex::Dense(index) => {
                let raw = index[id];
                let slot = if (raw >> 32) as u32 == self.generation {
                    (raw & SLOT_MASK) as usize
                } else {
                    let s = self.entries.len();
                    let slot_u32 = Self::checked_slot(s).expect("sparse pool exceeds u32::MAX");
                    self.entries.push(f());
                    index[id] = pack_index(self.generation, slot_u32);
                    s
                };
                &mut self.entries[slot]
            }
            PoolIndex::Sparse { .. } => {
                let slot = self.get_or_insert_sparse(id, f);
                &mut self.entries[slot]
            }
        }
    }

    fn insert_sparse(&mut self, id: usize, value: T) -> usize {
        let generation = self.generation;
        let target = id as u32;
        let entries_len = self.entries.len();
        let need_grow = match &mut self.index {
            PoolIndex::Sparse { slots, shift } => {
                if slots.is_empty() {
                    true
                } else {
                    let mask = slots.len() - 1;
                    let mut idx = fib_hash(id, *shift);
                    loop {
                        let s = slots[idx];
                        if (s.meta >> 32) as u32 != generation {
                            if (entries_len + 1) * 2 > slots.len() {
                                break true;
                            }
                            let slot_u32 = Self::checked_slot(entries_len)
                                .expect("sparse pool exceeds u32::MAX");
                            self.entries.push(value);
                            slots[idx] = SparseSlot {
                                key: target,
                                meta: pack_index(generation, slot_u32),
                            };
                            return entries_len;
                        }
                        if s.key == target {
                            let slot = (s.meta & SLOT_MASK) as usize;
                            self.entries[slot] = value;
                            return slot;
                        }
                        idx = (idx + 1) & mask;
                    }
                }
            }
            PoolIndex::Dense(_) => unreachable!(),
        };
        debug_assert!(need_grow);
        self.grow_or_promote();
        self.insert(id, value)
    }

    fn get_or_insert_sparse(&mut self, id: usize, f: impl FnOnce() -> T) -> usize {
        let generation = self.generation;
        let target = id as u32;
        let entries_len = self.entries.len();
        let need_grow = match &mut self.index {
            PoolIndex::Sparse { slots, shift } => {
                if slots.is_empty() {
                    true
                } else {
                    let mask = slots.len() - 1;
                    let mut idx = fib_hash(id, *shift);
                    loop {
                        let s = slots[idx];
                        if (s.meta >> 32) as u32 != generation {
                            if (entries_len + 1) * 2 > slots.len() {
                                break true;
                            }
                            let slot_u32 = Self::checked_slot(entries_len)
                                .expect("sparse pool exceeds u32::MAX");
                            self.entries.push(f());
                            slots[idx] = SparseSlot {
                                key: target,
                                meta: pack_index(generation, slot_u32),
                            };
                            return entries_len;
                        }
                        if s.key == target {
                            return (s.meta & SLOT_MASK) as usize;
                        }
                        idx = (idx + 1) & mask;
                    }
                }
            }
            PoolIndex::Dense(_) => unreachable!(),
        };
        debug_assert!(need_grow);
        self.grow_or_promote();
        match &mut self.index {
            PoolIndex::Dense(index) => {
                let raw = index[id];
                if (raw >> 32) as u32 == generation {
                    (raw & SLOT_MASK) as usize
                } else {
                    let s = self.entries.len();
                    let slot_u32 = Self::checked_slot(s).expect("sparse pool exceeds u32::MAX");
                    self.entries.push(f());
                    index[id] = pack_index(generation, slot_u32);
                    s
                }
            }
            PoolIndex::Sparse { .. } => self.get_or_insert_sparse(id, f),
        }
    }

    #[cold]
    #[inline(never)]
    fn promote_to_dense(&mut self) {
        let generation = self.generation;
        let PoolIndex::Sparse { slots, .. } = &self.index else {
            return;
        };
        let mut dense = vec![0u64; self.capacity];
        for &s in slots.iter() {
            if (s.meta >> 32) as u32 == generation {
                dense[s.key as usize] = s.meta;
            }
        }
        self.index = PoolIndex::Dense(dense);
    }

    #[cold]
    #[inline(never)]
    fn grow_or_promote(&mut self) {
        let generation = self.generation;
        let next_cap = match &self.index {
            PoolIndex::Sparse { slots, .. } => {
                if slots.is_empty() {
                    SPARSE_INIT_CAP
                } else {
                    slots.len() * 2
                }
            }
            PoolIndex::Dense(_) => return,
        };

        // Promote to dense once sparse slots would exceed the L1/L2 cap or
        // match dense storage (8 B/entry).
        if next_cap > SPARSE_MAX_CAP || next_cap.saturating_mul(2) >= self.capacity {
            self.promote_to_dense();
            return;
        }

        let PoolIndex::Sparse { slots, shift } = &mut self.index else {
            unreachable!()
        };
        let new_shift = 64 - next_cap.trailing_zeros();
        let mask = next_cap - 1;
        let mut new_slots = vec![SparseSlot::default(); next_cap];
        for &s in slots.iter() {
            if (s.meta >> 32) as u32 == generation {
                let mut idx = fib_hash(s.key as usize, new_shift);
                while new_slots[idx].meta != 0 {
                    idx = (idx + 1) & mask;
                }
                new_slots[idx] = s;
            }
        }
        *slots = new_slots;
        *shift = new_shift;
    }

    #[cfg(test)]
    pub(crate) fn force_near_wrap(&mut self) {
        self.generation = u32::MAX - 1;
    }
}

#[cfg(test)]
mod tests {
    use super::{DENSE_DIRECT_THRESHOLD, PoolIndex, SparsePool};

    #[test]
    fn allocates_densely_overwrites_resets_and_wraps() {
        let mut pool = SparsePool::new(16);
        assert!(matches!(pool.index, PoolIndex::Dense(_)));
        assert_eq!(pool.len(), 0);
        assert!(!pool.contains(5));
        assert_eq!(pool.get(5), None);

        let s5 = pool.insert(5, 50);
        let s12 = pool.insert(12, 120);
        assert_eq!(s5, 0);
        assert_eq!(s12, 1);
        assert_eq!(pool.len(), 2);
        assert_eq!(pool.get(5), Some(&50));
        assert_eq!(pool.get_stamped(12), &120);

        // Overwrite existing entry in place without growing pool.
        assert_eq!(pool.insert(5, 55), 0);
        assert_eq!(pool.len(), 2);
        assert_eq!(pool.get_stamped(5), &55);

        *pool.get_or_insert_with(3, || 30) += 3;
        assert_eq!(pool.get(3), Some(&33));
        assert_eq!(pool.len(), 3);

        pool.reset();
        assert_eq!(pool.len(), 0);
        assert!(!pool.contains(5));
        assert_eq!(pool.get(3), None);

        pool.force_near_wrap();
        pool.insert(7, 70);
        pool.reset(); // generation == u32::MAX
        assert!(!pool.contains(7));
        pool.insert(9, 90);
        assert_eq!(pool.get(9), Some(&90));
        pool.reset(); // wraps to 1 and clears index
        assert!(!pool.contains(7));
        assert!(!pool.contains(9));
        pool.insert(9, 99);
        assert_eq!(pool.get_stamped(9), &99);
    }

    #[test]
    fn sparse_mode_rehashes_wraps_and_promotes() {
        let n = DENSE_DIRECT_THRESHOLD * 2; // 4096 -> starts sparse
        let mut pool = SparsePool::new(n);
        assert!(matches!(
            pool.index,
            PoolIndex::Sparse { ref slots, .. } if slots.is_empty()
        ));
        assert!(!pool.contains(123));

        for i in 0..150 {
            let k = (i * 31 + 5) % n;
            pool.insert(k, i * 10);
        }
        assert!(matches!(pool.index, PoolIndex::Sparse { .. }));
        assert_eq!(pool.len(), 150);
        // Overwrite and get_or_insert_with on existing and new keys.
        pool.insert(5, 999);
        assert_eq!(pool.get_stamped(5), &999);
        *pool.get_or_insert_with(5, || 0) += 1;
        assert_eq!(pool.get_stamped(5), &1000);
        *pool.get_or_insert_with(4000, || 77) += 3;
        assert_eq!(pool.get(4000), Some(&80));

        // Wrap in sparse mode.
        pool.force_near_wrap();
        pool.insert(10, 1);
        pool.reset();
        assert_eq!(pool.get(10), None);
        pool.insert(20, 2);
        assert_eq!(pool.get(20), Some(&2));
        pool.reset();
        assert_eq!(pool.get(20), None);

        // Promote to Dense via insertions while preserving all entries.
        for i in 0..(n / 2) {
            pool.insert(i * 2, i);
        }
        assert!(matches!(pool.index, PoolIndex::Dense(_)));
        for i in 0..n {
            if i % 2 == 0 {
                assert_eq!(pool.get(i), Some(&(i / 2)));
            } else {
                assert_eq!(pool.get(i), None);
            }
        }

        // On a large domain, sparse mode promotes at the L1/L2 cap well below 25%.
        let big = 100_000usize;
        let mut big_pool = SparsePool::new(big);
        let limit = super::SPARSE_MAX_CAP / 2;
        for i in 0..=limit {
            big_pool.insert(i * 23, i + 7);
        }
        assert!(matches!(big_pool.index, PoolIndex::Dense(_)));
        for i in 0..=limit {
            assert_eq!(big_pool.get(i * 23), Some(&(i + 7)));
        }
        assert_eq!(big_pool.get(1), None);
    }

    #[test]
    fn checked_capacity_and_slot_boundaries_match_u32_limits() {
        let max_len = SparsePool::<u8>::MAX_LEN;
        assert!(SparsePool::<u8>::check_capacity(0));
        assert!(SparsePool::<u8>::check_capacity(max_len));
        assert_eq!(SparsePool::<u8>::checked_slot(0), Some(0));
        assert_eq!(
            SparsePool::<u8>::checked_slot(max_len - 1),
            Some(u32::MAX - 1)
        );
        assert_eq!(SparsePool::<u8>::checked_slot(max_len), None);
        assert_eq!(SparsePool::<u8>::checked_slot(usize::MAX), None);
        if max_len < usize::MAX {
            assert!(!SparsePool::<u8>::check_capacity(max_len + 1));
        }
    }
}
