//! Generation-stamped sparse object pool backed by a dense packed `u64` index.

const SLOT_MASK: u64 = 0xFFFF_FFFF;

#[inline(always)]
fn pack_index(generation: u32, slot: u32) -> u64 {
    ((generation as u64) << 32) | (slot as u64)
}

/// Maps sparse integer keys `0..len` to densely packed `entries: Vec<T>` with
/// O(1) lookup and O(1) reset (amortized over generation wraparound).
///
/// Each entry in `index` packs `[generation:32 | slot:32]` into a `u64`
/// initialized to `0` (`calloc`), keeping untouched pages unfaulted on sparse
/// queries while materialized values stay cache-dense in `entries`.
#[derive(Debug)]
pub(crate) struct SparsePool<T> {
    index: Vec<u64>,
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
        Self {
            index: vec![0u64; len],
            entries: Vec::new(),
            generation: 1,
        }
    }

    #[inline]
    pub(crate) fn reset(&mut self) {
        self.entries.clear();
        if self.generation == u32::MAX {
            self.index.fill(0);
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
    }

    #[inline(always)]
    pub(crate) fn slot(&self, id: usize) -> Option<usize> {
        let raw = self.index[id];
        if (raw >> 32) as u32 == self.generation {
            Some((raw & SLOT_MASK) as usize)
        } else {
            None
        }
    }

    #[inline(always)]
    pub(crate) fn contains(&self, id: usize) -> bool {
        (self.index[id] >> 32) as u32 == self.generation
    }

    #[inline(always)]
    pub(crate) fn get(&self, id: usize) -> Option<&T> {
        self.slot(id).map(|slot| &self.entries[slot])
    }

    /// Returns a reference to an entry already materialized in the current generation.
    #[inline(always)]
    pub(crate) fn get_stamped(&self, id: usize) -> &T {
        let raw = self.index[id];
        debug_assert_eq!((raw >> 32) as u32, self.generation);
        &self.entries[(raw & SLOT_MASK) as usize]
    }

    /// Returns a mutable reference to an entry already materialized in the current generation.
    #[inline(always)]
    pub(crate) fn get_stamped_mut(&mut self, id: usize) -> &mut T {
        let raw = self.index[id];
        debug_assert_eq!((raw >> 32) as u32, self.generation);
        &mut self.entries[(raw & SLOT_MASK) as usize]
    }

    #[inline]
    pub(crate) fn insert(&mut self, id: usize, value: T) -> usize {
        let raw = self.index[id];
        if (raw >> 32) as u32 == self.generation {
            let slot = (raw & SLOT_MASK) as usize;
            self.entries[slot] = value;
            slot
        } else {
            let slot = self.entries.len();
            let slot_u32 = Self::checked_slot(slot).expect("sparse pool exceeds u32::MAX");
            self.entries.push(value);
            self.index[id] = pack_index(self.generation, slot_u32);
            slot
        }
    }

    #[inline]
    pub(crate) fn get_or_insert_with(&mut self, id: usize, f: impl FnOnce() -> T) -> &mut T {
        let raw = self.index[id];
        let slot = if (raw >> 32) as u32 == self.generation {
            (raw & SLOT_MASK) as usize
        } else {
            let s = self.entries.len();
            let slot_u32 = Self::checked_slot(s).expect("sparse pool exceeds u32::MAX");
            self.entries.push(f());
            self.index[id] = pack_index(self.generation, slot_u32);
            s
        };
        &mut self.entries[slot]
    }

    #[cfg(test)]
    pub(crate) fn force_near_wrap(&mut self) {
        self.generation = u32::MAX - 1;
    }
}

#[cfg(test)]
mod tests {
    use super::SparsePool;

    #[test]
    fn allocates_densely_overwrites_resets_and_wraps() {
        let mut pool = SparsePool::new(16);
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
