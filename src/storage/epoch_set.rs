//! Generation-stamped adaptive sparse-to-dense boolean set with O(1) reset.

use super::fib_hash;

/// Domains up to this size start directly in dense `Vec<u32>` mode (<= 16 KiB).
const DENSE_DIRECT_THRESHOLD: usize = 4096;
/// Initial power-of-two capacity when the first element is written in sparse mode (512 B).
const SPARSE_INIT_CAP: usize = 64;
/// Maximum power-of-two slot capacity kept in sparse hash mode (4,096 * 8 B = 32 KiB,
/// holding up to 2,048 entries in L1/L2 cache before promoting to direct dense indexing).
const SPARSE_MAX_CAP: usize = 4096;

#[inline(always)]
const fn pack_gen_key(generation: u32, index: u32) -> u64 {
    ((generation as u64) << 32) | (index as u64)
}

#[derive(Debug)]
enum EpochSetStorage {
    Sparse {
        /// Open-addressed table storing `[generation:32 | index:32]`.
        /// Any slot whose upper 32 bits != current `generation` is empty.
        slots: Vec<u64>,
        shift: u32,
        count: usize,
    },
    Dense(Vec<u32>),
}

/// A reusable boolean marker set over indices `0..len` with O(1) reset.
///
/// For large domains (`len > 4096`), allocates zero bytes up front and stays in
/// a compact generation-stamped hash set on sparse queries, promoting
/// transparently to a dense `Vec<u32>` if a single query marks >= 25% of `len`.
#[derive(Debug)]
pub(crate) struct EpochSet {
    capacity: usize,
    storage: EpochSetStorage,
    generation: u32,
}

impl EpochSet {
    pub(crate) fn new(len: usize) -> Self {
        let storage = if len <= DENSE_DIRECT_THRESHOLD || len > u32::MAX as usize {
            EpochSetStorage::Dense(vec![0u32; len])
        } else {
            EpochSetStorage::Sparse {
                slots: Vec::new(),
                shift: 0,
                count: 0,
            }
        };
        Self {
            capacity: len,
            storage,
            generation: 1,
        }
    }

    #[inline]
    pub(crate) fn reset(&mut self) {
        if let EpochSetStorage::Sparse { count, .. } = &mut self.storage {
            *count = 0;
        }
        if self.generation == u32::MAX {
            match &mut self.storage {
                EpochSetStorage::Sparse { slots, .. } => slots.fill(0),
                EpochSetStorage::Dense(generations) => generations.fill(0),
            }
            self.generation = 1;
        } else {
            self.generation += 1;
        }
    }

    #[inline(always)]
    pub(crate) fn contains(&self, index: usize) -> bool {
        debug_assert!(index < self.capacity);
        match &self.storage {
            EpochSetStorage::Dense(generations) => generations[index] == self.generation,
            EpochSetStorage::Sparse { slots, shift, .. } => {
                if slots.is_empty() {
                    return false;
                }
                let target = pack_gen_key(self.generation, index as u32);
                let mask = slots.len() - 1;
                let mut idx = fib_hash(index, *shift);
                loop {
                    let raw = slots[idx];
                    if raw == target {
                        return true;
                    }
                    if (raw >> 32) as u32 != self.generation {
                        return false;
                    }
                    idx = (idx + 1) & mask;
                }
            }
        }
    }

    #[inline(always)]
    pub(crate) fn insert(&mut self, index: usize) -> bool {
        debug_assert!(index < self.capacity);
        match &mut self.storage {
            EpochSetStorage::Dense(generations) => {
                let slot = &mut generations[index];
                if *slot == self.generation {
                    false
                } else {
                    *slot = self.generation;
                    true
                }
            }
            EpochSetStorage::Sparse { .. } => self.insert_sparse(index),
        }
    }

    #[inline(always)]
    pub(crate) fn mark(&mut self, index: usize) {
        let _ = self.insert(index);
    }

    fn insert_sparse(&mut self, index: usize) -> bool {
        let generation = self.generation;
        let target = pack_gen_key(generation, index as u32);
        let need_grow = match &mut self.storage {
            EpochSetStorage::Sparse {
                slots,
                shift,
                count,
            } => {
                if slots.is_empty() {
                    true
                } else {
                    let mask = slots.len() - 1;
                    let mut idx = fib_hash(index, *shift);
                    loop {
                        let raw = slots[idx];
                        if raw == target {
                            return false;
                        }
                        if (raw >> 32) as u32 != generation {
                            if (*count + 1) * 2 > slots.len() {
                                break true;
                            }
                            slots[idx] = target;
                            *count += 1;
                            return true;
                        }
                        idx = (idx + 1) & mask;
                    }
                }
            }
            EpochSetStorage::Dense(_) => unreachable!(),
        };
        debug_assert!(need_grow);
        self.grow_or_promote();
        self.insert(index)
    }

    #[cold]
    #[inline(never)]
    fn grow_or_promote(&mut self) {
        let generation = self.generation;
        let EpochSetStorage::Sparse {
            slots,
            shift,
            count,
        } = &mut self.storage
        else {
            return;
        };

        let next_cap = if slots.is_empty() {
            SPARSE_INIT_CAP
        } else {
            slots.len() * 2
        };

        // Promote to dense once the sparse table would exceed the L1/L2 cap or
        // match dense storage (4 B/entry).
        if next_cap > SPARSE_MAX_CAP || next_cap.saturating_mul(2) >= self.capacity {
            let mut dense = vec![0u32; self.capacity];
            for &raw in slots.iter() {
                if (raw >> 32) as u32 == generation {
                    dense[(raw & 0xFFFF_FFFF) as usize] = generation;
                }
            }
            self.storage = EpochSetStorage::Dense(dense);
            return;
        }

        let new_shift = 64 - next_cap.trailing_zeros();
        let mask = next_cap - 1;
        let mut new_slots = vec![0u64; next_cap];
        for &raw in slots.iter() {
            if (raw >> 32) as u32 == generation {
                let key = (raw & 0xFFFF_FFFF) as usize;
                let mut idx = fib_hash(key, new_shift);
                while new_slots[idx] != 0 {
                    idx = (idx + 1) & mask;
                }
                new_slots[idx] = raw;
            }
        }
        *slots = new_slots;
        *shift = new_shift;
        let _ = count;
    }

    #[cfg(test)]
    pub(crate) fn force_near_wrap(&mut self) {
        self.generation = u32::MAX - 1;
    }
}

#[cfg(test)]
mod tests {
    use super::{DENSE_DIRECT_THRESHOLD, EpochSet, EpochSetStorage};

    #[test]
    fn marks_resets_and_wraps_cleanly() {
        let mut set = EpochSet::new(8);
        assert!(matches!(set.storage, EpochSetStorage::Dense(_)));
        assert!(!set.contains(3));
        assert!(set.insert(3));
        assert!(!set.insert(3));
        assert!(set.contains(3));
        set.mark(7);
        assert!(set.contains(7));

        set.reset();
        assert!(!set.contains(3));
        assert!(!set.contains(7));

        set.force_near_wrap();
        set.mark(2);
        assert!(set.contains(2));
        set.reset(); // generation == u32::MAX
        assert!(!set.contains(2));
        set.mark(5);
        assert!(set.contains(5));
        set.reset(); // wraps to 1 and zeroes backing vec
        assert!(!set.contains(2));
        assert!(!set.contains(5));
        assert!(set.insert(5));
        assert!(set.contains(5));
    }

    #[test]
    fn sparse_mode_rehashes_wraps_and_promotes_to_dense() {
        let n = DENSE_DIRECT_THRESHOLD * 2; // 8192 -> starts sparse
        let mut set = EpochSet::new(n);
        assert!(matches!(
            set.storage,
            EpochSetStorage::Sparse { ref slots, .. } if slots.is_empty()
        ));
        assert!(!set.contains(1234));

        // Insert 200 elements (triggers sparse rehash 64 -> 128 -> 256 -> 512).
        for i in 0..200 {
            let k = (i * 37 + 11) % n;
            assert!(set.insert(k));
            assert!(!set.insert(k));
        }
        assert!(matches!(set.storage, EpochSetStorage::Sparse { .. }));
        for i in 0..200 {
            assert!(set.contains((i * 37 + 11) % n));
        }
        assert!(!set.contains(0));

        // O(1) reset clears logically without promoting.
        set.reset();
        assert!(!set.contains(11));
        assert!(matches!(set.storage, EpochSetStorage::Sparse { .. }));

        // Generation wraparound in sparse mode.
        set.force_near_wrap();
        assert!(set.insert(5000));
        set.reset(); // generation == u32::MAX
        assert!(!set.contains(5000));
        assert!(set.insert(6000));
        assert!(set.contains(6000));
        set.reset(); // wraps to 1
        assert!(!set.contains(5000));
        assert!(!set.contains(6000));

        // Marking > 25% of domain promotes transparently to Dense, preserving all entries.
        let count_to_promote = n / 2;
        for i in 0..count_to_promote {
            assert!(set.insert(i * 2));
        }
        assert!(matches!(set.storage, EpochSetStorage::Dense(_)));
        for i in 0..n {
            assert_eq!(set.contains(i), i % 2 == 0);
        }

        // On a large domain, sparse mode promotes at the L1/L2 cap (SPARSE_MAX_CAP / 2)
        // well below 25% occupancy, preserving every marked entry.
        let big = 100_000usize;
        let mut big_set = EpochSet::new(big);
        let limit = super::SPARSE_MAX_CAP / 2;
        for i in 0..=limit {
            assert!(big_set.insert(i * 17));
        }
        assert!(matches!(big_set.storage, EpochSetStorage::Dense(_)));
        for i in 0..=limit {
            assert!(big_set.contains(i * 17));
        }
        assert!(!big_set.contains(1));
    }
}
