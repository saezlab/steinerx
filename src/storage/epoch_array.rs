//! Generation-stamped adaptive sparse-to-dense value array with O(1) reset.

use super::fib_hash;

/// Domains up to this size start directly in dense array mode.
const DENSE_DIRECT_THRESHOLD: usize = 2048;
/// Initial power-of-two capacity when the first entry is written in sparse mode.
const SPARSE_INIT_CAP: usize = 64;
/// Maximum power-of-two slot capacity kept in sparse hash mode (holding up to
/// 2,048 entries in L1/L2 cache before promoting to direct dense indexing).
const SPARSE_MAX_CAP: usize = 4096;

#[inline(always)]
const fn pack_gen_key(generation: u32, index: u32) -> u64 {
    ((generation as u64) << 32) | (index as u64)
}

#[derive(Debug)]
enum EpochArrayStorage<T> {
    Sparse {
        /// Open-addressed keys packing `[generation:32 | index:32]`.
        keys_gen: Vec<u64>,
        values: Vec<T>,
        shift: u32,
        count: usize,
    },
    Dense {
        generations: Vec<u32>,
        values: Vec<T>,
    },
}

/// A reusable partial map over indices `0..len` storing `T` with O(1) reset.
///
/// For large domains (`len > 2048`), allocates zero bytes up front and stays in
/// a compact generation-stamped hash table on sparse queries, promoting
/// transparently to dense parallel `Vec`s once occupancy reaches ~25% of `len`.
#[derive(Debug)]
pub(crate) struct EpochArray<T> {
    capacity: usize,
    storage: EpochArrayStorage<T>,
    generation: u32,
}

impl<T: Default + Clone> EpochArray<T> {
    pub(crate) fn new(len: usize) -> Self {
        let storage = if len <= DENSE_DIRECT_THRESHOLD || len > u32::MAX as usize {
            EpochArrayStorage::Dense {
                generations: vec![0u32; len],
                values: vec![T::default(); len],
            }
        } else {
            EpochArrayStorage::Sparse {
                keys_gen: Vec::new(),
                values: Vec::new(),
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

    /// Inserts `value` only if `index` is absent in the current generation.
    /// Returns `true` if inserted, or `false` if already present.
    #[inline(always)]
    pub(crate) fn try_insert(&mut self, index: usize, value: T) -> bool {
        debug_assert!(index < self.capacity);
        match &mut self.storage {
            EpochArrayStorage::Dense {
                generations,
                values,
            } => {
                let slot = &mut generations[index];
                if *slot == self.generation {
                    false
                } else {
                    *slot = self.generation;
                    values[index] = value;
                    true
                }
            }
            EpochArrayStorage::Sparse { .. } => self.write_sparse(index, value, false),
        }
    }

    #[inline(always)]
    pub(crate) fn set(&mut self, index: usize, value: T) {
        debug_assert!(index < self.capacity);
        match &mut self.storage {
            EpochArrayStorage::Dense {
                generations,
                values,
            } => {
                generations[index] = self.generation;
                values[index] = value;
            }
            EpochArrayStorage::Sparse { .. } => {
                let _ = self.write_sparse(index, value, true);
            }
        }
    }

    fn write_sparse(&mut self, index: usize, value: T, overwrite: bool) -> bool {
        let generation = self.generation;
        let target = pack_gen_key(generation, index as u32);
        let need_grow = match &mut self.storage {
            EpochArrayStorage::Sparse {
                keys_gen,
                values,
                shift,
                count,
            } => {
                if keys_gen.is_empty() {
                    true
                } else {
                    let mask = keys_gen.len() - 1;
                    let mut idx = fib_hash(index, *shift);
                    loop {
                        let raw = keys_gen[idx];
                        if raw == target {
                            if overwrite {
                                values[idx] = value;
                            }
                            return false;
                        }
                        if (raw >> 32) as u32 != generation {
                            if (*count + 1) * 2 > keys_gen.len() {
                                break true;
                            }
                            keys_gen[idx] = target;
                            values[idx] = value;
                            *count += 1;
                            return true;
                        }
                        idx = (idx + 1) & mask;
                    }
                }
            }
            EpochArrayStorage::Dense { .. } => unreachable!(),
        };
        debug_assert!(need_grow);
        self.grow_or_promote();
        if overwrite {
            self.set(index, value);
            true
        } else {
            self.try_insert(index, value)
        }
    }

    #[cold]
    #[inline(never)]
    fn grow_or_promote(&mut self) {
        let generation = self.generation;
        let EpochArrayStorage::Sparse {
            keys_gen,
            values,
            shift,
            count,
        } = &mut self.storage
        else {
            return;
        };

        let next_cap = if keys_gen.is_empty() {
            SPARSE_INIT_CAP
        } else {
            keys_gen.len() * 2
        };

        if next_cap > SPARSE_MAX_CAP || next_cap.saturating_mul(2) >= self.capacity {
            let mut dense_gen = vec![0u32; self.capacity];
            let mut dense_val = vec![T::default(); self.capacity];
            for (&raw, val) in keys_gen.iter().zip(values.iter()) {
                if (raw >> 32) as u32 == generation {
                    let key = (raw & 0xFFFF_FFFF) as usize;
                    dense_gen[key] = generation;
                    dense_val[key] = val.clone();
                }
            }
            self.storage = EpochArrayStorage::Dense {
                generations: dense_gen,
                values: dense_val,
            };
            return;
        }

        let new_shift = 64 - next_cap.trailing_zeros();
        let mask = next_cap - 1;
        let mut new_keys = vec![0u64; next_cap];
        let mut new_vals = vec![T::default(); next_cap];
        for (&raw, val) in keys_gen.iter().zip(values.iter()) {
            if (raw >> 32) as u32 == generation {
                let key = (raw & 0xFFFF_FFFF) as usize;
                let mut idx = fib_hash(key, new_shift);
                while new_keys[idx] != 0 {
                    idx = (idx + 1) & mask;
                }
                new_keys[idx] = raw;
                new_vals[idx] = val.clone();
            }
        }
        *keys_gen = new_keys;
        *values = new_vals;
        *shift = new_shift;
        let _ = count;
    }
}

impl<T> EpochArray<T> {
    #[inline]
    pub(crate) fn reset(&mut self) {
        if let EpochArrayStorage::Sparse { count, .. } = &mut self.storage {
            *count = 0;
        }
        if self.generation == u32::MAX {
            match &mut self.storage {
                EpochArrayStorage::Sparse { keys_gen, .. } => keys_gen.fill(0),
                EpochArrayStorage::Dense { generations, .. } => generations.fill(0),
            }
            self.generation = 1;
        } else {
            self.generation += 1;
        }
    }

    #[inline(always)]
    pub(crate) fn contains(&self, index: usize) -> bool {
        self.get(index).is_some()
    }

    #[inline(always)]
    pub(crate) fn get(&self, index: usize) -> Option<&T> {
        debug_assert!(index < self.capacity);
        match &self.storage {
            EpochArrayStorage::Dense {
                generations,
                values,
            } => {
                if generations[index] == self.generation {
                    Some(&values[index])
                } else {
                    None
                }
            }
            EpochArrayStorage::Sparse {
                keys_gen,
                values,
                shift,
                ..
            } => {
                if keys_gen.is_empty() {
                    return None;
                }
                let target = pack_gen_key(self.generation, index as u32);
                let mask = keys_gen.len() - 1;
                let mut idx = fib_hash(index, *shift);
                loop {
                    let raw = keys_gen[idx];
                    if raw == target {
                        return Some(&values[idx]);
                    }
                    if (raw >> 32) as u32 != self.generation {
                        return None;
                    }
                    idx = (idx + 1) & mask;
                }
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn force_near_wrap(&mut self) {
        self.generation = u32::MAX - 1;
    }
}

impl<T: Copy + Default> EpochArray<T> {
    #[inline(always)]
    pub(crate) fn get_or_default(&self, index: usize) -> T {
        self.get(index).copied().unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::{DENSE_DIRECT_THRESHOLD, EpochArray, EpochArrayStorage};

    #[test]
    fn stores_resets_rejects_duplicates_and_wraps() {
        let mut arr: EpochArray<f64> = EpochArray::new(6);
        assert!(matches!(arr.storage, EpochArrayStorage::Dense { .. }));
        assert_eq!(arr.get(2), None);
        assert_eq!(arr.get_or_default(2), 0.0);

        assert!(arr.try_insert(2, 4.5));
        assert!(!arr.try_insert(2, 9.0));
        assert_eq!(arr.get(2), Some(&4.5));
        assert_eq!(arr.get_or_default(2), 4.5);

        arr.set(2, 7.25);
        assert_eq!(arr.get_or_default(2), 7.25);

        arr.reset();
        assert!(!arr.contains(2));
        assert_eq!(arr.get(2), None);
        assert_eq!(arr.get_or_default(2), 0.0);

        arr.force_near_wrap();
        arr.set(1, 3.0);
        arr.reset(); // generation == u32::MAX
        assert_eq!(arr.get(1), None);
        arr.set(4, 8.0);
        assert_eq!(arr.get(4), Some(&8.0));
        arr.reset(); // wraps to 1
        assert_eq!(arr.get(1), None);
        assert_eq!(arr.get(4), None);
        assert!(arr.try_insert(4, 1.5));
        assert_eq!(arr.get_or_default(4), 1.5);
    }

    #[test]
    fn sparse_mode_rehashes_overwrites_wraps_and_promotes() {
        let n = DENSE_DIRECT_THRESHOLD * 2; // 4096 -> starts sparse
        let mut arr: EpochArray<f64> = EpochArray::new(n);
        assert!(matches!(
            arr.storage,
            EpochArrayStorage::Sparse { ref keys_gen, .. } if keys_gen.is_empty()
        ));
        assert_eq!(arr.get(500), None);
        assert_eq!(arr.get_or_default(500), 0.0);

        for i in 0..150 {
            let k = (i * 29 + 7) % n;
            assert!(arr.try_insert(k, i as f64 + 1.0));
            assert!(!arr.try_insert(k, 999.0));
        }
        assert!(matches!(arr.storage, EpochArrayStorage::Sparse { .. }));
        arr.set(7, 42.5);
        assert_eq!(arr.get(7), Some(&42.5));
        for i in 1..150 {
            let k = (i * 29 + 7) % n;
            assert_eq!(arr.get(k), Some(&(i as f64 + 1.0)));
        }

        // Reset + wrap in sparse mode.
        arr.force_near_wrap();
        arr.set(1000, 3.5);
        arr.reset();
        assert_eq!(arr.get(1000), None);
        arr.set(2000, 6.5);
        assert_eq!(arr.get(2000), Some(&6.5));
        arr.reset();
        assert_eq!(arr.get(2000), None);

        // Promote to Dense while preserving all live entries.
        for i in 0..(n / 2) {
            arr.set(i * 2 + 1, (i as f64) * 0.25);
        }
        assert!(matches!(arr.storage, EpochArrayStorage::Dense { .. }));
        for i in 0..n {
            if i % 2 == 1 {
                assert_eq!(arr.get(i), Some(&(((i - 1) / 2) as f64 * 0.25)));
            } else {
                assert_eq!(arr.get(i), None);
            }
        }

        // On a large domain, sparse mode promotes at the L1/L2 cap well below 25%.
        let big = 100_000usize;
        let mut big_arr: EpochArray<usize> = EpochArray::new(big);
        let limit = super::SPARSE_MAX_CAP / 2;
        for i in 0..=limit {
            big_arr.set(i * 19, i + 1);
        }
        assert!(matches!(big_arr.storage, EpochArrayStorage::Dense { .. }));
        for i in 0..=limit {
            assert_eq!(big_arr.get(i * 19), Some(&(i + 1)));
        }
        assert_eq!(big_arr.get(1), None);
    }
}
