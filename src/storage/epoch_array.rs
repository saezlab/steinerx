//! Generation-stamped dense-indexed value array with O(1) reset.

/// A reusable partial map over indices `0..len` storing `T` with O(1) reset.
///
/// For `T` whose `Default` representation is all-zero bits (e.g. `f64`, `usize`,
/// `u32`), both backing buffers allocate via zero-pages (`calloc`) so untouched
/// pages remain unfaulted on sparse queries.
#[derive(Debug)]
pub(crate) struct EpochArray<T> {
    generations: Vec<u32>,
    values: Vec<T>,
    generation: u32,
}

impl<T: Default + Clone> EpochArray<T> {
    pub(crate) fn new(len: usize) -> Self {
        Self {
            generations: vec![0u32; len],
            values: vec![T::default(); len],
            generation: 1,
        }
    }
}

impl<T> EpochArray<T> {
    #[inline]
    pub(crate) fn reset(&mut self) {
        if self.generation == u32::MAX {
            self.generations.fill(0);
            self.generation = 1;
        } else {
            self.generation += 1;
        }
    }

    #[inline(always)]
    #[allow(dead_code)]
    pub(crate) fn contains(&self, index: usize) -> bool {
        self.generations[index] == self.generation
    }

    #[inline(always)]
    #[allow(dead_code)]
    pub(crate) fn get(&self, index: usize) -> Option<&T> {
        if self.generations[index] == self.generation {
            Some(&self.values[index])
        } else {
            None
        }
    }

    /// Inserts `value` only if `index` is absent in the current generation.
    /// Returns `true` if inserted, or `false` if already present.
    #[inline(always)]
    pub(crate) fn try_insert(&mut self, index: usize, value: T) -> bool {
        let slot = &mut self.generations[index];
        if *slot == self.generation {
            false
        } else {
            *slot = self.generation;
            self.values[index] = value;
            true
        }
    }

    #[inline(always)]
    pub(crate) fn set(&mut self, index: usize, value: T) {
        self.generations[index] = self.generation;
        self.values[index] = value;
    }

    #[cfg(test)]
    pub(crate) fn force_near_wrap(&mut self) {
        self.generation = u32::MAX - 1;
    }
}

impl<T: Copy + Default> EpochArray<T> {
    #[inline(always)]
    pub(crate) fn get_or_default(&self, index: usize) -> T {
        if self.generations[index] == self.generation {
            self.values[index]
        } else {
            T::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::EpochArray;

    #[test]
    fn stores_resets_rejects_duplicates_and_wraps() {
        let mut arr: EpochArray<f64> = EpochArray::new(6);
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
}
