//! Generation-stamped dense-indexed boolean set with O(1) reset.

/// A reusable boolean marker set over indices `0..len` with O(1) reset.
///
/// Backing storage is zero-initialized (`vec![0u32; len]`) so OS zero-pages
/// stay unfaulted for untouched indices on sparse queries.
#[derive(Debug)]
pub(crate) struct EpochSet {
    generations: Vec<u32>,
    generation: u32,
}

impl EpochSet {
    pub(crate) fn new(len: usize) -> Self {
        Self {
            generations: vec![0u32; len],
            generation: 1,
        }
    }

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
    pub(crate) fn contains(&self, index: usize) -> bool {
        self.generations[index] == self.generation
    }

    #[inline(always)]
    #[allow(dead_code)]
    pub(crate) fn insert(&mut self, index: usize) -> bool {
        let slot = &mut self.generations[index];
        if *slot == self.generation {
            false
        } else {
            *slot = self.generation;
            true
        }
    }

    #[inline(always)]
    pub(crate) fn mark(&mut self, index: usize) {
        self.generations[index] = self.generation;
    }

    #[cfg(test)]
    pub(crate) fn force_near_wrap(&mut self) {
        self.generation = u32::MAX - 1;
    }
}

#[cfg(test)]
mod tests {
    use super::EpochSet;

    #[test]
    fn marks_resets_and_wraps_cleanly() {
        let mut set = EpochSet::new(8);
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
}
