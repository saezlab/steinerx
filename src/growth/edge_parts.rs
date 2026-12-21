//! Edge-part storage interface and adaptive sparse-to-dense generation-stamped implementation.

use crate::{collections::NONE, storage::fib_hash};

const EDGE_DELETED_BIT: u64 = 1u64 << 63;
const EDGE_EPOCH_SHIFT: u32 = 32;
const MAX_EPOCH: u32 = 0x7FFF_FFFF;
const EDGE_HANDLE_MASK: u64 = 0xFFFF_FFFF;
const EDGE_HANDLE_NONE: u32 = u32::MAX;

/// Half-edge counts up to this threshold start directly in dense `Vec<u64>` mode (<= 16 KiB).
const DENSE_DIRECT_THRESHOLD: usize = 2048;
/// Initial power-of-two capacity when the first edge part is written in sparse mode (1 KiB).
const SPARSE_INIT_CAP: usize = 64;
/// Maximum power-of-two slot capacity kept in sparse hash mode (32,768 * 16 B = 512 KiB,
/// holding up to 16,384 touched half-edges in L2 cache before promoting to dense indexing).
const SPARSE_MAX_CAP: usize = 32_768;

const ONESHOT_DELETED_BIT: u32 = 1u32 << 31;
const ONESHOT_HANDLE_MASK: u32 = 0x7FFF_FFFF;
const ONESHOT_WIDE_DELETED_BIT: u64 = 1u64 << 63;
const ONESHOT_WIDE_HANDLE_MASK: u64 = 0x7FFF_FFFF_FFFF_FFFF;

#[inline(always)]
fn pack_edge_part(epoch: u32, deleted: bool, handle: usize) -> u64 {
    debug_assert!(epoch <= MAX_EPOCH);
    let h = if handle == NONE {
        EDGE_HANDLE_NONE
    } else {
        assert!(
            handle < EDGE_HANDLE_NONE as usize,
            "edge-part heap handle {handle} exceeds u32::MAX - 1"
        );
        handle as u32
    };
    let del_bit = if deleted { EDGE_DELETED_BIT } else { 0 };
    del_bit | ((epoch as u64) << EDGE_EPOCH_SHIFT) | (h as u64)
}

#[inline(always)]
fn edge_part_epoch(raw: u64) -> u32 {
    ((raw & !EDGE_DELETED_BIT) >> EDGE_EPOCH_SHIFT) as u32
}

/// Internal storage abstraction for per-half-edge growth state.
///
/// Decouples the adaptive GW growth engine from the backing representation so
/// packed sparse-to-dense tables and one-shot eager tables share the exact same
/// algorithm logic via static dispatch.
pub(crate) trait EdgePartStore {
    fn is_deleted(&self, part: usize) -> bool;
    fn heap_node(&self, part: usize) -> usize;
    fn set(&mut self, part: usize, deleted: bool, heap_node: usize);
    fn mark_deleted(&mut self, part: usize);
}

#[derive(Clone, Copy, Debug, Default)]
struct SparseEdgeSlot {
    key: u32,
    /// Packed `[deleted:1 | epoch:31 | heap_handle:32]`.
    meta: u64,
}

#[derive(Debug)]
enum PackedStorage {
    Sparse {
        slots: Vec<SparseEdgeSlot>,
        shift: u32,
        count: usize,
    },
    Dense(Vec<u64>),
}

/// Adaptive generation-stamped edge-part table (`[deleted:1 | epoch:31 | heap_handle:32]`).
///
/// For large graphs (`num_parts > 2048`), allocates zero bytes up front and keeps
/// touched half-edges in a compact open-addressed hash table so sparse queries
/// never reserve `O(|E|)` workspace memory. Automatically promotes to a dense
/// `Vec<u64>` once a single query touches >= 25% of `num_parts`. Resets in O(1)
/// by advancing a 31-bit epoch stamp.
#[derive(Debug)]
pub(crate) struct PackedEdgePartTable {
    num_parts: usize,
    storage: PackedStorage,
    epoch: u32,
}

impl PackedEdgePartTable {
    pub(crate) fn new(num_parts: usize) -> Self {
        let storage = if num_parts <= DENSE_DIRECT_THRESHOLD || num_parts > u32::MAX as usize {
            PackedStorage::Dense(vec![0u64; num_parts])
        } else {
            PackedStorage::Sparse {
                slots: Vec::new(),
                shift: 0,
                count: 0,
            }
        };
        Self {
            num_parts,
            storage,
            epoch: 1,
        }
    }

    #[inline]
    pub(crate) fn reset(&mut self) {
        if let PackedStorage::Sparse { count, .. } = &mut self.storage {
            *count = 0;
        }
        if self.epoch == MAX_EPOCH {
            match &mut self.storage {
                PackedStorage::Sparse { slots, .. } => {
                    for s in slots.iter_mut() {
                        s.meta = 0;
                    }
                }
                PackedStorage::Dense(parts) => parts.fill(0),
            }
            self.epoch = 1;
        } else {
            self.epoch += 1;
        }
    }

    #[inline(always)]
    fn get_sparse_meta(&self, part: usize) -> u64 {
        let PackedStorage::Sparse { slots, shift, .. } = &self.storage else {
            unreachable!()
        };
        if slots.is_empty() {
            return 0;
        }
        let target = part as u32;
        let mask = slots.len() - 1;
        let mut idx = fib_hash(part, *shift);
        loop {
            let s = slots[idx];
            if edge_part_epoch(s.meta) != self.epoch {
                return 0;
            }
            if s.key == target {
                return s.meta;
            }
            idx = (idx + 1) & mask;
        }
    }

    fn set_sparse(&mut self, part: usize, packed: u64) {
        let epoch = self.epoch;
        let target = part as u32;
        let need_grow = match &mut self.storage {
            PackedStorage::Sparse {
                slots,
                shift,
                count,
            } => {
                if slots.is_empty() {
                    true
                } else {
                    let mask = slots.len() - 1;
                    let mut idx = fib_hash(part, *shift);
                    loop {
                        let s = slots[idx];
                        if edge_part_epoch(s.meta) != epoch {
                            if (*count + 1) * 2 > slots.len() {
                                break true;
                            }
                            slots[idx] = SparseEdgeSlot {
                                key: target,
                                meta: packed,
                            };
                            *count += 1;
                            return;
                        }
                        if s.key == target {
                            slots[idx].meta = packed;
                            return;
                        }
                        idx = (idx + 1) & mask;
                    }
                }
            }
            PackedStorage::Dense(_) => unreachable!(),
        };
        debug_assert!(need_grow);
        self.grow_or_promote();
        match &mut self.storage {
            PackedStorage::Dense(parts) => parts[part] = packed,
            PackedStorage::Sparse { .. } => self.set_sparse(part, packed),
        }
    }

    fn mark_deleted_sparse(&mut self, part: usize) {
        let epoch = self.epoch;
        let target = part as u32;
        let need_grow = match &mut self.storage {
            PackedStorage::Sparse {
                slots,
                shift,
                count,
            } => {
                if slots.is_empty() {
                    true
                } else {
                    let mask = slots.len() - 1;
                    let mut idx = fib_hash(part, *shift);
                    loop {
                        let s = slots[idx];
                        if edge_part_epoch(s.meta) != epoch {
                            if (*count + 1) * 2 > slots.len() {
                                break true;
                            }
                            slots[idx] = SparseEdgeSlot {
                                key: target,
                                meta: pack_edge_part(epoch, true, NONE),
                            };
                            *count += 1;
                            return;
                        }
                        if s.key == target {
                            slots[idx].meta = s.meta | EDGE_DELETED_BIT;
                            return;
                        }
                        idx = (idx + 1) & mask;
                    }
                }
            }
            PackedStorage::Dense(_) => unreachable!(),
        };
        debug_assert!(need_grow);
        self.grow_or_promote();
        self.mark_deleted(part);
    }

    #[cold]
    #[inline(never)]
    fn grow_or_promote(&mut self) {
        let epoch = self.epoch;
        let PackedStorage::Sparse { slots, shift, .. } = &mut self.storage else {
            return;
        };

        let next_cap = if slots.is_empty() {
            SPARSE_INIT_CAP
        } else {
            slots.len() * 2
        };

        // Promote to dense once sparse slots would exceed the L2 cap or match
        // dense storage (8 B/part).
        if next_cap > SPARSE_MAX_CAP || next_cap.saturating_mul(2) >= self.num_parts {
            let mut dense = vec![0u64; self.num_parts];
            for &s in slots.iter() {
                if edge_part_epoch(s.meta) == epoch {
                    dense[s.key as usize] = s.meta;
                }
            }
            self.storage = PackedStorage::Dense(dense);
            return;
        }

        let new_shift = 64 - next_cap.trailing_zeros();
        let mask = next_cap - 1;
        let mut new_slots = vec![SparseEdgeSlot::default(); next_cap];
        for &s in slots.iter() {
            if edge_part_epoch(s.meta) == epoch {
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
        self.epoch = MAX_EPOCH - 1;
    }
}

impl EdgePartStore for PackedEdgePartTable {
    #[inline(always)]
    fn is_deleted(&self, part: usize) -> bool {
        debug_assert!(part < self.num_parts);
        let raw = match &self.storage {
            PackedStorage::Dense(parts) => parts[part],
            PackedStorage::Sparse { .. } => self.get_sparse_meta(part),
        };
        (raw & EDGE_DELETED_BIT) != 0 && edge_part_epoch(raw) == self.epoch
    }

    #[inline(always)]
    fn heap_node(&self, part: usize) -> usize {
        debug_assert!(part < self.num_parts);
        let raw = match &self.storage {
            PackedStorage::Dense(parts) => parts[part],
            PackedStorage::Sparse { .. } => self.get_sparse_meta(part),
        };
        if edge_part_epoch(raw) == self.epoch {
            let h = (raw & EDGE_HANDLE_MASK) as u32;
            if h == EDGE_HANDLE_NONE {
                NONE
            } else {
                h as usize
            }
        } else {
            NONE
        }
    }

    #[inline(always)]
    fn set(&mut self, part: usize, deleted: bool, heap_node: usize) {
        debug_assert!(part < self.num_parts);
        let packed = pack_edge_part(self.epoch, deleted, heap_node);
        match &mut self.storage {
            PackedStorage::Dense(parts) => parts[part] = packed,
            PackedStorage::Sparse { .. } => self.set_sparse(part, packed),
        }
    }

    #[inline(always)]
    fn mark_deleted(&mut self, part: usize) {
        debug_assert!(part < self.num_parts);
        match &mut self.storage {
            PackedStorage::Dense(parts) => {
                let raw = parts[part];
                if edge_part_epoch(raw) == self.epoch {
                    parts[part] = raw | EDGE_DELETED_BIT;
                } else {
                    parts[part] = pack_edge_part(self.epoch, true, NONE);
                }
            }
            PackedStorage::Sparse { .. } => self.mark_deleted_sparse(part),
        }
    }
}

/// Adaptive edge-part table for single-shot eager [`crate::grow_moats`] solves.
///
/// Starts in 4-byte-per-part `Compact` mode (`[deleted:1 | handle_plus_one:31]`,
/// `calloc` zero-pages) with zero per-access epoch checks. If a heap handle
/// ever reaches `>= 2^31 - 1` (e.g. billion-edge graphs or extreme stale-node
/// overflow bursts), it transparently promotes to 8-byte `Wide` mode
/// (`[deleted:1 | handle_plus_one:63]`) without losing existing flags or handles.
#[derive(Debug)]
pub(crate) enum OneShotEdgePartTable {
    Compact(Vec<u32>),
    Wide(Vec<u64>),
}

impl OneShotEdgePartTable {
    pub(crate) fn new(num_parts: usize) -> Self {
        Self::Compact(vec![0u32; num_parts])
    }

    #[cold]
    #[inline(never)]
    fn promote_to_wide(&mut self) {
        let Self::Compact(compact) = self else {
            return;
        };
        let mut wide = Vec::with_capacity(compact.len());
        for &raw in compact.iter() {
            let del = if (raw & ONESHOT_DELETED_BIT) != 0 {
                ONESHOT_WIDE_DELETED_BIT
            } else {
                0
            };
            let h = (raw & ONESHOT_HANDLE_MASK) as u64;
            wide.push(del | h);
        }
        *self = Self::Wide(wide);
    }

    #[inline(always)]
    fn pack_wide(deleted: bool, heap_node: usize) -> u64 {
        let h = if heap_node == NONE {
            0
        } else {
            assert!(
                (heap_node as u64) < ONESHOT_WIDE_HANDLE_MASK,
                "edge-part heap handle {heap_node} exceeds 63-bit wide capacity"
            );
            (heap_node as u64) + 1
        };
        let del = if deleted { ONESHOT_WIDE_DELETED_BIT } else { 0 };
        del | h
    }
}

impl EdgePartStore for OneShotEdgePartTable {
    #[inline(always)]
    fn is_deleted(&self, part: usize) -> bool {
        match self {
            Self::Compact(parts) => (parts[part] & ONESHOT_DELETED_BIT) != 0,
            Self::Wide(parts) => (parts[part] & ONESHOT_WIDE_DELETED_BIT) != 0,
        }
    }

    #[inline(always)]
    fn heap_node(&self, part: usize) -> usize {
        match self {
            Self::Compact(parts) => {
                let h = parts[part] & ONESHOT_HANDLE_MASK;
                if h == 0 { NONE } else { (h - 1) as usize }
            }
            Self::Wide(parts) => {
                let h = parts[part] & ONESHOT_WIDE_HANDLE_MASK;
                if h == 0 { NONE } else { (h - 1) as usize }
            }
        }
    }

    #[inline(always)]
    fn set(&mut self, part: usize, deleted: bool, heap_node: usize) {
        match self {
            Self::Compact(parts) => {
                if heap_node == NONE {
                    parts[part] = if deleted { ONESHOT_DELETED_BIT } else { 0 };
                } else if heap_node < ONESHOT_HANDLE_MASK as usize {
                    let del = if deleted { ONESHOT_DELETED_BIT } else { 0 };
                    parts[part] = del | ((heap_node + 1) as u32);
                } else {
                    self.promote_to_wide();
                    let Self::Wide(wide) = self else {
                        unreachable!()
                    };
                    wide[part] = Self::pack_wide(deleted, heap_node);
                }
            }
            Self::Wide(parts) => {
                parts[part] = Self::pack_wide(deleted, heap_node);
            }
        }
    }

    #[inline(always)]
    fn mark_deleted(&mut self, part: usize) {
        match self {
            Self::Compact(parts) => parts[part] |= ONESHOT_DELETED_BIT,
            Self::Wide(parts) => parts[part] |= ONESHOT_WIDE_DELETED_BIT,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DENSE_DIRECT_THRESHOLD, EdgePartStore, OneShotEdgePartTable, PackedEdgePartTable,
        PackedStorage,
    };
    use crate::collections::NONE;

    #[test]
    fn oneshot_promotes_cleanly_at_31_bit_handle_boundary() {
        let mut table = OneShotEdgePartTable::new(8);
        assert!(matches!(table, OneShotEdgePartTable::Compact(_)));

        // Seed existing states before promotion: untouched, live max compact, deleted live, deleted NONE.
        let max_compact = (1usize << 31) - 2; // 2_147_483_646
        table.set(1, false, max_compact);
        table.set(2, false, 42);
        table.mark_deleted(2);
        table.mark_deleted(3);

        assert!(matches!(table, OneShotEdgePartTable::Compact(_)));
        assert_eq!(table.heap_node(0), NONE);
        assert!(!table.is_deleted(0));
        assert_eq!(table.heap_node(1), max_compact);
        assert!(!table.is_deleted(1));
        assert_eq!(table.heap_node(2), 42);
        assert!(table.is_deleted(2));
        assert_eq!(table.heap_node(3), NONE);
        assert!(table.is_deleted(3));

        // Boundary handles 2^31 - 1 (2_147_483_647) and 2^31 (2_147_483_648) must promote cleanly.
        let boundary = (1usize << 31) - 1;
        table.set(4, false, boundary);
        assert!(matches!(table, OneShotEdgePartTable::Wide(_)));
        assert_eq!(table.heap_node(4), boundary);
        assert!(!table.is_deleted(4));

        table.set(5, false, boundary + 1);
        assert_eq!(table.heap_node(5), boundary + 1);
        assert!(!table.is_deleted(5));

        let max_u32_handle = (u32::MAX as usize) - 1;
        table.set(6, true, max_u32_handle);
        assert_eq!(table.heap_node(6), max_u32_handle);
        assert!(table.is_deleted(6));

        // Previously stored entries must survive promotion bit-for-bit identically.
        assert_eq!(table.heap_node(0), NONE);
        assert!(!table.is_deleted(0));
        assert_eq!(table.heap_node(1), max_compact);
        assert!(!table.is_deleted(1));
        assert_eq!(table.heap_node(2), 42);
        assert!(table.is_deleted(2));
        assert_eq!(table.heap_node(3), NONE);
        assert!(table.is_deleted(3));

        // Subsequent mark_deleted and NONE writes work in Wide mode.
        table.mark_deleted(4);
        assert!(table.is_deleted(4));
        assert_eq!(table.heap_node(4), boundary);
        table.set(7, false, NONE);
        assert_eq!(table.heap_node(7), NONE);
        assert!(!table.is_deleted(7));
    }

    #[test]
    fn stores_deletes_resets_and_wraps_cleanly() {
        let mut table = PackedEdgePartTable::new(8);
        assert!(matches!(table.storage, PackedStorage::Dense(_)));
        assert!(!table.is_deleted(0));
        assert_eq!(table.heap_node(0), NONE);

        table.set(2, false, 42);
        assert!(!table.is_deleted(2));
        assert_eq!(table.heap_node(2), 42);

        table.mark_deleted(2);
        assert!(table.is_deleted(2));
        assert_eq!(table.heap_node(2), 42);

        table.mark_deleted(5);
        assert!(table.is_deleted(5));
        assert_eq!(table.heap_node(5), NONE);

        table.reset();
        assert!(!table.is_deleted(2));
        assert_eq!(table.heap_node(2), NONE);
        assert!(!table.is_deleted(5));

        table.force_near_wrap();
        table.set(1, false, 7);
        table.reset(); // epoch == MAX_EPOCH
        assert_eq!(table.heap_node(1), NONE);
        table.set(3, true, 9);
        assert!(table.is_deleted(3));
        table.reset(); // wraps to 1 and zeroes backing vec
        assert!(!table.is_deleted(3));
        assert_eq!(table.heap_node(3), NONE);
        table.set(3, false, 11);
        assert_eq!(table.heap_node(3), 11);
    }

    #[test]
    fn packed_sparse_mode_rehashes_wraps_and_promotes_to_dense() {
        let n = DENSE_DIRECT_THRESHOLD * 2; // 4096 -> starts sparse
        let mut table = PackedEdgePartTable::new(n);
        assert!(matches!(
            table.storage,
            PackedStorage::Sparse { ref slots, .. } if slots.is_empty()
        ));
        assert!(!table.is_deleted(100));
        assert_eq!(table.heap_node(100), NONE);

        for i in 0..150 {
            let p = (i * 23 + 3) % n;
            table.set(p, false, i + 10);
            if i % 3 == 0 {
                table.mark_deleted(p);
            }
        }
        table.mark_deleted(4001);
        assert!(matches!(table.storage, PackedStorage::Sparse { .. }));
        assert!(table.is_deleted(4001));
        assert_eq!(table.heap_node(4001), NONE);
        for i in 0..150 {
            let p = (i * 23 + 3) % n;
            assert_eq!(table.heap_node(p), i + 10);
            assert_eq!(table.is_deleted(p), i % 3 == 0);
        }

        // Wraparound in sparse mode.
        table.force_near_wrap();
        table.set(500, false, 77);
        table.reset(); // epoch == MAX_EPOCH
        assert_eq!(table.heap_node(500), NONE);
        table.set(501, true, 88);
        assert!(table.is_deleted(501));
        table.reset(); // wraps to 1
        assert!(!table.is_deleted(501));
        assert_eq!(table.heap_node(501), NONE);

        // Promote to Dense while preserving all live handles and delete flags.
        for i in 0..(n / 2) {
            table.set(i * 2, i % 5 == 0, i + 1);
        }
        assert!(matches!(table.storage, PackedStorage::Dense(_)));
        for i in 0..n {
            if i % 2 == 0 {
                let k = i / 2;
                assert_eq!(table.heap_node(i), k + 1);
                assert_eq!(table.is_deleted(i), k % 5 == 0);
            } else {
                assert_eq!(table.heap_node(i), NONE);
                assert!(!table.is_deleted(i));
            }
        }

        // On a large domain, promotes at the L2 cap (SPARSE_MAX_CAP / 2) well below 25%.
        let big = 200_000usize;
        let mut big_table = PackedEdgePartTable::new(big);
        let limit = super::SPARSE_MAX_CAP / 2;
        for i in 0..=limit {
            big_table.set(i * 11, i % 4 == 0, i + 5);
        }
        assert!(matches!(big_table.storage, PackedStorage::Dense(_)));
        for i in 0..=limit {
            assert_eq!(big_table.heap_node(i * 11), i + 5);
            assert_eq!(big_table.is_deleted(i * 11), i % 4 == 0);
        }
        assert_eq!(big_table.heap_node(1), NONE);
    }
}
