//! Edge-part storage interface and packed generation-stamped implementation.

use crate::collections::NONE;

const EDGE_DELETED_BIT: u64 = 1u64 << 63;
const EDGE_EPOCH_SHIFT: u32 = 32;
const MAX_EPOCH: u32 = 0x7FFF_FFFF;
const EDGE_HANDLE_MASK: u64 = 0xFFFF_FFFF;
const EDGE_HANDLE_NONE: u32 = u32::MAX;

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
/// packed dense arrays and future exploration-proportional maps (e.g. C2.4)
/// share the exact same algorithm logic via static dispatch.
pub(crate) trait EdgePartStore {
    fn is_deleted(&self, part: usize) -> bool;
    fn heap_node(&self, part: usize) -> usize;
    fn set(&mut self, part: usize, deleted: bool, heap_node: usize);
    fn mark_deleted(&mut self, part: usize);
}

/// Packed `u64` per edge part (`[deleted:1 | epoch:31 | heap_handle:32]`).
///
/// Allocated via `vec![0u64; num_parts]` so OS zero-pages remain unfaulted on
/// sparse queries, and resets in O(1) by advancing a 31-bit epoch stamp.
#[derive(Debug)]
pub(crate) struct PackedEdgePartTable {
    parts: Vec<u64>,
    epoch: u32,
}

impl PackedEdgePartTable {
    pub(crate) fn new(num_parts: usize) -> Self {
        Self {
            parts: vec![0u64; num_parts],
            epoch: 1,
        }
    }

    #[inline]
    pub(crate) fn reset(&mut self) {
        if self.epoch == MAX_EPOCH {
            self.parts.fill(0);
            self.epoch = 1;
        } else {
            self.epoch += 1;
        }
    }

    #[cfg(test)]
    pub(crate) fn force_near_wrap(&mut self) {
        self.epoch = MAX_EPOCH - 1;
    }
}

impl EdgePartStore for PackedEdgePartTable {
    #[inline(always)]
    fn is_deleted(&self, part: usize) -> bool {
        let raw = self.parts[part];
        (raw & EDGE_DELETED_BIT) != 0 && edge_part_epoch(raw) == self.epoch
    }

    #[inline(always)]
    fn heap_node(&self, part: usize) -> usize {
        let raw = self.parts[part];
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
        self.parts[part] = pack_edge_part(self.epoch, deleted, heap_node);
    }

    #[inline(always)]
    fn mark_deleted(&mut self, part: usize) {
        let raw = self.parts[part];
        if edge_part_epoch(raw) == self.epoch {
            self.parts[part] = raw | EDGE_DELETED_BIT;
        } else {
            self.parts[part] = pack_edge_part(self.epoch, true, NONE);
        }
    }
}

/// Adaptive edge-part table for single-shot [`crate::grow_moats`] solves.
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
    use super::{EdgePartStore, OneShotEdgePartTable, PackedEdgePartTable};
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
}
