//! The blocks that the guests of one stored system read from its drive.
use alloc::vec;
use alloc::vec::Vec;

const BLOCK: u64 = 4096;
const BLOCKS: u64 = u64::BITS as u64;
const INITIAL_SLOTS: usize = 64;

/// One bit for each block of 4 KiB that a guest read.
#[derive(Default)]
pub struct ReadBlocks {
    // Open-addressed linear-probing table storing `(chunk + 1, bitmask)` so `0` marks an empty
    // slot without B-tree node allocations (chunk <= u64::MAX >> 18, so `chunk + 1` never wraps).
    slots: Vec<(u64, u64)>,
    len: usize,
}

#[inline]
fn slot_hash(tag: u64, mask: usize) -> usize {
    let h = tag.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    ((h ^ (h >> 30)) as usize) & mask
}

impl ReadBlocks {
    fn grow(&mut self) {
        let new_cap = if self.slots.is_empty() {
            INITIAL_SLOTS
        } else {
            self.slots.len().saturating_mul(2)
        };
        let mask = new_cap - 1;
        let mut next = vec![(0u64, 0u64); new_cap];
        for &(tag, bits) in &self.slots {
            if tag == 0 {
                continue;
            }
            let mut idx = slot_hash(tag, mask);
            while next[idx].0 != 0 {
                idx = (idx + 1) & mask;
            }
            next[idx] = (tag, bits);
        }
        self.slots = next;
    }

    #[inline]
    fn chunk_slot(&mut self, chunk: u64) -> usize {
        if self.slots.is_empty() || (self.len + 1) * 4 > self.slots.len() * 3 {
            self.grow();
        }
        let tag = chunk + 1;
        let mask = self.slots.len() - 1;
        let mut idx = slot_hash(tag, mask);
        loop {
            let slot_tag = self.slots[idx].0;
            if slot_tag == tag {
                return idx;
            }
            if slot_tag == 0 {
                self.slots[idx] = (tag, 0);
                self.len += 1;
                return idx;
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Notes a read of the drive. Returns how many of these bytes a guest read before. CranOS could have
    /// kept them in the RAM.
    pub fn note(&mut self, at: u64, len: usize) -> u64 {
        let end = at.saturating_add(len as u64);
        let (mut at, mut again) = (at, 0);
        let mut cached_chunk = u64::MAX;
        let mut cached_idx = 0usize;
        while at < end {
            let block = at / BLOCK;
            let next = (block + 1).saturating_mul(BLOCK).min(end);
            let chunk = block / BLOCKS;
            if chunk != cached_chunk {
                cached_idx = self.chunk_slot(chunk);
                cached_chunk = chunk;
            }
            let bits = &mut self.slots[cached_idx].1;
            let bit = 1u64 << (block % BLOCKS);
            if *bits & bit != 0 {
                again += next - at;
            }
            *bits |= bit;
            at = next;
        }
        again
    }
}
