//! The blocks that the guests of one stored system read from its drive.
use alloc::collections::BTreeMap;

const BLOCK: u64 = 4096;
const BLOCKS: u64 = u64::BITS as u64;

/// One bit for each block of 4 KiB that a guest read.
#[derive(Default)]
pub struct ReadBlocks(BTreeMap<u64, u64>);

impl ReadBlocks {
    /// Notes a read of the drive. Returns how many of these bytes a guest read before. CranOS could have
    /// kept them in the RAM.
    pub fn note(&mut self, at: u64, len: usize) -> u64 {
        let end = at.saturating_add(len as u64);
        let (mut at, mut again) = (at, 0);
        while at < end {
            let block = at / BLOCK;
            let next = (block + 1).saturating_mul(BLOCK).min(end);
            let (bits, bit) = (self.0.entry(block / BLOCKS).or_default(), 1 << (block % BLOCKS));
            if *bits & bit != 0 {
                again += next - at;
            }
            *bits |= bit;
            at = next;
        }
        again
    }
}
