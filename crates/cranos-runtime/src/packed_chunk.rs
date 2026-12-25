//! The packed form of 2 MiB of guest memory in the store. Each block of a chunk stands on its own, so a
//! processor packs or unpacks one block in less than a millisecond. Empty memory takes no place.
//!
//! A packed chunk starts with the length of each block. A chunk that LZ4 cannot make smaller stays as it is.

use alloc::vec::Vec;

pub const CHUNK: usize = 2 * 1024 * 1024;
pub const BLOCK: usize = 256 * 1024;
const BLOCKS: usize = CHUNK / BLOCK;
const TABLE: usize = BLOCKS * 4;
/// The drive takes only whole sectors. The rest of the last one is empty.
const SECTOR: usize = 4096;
/// A smaller gain costs more time than it saves.
const LONGEST: usize = CHUNK - CHUNK / 16;

/// Packs one chunk block by block.
pub struct Packer {
    bytes: Vec<u8>,
    next: usize,
}

impl Default for Packer {
    fn default() -> Self {
        let mut bytes = Vec::with_capacity(CHUNK / 2);
        bytes.resize(TABLE, 0);
        Self { bytes, next: 0 }
    }
}

impl Packer {
    /// Packs the next block. Returns true at the end of the chunk.
    pub fn step(&mut self, chunk: &[u8]) -> bool {
        let raw = &chunk[self.next * BLOCK..][..BLOCK];
        let at = self.bytes.len();
        let len = if is_empty(raw) {
            0
        } else {
            self.bytes.resize(at + lz4_flex::block::get_maximum_output_size(BLOCK), 0);
            match lz4_flex::block::compress_into(raw, &mut self.bytes[at..]) {
                Ok(len) if len < BLOCK => len,
                _ => {
                    self.bytes[at..at + BLOCK].copy_from_slice(raw);
                    BLOCK
                }
            }
        };
        self.bytes.truncate(at + len);
        self.bytes[self.next * 4..][..4].copy_from_slice(&(len as u32).to_le_bytes());
        self.next += 1;
        self.next == BLOCKS || self.bytes.len() > LONGEST
    }

    /// The bytes for the store. `None`: the chunk stays as it is.
    pub fn finish(mut self) -> Option<Vec<u8>> {
        self.bytes.resize(self.bytes.len().next_multiple_of(SECTOR), 0);
        (self.next == BLOCKS && self.bytes.len() <= LONGEST).then_some(self.bytes)
    }
}

fn is_empty(raw: &[u8]) -> bool {
    // SAFETY: each pattern of bits is a number.
    let (head, words, tail) = unsafe { raw.align_to::<u64>() };
    head.iter().chain(tail).all(|&byte| byte == 0)
        && words.chunks(64).all(|words| words.iter().fold(0, |all, word| all | word) == 0)
}

/// Unpacks `count` consecutive blocks starting at `first_block` into `raw` (`raw.len() == count * BLOCK`)
/// in one pass over the length table. A chunk with the length [`CHUNK`] is not packed.
pub fn unpack_range(
    stored: &[u8],
    first_block: usize,
    count: usize,
    raw: &mut [u8],
) -> Result<(), &'static str> {
    let want_end = first_block
        .checked_add(count)
        .filter(|&end| end <= BLOCKS && raw.len() == count * BLOCK)
        .ok_or("packed block range invalid")?;
    if stored.len() == CHUNK {
        raw.copy_from_slice(&stored[first_block * BLOCK..][..count * BLOCK]);
        return Ok(());
    }
    let table = stored.get(..TABLE).ok_or("packed chunk without its table")?;
    let mut lens = [0usize; BLOCKS];
    for (slot, chunk) in lens.iter_mut().zip(table.chunks_exact(4)) {
        *slot = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize;
    }
    let mut pos = lens[..first_block]
        .iter()
        .try_fold(TABLE, |sum, &len| sum.checked_add(len))
        .ok_or("packed block outside of its chunk")?;
    for (block_idx, dst) in (first_block..want_end).zip(raw.chunks_exact_mut(BLOCK)) {
        let len = lens[block_idx];
        let end = pos.checked_add(len).ok_or("packed block outside of its chunk")?;
        let block = stored.get(pos..end).ok_or("packed block outside of its chunk")?;
        match len {
            0 => dst.fill(0),
            BLOCK => dst.copy_from_slice(block),
            _ => match lz4_flex::block::decompress_into(block, dst) {
                Ok(BLOCK) => {}
                _ => return Err("damaged packed block"),
            },
        }
        pos = end;
    }
    Ok(())
}

/// Unpacks the block `number` into `raw`. A chunk with the length [`CHUNK`] is not packed.
pub fn unpack(stored: &[u8], number: usize, raw: &mut [u8]) -> Result<(), &'static str> {
    unpack_range(stored, number, 1, raw)
}
