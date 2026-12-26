#![forbid(unsafe_code)]
//! The packed form of 2 MiB of guest memory in the store. Each block of a chunk stands on its own, so a
//! processor packs or unpacks one block in less than a millisecond. Empty memory takes no place.
//!
//! A packed chunk starts with the length of each block. A chunk that LZ4 cannot make smaller stays as it is.

use alloc::vec;
use alloc::vec::Vec;
use lz4_flex::block::{CompressTable, compress_into_with_table, get_maximum_output_size};

pub const CHUNK: usize = 2 * 1024 * 1024;
pub const BLOCK: usize = 256 * 1024;
const BLOCKS: usize = CHUNK / BLOCK;
const TABLE: usize = BLOCKS * 4;
// The drive takes only whole sectors. The rest of the last one is empty.
const SECTOR: usize = 4096;
// A smaller gain costs more time than it saves.
const LONGEST: usize = CHUNK - CHUNK / 16;

const _: () = assert!(CHUNK.is_multiple_of(BLOCK));
const _: () = assert!(BLOCK.is_multiple_of(512));
const _: () = assert!(LONGEST.is_multiple_of(SECTOR));

/// Packs one chunk block by block.
#[derive(Default)]
pub struct Packer {
    bytes: Vec<u8>,
    scratch: Vec<u8>,
    table: Option<CompressTable>,
    next: usize,
    too_long: bool,
}

impl Packer {
    /// Packs the next block. Returns true at the end of the chunk.
    pub fn step(&mut self, chunk: &[u8]) -> bool {
        let raw = &chunk[self.next * BLOCK..][..BLOCK];
        if is_empty(raw) {
            self.next += 1;
            return self.next == BLOCKS || self.too_long;
        }
        if self.scratch.is_empty() {
            self.scratch.resize(get_maximum_output_size(BLOCK), 0);
        }
        let table = self.table.get_or_insert_with(CompressTable::large);
        let (src, len) = match compress_into_with_table(raw, &mut self.scratch, table) {
            Ok(len) if len < BLOCK => (&self.scratch[..len], len),
            _ => (raw, BLOCK),
        };
        let at = if self.bytes.is_empty() {
            TABLE
        } else {
            self.bytes.len()
        };
        if at + len > LONGEST {
            self.too_long = true;
            self.next += 1;
            return true;
        }
        if self.bytes.is_empty() {
            let max_tail = ((BLOCKS - self.next) * BLOCK + TABLE).next_multiple_of(SECTOR);
            let cap = if self.next < 4 {
                max_tail.min(CHUNK / 2)
            } else {
                max_tail
            };
            self.bytes.reserve_exact(cap);
            self.bytes.resize(TABLE, 0);
        }
        if at + len > self.bytes.capacity() {
            self.bytes.reserve_exact(LONGEST - at);
        }
        self.bytes.extend_from_slice(src);
        self.bytes[self.next * 4..][..4].copy_from_slice(&(len as u32).to_le_bytes());
        self.next += 1;
        self.next == BLOCKS
    }

    /// The bytes for the store. `None`: the chunk stays as it is.
    pub fn finish(mut self) -> Option<Vec<u8>> {
        if self.too_long || self.next != BLOCKS {
            return None;
        }
        if self.bytes.is_empty() {
            return Some(vec![0; SECTOR]);
        }
        let padded = self.bytes.len().next_multiple_of(SECTOR);
        if padded > LONGEST {
            return None;
        }
        self.bytes.resize(padded, 0);
        Some(self.bytes)
    }
}

#[inline]
fn is_empty(raw: &[u8]) -> bool {
    let (stripes, tail) = raw.as_chunks::<512>();
    for stripe in stripes {
        let (words, _) = stripe.as_chunks::<8>();
        let mut any = 0u64;
        for &word in words {
            any |= u64::from_ne_bytes(word);
        }
        if any != 0 {
            return false;
        }
    }
    let (words, rem) = tail.as_chunks::<8>();
    let mut any = 0u64;
    for &word in words {
        any |= u64::from_ne_bytes(word);
    }
    any == 0 && rem.iter().all(|&byte| byte == 0)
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
    let table = stored
        .get(..TABLE)
        .ok_or("packed chunk without its table")?;
    let mut lens = [0usize; BLOCKS];
    let (table_words, _) = table.as_chunks::<4>();
    for (slot, &chunk) in lens.iter_mut().zip(table_words) {
        *slot = u32::from_le_bytes(chunk) as usize;
    }
    let mut pos = lens[..first_block]
        .iter()
        .try_fold(TABLE, |sum, &len| sum.checked_add(len))
        .ok_or("packed block outside of its chunk")?;
    let (dst_blocks, _) = raw.as_chunks_mut::<BLOCK>();
    for (&len, dst) in lens[first_block..want_end].iter().zip(dst_blocks) {
        let end = pos
            .checked_add(len)
            .ok_or("packed block outside of its chunk")?;
        let block = stored
            .get(pos..end)
            .ok_or("packed block outside of its chunk")?;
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
