use alloc::vec::Vec;

use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::packed_chunk::BLOCK;

pub const CHUNK: usize = PAGE_2M as usize;
pub(super) const WORK_BATCH: usize = 4 * BLOCK;
pub(super) const UNPACK_BATCH_BLOCKS: usize = 4;
pub(super) const WAITING: usize = 48;
// Bound how many chunks a single coalesced NVMe transfer may span so the oldest incomplete chunk
// always satisfies `batch.max_chunk < checked + WAITING` without stalling.
pub(super) const MAX_BATCH_CHUNK_SPAN: usize = WAITING / 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    /// The guest cannot use this memory, or the RAM has no place for it.
    Refused,
    Read,
    Hash,
}

#[derive(Clone, Copy)]
pub(super) struct Segment {
    pub(super) src_at: usize,
    pub(super) len: usize,
    pub(super) chunk: usize,
    pub(super) dst_at: usize,
}

pub(super) struct ReadBatch {
    pub(super) place: u64,
    pub(super) len: usize,
    pub(super) min_chunk: usize,
    pub(super) max_chunk: usize,
    pub(super) segments: Vec<Segment>,
}

/// The places of one chunk on the disk with their lengths, and the hash of its data there. A chunk that is
/// shorter than [`CHUNK`] there is packed.
pub struct ChunkPlaces {
    pub places: Vec<(u64, usize)>,
    pub sha256: [u8; 32],
}
