use alloc::sync::Arc;
use alloc::vec::Vec;

use cranos_runtime::packed_chunk::{CHUNK, SECTOR};

use crate::chunk_writer::Data;

use super::memory::Memory;

// One chunk for the disk.
pub(in super::super) struct Packed {
    pub len: u32,
    pub sha256: [u8; 32],
    // `None`: the chunk goes to the disk as it is.
    own: Option<Vec<u8>>,
    memory: Arc<dyn Memory>,
    number: usize,
}

impl Packed {
    pub(super) fn new(
        len: u32,
        sha256: [u8; 32],
        own: Option<Vec<u8>>,
        memory: Arc<dyn Memory>,
        number: usize,
    ) -> Self {
        Self {
            len,
            sha256,
            own,
            memory,
            number,
        }
    }
}

impl Data for Packed {
    fn bytes(&self) -> &[u8] {
        self.own
            .as_deref()
            .or_else(|| self.memory.chunk(self.number))
            .unwrap_or_default()
    }
}

// Outcome of measuring one 2 MiB chunk on the exact-size fallback path so the subsequent write
// pass reuses compression results instead of packing every chunk a second time.
pub(in super::super) enum MeasuredChunk {
    Zero,
    Raw,
    RawOwned(Vec<u8>),
    Packed(Vec<u8>),
    Repack(u32),
}

impl MeasuredChunk {
    pub(in super::super) fn len(&self) -> u32 {
        match self {
            Self::Zero => SECTOR as u32,
            Self::Raw | Self::RawOwned(_) => CHUNK as u32,
            Self::Packed(bytes) => bytes.len() as u32,
            Self::Repack(len) => *len,
        }
    }
}
