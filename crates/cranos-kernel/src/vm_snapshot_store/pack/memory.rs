use alloc::vec::Vec;

use cranos_runtime::packed_chunk::CHUNK;

use crate::vm_snapshot_host::LiveVmSnapshot;

/// The parts of a copy with the length [`CHUNK`]. Nobody writes into them.
pub trait Memory: Send + Sync {
    fn chunks(&self) -> usize;
    /// `None`: the bytes of this part lie at many places in the RAM.
    fn chunk(&self, number: usize) -> Option<&[u8]>;
    /// Puts such a part together.
    fn collect(&self, _number: usize) -> Vec<u8> {
        Vec::new()
    }
}

/// A small record with zeros behind it.
pub struct Bytes(Vec<u8>);

impl Bytes {
    pub fn new(mut bytes: Vec<u8>) -> Self {
        bytes.resize(bytes.len().next_multiple_of(CHUNK).max(CHUNK), 0);
        Self(bytes)
    }

    pub fn mib(&self) -> u32 {
        (self.0.len() >> 20) as u32
    }
}

impl Memory for Bytes {
    fn chunks(&self) -> usize {
        self.0.len() / CHUNK
    }

    fn chunk(&self, number: usize) -> Option<&[u8]> {
        self.0
            .as_chunks::<CHUNK>()
            .0
            .get(number)
            .map(<[u8; CHUNK]>::as_slice)
    }
}

impl Memory for LiveVmSnapshot {
    fn chunks(&self) -> usize {
        self.chunk_frames.len()
    }

    fn chunk(&self, number: usize) -> Option<&[u8]> {
        // SAFETY: the snapshot keeps the frame, and nobody writes into it.
        Some(unsafe {
            core::slice::from_raw_parts(self.chunk_frames[number].1 as *const u8, CHUNK)
        })
    }
}
