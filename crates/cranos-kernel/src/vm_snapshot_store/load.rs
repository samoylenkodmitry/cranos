//! Reads the saved memory of a program from the store, first the header and then the chunks.
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use cranos_runtime::vm_snapshot::{
    DiskSnapshotHeader, SnapshotManifest, SnapshotStoreSlot, decode_disk_header, has_disk_magic,
};

use super::{STEP_NS, STORE, StoreBacking, cache_name, ensure_store_open};
use crate::chunk_reader::{self, CHUNK, ChunkPlaces, ChunkReader};
use crate::cpu;
use crate::nvme::Job;
use crate::vm_snapshot_host::LiveVmSnapshot;

/// The start of a header has the length of the whole header.
const PREFIX: usize = 64;
const MAX_HEADER: usize = 2 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fault {
    /// Another disk state can have other slots.
    StoreReopened,
    /// The memory does not fit to the guest, or the RAM has no place for it.
    Refused,
    Read,
    Hash,
}

impl From<chunk_reader::Fault> for Fault {
    fn from(fault: chunk_reader::Fault) -> Self {
        match fault {
            chunk_reader::Fault::Refused => Self::Refused,
            chunk_reader::Fault::Read => Self::Read,
            chunk_reader::Fault::Hash => Self::Hash,
        }
    }
}

pub(super) struct Load {
    /// The open store that gave the slot. A store that opens again can have other slots.
    pub store: u64,
    pub app_key: String,
    pub started_ns: u64,
    slot: SnapshotStoreSlot,
    /// The request for the header and its length.
    request: Option<Job>,
    header_len: usize,
    /// `None` before the header is here.
    parts: Option<(DiskSnapshotHeader, ChunkReader)>,
}

impl Load {
    pub fn new(store: &StoreBacking, slot: &SnapshotStoreSlot) -> Self {
        Self {
            store: store.number,
            app_key: slot.app_key.clone(),
            started_ns: cpu::now_nanos(),
            slot: slot.clone(),
            request: None,
            header_len: PREFIX,
            parts: None,
        }
    }

    pub fn manifest(&self) -> Option<&SnapshotManifest> {
        Some(&self.parts.as_ref()?.0.manifest)
    }

    /// Works on the memory without a wait. Returns true at its end. `accept` sees the header first. A person
    /// waits for an `urgent` load. The other loads leave the drive to its other users.
    pub fn step(&mut self, urgent: bool, accept: &dyn Fn(&SnapshotManifest) -> bool) -> Result<bool, Fault> {
        let end = cpu::now_nanos() + STEP_NS;
        while self.parts.is_none() {
            let Some(bytes) = self.receive_header()? else { return Ok(false) };
            self.take_header(&bytes, accept)?;
        }
        self.with_store(|_| ())?;
        let (_, chunks) = self.parts.as_mut().ok_or(Fault::Read)?;
        let ready = chunks.step(urgent, end);
        if ready == Err(chunk_reader::Fault::Hash) {
            crate::kprintln!("[vm-snapshot-store] SHA-256 mismatch in '{}'", self.app_key);
        }
        Ok(ready?)
    }

    fn with_store<T>(&self, work: impl FnOnce(&StoreBacking) -> T) -> Result<T, Fault> {
        let mut guard = STORE.lock();
        let store = ensure_store_open(&mut guard).filter(|store| store.number == self.store);
        store.map(|store| work(store)).ok_or(Fault::StoreReopened)
    }

    fn receive_header(&mut self) -> Result<Option<Vec<u8>>, Fault> {
        let mut request = match self.request.take() {
            Some(request) => request,
            None => self.with_store(|store| store.read(self.slot.offset, self.header_len))?.map_err(|_| Fault::Read)?,
        };
        match request.poll() {
            Some((_, answer)) => answer.map(Some).map_err(|_| Fault::Read),
            None => {
                self.request = Some(request);
                Ok(None)
            }
        }
    }

    /// Takes the start of the header or the whole header. Then the load gets its RAM.
    fn take_header(&mut self, bytes: &[u8], accept: &dyn Fn(&SnapshotManifest) -> bool) -> Result<(), Fault> {
        let len = bytes.get(8..).filter(|_| has_disk_magic(bytes));
        let len = len.and_then(|rest| rest.first_chunk()).map(|len| u32::from_le_bytes(*len) as usize);
        self.header_len = len.filter(|len| (PREFIX..=MAX_HEADER).contains(len)).ok_or(Fault::Refused)?;
        if bytes.len() < self.header_len {
            return Ok(());
        }
        let header = decode_disk_header(bytes).map_err(|_| Fault::Refused)?;
        if !accept(&header.manifest) {
            return Err(Fault::Refused);
        }
        let chunks = self.with_store(|store| {
            let mut chunks = Vec::with_capacity(header.manifest.chunks.len());
            let stored = header.chunk_offsets.iter().zip(&header.stored);
            for (desc, (offset, &len)) in header.manifest.chunks.iter().zip(stored) {
                if desc.byte_len as usize != CHUNK {
                    return Err(Fault::Refused);
                }
                let place = self.slot.offset.saturating_add(*offset);
                let places = store.translate_slices(place, len as usize).ok_or(Fault::Read)?;
                chunks.push(ChunkPlaces { places, sha256: desc.sha256 });
            }
            Ok(ChunkReader::new(store.disk, &chunks, None)?)
        })??;
        self.parts = Some((header, chunks));
        Ok(())
    }

    /// The number of requests that the drive had at one time.
    pub fn most(&self) -> usize {
        self.parts.as_ref().map_or(0, |(_, chunks)| chunks.most())
    }

    /// Call it after the last step.
    pub fn finish(mut self) -> Option<Arc<LiveVmSnapshot>> {
        let (header, chunks) = self.parts.take()?;
        let (owner, frames) = chunks.keep();
        let frames = header.manifest.chunks.iter().zip(frames);
        let frames = frames.map(|(desc, frame)| (desc.chunk_idx as usize, frame)).collect();
        Some(Arc::new(LiveVmSnapshot::from_loaded_parts(
            cache_name(&self.app_key),
            (header.manifest.mem_mib as usize) * 1024 * 1024,
            header.manifest,
            header.header_bytes,
            owner,
            frames,
        )))
    }

    /// The memory that is ready and the whole memory.
    pub fn mib(&self) -> (u64, u64) {
        let (ready, all) = self.parts.as_ref().map_or((0, 0), |(_, chunks)| chunks.count());
        (ready as u64 * 2, all as u64 * 2)
    }
}
