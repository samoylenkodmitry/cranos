//! Reads the saved memory of a program from the store, first the header and then the chunks. With a password the
//! copy is encrypted, see [`cranos_runtime::sealed`]. Its header then holds the manifest and the list of the chunks.
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use cranos_runtime::sealed::{self, SaveKey};
use cranos_runtime::store_keys::Closed;
use cranos_runtime::vm_snapshot::{
    SnapshotManifest, SnapshotStoreSlot, decode_disk_header, decode_manifest, has_disk_magic,
};

use super::{STEP_NS, STORE, StoreBacking, cache_name, ensure_store_open};
use crate::chunk_reader::{self, CHUNK, ChunkPlaces, ChunkReader};
use crate::cpu;
use crate::nvme::Job;
use crate::vm_snapshot_host::LiveVmSnapshot;

// The start of a header has the length of the whole header. No header is shorter.
const PREFIX: usize = sealed::PREFIX;
const MAX_HEADER: usize = 2 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fault {
    // Another disk state can have other slots.
    StoreReopened,
    // The memory does not fit to the guest, or the RAM has no place for it.
    Refused,
    // The computer has no key for it.
    Closed,
    Read,
    Hash,
}

// What stands before the chunks.
pub(super) struct Header {
    pub manifest: SnapshotManifest,
    bytes: usize,
    /// The place of each chunk behind the start of the copy, its length and its hash.
    pub chunks: Vec<(u64, u32, [u8; 32])>,
    pub key: Option<Arc<SaveKey>>,
}

impl Header {
    pub fn open(name: &str, bytes: &[u8]) -> Result<Self, Fault> {
        if has_disk_magic(bytes) {
            let header = decode_disk_header(bytes).map_err(|_| Fault::Refused)?;
            let count = header
                .chunk_offsets
                .len()
                .min(header.stored.len())
                .min(header.manifest.chunks.len());
            let mut chunks = Vec::with_capacity(count);
            for ((&at, &len), chunk) in header
                .chunk_offsets
                .iter()
                .zip(&header.stored)
                .zip(&header.manifest.chunks)
            {
                chunks.push((at, len, chunk.sha256));
            }
            return Ok(Self {
                chunks,
                bytes: header.header_bytes,
                manifest: header.manifest,
                key: None,
            });
        }
        let copy = crate::store_key::open(name, bytes).map_err(|why| {
            crate::kprintln!("[vm-snapshot-store] '{name}' does not open: {}", why.text());
            if why == Closed::Damaged {
                Fault::Hash
            } else {
                Fault::Closed
            }
        })?;
        let manifest = decode_manifest(&copy.about).map_err(|_| Fault::Refused)?;
        if manifest.chunks.len() != copy.blocks.len()
            || copy.blocks.iter().any(|block| block.len as usize > CHUNK)
        {
            return Err(Fault::Refused);
        }
        let mut chunks = Vec::with_capacity(copy.places.len().min(copy.blocks.len()));
        for (&at, block) in copy.places.iter().zip(&copy.blocks) {
            chunks.push((at, block.len, block.sha256));
        }
        Ok(Self {
            manifest,
            bytes: bytes.len(),
            chunks,
            key: Some(copy.key),
        })
    }
}

// Reads the length of the whole header from its start.
pub(super) fn header_len(start: &[u8]) -> Option<usize> {
    let open = || {
        let len = start
            .get(8..)
            .filter(|_| has_disk_magic(start))?
            .first_chunk()?;
        Some(u32::from_le_bytes(*len) as usize)
    };
    sealed::head_len(start)
        .or_else(open)
        .filter(|len| (PREFIX..=MAX_HEADER).contains(len))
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
    // The request for the header and its length.
    request: Option<Job>,
    header_len: usize,
    // `None` before the header is here.
    parts: Option<(Header, ChunkReader)>,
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
    pub fn step(
        &mut self,
        urgent: bool,
        accept: &dyn Fn(&SnapshotManifest) -> bool,
    ) -> Result<bool, Fault> {
        let end = cpu::now_nanos() + STEP_NS;
        let had_parts = self.parts.is_some();
        while self.parts.is_none() {
            let Some(bytes) = self.receive_header()? else {
                return Ok(false);
            };
            self.take_header(&bytes, accept)?;
        }
        if had_parts {
            self.with_store(|_| ())?;
        }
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
            None => self
                .with_store(|store| store.read(self.slot.offset, self.header_len))?
                .map_err(|_| Fault::Read)?,
        };
        match request.poll() {
            Some((_, answer)) => answer.map(Some).map_err(|_| Fault::Read),
            None => {
                self.request = Some(request);
                Ok(None)
            }
        }
    }

    // Takes the start of the header or the whole header. Then the load gets its RAM.
    fn take_header(
        &mut self,
        bytes: &[u8],
        accept: &dyn Fn(&SnapshotManifest) -> bool,
    ) -> Result<(), Fault> {
        self.header_len = header_len(bytes).ok_or(Fault::Refused)?;
        if bytes.len() < self.header_len {
            return Ok(());
        }
        let header = Header::open(&self.app_key, bytes)?;
        if !accept(&header.manifest) {
            return Err(Fault::Refused);
        }
        let chunks = self.with_store(|store| {
            let mut chunks = Vec::with_capacity(header.chunks.len());
            for (desc, &(offset, len, sha256)) in header.manifest.chunks.iter().zip(&header.chunks)
            {
                if desc.byte_len as usize != CHUNK {
                    return Err(Fault::Refused);
                }
                let place = self.slot.offset.saturating_add(offset);
                let places = store
                    .translate_slices(place, len as usize)
                    .ok_or(Fault::Read)?;
                chunks.push(ChunkPlaces { places, sha256 });
            }
            Ok(ChunkReader::new(
                store.disk,
                &chunks,
                header.key.as_ref().map(Arc::clone),
            )?)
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
        let (owner, raw_frames) = chunks.keep();
        let mut frames = Vec::with_capacity(header.manifest.chunks.len().min(raw_frames.len()));
        for (desc, frame) in header.manifest.chunks.iter().zip(raw_frames) {
            frames.push((desc.chunk_idx as usize, frame));
        }
        Some(Arc::new(LiveVmSnapshot::from_loaded_parts(
            cache_name(&self.app_key),
            (header.manifest.mem_mib as usize) * 1024 * 1024,
            header.manifest,
            header.bytes,
            owner,
            frames,
        )))
    }

    /// The memory that is ready and the whole memory.
    pub fn mib(&self) -> (u64, u64) {
        let (ready, all) = self
            .parts
            .as_ref()
            .map_or((0, 0), |(_, chunks)| chunks.count());
        (ready as u64 * 2, all as u64 * 2)
    }
}
