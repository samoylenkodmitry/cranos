//! Reads the saved memory of a program. The drive works on several requests at a time.
//!
//! The desktop core only sends the requests and takes the answers. A free processor copies an answer into
//! the memory of the program and checks each chunk, see [`crate::spare_work`]. A load that ends early drops
//! its part. The memory goes back after the last processor has left it, so no other load gets it before.
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::vm_snapshot::{
    ChunkCheck, DISK_SNAPSHOT_MAGIC, DiskSnapshotHeader, SnapshotManifest, SnapshotStoreSlot, decode_disk_header,
};

use super::{STEP_NS, STORE, StoreBacking, cache_name, ensure_store_open};
use crate::nvme::{Answer, Job, Stream, Ticket};
use crate::spare_work::{self, Work};
use crate::vm_snapshot_host::LiveVmSnapshot;
use crate::{cpu, mem};

const CHUNK: usize = PAGE_2M as usize;
/// The start of a header has the length of the whole header.
const PREFIX: usize = 64;
const MAX_HEADER: usize = 2 * 1024 * 1024;
/// A processor checks so many bytes in one piece of work.
const CHECKED: usize = 256 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fault {
    /// Another disk state can have other slots.
    StoreReopened,
    /// The memory does not fit to the guest, or the RAM has no place for it.
    Refused,
    Read,
    Hash,
}

struct Chunk {
    frame: u64,
    hash: [u8; 32],
    /// So many bytes are not in the frame yet.
    missing: AtomicUsize,
}

/// The memory of the program. The load and each piece of work for it share this value.
struct Memory {
    id: SparseVmId,
    chunks: Vec<Chunk>,
    /// So many chunks have the right hash.
    checked: AtomicUsize,
    wrong: AtomicBool,
    /// The load ended early. The rest of the work has no use.
    left: AtomicBool,
    /// The memory has a new owner.
    kept: AtomicBool,
}

impl Drop for Memory {
    fn drop(&mut self) {
        if !*self.kept.get_mut() {
            let _ = mem::release_all_sparse_guest_frames(self.id);
        }
    }
}

impl Memory {
    fn is_useless(&self) -> bool {
        self.left.load(Ordering::Relaxed) || self.wrong.load(Ordering::Relaxed)
    }

    /// Copies an answer into its chunk. The last one of a chunk starts the check.
    fn copy(self: Arc<Self>, chunk: usize, at: usize, answer: Answer) -> Option<Work> {
        if self.is_useless() {
            return None;
        }
        let bytes = answer.bytes();
        let to = &self.chunks[chunk];
        assert!(at + bytes.len() <= CHUNK);
        // SAFETY: the frame has the size of a chunk and belongs to `self`. No other answer has this part.
        unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), (to.frame as *mut u8).add(at), bytes.len()) };
        let missing = to.missing.fetch_sub(bytes.len(), Ordering::AcqRel) - bytes.len();
        // The driver gets its buffer back here.
        drop(answer);
        (missing == 0).then(|| Work::new(move || self.check(chunk, 0, ChunkCheck::new())))
    }

    /// Checks a part of a chunk. This is the only place that decides about the data of the disk.
    fn check(self: Arc<Self>, chunk: usize, at: usize, mut check: ChunkCheck) -> Option<Work> {
        if self.is_useless() {
            return None;
        }
        let Chunk { frame, hash, .. } = &self.chunks[chunk];
        // SAFETY: all bytes of the frame are there, and nobody writes to it before the end of the load.
        check.add(unsafe { core::slice::from_raw_parts((*frame as *const u8).add(at), CHECKED) });
        let at = at + CHECKED;
        if at < CHUNK {
            return Some(Work::new(move || self.check(chunk, at, check)));
        }
        if check.ends_with(hash) {
            self.checked.fetch_add(1, Ordering::Release);
        } else {
            self.wrong.store(true, Ordering::Release);
        }
        None
    }
}

/// A part of a chunk on the disk.
struct Part {
    place: u64,
    len: usize,
    chunk: usize,
    at: usize,
}

struct Parts {
    header: DiskSnapshotHeader,
    memory: Arc<Memory>,
    stream: Stream,
    /// In the order of the disk. The next one is the last one.
    left: Vec<Part>,
    running: Vec<(Ticket, Part)>,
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
    parts: Option<Parts>,
}

impl Drop for Load {
    fn drop(&mut self) {
        if let Some(parts) = &self.parts {
            parts.memory.left.store(true, Ordering::Relaxed);
        }
    }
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
        Some(&self.parts.as_ref()?.header.manifest)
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
        let parts = self.parts.as_mut().ok_or(Fault::Read)?;
        parts.take_answers()?;
        parts.send(urgent)?;
        spare_work::help(end);
        if parts.memory.wrong.load(Ordering::Acquire) {
            crate::kprintln!("[vm-snapshot-store] SHA-256 mismatch in '{}'", self.app_key);
            return Err(Fault::Hash);
        }
        Ok(parts.memory.checked.load(Ordering::Acquire) == parts.memory.chunks.len())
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
        let len = bytes.strip_prefix(DISK_SNAPSHOT_MAGIC.as_slice());
        let len = len.and_then(|rest| rest.first_chunk()).map(|len| u32::from_le_bytes(*len) as usize);
        self.header_len = len.filter(|len| (PREFIX..=MAX_HEADER).contains(len)).ok_or(Fault::Refused)?;
        if bytes.len() < self.header_len {
            return Ok(());
        }
        let header = decode_disk_header(bytes).map_err(|_| Fault::Refused)?;
        if !accept(&header.manifest) {
            return Err(Fault::Refused);
        }
        let (stream, mut left) = self.with_store(|store| {
            let stream = Stream::new(store.disk);
            let piece = stream.piece().map_err(|_| Fault::Read)?;
            let mut left = Vec::new();
            for (chunk, offset) in header.chunk_offsets.iter().enumerate() {
                let place = self.slot.offset.saturating_add(*offset);
                let mut at = 0;
                for (mut place, mut len) in store.translate_slices(place, CHUNK).ok_or(Fault::Read)? {
                    while len > 0 {
                        let take = len.min(piece);
                        left.push(Part { place, len: take, chunk, at });
                        (place, len, at) = (place + take as u64, len - take, at + take);
                    }
                }
            }
            Ok((stream, left))
        })??;
        left.reverse();
        let mut memory = Memory {
            id: mem::next_sparse_vm_id(),
            chunks: Vec::with_capacity(header.manifest.chunks.len()),
            checked: AtomicUsize::new(0),
            wrong: AtomicBool::new(false),
            left: AtomicBool::new(false),
            kept: AtomicBool::new(false),
        };
        for desc in &header.manifest.chunks {
            let fits = desc.byte_len as usize == CHUNK;
            let frame = fits.then(|| mem::alloc_sparse_guest_frame(memory.id)).flatten().ok_or(Fault::Refused)?;
            memory.chunks.push(Chunk { frame, hash: desc.sha256, missing: AtomicUsize::new(CHUNK) });
        }
        self.parts = Some(Parts { header, memory: Arc::new(memory), stream, left, running: Vec::new() });
        Ok(())
    }

    /// The number of requests that the drive had at one time.
    pub fn most(&self) -> usize {
        self.parts.as_ref().map_or(0, |parts| parts.stream.most())
    }

    /// Call it after the last step.
    pub fn finish(mut self) -> Option<Arc<LiveVmSnapshot>> {
        let Parts { header, memory, .. } = self.parts.take()?;
        memory.kept.store(true, Ordering::Release);
        let frames = header.manifest.chunks.iter().zip(&memory.chunks);
        let frames = frames.map(|(desc, chunk)| (desc.chunk_idx as usize, chunk.frame)).collect();
        Some(Arc::new(LiveVmSnapshot::from_loaded_parts(
            cache_name(&self.app_key),
            (header.manifest.mem_mib as usize) * 1024 * 1024,
            header.manifest,
            header.header_bytes,
            memory.id,
            frames,
        )))
    }

    /// The memory that is ready and the whole memory.
    pub fn mib(&self) -> (u64, u64) {
        self.parts.as_ref().map_or((0, 0), |Parts { memory, .. }| {
            (memory.checked.load(Ordering::Relaxed) as u64 * 2, memory.chunks.len() as u64 * 2)
        })
    }
}

impl Parts {
    fn take_answers(&mut self) -> Result<(), Fault> {
        let (mut index, mut works) = (0, Vec::new());
        while let Some((ticket, part)) = self.running.get_mut(index) {
            let Some(answer) = ticket.poll() else {
                index += 1;
                continue;
            };
            let answer = answer.map_err(|_| Fault::Read)?;
            let (memory, chunk, at) = (self.memory.clone(), part.chunk, part.at);
            works.push(Work::new(move || memory.copy(chunk, at, answer)));
            self.running.swap_remove(index);
        }
        spare_work::give(works);
        Ok(())
    }

    fn send(&mut self, urgent: bool) -> Result<(), Fault> {
        while let Some(part) = self.left.pop() {
            match self.stream.read(part.place, part.len, urgent).map_err(|_| Fault::Read)? {
                Some(ticket) => self.running.push((ticket, part)),
                None => {
                    self.left.push(part);
                    break;
                }
            }
        }
        Ok(())
    }
}
