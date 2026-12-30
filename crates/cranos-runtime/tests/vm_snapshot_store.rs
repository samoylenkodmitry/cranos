//! Runs the snapshot store of the kernel on a model of a disk. The model fails chosen reads after a
//! controller reset. The store must not write before it knows its index again. A model of a power cut
//! loses any part of the writes since the last flush. No index may then name a half copy.
#![allow(dead_code)] // The kernel uses the rest.
extern crate alloc;

use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::kept_memory::Rules;
use cranos_runtime::session_end::Hold;
use cranos_runtime::vm_snapshot::{
    DeviceSnapshot, PlatformSnapshot, SnapshotChunkDesc, SnapshotImage, SnapshotManifest,
    SnapshotStoreIndex, SnapshotStoreSlot, VcpuSnapshot, encode_disk_snapshot, encode_store_index,
    newest_store_index, sha256_chunk,
};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use vm_snapshot_host::LiveVmSnapshot;

macro_rules! kprintln {
    ($($arg:tt)*) => { println!($($arg)*) };
}
pub(crate) use kprintln;

#[path = "../../cranos-kernel/src/chunk_reader/mod.rs"]
mod chunk_reader;
#[path = "../../cranos-kernel/src/chunk_writer.rs"]
mod chunk_writer;
#[path = "../../cranos-kernel/src/spare_work.rs"]
mod spare_work;
#[path = "../../cranos-kernel/src/sync.rs"]
mod sync;
#[path = "../../cranos-kernel/src/vm_snapshot_store/mod.rs"]
mod vm_snapshot_store;
use vm_snapshot_store::{
    Expected, delete_slot, load_percent, load_snapshot, reset_probe, save, status_json,
    step_prefetch,
};

const MIB: usize = 1 << 20;
const CAPACITY: usize = 64 * MIB;
/// The place of the store file on the disk.
const START: u64 = MIB as u64;
const BANK_A: u64 = START;
const BANK_B: u64 = START + 4096;
const DISK_BYTES: usize = START as usize + CAPACITY;
const DIRTY_PAGES: usize = DISK_BYTES / 4096;
const DIRTY_WORDS: usize = DIRTY_PAGES.div_ceil(64);

/// Compact simulated storage-service file metadata (avoids allocating multi-hundred-MiB zero buffers
/// during store growth loops while still verifying exact length, first byte, and zero-fill).
#[derive(Clone, Copy)]
struct SvcFile {
    len: usize,
    first_byte: u8,
    all_zero: bool,
}

impl SvcFile {
    const fn empty() -> Self {
        Self {
            len: 0,
            first_byte: 0,
            all_zero: true,
        }
    }

    const fn new_filled(byte: u8, len: usize) -> Self {
        Self {
            len,
            first_byte: if len > 0 { byte } else { 0 },
            all_zero: len == 0 || byte == 0,
        }
    }
}

struct Disk {
    data: Vec<u8>,
    /// Drive writes and direct edits by the tests can change these bytes between flushes.
    changed: Vec<std::ops::Range<usize>>,
    /// A power cut can lose these writes.
    unflushed: Vec<(u64, Vec<u8>)>,
    flushed: Vec<u8>,
    /// 4 KiB page bitmap tracking every page written in `data` or `flushed` since `boot()`.
    dirty: [u64; DIRTY_WORDS],
    /// The one command that the drive has now. It ends before the next command, also when nobody waits
    /// for its answer.
    in_flight: Option<Command>,
    /// The writes of the second queue without an answer.
    sent: Vec<Sent>,
    /// This write and all later ones fail.
    failing_write: usize,
    flushes_fail: bool,
    resets: usize,
    /// No read of these offsets gets an answer.
    broken: Vec<u64>,
    /// Such a read ends with a reset of the controller.
    broken_resets: bool,
    /// Only one read of these places fails. So many come before it.
    broken_once: Option<usize>,
    open_error: Option<&'static str>,
    opens: usize,
    writes: usize,
    claims: usize,
    takes: usize,
    claim_error: Option<&'static str>,
    /// The storage service has not answered yet.
    service_thinks: bool,
    service_starts: usize,
    /// The first byte of each program in the memory cache.
    cached: Vec<(String, u8)>,
    /// The person read so often that CranOS cannot read a saved memory.
    unreadable: usize,
    /// The person read that the copies of these programs left the disk.
    removed: Vec<String>,
    /// The person read that the computer has no key for the memory of these programs.
    closed: Vec<String>,
    /// The time for a read of one chunk.
    read_ns: u64,
    /// The drive answers its last request at this time.
    drive_free: u64,
    /// The requests of the loads that have no answer yet, and their greatest number.
    on_their_way: usize,
    most: usize,
    /// The disk read so many bytes of chunks.
    read_bytes: usize,
    /// The disk gives no answer now.
    silent: bool,
    /// Some bytes near the start of each write of a part of a chunk. The head of a copy has its key there.
    heads: Vec<Vec<u8>>,
    now: u64,
    /// Simulated storage-service state for `/cranos/snapshots.img` auto-creation tests.
    svc_enabled: bool,
    svc_running: bool,
    svc_rw: bool,
    svc_protects_files: bool,
    svc_gen: u64,
    svc_linux_asleep: bool,
    svc_settled: bool,
    /// A program starts, and it has no window yet.
    starting: bool,
    svc_last_eject: bool,
    svc_total_bytes: u64,
    svc_free_bytes: u64,
    svc_fail_write_after: usize,
    svc_writes: usize,
    svc_syncs: usize,
    svc_fallocates: usize,
    svc_renames: usize,
    svc_files: std::collections::BTreeMap<String, SvcFile>,
    notices: Vec<String>,
}

struct Sent {
    number: usize,
    at: u64,
    data: Vec<u8>,
    ready: u64,
    /// Nobody waits for the answer.
    lost: bool,
}

/// The parts of a write. A flush has none.
type Command = Option<Vec<(u64, Vec<u8>)>>;

static DISK: Mutex<Disk> = Mutex::new(Disk {
    data: Vec::new(),
    changed: Vec::new(),
    unflushed: Vec::new(),
    flushed: Vec::new(),
    dirty: [0; DIRTY_WORDS],
    in_flight: None,
    sent: Vec::new(),
    failing_write: usize::MAX,
    flushes_fail: false,
    resets: 0,
    broken: Vec::new(),
    broken_resets: false,
    broken_once: None,
    open_error: None,
    opens: 0,
    writes: 0,
    claims: 0,
    takes: 0,
    claim_error: None,
    service_thinks: false,
    service_starts: 0,
    cached: Vec::new(),
    unreadable: 0,
    removed: Vec::new(),
    closed: Vec::new(),
    read_ns: 0,
    drive_free: 0,
    on_their_way: 0,
    most: 0,
    read_bytes: 0,
    silent: false,
    heads: Vec::new(),
    now: 0,
    svc_enabled: false,
    svc_running: false,
    svc_rw: false,
    svc_protects_files: true,
    svc_gen: 0,
    svc_linux_asleep: false,
    svc_settled: true,
    starting: false,
    svc_last_eject: false,
    svc_total_bytes: 0,
    svc_free_bytes: 0,
    svc_fail_write_after: usize::MAX,
    svc_writes: 0,
    svc_syncs: 0,
    svc_fallocates: 0,
    svc_renames: 0,
    svc_files: std::collections::BTreeMap::new(),
    notices: Vec::new(),
});

fn disk() -> std::sync::MutexGuard<'static, Disk> {
    DISK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

mod cpu {
    pub fn now_nanos() -> u64 {
        let mut disk = super::disk();
        disk.now += 1_000;
        disk.now
    }
}

mod smp {
    use super::{AtomicBool, Ordering};
    /// Another core takes the spare work. It works when a test calls [`super::core_works`].
    pub static FREE_CORE: AtomicBool = AtomicBool::new(false);
    pub fn sleeping_core() -> Option<usize> {
        FREE_CORE.load(Ordering::Relaxed).then_some(1)
    }
    pub fn wake_for_spare_work(_: usize) {}
}

/// The memory of the programs. A frame gets its next owner after its release.
mod mem {
    use cranos_runtime::frame_pool::SparseVmId;
    use std::collections::BTreeMap;
    use std::sync::Mutex;
    pub struct MemoryStats {
        pub total_bytes: usize,
    }
    pub fn stats() -> MemoryStats {
        MemoryStats {
            total_bytes: 4 << 30,
        }
    }
    pub struct Ram {
        last: u64,
        pub owned: BTreeMap<u64, Vec<u64>>,
        free: Vec<u64>,
    }
    pub static RAM: Mutex<Ram> = Mutex::new(Ram {
        last: 0,
        owned: BTreeMap::new(),
        free: Vec::new(),
    });
    pub static FREE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(4 << 30);
    pub fn free_guest_ram_bytes() -> usize {
        FREE.load(std::sync::atomic::Ordering::Relaxed)
    }
    pub fn heap_free_bytes() -> usize {
        FREE.load(std::sync::atomic::Ordering::Relaxed)
    }
    pub fn next_sparse_vm_id() -> SparseVmId {
        let mut ram = RAM.lock().unwrap();
        ram.last += 1;
        SparseVmId(ram.last)
    }
    pub fn alloc_sparse_guest_frame(id: SparseVmId) -> Option<u64> {
        let mut ram = RAM.lock().unwrap();
        let frame = ram
            .free
            .pop()
            .unwrap_or_else(|| vec![0u8; 2 * super::MIB].leak().as_ptr() as u64);
        ram.owned.entry(id.0).or_default().push(frame);
        Some(frame)
    }
    pub fn release_all_sparse_guest_frames(id: SparseVmId) -> usize {
        let mut ram = RAM.lock().unwrap();
        let frames = ram.owned.remove(&id.0).unwrap_or_default();
        ram.free.extend(&frames);
        frames.len()
    }
}

mod file_claim {
    use super::{START, disk};
    use cranos_runtime::block_volume::PhysicalExtent;
    use std::task::Poll;
    pub const LATER: &str = "later";
    pub const NEEDS_SERVICE: &str = "needs the storage service";
    pub const UNSUITABLE: &str = "a file with holes";
    pub const TOO_OLD: &str =
        "STORAGE.CPO is too old for this file. Update it or eject the disks first.";
    pub fn service_protects_files() -> bool {
        disk().svc_protects_files
    }
    pub struct FileClaim {
        pub disk: usize,
        pub extents: Vec<PhysicalExtent>,
    }
    impl FileClaim {
        pub async fn take(_: &str, len: u64) -> Result<Self, &'static str> {
            std::future::poll_fn(|_| {
                if disk().service_thinks {
                    Poll::Pending
                } else {
                    Poll::Ready(())
                }
            })
            .await;
            let mut disk = disk();
            disk.takes += 1;
            if let Some(error) = disk.claim_error {
                return Err(error);
            }
            disk.claims += 1;
            Ok(Self {
                disk: 0,
                extents: vec![PhysicalExtent {
                    log_start: 0,
                    phys_start: START,
                    len,
                }],
            })
        }
        pub async fn take_from_service(_: &str, _: &str, len: u64) -> Result<Self, &'static str> {
            Self::take("", len).await
        }
    }
    impl Drop for FileClaim {
        fn drop(&mut self) {
            disk().claims -= 1;
        }
    }
}

mod zygote_bridge {
    pub fn set_notice(text: String) {
        super::disk().notices.push(text);
    }
}

mod storage_bridge {
    use super::disk;
    use cranos_runtime::sleeping_linux::ASLEEP;
    use cranos_runtime::storage_rpc::VfsMessage;
    use cranos_runtime::storage_service::{FileMap, FsKind, PartitionDesc};
    use cranos_runtime::vfs_bridge::{
        OP_CREATE, OP_FALLOCATE, OP_FSYNC, OP_RENAME, OP_STAT, OP_STATFS, OP_TRUNCATE, OP_UNLINK,
        OP_WRITE, STATUS_EEXIST, STATUS_ENOENT, STATUS_ENOSPC, STATUS_EROFS, STATUS_OK, VfsStatFs,
    };

    pub fn closed_by_linux() -> Option<&'static str> {
        disk().svc_linux_asleep.then_some(ASLEEP)
    }

    pub fn is_last_eject_active() -> bool {
        disk().svc_last_eject
    }

    pub fn why_read_only(vol: &str) -> String {
        if disk().svc_linux_asleep {
            String::from(ASLEEP)
        } else {
            format!("The storage service cannot write to '{vol}'.")
        }
    }

    pub fn active_service_vol(vol: &str) -> Option<(u64, bool)> {
        let d = disk();
        (vol == "vol0" && d.svc_running).then_some((d.svc_gen, d.svc_rw && !d.svc_linux_asleep))
    }

    pub fn vol_file_map(vol: &str) -> Option<(PartitionDesc, FileMap)> {
        let d = disk();
        if vol != "vol0" || !d.svc_enabled {
            return None;
        }
        let desc = PartitionDesc {
            vol_name: String::from("vol0"),
            disk_idx: 0,
            part_num: 1,
            byte_start: super::START,
            byte_len: d.svc_total_bytes.max(1 << 30),
            sector_size: 512,
            fs_kind: FsKind::Ext4,
            is_esp: false,
            writable_backing: true,
            volume_id: Vec::new(),
        };
        let map = if d.svc_running {
            if d.svc_rw && !d.svc_linux_asleep {
                FileMap::Service(d.svc_gen)
            } else {
                FileMap::ReadOnly
            }
        } else {
            FileMap::Host
        };
        Some((desc, map))
    }

    pub async fn ensure_service_ready() -> Result<(), String> {
        cranos_runtime::checkpoint().await;
        let mut d = disk();
        if !d.svc_enabled {
            return Err(String::from("no storage service"));
        }
        if !d.svc_running {
            d.svc_gen += 1;
            d.svc_running = true;
            d.service_starts += 1;
        }
        Ok(())
    }

    pub async fn ensure_dir_all(_vol: &str, _dir: &str) -> Result<(), String> {
        cranos_runtime::checkpoint().await;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn execute_vfs2_rpc_async(
        _vol: &str,
        require_rw: bool,
        op: u16,
        arg0: u64,
        arg1: u32,
        aux0: u32,
        _aux1: u32,
        payload: Vec<u8>,
    ) -> Result<VfsMessage, i16> {
        cranos_runtime::checkpoint().await;
        let mut d = disk();
        if !d.svc_running {
            return Err(-5);
        }
        if require_rw && (!d.svc_rw || d.svc_linux_asleep) {
            return Err(STATUS_EROFS);
        }
        let mut ok = VfsMessage {
            status: STATUS_OK,
            arg0: 0,
            arg1: 0,
            aux0: 0,
            aux1: 0,
            payload: Vec::new(),
        };
        match op {
            OP_STAT => {
                let path = String::from_utf8_lossy(&payload).into_owned();
                if let Some(file) = d.svc_files.get(&path) {
                    ok.arg0 = file.len as u64;
                } else {
                    ok.status = STATUS_ENOENT;
                }
            }
            OP_STATFS => {
                let used: u64 = d.svc_files.values().map(|v| v.len as u64).sum();
                let free = d.svc_free_bytes.saturating_sub(used);
                let bsize = 4096u64;
                let st = VfsStatFs {
                    blocks: d.svc_total_bytes / bsize,
                    bfree: free / bsize,
                    bavail: free / bsize,
                    files: 1024,
                    ffree: 1000,
                    bsize,
                };
                ok.payload = st.to_le_bytes().to_vec();
            }
            OP_CREATE => {
                let path = String::from_utf8_lossy(&payload).into_owned();
                let entry = d
                    .svc_files
                    .entry(path)
                    .or_insert_with(super::SvcFile::empty);
                if aux0 & 0o1000 != 0 {
                    *entry = super::SvcFile::empty();
                }
                ok.arg0 = entry.len as u64;
            }
            OP_TRUNCATE => {
                let path = String::from_utf8_lossy(&payload).into_owned();
                if let Some(file) = d.svc_files.get_mut(&path) {
                    let new_len = arg0 as usize;
                    if new_len == 0 {
                        *file = super::SvcFile::empty();
                    } else {
                        file.len = new_len;
                    }
                } else {
                    ok.status = STATUS_ENOENT;
                }
            }
            OP_WRITE => {
                let path = String::from_utf8_lossy(&payload[..aux0 as usize]).into_owned();
                let data = &payload[aux0 as usize..];
                d.svc_writes += 1;
                if d.svc_writes > d.svc_fail_write_after {
                    ok.status = STATUS_ENOSPC;
                    return Ok(ok);
                }
                let Some(file) = d.svc_files.get_mut(&path) else {
                    ok.status = STATUS_ENOENT;
                    return Ok(ok);
                };
                if arg0 == 0 && !data.is_empty() {
                    file.first_byte = data[0];
                }
                if file.all_zero {
                    static ZERO_512K: [u8; 512 * 1024] = [0; 512 * 1024];
                    file.all_zero = data
                        .chunks(ZERO_512K.len())
                        .all(|chunk| chunk == &ZERO_512K[..chunk.len()]);
                }
                let end = arg0 as usize + data.len();
                if file.len < end {
                    file.len = end;
                }
                ok.arg0 = data.len() as u64;
            }
            OP_FSYNC => {
                d.svc_syncs += 1;
            }
            OP_FALLOCATE => {
                d.svc_fallocates += 1;
            }
            OP_UNLINK => {
                let path = String::from_utf8_lossy(&payload).into_owned();
                if d.svc_files.remove(&path).is_none() {
                    ok.status = STATUS_ENOENT;
                }
            }
            OP_RENAME => {
                let from = String::from_utf8_lossy(&payload[..aux0 as usize]).into_owned();
                let to = String::from_utf8_lossy(&payload[aux0 as usize..]).into_owned();
                if arg1 == 1 && d.svc_files.contains_key(&to) {
                    ok.status = STATUS_EEXIST;
                    return Ok(ok);
                }
                if let Some(data) = d.svc_files.remove(&from) {
                    d.svc_files.insert(to, data);
                    d.svc_renames += 1;
                } else {
                    ok.status = STATUS_ENOENT;
                }
            }
            _ => ok.status = -38,
        }
        Ok(ok)
    }
}

mod tools {
    pub fn start_storage_service_vm() -> Result<(), String> {
        super::disk().service_starts += 1;
        Ok(())
    }
}

mod ext4 {
    use super::{CAPACITY, disk};
    pub fn is_settled(_disk: usize, _start: u64) -> Result<bool, &'static str> {
        Ok(disk().svc_settled)
    }
    pub struct OpenFile;
    impl OpenFile {
        pub fn open(_: &str) -> Result<Self, &'static str> {
            let mut disk = disk();
            disk.opens += 1;
            disk.open_error.map_or(Ok(Self), Err)
        }
        pub fn size(&self) -> u64 {
            CAPACITY as u64
        }
    }
}

mod nvme {
    use super::disk;
    type Result<T> = core::result::Result<T, &'static str>;
    pub fn disk_count() -> usize {
        1
    }
    #[derive(Clone, Copy)]
    pub struct OpenDisk(usize);
    impl OpenDisk {
        pub fn new(_: usize) -> Result<Self> {
            Ok(Self(disk().resets))
        }
        pub fn check(&self) -> Result<()> {
            if self.0 == disk().resets {
                Ok(())
            } else {
                Err("the disk was reset")
            }
        }
        fn read(&self, ranges: &[(u64, usize)]) -> Result<Vec<u8>> {
            self.check()?;
            let mut disk = disk();
            disk.end_command();
            let mut data = Vec::new();
            for &(at, len) in ranges {
                let is_broken = disk
                    .broken
                    .iter()
                    .any(|place| (at..at + len as u64).contains(place));
                if is_broken && disk.broken_once.is_none_or(|before| before == 0) {
                    disk.resets += disk.broken_resets as usize;
                    if disk.broken_once.is_some() {
                        disk.broken.clear();
                    }
                    return Err("the NVMe controller is in recovery");
                }
                if let Some(before) = disk.broken_once.as_mut().filter(|_| is_broken) {
                    *before -= 1;
                }
                if len >= super::MIB / 2 {
                    disk.read_bytes += len;
                }
                data.extend_from_slice(&disk.data[at as usize..at as usize + len]);
            }
            Ok(data)
        }
        fn submit(&self, command: super::Command) -> Result<()> {
            self.check()?;
            let mut disk = disk();
            disk.end_command();
            disk.writes += command.is_some() as usize;
            if command.is_none() && disk.flushes_fail || disk.writes > disk.failing_write {
                return Err("the NVMe command failed");
            }
            disk.in_flight = Some(command);
            Ok(())
        }
    }

    /// The drive works on several requests. It gives its answers one after the other.
    pub struct Stream(OpenDisk);
    pub struct Ticket {
        disk: OpenDisk,
        range: (u64, usize),
        ready: u64,
        /// The number of a write. `Err`: the drive refuses it.
        write: Option<Result<usize>>,
    }
    pub struct Piece(Vec<u8>);
    pub struct Blank;

    impl Piece {
        pub fn bytes(&self) -> &[u8] {
            &self.0
        }
    }

    impl Blank {
        pub fn fill(self, from: &[u8]) -> Piece {
            assert!(from.len() <= super::MIB / 2);
            Piece(from.to_vec())
        }
    }

    pub fn has_lost_write(at: OpenDisk) -> Result<bool> {
        at.check()
            .map(|()| disk().sent.iter().any(|sent| sent.lost))
    }

    impl Stream {
        pub fn new(disk: OpenDisk) -> Self {
            Self(disk)
        }
        pub fn piece(&self) -> Result<usize> {
            Ok(super::MIB / 2)
        }
        pub fn most(&self) -> usize {
            disk().most
        }
        pub fn read(&mut self, at: u64, len: usize, urgent: bool) -> Result<Option<Ticket>> {
            self.start(at, len, urgent, None)
        }
        pub fn write(&mut self, at: u64, piece: &Piece, urgent: bool) -> Result<Option<Ticket>> {
            self.start(at, piece.0.len(), urgent, Some(piece))
        }
        pub fn blank(&mut self) -> Result<Option<Blank>> {
            self.0.check().map(|()| Some(Blank))
        }
        pub async fn flush(&mut self) -> Result<()> {
            let mut job = Job::flush(self.0).without_wait();
            loop {
                if let Some((_, answer)) = job.poll() {
                    return answer.map(drop);
                }
                cranos_runtime::checkpoint().await;
            }
        }
        fn start(
            &self,
            at: u64,
            len: usize,
            urgent: bool,
            piece: Option<&Piece>,
        ) -> Result<Option<Ticket>> {
            self.0.check()?;
            let mut disk = disk();
            // The driver starts no write before the end of a lost one.
            if disk.on_their_way == if urgent { 16 } else { 4 }
                || piece.is_some() && disk.sent.iter().any(|sent| sent.lost)
            {
                return Ok(None);
            }
            disk.on_their_way += 1;
            disk.most = disk.most.max(disk.on_their_way);
            disk.drive_free =
                disk.drive_free.max(disk.now) + disk.read_ns * len as u64 / (2 * super::MIB as u64);
            let ready = disk.drive_free;
            let write = piece.map(|piece| {
                disk.writes += 1;
                if disk.writes > disk.failing_write {
                    return Err("the NVMe command failed");
                }
                let number = disk.writes;
                disk.sent.push(super::Sent {
                    number,
                    at,
                    data: piece.0.clone(),
                    ready,
                    lost: false,
                });
                Ok(number)
            });
            Ok(Some(Ticket {
                disk: self.0,
                range: (at, len),
                ready,
                write,
            }))
        }
    }

    impl Ticket {
        pub fn poll(&mut self) -> Option<Result<Piece>> {
            if disk().silent || disk().now < self.ready {
                return None;
            }
            let Some(write) = self.write else {
                return Some(self.disk.read(&[self.range]).map(Piece));
            };
            Some(self.disk.check().and(write).map(|number| {
                disk().end_writes(|sent| sent.number == number);
                Piece(Vec::new())
            }))
        }
    }

    impl Drop for Ticket {
        fn drop(&mut self) {
            let mut disk = disk();
            disk.on_their_way -= 1;
            if let Some(Ok(number)) = self.write {
                disk.sent
                    .iter_mut()
                    .filter(|sent| sent.number == number)
                    .for_each(|sent| sent.lost = true);
            }
        }
    }

    impl super::Disk {
        /// The drive has written this data into its cache.
        pub fn end_writes(&mut self, ends: impl Fn(&super::Sent) -> bool) {
            let (ended, sent) = core::mem::take(&mut self.sent).into_iter().partition(ends);
            self.sent = sent;
            for super::Sent { at, data, .. } in ended {
                self.heads.push(data[70..102].to_vec());
                self.edit(at as usize, data.len()).copy_from_slice(&data);
                self.unflushed.push((at, data));
            }
        }

        pub fn mark_dirty(&mut self, at: usize, len: usize) {
            if len == 0 {
                return;
            }
            let first = at / 4096;
            let last = (at + len - 1) / 4096;
            for page in first..=last {
                self.dirty[page / 64] |= 1u64 << (page % 64);
            }
        }

        pub fn edit(&mut self, at: usize, len: usize) -> &mut [u8] {
            self.mark_dirty(at, len);
            self.changed.push(at..at + len);
            &mut self.data[at..at + len]
        }

        pub fn flush(&mut self) {
            let super::Disk {
                data,
                flushed,
                changed,
                dirty,
                ..
            } = self;
            for range in changed.drain(..) {
                if !range.is_empty() {
                    let first = range.start / 4096;
                    let last = (range.end - 1) / 4096;
                    for page in first..=last {
                        dirty[page / 64] |= 1u64 << (page % 64);
                    }
                    flushed[range.clone()].copy_from_slice(&data[range]);
                }
            }
            self.unflushed.clear();
        }

        pub fn end_command(&mut self) {
            match self.in_flight.take() {
                None => {}
                Some(None) => self.flush(),
                Some(Some(parts)) => {
                    for (at, data) in parts {
                        if data.len() > 4096 {
                            self.heads.push(data[70..102].to_vec());
                        }
                        self.edit(at as usize, data.len()).copy_from_slice(&data);
                        self.unflushed.push((at, data));
                    }
                }
            }
        }
    }

    pub mod background {
        /// The driver takes the answer of the drive.
        pub fn poll() -> bool {
            let mut disk = crate::disk();
            disk.end_command();
            if !disk.silent {
                let now = disk.now;
                disk.end_writes(|sent| sent.lost && sent.ready <= now);
            }
            true
        }
    }

    enum Work {
        Read(Vec<(u64, usize)>),
        /// A write or a flush.
        Change(super::Command),
    }

    /// The first poll gives the command to the drive. The answer of a change comes after a poll of the
    /// driver. The answer of a read comes at once when the caller waits for it.
    pub struct Job {
        disk: OpenDisk,
        work: Option<Work>,
        sent: Option<Result<Vec<u8>>>,
        waits: bool,
    }
    impl Job {
        fn new(disk: OpenDisk, work: Work) -> Self {
            Self {
                disk,
                work: Some(work),
                sent: None,
                waits: true,
            }
        }
        pub fn read(disk: OpenDisk, ranges: Vec<(u64, usize)>) -> Self {
            Self::new(disk, Work::Read(ranges))
        }
        pub fn write(disk: OpenDisk, ranges: Vec<(u64, usize)>, data: Vec<u8>) -> Self {
            let (mut data, mut parts) = (&data[..], Vec::new());
            for (at, len) in ranges {
                let (part, rest) = data.split_at(len);
                parts.push((at, part.to_vec()));
                data = rest;
            }
            Self::new(disk, Work::Change(Some(parts)))
        }
        pub fn flush(disk: OpenDisk) -> Self {
            Self::new(disk, Work::Change(None))
        }
        pub fn without_wait(self) -> Self {
            Self {
                waits: false,
                ..self
            }
        }
        pub fn poll(&mut self) -> Option<(OpenDisk, Result<Vec<u8>>)> {
            let first = self.work.is_some();
            let mut later = first && !self.waits;
            match self.work.take() {
                Some(Work::Read(ranges)) => self.sent = Some(self.disk.read(&ranges)),
                Some(Work::Change(command)) => {
                    self.sent = Some(self.disk.submit(command).map(|()| Vec::new()));
                    later = true;
                }
                None => {}
            }
            let mut model = disk();
            if model.silent {
                // The driver gives a slow disk 1 ms, then 50 us in each later turn.
                model.now += if !self.waits {
                    0
                } else if first {
                    1_000_000
                } else {
                    50_000
                };
                later = true;
            } else if !first {
                model.end_command();
            }
            let answer = self.sent.take()?;
            if later || answer.is_ok() && model.in_flight.is_some() {
                self.sent = Some(answer);
                return None;
            }
            drop(model);
            Some((self.disk, self.disk.check().and(answer)))
        }
    }
}

mod read_later {
    pub async fn read_later<T>(mut reader: impl FnMut() -> T) -> T {
        cranos_runtime::checkpoint().await;
        reader()
    }
}

mod svm_uefi {
    /// The calls for a new save of Windows.
    pub static AGAIN: super::AtomicUsize = super::AtomicUsize::new(0);
    pub fn save_stored_again() {
        AGAIN.fetch_add(1, super::Ordering::Relaxed);
    }
}

fn guest_samples() -> Vec<cranos_runtime::snapshot_store_init::GuestSample> {
    let starts = disk().starting;
    starts
        .then_some(cranos_runtime::snapshot_store_init::GuestSample {
            id: (1, 1),
            open: false,
        })
        .into_iter()
        .collect()
}

mod prepare {
    use super::{AtomicBool, Ordering};
    pub static RUNS: AtomicBool = AtomicBool::new(false);
    pub fn is_running() -> bool {
        RUNS.load(Ordering::Relaxed)
    }
}

/// The keys of a computer with their files.
mod store_key {
    use cranos_runtime::lock::{
        self, Derive, Disk, File, Key, Press, Protection, Screen, Task, Typed,
    };
    use cranos_runtime::sealed::{self, MainKey, Save, Sealed};
    use cranos_runtime::store_keys::{Closed, Found, Id, Keys, Name, Older, Outside, Write};
    pub use cranos_runtime::store_keys::{Kind, State};
    use std::collections::BTreeMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct Files(BTreeMap<Name, Vec<u8>>);

    struct Computer {
        keys: Keys,
        files: Files,
        works: Vec<(u64, Derive)>,
        /// No processor has time for the second PBKDF2.
        is_slow: bool,
        /// A read of the files with the keys fails.
        unreadable: bool,
    }
    static COMPUTER: Mutex<Computer> = Mutex::new(Computer {
        keys: Keys::new(),
        files: Files(BTreeMap::new()),
        works: Vec::new(),
        is_slow: false,
        unreadable: false,
    });

    fn random(out: &mut [u8]) -> Result<(), &'static str> {
        static RANDOM: AtomicU64 = AtomicU64::new(1);
        for part in out.chunks_mut(8) {
            let number = RANDOM
                .fetch_add(1, Ordering::Relaxed)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15);
            part.copy_from_slice(&number.to_le_bytes()[..part.len()]);
        }
        Ok(())
    }

    fn computer() -> std::sync::MutexGuard<'static, Computer> {
        COMPUTER
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    impl Outside for Files {
        fn write(&mut self, name: Name, data: &[u8]) -> Result<(), String> {
            self.0.insert(name, data.to_vec());
            Ok(())
        }
        fn retire(&mut self, _: &Id) -> Result<(), String> {
            Ok(())
        }
    }

    impl Computer {
        fn file(&self, name: Name) -> File<'_> {
            self.files
                .0
                .get(&name)
                .map_or(File::Missing, |bytes| File::Content(bytes))
        }
        fn store(&self) -> [File<'_>; 2] {
            [Name::StoreKey, Name::StoreCopy].map(|name| {
                if self.unreadable {
                    File::Unreadable
                } else {
                    self.file(name)
                }
            })
        }
        fn protection(&self) -> Protection {
            lock::protection(self.file(Name::LockKey), self.file(Name::LockCopy))
        }
        fn run(&mut self) {
            let works = if self.is_slow {
                Vec::new()
            } else {
                core::mem::take(&mut self.works)
            };
            for (number, mut work) in works {
                self.keys
                    .derived(number, sealed::Key::take(&mut work.step(u32::MAX).unwrap()));
            }
            if let Some(writes) = self.keys.step(&random) {
                self.bring(writes);
            }
        }
        fn bring(&mut self, writes: Vec<Write>) {
            let count = writes.len();
            self.files.0.extend(writes);
            if self.keys.written(count) {
                super::vm_snapshot_store::look_again();
            }
        }
    }

    impl Disk for Computer {
        fn write_attempts(&mut self, _: u32) -> Result<(), String> {
            Ok(())
        }
        fn typed(&mut self, typed: &Typed, key: &Key) {
            self.works.extend(self.keys.typed(typed, key, [1; 16]));
        }
        fn checked(&mut self, right: bool) {
            self.keys.checked(right);
        }
        fn typed_new(&mut self, typed: &Typed, rounds: u32) {
            self.works.push(self.keys.typed_new(typed, [2; 16], rounds));
        }
        fn is_ready(&mut self) -> bool {
            self.run();
            self.keys.is_ready()
        }
        fn write_key(&mut self, key: Option<&Key>) -> Result<(), String> {
            self.keys.write(key, &random, &mut self.files)
        }
        fn typed_old(&mut self, typed: &Typed) {
            self.works.extend(self.keys.typed_old(typed));
        }
        fn old_end(&mut self) -> Option<Older> {
            self.run();
            self.keys.old_end()
        }
    }

    fn board(number: u8) -> Option<MainKey> {
        Some(MainKey {
            id: [number; 16],
            key: sealed::Key::take(&mut [number; 32]),
        })
    }

    /// The disk moves to another computer without a password.
    pub fn set_computer(number: u8) {
        computer().keys.set_board(board(number));
    }

    /// The computer starts again.
    pub fn restart() {
        let mut computer = computer();
        let [store, copy] = computer.store();
        computer.keys = Keys::at_start(store, copy, &computer.protection(), board(1));
        computer.works.clear();
    }

    /// A new computer without a password.
    pub fn reset() {
        let mut now = computer();
        now.files.0.clear();
        (now.is_slow, now.unreadable) = (false, false);
        drop(now);
        restart();
    }

    pub fn snapshot_files() -> Vec<(Name, Vec<u8>)> {
        computer()
            .files
            .0
            .iter()
            .map(|(k, v)| (*k, v.clone()))
            .collect()
    }

    pub fn restore_files(files: &[(Name, Vec<u8>)]) {
        let mut now = computer();
        now.files.0.clear();
        for (k, v) in files {
            now.files.0.insert(*k, v.clone());
        }
        (now.is_slow, now.unreadable) = (false, false);
        drop(now);
        restart();
    }

    /// The computer loses its files with the keys. A second call brings them back.
    pub fn exchange_files(files: &mut Vec<(Name, Vec<u8>)>) {
        let mut now = computer();
        let ours = [Name::StoreKey, Name::StoreCopy]
            .into_iter()
            .filter_map(|name| now.files.0.remove_entry(&name))
            .collect();
        now.files.0.extend(core::mem::replace(files, ours));
    }

    pub fn set_unreadable(unreadable: bool) {
        computer().unreadable = unreadable;
    }

    /// The person types the texts one after the other.
    fn enter(screen: &mut Screen, texts: &[&str]) {
        let mut computer = computer();
        for text in texts {
            text.chars()
                .for_each(|letter| screen.press(Press::Char(letter), 0, &mut *computer));
            screen.press(Press::Enter, 0, &mut *computer);
            while screen.has_work(0) {
                screen.work(9, 0, &mut *computer);
            }
            computer.run();
        }
    }

    /// Returns false for a wrong password.
    pub fn unlock(password: &str) -> bool {
        let mut screen = Screen::at_start(computer().protection(), 0, 0);
        enter(&mut screen, &[password]);
        !screen.is_locked()
    }

    /// The second PBKDF2 for this password comes later, see [`works`].
    pub fn unlock_slowly(password: &str) {
        computer().is_slow = true;
        assert!(unlock(password));
        computer().is_slow = false;
    }

    pub fn works() {
        computer().run();
    }

    /// `old`, `new`: an empty text is no password.
    pub fn change(old: &str, new: &str) {
        let mut screen = Screen::at_start(computer().protection(), 0, 0);
        if !old.is_empty() {
            enter(&mut screen, &[old]);
        }
        screen.open(
            if new.is_empty() {
                Task::Remove
            } else {
                Task::Change
            },
            [3; 16],
            2,
        );
        let texts: Vec<&str> = [old]
            .into_iter()
            .chain([new; 3])
            .filter(|text| !text.is_empty())
            .collect();
        enter(&mut screen, &texts);
        assert!(!screen.is_shown());
    }

    /// Somebody removes the file with the password from another system. The computer starts again.
    pub fn remove_lock() {
        computer().files.0.remove(&Name::LockKey).unwrap();
        restart();
    }

    /// The person types a password from before. Returns false for a wrong one.
    pub fn type_old(password: &str) -> bool {
        let mut screen = Screen::new();
        screen.open(Task::Old, [4; 16], 2);
        enter(&mut screen, &[password]);
        !screen.is_shown()
    }

    /// The person deleted the copies behind an older password. Returns false when no door is left for one.
    pub fn forget_old() -> bool {
        let Some(needed) = super::vm_snapshot_store::needed_keys() else {
            return false;
        };
        let mut computer = computer();
        let writes = computer.keys.forget_old(|id| needed.contains(id));
        let is_there = writes.is_some();
        writes.into_iter().for_each(|writes| computer.bring(writes));
        is_there
    }

    pub fn is_behind_old(id: &Id) -> bool {
        computer().keys.is_behind_old(id)
    }

    pub fn state() -> State {
        computer().keys.state()
    }
    pub fn program_key() -> Option<Id> {
        let computer = computer();
        if computer.keys.state() != State::Ready || computer.keys.comes_soon() {
            return None;
        }
        computer
            .keys
            .for_save(Kind::Programs)
            .ok()
            .flatten()
            .map(|main| main.id)
    }
    pub async fn new_save(kind: Kind) -> Result<Option<Save>, &'static str> {
        while computer().keys.comes_soon() {
            cranos_runtime::checkpoint().await;
        }
        computer()
            .keys
            .for_save(kind)?
            .map(|main| Save::new(main, &random))
            .transpose()
    }
    pub fn find(id: &Id) -> Found<()> {
        match computer().keys.find(id) {
            Found::Key(_) => Found::Key(()),
            Found::Later => Found::Later,
            Found::Unreadable => Found::Unreadable,
            Found::Nothing => Found::Nothing,
        }
    }
    pub fn open(name: &str, head: &[u8]) -> Result<Sealed, Closed> {
        computer().keys.open(name, head)
    }
    pub async fn read_again() {
        let mut guard = computer();
        let Computer {
            keys,
            files,
            unreadable,
            ..
        } = &mut *guard;
        let file = |name| match files.0.get(&name) {
            _ if *unreadable => File::Unreadable,
            Some(bytes) => File::Content(bytes),
            None => File::Missing,
        };
        keys.read_again(file(Name::StoreKey), file(Name::StoreCopy));
    }
}

mod vm_snapshot_host {
    use cranos_runtime::{frame_pool::SparseVmId, vm_snapshot::SnapshotManifest};
    use std::sync::Arc;
    pub fn program_label(key: &str) -> Option<String> {
        Some(key.to_uppercase())
    }
    pub struct LiveVmSnapshot {
        pub manifest: SnapshotManifest,
        pub chunk_frames: Vec<(usize, u64)>,
        pub id: SparseVmId,
    }
    impl Drop for LiveVmSnapshot {
        fn drop(&mut self) {
            super::mem::release_all_sparse_guest_frames(self.id);
        }
    }
    impl LiveVmSnapshot {
        pub fn from_loaded_parts(
            _: String,
            _: usize,
            manifest: SnapshotManifest,
            _: usize,
            id: SparseVmId,
            chunk_frames: Vec<(usize, u64)>,
        ) -> Self {
            Self {
                manifest,
                chunk_frames,
                id,
            }
        }
        pub fn set_prepared(&self, _: bool) {}
    }
    pub fn get_snapshot(_: &str) -> Option<Arc<LiveVmSnapshot>> {
        None
    }
    pub fn tell_unreadable(_: &str) {
        super::disk().unreadable += 1;
    }
    pub fn tell_closed(key: &str) {
        super::disk().closed.push(key.into());
    }
    pub fn tell_removed(key: &str) {
        super::disk().removed.push(key.into());
    }
    pub fn insert_snapshot(snapshot: Arc<LiveVmSnapshot>) {
        let first = unsafe { *(snapshot.chunk_frames[0].1 as *const u8) };
        super::disk()
            .cached
            .push((snapshot.manifest.name.clone(), first));
    }
}

fn manifest_of(key: &str, chunks: usize) -> SnapshotManifest {
    let platform = PlatformSnapshot {
        app_key: key.into(),
        image: SnapshotImage {
            size: 1,
            superblock_sha256: [1; 32],
        },
        ..Default::default()
    };
    let chunk = |i| SnapshotChunkDesc {
        chunk_idx: i,
        gpa: 0,
        byte_len: 2 << 20,
        sha256: [0; 32],
    };
    SnapshotManifest {
        name: key.into(),
        mem_mib: 2 * chunks as u32,
        tsc_hz: 1,
        vcpus: vec![VcpuSnapshot::default()],
        device: DeviceSnapshot::default(),
        chunks: (0..chunks as u32).map(chunk).collect(),
        platform: Some(platform),
    }
}

/// The memory of a program begins with `fill`. LZ4 finds no pattern in it, so it keeps its size on the disk.
/// From [`SPARSE`] on the memory is empty behind its first block.
fn memory(fill: u8) -> &'static [u8] {
    static ALL: Mutex<Vec<(u8, &[u8])>> = Mutex::new(Vec::new());
    let mut all = ALL.lock().unwrap();
    if let Some((_, memory)) = all.iter().find(|(of, _)| *of == fill) {
        return memory;
    }
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut memory: Vec<u8> = (0..2 * MIB / 8)
        .flat_map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state ^ u64::from(fill)).to_le_bytes()
        })
        .collect();
    if fill >= SPARSE {
        memory[256 * 1024..].fill(0);
    }
    memory[0] = fill;
    let memory = memory.leak();
    all.push((fill, memory));
    memory
}

const SPARSE: u8 = 200;

/// The memory of a closed program. All chunks are the same.
fn start_large(key: &str, fill: u8, chunks: usize) {
    start_copy(key, fill, chunks, false);
}

fn start_copy(key: &str, fill: u8, chunks: usize, prepared: bool) {
    let chunk_frames = (0..chunks)
        .map(|i| (i, memory(fill).as_ptr() as u64))
        .collect();
    let snap = LiveVmSnapshot {
        manifest: manifest_of(key, chunks),
        chunk_frames,
        id: SparseVmId(0),
    };
    save::start(save::Copy {
        snap: snap.into(),
        key: key.into(),
        image_size: 0,
        home_write_seq: 0,
        prepared,
    });
}

/// Nobody used this program.
fn prepare(key: &str, fill: u8) -> Result<(), ()> {
    start_copy(key, fill, 1, true);
    while pass() {}
    save::is_saved(key).then_some(()).ok_or(())
}

fn start(key: &str, fill: u8) {
    start_large(key, fill, 1);
}

/// One pass of the main loop.
fn pass() -> bool {
    disk().now += 1_000_000;
    nvme::background::poll();
    save::step()
}

fn save(key: &str, fill: u8) -> Result<(), ()> {
    save_large(key, fill, 1)
}

/// One turn of the desktop loads 4 chunks.
fn save_large(key: &str, fill: u8, chunks: usize) -> Result<(), ()> {
    start_large(key, fill, chunks);
    while pass() {}
    save::is_saved(key).then_some(()).ok_or(())
}

fn holds_eject(service_runs: bool) -> bool {
    !save::holds(service_runs).is_empty()
}

/// Runs the main loop until the work of a start ends.
fn wait<T>(work: impl Future<Output = T>) -> T {
    let mut work = std::pin::pin!(work);
    loop {
        match work
            .as_mut()
            .poll(&mut std::task::Context::from_waker(std::task::Waker::noop()))
        {
            std::task::Poll::Ready(result) => return result,
            std::task::Poll::Pending => drop(pass()),
        }
    }
}

fn forget(key: &str) -> bool {
    wait(vm_snapshot_store::forget(key))
}

/// The first byte of a saved snapshot. The store has checked its SHA-256.
fn load(key: &str) -> Option<u8> {
    let mut start = begin_start(key);
    loop {
        if let Some(memory) = start.pass() {
            return memory;
        }
    }
}

/// A start that reads its memory in some passes of the main loop.
struct Start(std::pin::Pin<Box<dyn Future<Output = Option<u8>>>>);

fn begin_start(key: &str) -> Start {
    let key = key.to_string();
    Start(Box::pin(async move {
        let snapshot = load_snapshot(&key, Expected::default(), |_| true).await?;
        Some(unsafe { *(snapshot.chunk_frames[0].1 as *const u8) })
    }))
}

impl Start {
    fn pass(&mut self) -> Option<Option<u8>> {
        match self
            .0
            .as_mut()
            .poll(&mut std::task::Context::from_waker(std::task::Waker::noop()))
        {
            std::task::Poll::Ready(memory) => Some(memory),
            std::task::Poll::Pending => None,
        }
    }
}

fn reset_state_under_lock() {
    save::abandon();
    reset_probe();
    vm_snapshot_store::wipe::set_rules(Rules::unknown());
    svm_uefi::AGAIN.store(0, Ordering::Relaxed);
    let mut disk = disk();
    if disk.data.len() != DISK_BYTES {
        disk.data = vec![0; DISK_BYTES];
        disk.flushed = vec![0; DISK_BYTES];
        disk.dirty.fill(0);
    } else {
        let Disk {
            data,
            flushed,
            dirty,
            ..
        } = &mut *disk;
        for (word_idx, word) in dirty.iter_mut().enumerate() {
            let mut bits = *word;
            *word = 0;
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let off = (word_idx * 64 + bit) * 4096;
                let end = (off + 4096).min(DISK_BYTES);
                data[off..end].fill(0);
                flushed[off..end].fill(0);
            }
        }
    }
    disk.changed.clear();
    (disk.unflushed, disk.in_flight, disk.sent) = (Vec::new(), None, Vec::new());
    (disk.failing_write, disk.flushes_fail) = (usize::MAX, false);
    (disk.broken, disk.open_error, disk.opens, disk.writes) = (Vec::new(), None, 0, 0);
    (
        disk.takes,
        disk.claim_error,
        disk.service_thinks,
        disk.service_starts,
    ) = (0, None, false, 0);
    (disk.broken_resets, disk.broken_once) = (false, None);
    (disk.unreadable, disk.read_ns, disk.read_bytes, disk.silent) = (0, 0, 0, false);
    (disk.drive_free, disk.on_their_way, disk.most) = (0, 0, 0);
    smp::FREE_CORE.store(false, Ordering::Relaxed);
    disk.removed.clear();
    disk.closed.clear();
    disk.cached.clear();
    disk.heads.clear();
    store_key::reset();
    disk.svc_enabled = false;
    disk.svc_running = false;
    disk.svc_rw = false;
    disk.svc_protects_files = true;
    disk.svc_gen = 0;
    disk.svc_linux_asleep = false;
    disk.svc_settled = true;
    disk.starting = false;
    disk.svc_last_eject = false;
    disk.svc_total_bytes = 0;
    disk.svc_free_bytes = 0;
    disk.svc_fail_write_after = usize::MAX;
    disk.svc_writes = 0;
    disk.svc_syncs = 0;
    disk.svc_fallocates = 0;
    disk.svc_renames = 0;
    disk.svc_files.clear();
    disk.notices.clear();
}

/// The store has global state. One test uses it at a time.
fn boot() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    let lock = LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    reset_state_under_lock();
    lock
}

/// Compact snapshot of a flushed disk fixture (only non-zero 4 KiB dirty pages + key files).
struct DiskSnapshot {
    pages: Vec<(usize, [u8; 4096])>,
    key_files: Vec<(cranos_runtime::store_keys::Name, Vec<u8>)>,
    now: u64,
    opened: bool,
}

fn capture_flushed_snapshot(opened: bool) -> DiskSnapshot {
    let disk = disk();
    assert!(
        disk.unflushed.is_empty()
            && disk.changed.is_empty()
            && disk.in_flight.is_none()
            && disk.sent.is_empty(),
        "fixture snapshot requires a fully flushed quiescent disk"
    );
    let mut pages = Vec::new();
    for (word_idx, &word) in disk.dirty.iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let off = (word_idx * 64 + bit) * 4096;
            let mut buf = [0u8; 4096];
            buf.copy_from_slice(&disk.data[off..off + 4096]);
            pages.push((off, buf));
        }
    }
    let now = disk.now;
    drop(disk);
    let key_files = store_key::snapshot_files();
    DiskSnapshot {
        pages,
        key_files,
        now,
        opened,
    }
}

fn restore_flushed_snapshot(snap: &DiskSnapshot) {
    {
        let mut disk = disk();
        for &(off, ref buf) in &snap.pages {
            disk.mark_dirty(off, 4096);
            disk.data[off..off + 4096].copy_from_slice(buf);
            disk.flushed[off..off + 4096].copy_from_slice(buf);
        }
        disk.now = snap.now;
    }
    store_key::restore_files(&snap.key_files);
    if snap.opened {
        wait(vm_snapshot_store::opened());
    }
}

/// Snapshot of disk state immediately before `power_cut` selects which unflushed writes survive,
/// allowing multiple power-cut survival patterns to replay from one simulation of `0..steps`.
struct PreCutSnapshot {
    flushed_pages: Vec<(usize, [u8; 4096])>,
    writes: Vec<(u64, Vec<u8>)>,
    key_files: Vec<(cranos_runtime::store_keys::Name, Vec<u8>)>,
    now: u64,
}

fn capture_pre_cut() -> PreCutSnapshot {
    save::abandon();
    let mut disk = disk();
    disk.in_flight.take_if(|command| command.is_none());
    disk.end_command();
    disk.end_writes(|_| true);
    let writes = std::mem::take(&mut disk.unflushed);
    let mut flushed_pages = Vec::new();
    for (word_idx, &word) in disk.dirty.iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let off = (word_idx * 64 + bit) * 4096;
            let mut buf = [0u8; 4096];
            buf.copy_from_slice(&disk.flushed[off..off + 4096]);
            flushed_pages.push((off, buf));
        }
    }
    let now = disk.now;
    drop(disk);
    let key_files = store_key::snapshot_files();
    PreCutSnapshot {
        flushed_pages,
        writes,
        key_files,
        now,
    }
}

fn apply_pre_cut(pre: &PreCutSnapshot, kept: impl Fn(usize, usize) -> bool) {
    reset_state_under_lock();
    {
        let mut disk = disk();
        for &(off, ref buf) in &pre.flushed_pages {
            disk.mark_dirty(off, 4096);
            disk.flushed[off..off + 4096].copy_from_slice(buf);
            disk.data[off..off + 4096].copy_from_slice(buf);
        }
        let total = pre.writes.len();
        for (i, (at, data)) in pre.writes.iter().enumerate() {
            if kept(i, total) {
                let start = *at as usize;
                disk.mark_dirty(start, data.len());
                disk.flushed[start..start + data.len()].copy_from_slice(data);
                disk.data[start..start + data.len()].copy_from_slice(data);
            }
        }
        disk.now = pre.now + 2_000_000_000;
    }
    store_key::restore_files(&pre.key_files);
    reset_probe();
}

fn kept_mask(len: usize, kept: impl Fn(usize, usize) -> bool) -> Vec<u64> {
    let mut words = vec![0u64; len.div_ceil(64)];
    for i in 0..len {
        if kept(i, len) {
            words[i / 64] |= 1u64 << (i % 64);
        }
    }
    words
}

#[test]
fn a_failed_read_of_the_index_after_a_reset_allows_no_write() {
    for broken in [vec![BANK_A], vec![BANK_B], vec![BANK_A, BANK_B]] {
        let _lock = boot();
        save("one", 1).unwrap();
        save("two", 2).unwrap();
        disk().writes = 0;
        disk().resets += 1;
        disk().broken = broken.clone();
        for _ in 0..3 {
            assert!(save("three", 3).is_err(), "{broken:?}");
            assert_eq!(
                disk().writes,
                0,
                "{broken:?}: a write without a known index"
            );
            assert_eq!(
                disk().claims,
                0,
                "{broken:?}: the closed store keeps its claim"
            );
            disk().now += 2_000_000_000;
        }
        disk().broken.clear();
        save("three", 3).unwrap();
        assert_eq!(
            [load("one"), load("two"), load("three")],
            [Some(1), Some(2), Some(3)]
        );
        assert_eq!(disk().claims, 1);
    }
}

#[test]
fn a_failed_open_is_tried_again() {
    let _lock = boot();
    save("one", 1).unwrap();
    disk().resets += 1;
    disk().open_error = Some("NVMe command timeout");
    let opens = disk().opens;
    assert!(save("two", 2).is_err());
    // The store does not ask the disk again in each pass.
    assert!(disk().opens <= opens + 31);
    // The disk answers while the job waits.
    start("two", 2);
    for _ in 0..500 {
        assert!(pass());
    }
    disk().open_error = None;
    while pass() {}
    assert_eq!((load("one"), load("two")), (Some(1), Some(2)));
}

#[test]
fn a_missing_store_file_is_looked_for_once() {
    let _lock = boot();
    disk().open_error = Some("path not found");
    for _ in 0..3 {
        assert!(save("one", 1).is_err());
        disk().now += 2_000_000_000;
    }
    assert_eq!(disk().opens, 1);
    assert_eq!(disk().claims, 0);
}

#[test]
fn an_invalid_bank_is_not_an_error() {
    let _lock = boot();
    save("one", 1).unwrap();
    save("two", 2).unwrap();
    // A power cut during the write of bank A leaves an invalid page. Bank B has the older index.
    disk().edit(BANK_A as usize, 1)[0] ^= 1;
    disk().resets += 1;
    assert_eq!((load("one"), load("two")), (Some(1), None));
}

/// The entries of the index in `data`.
fn entries_in(data: &[u8]) -> Vec<SnapshotStoreSlot> {
    let bank = |at: u64| data[at as usize..at as usize + 4096].try_into().unwrap();
    newest_store_index(&[bank(BANK_A), bank(BANK_B)]).slots
}

/// The entries that the next boot reads.
fn entries() -> Vec<SnapshotStoreSlot> {
    entries_in(&disk().data)
}

/// The power fails and comes back. `kept` chooses the writes since the last flush that reached the disk.
fn power_cut(kept: impl Fn(usize, usize) -> bool) {
    save::abandon();
    let mut disk = disk();
    // A write can still reach the disk. A flush without an answer means nothing.
    disk.in_flight.take_if(|command| command.is_none());
    disk.end_command();
    disk.end_writes(|_| true);
    // Replay surviving writes in order. Overlapping writes can lose different bytes.
    let writes = std::mem::take(&mut disk.unflushed);
    for (i, (at, data)) in writes.iter().enumerate() {
        if kept(i, writes.len()) {
            let start = *at as usize;
            disk.mark_dirty(start, data.len());
            disk.flushed[start..start + data.len()].copy_from_slice(data);
        }
    }
    // The two images already agree everywhere else.
    let Disk {
        data,
        flushed,
        changed,
        ..
    } = &mut *disk;
    for range in changed.drain(..) {
        data[range.clone()].copy_from_slice(&flushed[range]);
    }
    (disk.failing_write, disk.flushes_fail) = (usize::MAX, false);
    disk.now += 2_000_000_000;
    drop(disk);
    reset_probe();
}

#[test]
fn simulated_disk_recovers_every_subset_of_overlapping_writes() {
    let writes = [(2, vec![1; 5]), (4, vec![2; 4]), (1, vec![3; 3])];
    for mask in 0..8 {
        let _lock = boot();
        let mut expected = [7; 10];
        {
            let mut disk = disk();
            disk.edit(0, 10).copy_from_slice(&expected);
            disk.in_flight = Some(None);
            disk.end_command();
            disk.edit(9, 1)[0] = 8;
            for (i, (at, bytes)) in writes.iter().enumerate() {
                disk.in_flight = Some(Some(vec![(*at as u64, bytes.clone())]));
                disk.end_command();
                if mask & (1 << i) != 0 {
                    expected[*at..*at + bytes.len()].copy_from_slice(bytes);
                }
            }
            assert_eq!(&disk.data[..10], &[7, 3, 3, 3, 2, 2, 2, 2, 7, 8]);
        }
        power_cut(|i, _| mask & (1 << i) != 0);
        let disk = disk();
        assert_eq!(&disk.data[..10], &expected, "live bytes after mask {mask}");
        assert_eq!(
            &disk.flushed[..10],
            &expected,
            "stable bytes after mask {mask}"
        );
        assert!(disk.changed.is_empty() && disk.unflushed.is_empty());
    }
}

/// Two copies, then an entry that fills the store. The next copy takes the place of "old".
fn full_store() {
    full_store_after(|| {
        save("old", 1).unwrap();
        save("other", 2).unwrap();
    });
}

fn full_store_after(copies: impl FnOnce()) {
    copies();
    let mut index = {
        let disk = disk();
        let bank = |at: u64| {
            disk.data[at as usize..at as usize + 4096]
                .try_into()
                .unwrap()
        };
        newest_store_index(&[bank(BANK_A), bank(BANK_B)])
    };
    let offset = index
        .slots
        .iter()
        .map(|s| s.offset + s.byte_len.next_multiple_of(2 << 20))
        .max()
        .unwrap();
    index.seq += 1;
    index.add(SnapshotStoreSlot {
        app_key: "filler".into(),
        offset,
        byte_len: CAPACITY as u64 - offset,
        ..Default::default()
    });
    let page = encode_store_index(&index).unwrap();
    let at = if index.seq & 1 == 0 { BANK_A } else { BANK_B } as usize;
    let mut disk = disk();
    disk.edit(at, 4096).copy_from_slice(&page);
    disk.flush();
    drop(disk);
    reset_probe();
}

/// Every named copy must be whole. `new` can be there or not.
fn check_entries(at: &str) {
    for slot in entries() {
        let expected = match slot.app_key.as_str() {
            "old" => 1,
            "other" => 2,
            "new" => 3,
            _ => continue,
        };
        assert_eq!(
            load(&slot.app_key),
            Some(expected),
            "{at}: the entry of {:?}",
            slot.app_key
        );
    }
    assert_eq!(
        load("other"),
        Some(2),
        "{at}: the save touched another copy"
    );
}

#[test]
fn a_power_cut_at_any_step_leaves_no_half_copy() {
    type LossProbe<'a> = (&'a str, fn(usize, usize) -> bool);
    let lost: [LossProbe<'_>; 4] = [
        ("no write", |_, _| false),
        ("all writes", |_, _| true),
        ("the last write", |i, len| i + 1 == len),
        ("all but the last", |i, len| i + 1 < len),
    ];
    for has_space in [false, true] {
        let base_snap = {
            let _lock = boot();
            match has_space {
                true => ["old", "other"]
                    .iter()
                    .zip(1..)
                    .for_each(|(key, fill)| save(key, fill).unwrap()),
                false => full_store(),
            }
            capture_flushed_snapshot(has_space)
        };
        let mut complete = 0;
        for steps in 1.. {
            let _lock = boot();
            restore_flushed_snapshot(&base_snap);
            start("new", 3);
            let running = (0..steps).all(|_| pass());
            let pre = capture_pre_cut();
            let mut verified: Vec<(Vec<u64>, bool)> = Vec::with_capacity(4);
            for (name, kept) in lost {
                let mask = kept_mask(pre.writes.len(), kept);
                if let Some(&(_, has_new)) = verified.iter().find(|(m, _)| *m == mask) {
                    complete += usize::from(has_new);
                    continue;
                }
                apply_pre_cut(&pre, kept);
                check_entries(&format!("{name} after {steps} steps, space: {has_space}"));
                let has_new = load("new").is_some();
                complete += usize::from(has_new);
                if has_space {
                    assert_eq!(load("old"), Some(1), "the save took a place for nothing");
                }
                if !running {
                    assert_eq!(
                        (load("new"), load("old")),
                        (Some(3), has_space.then_some(1))
                    );
                }
                verified.push((mask, has_new));
            }
            if !running {
                break;
            }
            assert!(steps < 100, "the job does not end");
        }
        assert!(complete > 4);
    }
}

#[test]
fn a_disk_fault_at_any_step_leaves_no_half_copy() {
    let full_snap = {
        let _lock = boot();
        full_store();
        capture_flushed_snapshot(false)
    };
    for fault in ["write", "flush", "reset", "store opens again"] {
        for step in 0.. {
            let _lock = boot();
            restore_flushed_snapshot(&full_snap);
            start("new", 3);
            let running = (0..step).all(|_| pass());
            {
                let mut disk = disk();
                match fault {
                    "write" => disk.failing_write = disk.writes,
                    "flush" => disk.flushes_fail = true,
                    "reset" => {
                        // The drive forgets its commands.
                        disk.in_flight = None;
                        disk.sent.clear();
                        disk.resets += 1;
                    }
                    _ => {}
                }
            }
            if fault == "store opens again" {
                reset_probe();
            }
            while pass() {}
            // The store opens again after a reset.
            idle(5);
            let saved = save::is_saved("new");
            power_cut(|_, _| true);
            check_entries(&format!("{fault} fails at step {step}"));
            if saved {
                assert_eq!(load("new"), Some(3));
            }
            if step == 5 {
                // The index can be another one now, so the place of the copy is unknown.
                assert!(!saved, "{fault}");
            }
            save("new", 3).unwrap();
            assert_eq!(load("new"), Some(3));
            if !running {
                assert!(saved);
                break;
            }
        }
    }
}

#[test]
fn a_deleted_copy_never_comes_back() {
    for steps in 0.. {
        let _lock = boot();
        // The disk has a copy from an earlier close too.
        save("new", 9).unwrap();
        start("new", 3);
        let running = (0..steps).all(|_| pass());
        // The program starts again with its home. The old memory must not continue later.
        assert!(forget("new"));
        assert!(save::busy().is_empty(), "the job goes on after a delete");
        assert_eq!(load("new"), None, "after {steps} steps");
        power_cut(|_, _| false);
        assert_eq!(load("new"), None, "after {steps} steps and a power cut");
        if !running {
            break;
        }
    }
}

#[test]
fn an_older_copy_does_not_count_as_the_newest_one() {
    let _lock = boot();
    save("one", 1).unwrap();
    // The store opens again and does not find its file in time.
    disk().resets += 1;
    disk().service_thinks = true;
    start("one", 2);
    while pass() {
        disk().now += 100_000_000;
    }
    disk().service_thinks = false;
    idle(5);
    assert_eq!(entries().len(), 1);
    assert!(!save::is_saved("one"), "the disk has only the older copy");
    save("one", 3).unwrap();
    assert_eq!(load("one"), Some(3));
}

#[test]
fn a_newer_copy_replaces_a_running_one() {
    for steps in 0.. {
        let _lock = boot();
        save("new", 9).unwrap();
        start("new", 8);
        start("other", 2);
        let running = (0..steps).all(|_| pass());
        start("new", 3);
        assert_eq!(
            save::busy()
                .iter()
                .filter(|copy| copy.label == "NEW")
                .count(),
            1
        );
        while pass() {}
        power_cut(|_, _| false);
        assert_eq!(
            (load("new"), load("other")),
            (Some(3), Some(2)),
            "after {steps} steps"
        );
        assert_eq!(entries().len(), 2);
        if !running {
            break;
        }
    }
}

#[test]
fn a_restart_sees_each_copy_until_it_is_on_the_disk() {
    let _lock = boot();
    start("one", 1);
    start("two", 2);
    let names = || {
        save::busy()
            .into_iter()
            .map(|copy| copy.label)
            .collect::<Vec<_>>()
    };
    assert_eq!(names(), ["ONE", "TWO"]);
    assert!(save::time_left_ns("two") > save::time_left_ns("one"));
    assert_eq!(save::time_left_ns("three"), None);
    let mut last = 2;
    while pass() {
        let copies = save::busy();
        assert!(copies.len() <= last);
        assert!(
            copies
                .iter()
                .all(|copy| copy.done_mib <= copy.total_mib && copy.total_mib == 2)
        );
        last = copies.len();
        // A copy without a job must stay after a power cut.
        for (key, fill) in [("one", 1), ("two", 2)] {
            if save::time_left_ns(key).is_none() {
                assert!(
                    entries_in(&disk().flushed)
                        .iter()
                        .any(|slot| slot.app_key == key)
                );
                assert_eq!(load(key), Some(fill));
            }
        }
    }
    assert_eq!(last, 0);
    start("one", 4);
    start("two", 5);
    while holds_eject(true) {
        pass();
    }
    assert!(names().is_empty());
    power_cut(|_, _| false);
    assert_eq!((load("one"), load("two")), (Some(4), Some(5)));
    start("three", 3);
    pass();
    save::abandon();
    assert!(names().is_empty());
    while pass() {}
    assert_eq!(load("three"), None);
}

#[test]
fn a_copy_that_can_never_fit_keeps_the_others() {
    let _lock = boot();
    full_store();
    start_large("big", 4, 40);
    while pass() {}
    assert!(!save::is_saved("big"));
    assert_eq!(entries().len(), 3);
}

#[test]
fn a_prepared_program_takes_no_place_of_a_person() {
    let _lock = boot();
    full_store();
    assert!(prepare("ready", 4).is_err());
    assert_eq!(entries().len(), 3);
    assert_eq!((load("old"), load("other")), (Some(1), Some(2)));
    assert!(disk().removed.is_empty() && disk().notices.is_empty());
    // CranOS knows the size now and does not start this version again in vain.
    let version = SnapshotImage {
        size: 1,
        superblock_sha256: [1; 32],
    }
    .version();
    assert!(!vm_snapshot_store::can_prepare("ready", version));
    assert!(vm_snapshot_store::can_prepare("ready", version + 1));
}

#[test]
fn the_memory_of_a_person_takes_the_place_of_a_prepared_program() {
    let _lock = boot();
    prepare("old", 1).unwrap();
    assert!(vm_snapshot_store::is_prepared("old"));
    // The program with the name "old" is the only prepared one now.
    full_store_after(|| save("other", 2).unwrap());
    restart();
    save("new", 3).unwrap();
    assert_eq!(
        (load("old"), load("other"), load("new")),
        (None, Some(2), Some(3))
    );
    // Nobody used the program, so CranOS says nothing.
    assert!(disk().removed.is_empty(), "{:?}", disk().removed);
    assert!(!vm_snapshot_store::is_prepared("new"));
}

#[test]
fn a_prepared_program_never_replaces_its_kept_memory() {
    let _lock = boot();
    save("one", 1).unwrap();
    assert!(prepare("one", 2).is_err());
    assert_eq!(load("one"), Some(1));
    // A person closes a prepared program. Its memory belongs to the person.
    prepare("two", 3).unwrap();
    save("two", 4).unwrap();
    assert_eq!(load("two"), Some(4));
    assert!(!vm_snapshot_store::is_prepared("two"));
}

#[test]
fn notes_of_programs_stay_after_a_restart() {
    let _lock = boot();
    save("one", 1).unwrap();
    vm_snapshot_store::change_note("two", |note| (note.version, note.refused) = (7, 5));
    while pass() {}
    restart();
    idle(20);
    let notes = vm_snapshot_store::notes();
    assert!(
        notes
            .iter()
            .any(|note| note.key == "two" && note.refuses(7, 5)),
        "{notes:?}"
    );
}

/// Runs the idle loop of the desktop for some seconds.
fn idle(turns: usize) {
    for _ in 0..turns {
        let _ = step_prefetch();
        disk().now += 100_000_000;
    }
}

fn cached() -> Vec<(String, u8)> {
    core::mem::take(&mut disk().cached)
}

/// The next boot. The disk keeps its data.
fn restart() {
    reset_probe();
    let mut disk = disk();
    (disk.takes, disk.opens) = (0, 0);
}

/// How often the store looked for its file, how often it asked for a claim and the open claims.
fn counts() -> (usize, usize, usize) {
    let disk = disk();
    (disk.opens, disk.takes, disk.claims)
}

#[test]
fn the_desktop_runs_until_the_storage_service_answers() {
    let _lock = boot();
    save("one", 1).unwrap();
    restart();
    disk().service_thinks = true;
    idle(50);
    assert!(save("two", 2).is_err() && load("one").is_none());
    // One question waits. It does not start again in each turn.
    assert_eq!(counts(), (1, 0, 0));
    assert!(!forget("one"), "nobody knows the index yet");
    disk().service_thinks = false;
    idle(5);
    assert_eq!(cached(), [("one".into(), 1)]);
    assert_eq!(counts(), (1, 1, 1));
    assert_eq!(disk().service_starts, 0);
    // The store can open again after a reset of the disk, while the desktop has nothing else to do.
    disk().resets += 1;
    disk().service_thinks = true;
    assert_eq!(load("one"), None);
    disk().service_thinks = false;
    idle(5);
    assert_eq!(disk().claims, 1);
}

#[test]
fn a_busy_partition_only_delays_the_store() {
    let _lock = boot();
    save("one", 1).unwrap();
    restart();
    disk().claim_error = Some(file_claim::LATER);
    idle(50);
    // One look in each second.
    let (_, takes, _) = counts();
    assert!((4..=6).contains(&takes), "{takes}");
    assert!(cached().is_empty());
    disk().claim_error = None;
    idle(15);
    assert_eq!(cached(), [("one".into(), 1)]);
    assert_eq!(load("one"), Some(1));
}

#[test]
fn a_disk_that_nobody_unmounted_starts_the_storage_service_once() {
    let _lock = boot();
    disk().claim_error = Some(file_claim::NEEDS_SERVICE);
    idle(50);
    assert_eq!(disk().service_starts, 1);
    disk().claim_error = None;
    idle(15);
    save("one", 1).unwrap();
}

#[test]
fn other_errors_do_not_occupy_the_idle_loop() {
    for error in [file_claim::UNSUITABLE, "the disk does not answer"] {
        let _lock = boot();
        disk().claim_error = Some(error);
        idle(50);
        assert_eq!(disk().takes, 1, "{error}");
        disk().claim_error = None;
        // A later save looks again after an error of the disk, but the file with holes stays as it is.
        assert_eq!(save("one", 1).is_err(), error == file_claim::UNSUITABLE);
    }
}

#[test]
fn a_failed_read_ends_the_preparation() {
    let _lock = boot();
    save_large("one", 1, 6).unwrap();
    restart();
    // Only the header of the program is readable. A read of the rest resets the controller.
    let header = START + 2 * MIB as u64;
    disk().broken = (header + 4096..header + 16 * MIB as u64)
        .step_by(4096)
        .collect();
    disk().broken_resets = true;
    let resets = disk().resets;
    idle(50);
    assert_eq!(disk().resets, resets + 1);
    assert!(cached().is_empty());
    disk().broken.clear();
    assert_eq!(load("one"), Some(1));
}

#[test]
fn a_reset_between_two_reads_starts_the_preparation_again() {
    let _lock = boot();
    save_large("one", 1, 6).unwrap();
    restart();
    idle(1);
    // Another program has the same place now.
    save_large("one", 7, 6).unwrap();
    disk().resets += 1;
    idle(20);
    assert!(cached().iter().all(|entry| entry == &("one".into(), 7)));
    assert_eq!(load("one"), Some(7));
}

#[test]
fn a_program_continues_only_after_the_disk_lost_its_copy() {
    let _lock = boot();
    save("one", 1).unwrap();
    save("two", 2).unwrap();
    assert!(forget("none") && forget("one") && forget("one"));
    assert!(delete_slot("two") && !delete_slot("two"));
    save("one", 1).unwrap();
    disk().failing_write = 0;
    assert!(!forget("one"));
    disk().failing_write = usize::MAX;
    // The store read its index again, so the next start can delete the copy.
    assert_eq!(load("one"), Some(1));
    assert!(forget("one"));
    restart();
    assert_eq!(load("one"), None);

    // The store is there, but nobody can use it now. It can still hold the copy.
    save("one", 1).unwrap();
    restart();
    for error in [
        file_claim::UNSUITABLE,
        file_claim::LATER,
        "NVMe command timeout",
    ] {
        reset_probe();
        disk().claim_error = Some(error);
        assert!(!forget("one"), "{error}");
    }
    disk().claim_error = None;
    restart();
    assert_eq!(load("one"), Some(1));

    for error in ["path not found", "no ext4 NVMe volumes mounted"] {
        // The disk goes away after this boot read the copy. It comes back with the copy.
        restart();
        assert_eq!(load("one"), Some(1));
        disk().resets += 1;
        disk().open_error = Some(error);
        assert!(!forget("one"), "{error}");
        // A machine without a store has no copy.
        reset_probe();
        assert!(forget("one"));
        disk().open_error = None;
    }
    reset_probe();
    disk().open_error = Some("NVMe command timeout");
    assert!(!forget("one"));
}

/// Runs the turns of the desktop while the disk gives no answer. Each turn must stay short.
fn without_an_answer(mut turn: impl FnMut()) {
    disk().silent = true;
    for _ in 0..50 {
        let began = disk().now;
        turn();
        let took = disk().now - began;
        assert!(
            took < 1_200_000,
            "the desktop waited {took} ns for the disk"
        );
    }
    disk().silent = false;
}

#[test]
fn a_disk_without_an_answer_never_stops_the_desktop() {
    let _lock = boot();
    save_large("one", 1, 6).unwrap();
    save("two", 2).unwrap();
    save("three", 3).unwrap();
    restart();
    // The index, then the memory after the boot.
    without_an_answer(|| drop(step_prefetch()));
    assert!(status_json().contains("\"mounted\":false") && cached().is_empty());
    while cached().is_empty() {
        idle(1);
    }
    without_an_answer(|| drop(step_prefetch()));
    // A start takes over this memory.
    let mut start = begin_start("one");
    without_an_answer(|| assert!(start.pass().is_none()));
    let memory = loop {
        if let Some(memory) = start.pass() {
            break memory;
        }
    };
    assert_eq!((memory, disk().unreadable), (Some(1), 0));
    // The start waits until no power cut can bring its old memory back.
    let mut removal = Box::pin(vm_snapshot_store::forget("one"));
    let mut poll = || {
        nvme::background::poll();
        removal
            .as_mut()
            .poll(&mut std::task::Context::from_waker(std::task::Waker::noop()))
    };
    without_an_answer(|| assert!(poll().is_pending()));
    // A person removes another program. The desktop does not wait.
    without_an_answer(|| {
        delete_slot("two");
    });
    assert!(
        holds_eject(true)
            && entries_in(&disk().flushed)
                .iter()
                .any(|slot| slot.app_key == "two")
    );
    while poll().is_pending() {}
    while pass() {}
    power_cut(|_, _| false);
    assert_eq!(
        [load("one"), load("two"), load("three")],
        [None, None, Some(3)]
    );
}

#[test]
fn a_start_that_ends_during_a_removal_leaves_a_true_index() {
    for polls in 1.. {
        let _lock = boot();
        save("one", 1).unwrap();
        save("two", 2).unwrap();
        let mut removal = Box::pin(vm_snapshot_store::forget("one"));
        let mut poll = |_| {
            removal
                .as_mut()
                .poll(&mut std::task::Context::from_waker(std::task::Waker::noop()))
                .is_ready()
        };
        let ended = (0..polls).any(&mut poll);
        drop(removal);
        // The next start of the same program must not trust the index in the RAM.
        assert!(forget("one"));
        power_cut(|_, _| false);
        assert_eq!(
            (load("one"), load("two")),
            (None, Some(2)),
            "after {polls} polls"
        );
        if ended {
            // The turn for the index, the write and the flush.
            assert!(polls > 2);
            break;
        }
    }
}

#[test]
fn a_start_reads_its_memory_a_second_time_after_an_error() {
    for stays in [false, true] {
        let _lock = boot();
        save_large("one", 1, 6).unwrap();
        let mut start = begin_start("one");
        assert!(start.pass().is_none());
        disk().broken = (START + 6 * MIB as u64..START + 16 * MIB as u64)
            .step_by(4096)
            .collect();
        disk().broken_resets = true;
        let resets = disk().resets;
        let memory = loop {
            if let Some(memory) = start.pass() {
                break memory;
            }
            if !stays && disk().resets > resets {
                disk().broken.clear();
            }
        };
        assert_eq!(memory, (!stays).then_some(1));
        let disk = disk();
        assert_eq!(
            (disk.resets - resets, disk.unreadable),
            (1 + usize::from(stays), usize::from(stays))
        );
    }
}

#[test]
fn a_boot_loads_copies_into_half_of_the_free_memory() {
    let _lock = boot();
    save_large("old", 1, 6).unwrap();
    save_large("new", 2, 6).unwrap();
    save("small", 3).unwrap();
    // The copy "new" does not fit, and the smaller one does.
    mem::FREE.store(20 * MIB, Ordering::Relaxed);
    restart();
    idle(40);
    assert_eq!(cached(), [("small".into(), 3)]);
    mem::FREE.store(4 << 30, Ordering::Relaxed);
    restart();
    idle(40);
    assert_eq!(
        cached(),
        [("small".into(), 3), ("new".into(), 2), ("old".into(), 1)]
    );
}

#[test]
fn a_damaged_copy_does_not_continue() {
    for damaged in [0, 5] {
        let _lock = boot();
        save_large("one", 1, 6).unwrap();
        let slot = entries()[0].offset + (damaged + 1) * 2 * MIB as u64 - 9;
        disk().edit((START + slot) as usize, 1)[0] ^= 1;
        restart();
        idle(20);
        assert!(cached().is_empty());
        assert_eq!(disk().unreadable, 0);
        assert_eq!(load("one"), None);
        assert_eq!(disk().unreadable, 1);
    }
}

/// The free core does all its work now.
fn core_works() {
    assert!(spare_work::run(|| true), "the core has no work");
    assert!(!spare_work::is_busy());
}

#[test]
fn a_start_reads_its_memory_with_many_requests_at_a_time() {
    let _lock = boot();
    save_large("one", 1, 20).unwrap();
    disk().read_ns = 500_000;
    let began = disk().now;
    let mut start = begin_start("one");
    let mut last = 0;
    loop {
        let step = disk().now;
        let done = start.pass();
        assert!(disk().now - step < 1_500_000);
        if let Some(memory) = done {
            assert_eq!((memory, load_percent()), (Some(1), None));
            assert!(last >= 80, "{last} %");
            break;
        }
        assert!(load_percent().unwrap() >= last);
        last = load_percent().unwrap();
        // The desktop draws a picture.
        disk().now += 1_000_000;
    }
    // The drive needs 10 ms. One request in each pass would need 80 ms.
    let took = disk().now - began;
    assert!(took < 14_000_000, "{took} ns");
    let disk = disk();
    assert_eq!((disk.most, disk.read_bytes), (16, 40 * MIB));
}

#[test]
fn a_save_writes_its_memory_with_some_requests_at_a_time() {
    let _lock = boot();
    disk().read_ns = 500_000;
    let began = disk().now;
    save_large("one", 1, 20).unwrap();
    // The drive needs 10 ms for the chunks. The desktop makes a pass each millisecond. One request in each
    // pass would need 80 ms.
    let took = disk().now - began;
    assert!(took < 40_000_000, "{took} ns");
    assert_eq!(disk().most, 4);
    assert_eq!(load("one"), Some(1));
}

#[test]
fn a_free_core_copies_and_hashes_the_memory_of_a_save() {
    let _lock = boot();
    smp::FREE_CORE.store(true, Ordering::Relaxed);
    start_large("one", 1, 3);
    (0..50).for_each(|_| {
        let _ = pass();
    });
    assert!(
        disk().sent.is_empty() && disk().on_their_way == 0,
        "the desktop core copied the memory"
    );
    let mut turns = 0;
    while pass() {
        spare_work::run(|| true);
        turns += 1;
        assert!(turns < 100, "the save does not end");
    }
    assert!(save::is_saved("one"));
    smp::FREE_CORE.store(false, Ordering::Relaxed);
    assert_eq!(load("one"), Some(1));
}

#[test]
fn a_late_core_of_an_ended_save_writes_nothing() {
    let _lock = boot();
    smp::FREE_CORE.store(true, Ordering::Relaxed);
    start_large("one", 9, 3);
    while !spare_work::is_busy() {
        pass();
    }
    let writes = disk().writes;
    save::cancel("one");
    core_works();
    assert_eq!(disk().writes, writes);
    smp::FREE_CORE.store(false, Ordering::Relaxed);
    save("one", 3).unwrap();
    assert_eq!(load("one"), Some(3));
}

#[test]
fn a_start_takes_over_the_preparation_after_the_boot() {
    let _lock = boot();
    // The preparation begins with the newest program.
    save_large("three", 3, 1).unwrap();
    save_large("one", 1, 20).unwrap();
    save_large("two", 2, 1).unwrap();
    restart();
    disk().read_bytes = 0;
    while disk().read_bytes < 6 * MIB {
        idle(1);
    }
    assert_eq!(cached(), [("two".into(), 2)]);
    // The preparation leaves the drive to its other users.
    assert_eq!(disk().most, 4);
    let mut start = begin_start("one");
    assert!(start.pass().is_none());
    // The start has the disk for itself.
    let before = disk().now;
    let bytes = disk().read_bytes;
    assert!(step_prefetch().is_none());
    assert!(disk().now - before < 500_000);
    assert_eq!(disk().read_bytes, bytes);
    while start.pass().is_none() {}
    // The disk read each of the 21 blocks once.
    assert_eq!(disk().read_bytes, 42 * MIB);
}

#[test]
fn a_free_core_copies_and_checks_the_memory() {
    let _lock = boot();
    save_large("one", 1, 3).unwrap();
    smp::FREE_CORE.store(true, Ordering::Relaxed);
    let mut start = begin_start("one");
    for _ in 0..20 {
        assert!(start.pass().is_none(), "the desktop core did the work");
    }
    assert!(spare_work::is_busy() && load_percent() == Some(0));
    core_works();
    assert_eq!(start.pass(), Some(Some(1)));
    // The check finds a wrong byte.
    let slot = entries()[0].offset + 6 * MIB as u64 - 9;
    disk().edit((START + slot) as usize, 1)[0] ^= 1;
    let mut start = begin_start("one");
    while !spare_work::is_busy() {
        assert!(start.pass().is_none());
    }
    core_works();
    assert_eq!((start.pass(), disk().unreadable), (Some(None), 1));
}

/// All memory of a program after its load.
fn load_all(key: &str) -> Option<Vec<u8>> {
    let snapshot = wait(load_snapshot(key, Expected::default(), |_| true))?;
    let mut out = Vec::with_capacity(snapshot.chunk_frames.len() * 2 * MIB);
    for &(_, frame) in &snapshot.chunk_frames {
        let bytes = unsafe { core::slice::from_raw_parts(frame as *const u8, 2 * MIB) };
        out.extend_from_slice(bytes);
    }
    Some(out)
}

/// The memory of most programs is empty or has a pattern.
#[test]
fn the_store_packs_the_memory() {
    let _lock = boot();
    let pages = |fill: u8| {
        (0..2 * MIB).map(move |i| {
            if i >> 19 == 1 {
                0
            } else {
                (i >> 12) as u8 ^ fill
            }
        })
    };
    let chunks: Vec<&[u8]> = vec![
        pages(3).collect::<Vec<_>>().leak(),
        vec![0; 2 * MIB].leak(),
        memory(9),
        pages(5).collect::<Vec<_>>().leak(),
    ];
    save::start(save::Copy {
        snap: LiveVmSnapshot {
            manifest: manifest_of("one", 4),
            chunk_frames: chunks
                .iter()
                .enumerate()
                .map(|(i, chunk)| (i, chunk.as_ptr() as u64))
                .collect(),
            id: SparseVmId(0),
        }
        .into(),
        key: "one".into(),
        image_size: 0,
        home_write_seq: 0,
        prepared: false,
    });
    while pass() {}
    let entry = &entries()[0];
    assert!(
        (2 * MIB as u64..2 * MIB as u64 + 200_000).contains(&entry.byte_len),
        "{}",
        entry.byte_len
    );
    assert!(load_all("one").unwrap() == chunks.concat());
    // The check finds a wrong byte in the packed data.
    disk().edit((START + entry.offset) as usize + 4096 * 2, 1)[0] ^= 1;
    assert!(load_all("one").is_none());
    assert_eq!(disk().unreadable, 1);
}

/// The store has copies from an older CranOS.
#[test]
fn a_copy_without_packing_still_continues() {
    let _lock = boot();
    save("new", 1).unwrap();
    let mut manifest = manifest_of("old", 2);
    let chunks = [memory(4), memory(5)];
    for (desc, chunk) in manifest.chunks.iter_mut().zip(chunks) {
        desc.sha256 = sha256_chunk(chunk);
    }
    let entry = encode_disk_snapshot(&manifest, &chunks).unwrap();
    let mut index = SnapshotStoreIndex {
        slots: entries(),
        seq: 100,
        ..Default::default()
    };
    let offset = 20 * MIB as u64;
    index.add(SnapshotStoreSlot {
        app_key: "old".into(),
        offset,
        byte_len: entry.len() as u64,
        ..Default::default()
    });
    disk()
        .edit((START + offset) as usize, entry.len())
        .copy_from_slice(&entry);
    disk()
        .edit(BANK_A as usize, 4096)
        .copy_from_slice(&encode_store_index(&index).unwrap());
    reset_probe();
    assert!(load_all("old").unwrap() == chunks.concat());
    assert_eq!(load("new"), Some(1));
}

/// A core is slow. The person cancels the start and opens the program again.
#[test]
fn a_late_core_never_reaches_the_memory_of_the_next_start() {
    let _lock = boot();
    save_large("one", 1, 3).unwrap();
    save_large("two", 7, 3).unwrap();
    smp::FREE_CORE.store(true, Ordering::Relaxed);
    let frames = || {
        mem::RAM
            .lock()
            .unwrap()
            .owned
            .values()
            .flatten()
            .copied()
            .collect::<Vec<u64>>()
    };
    assert!(frames().is_empty());
    let mut start = begin_start("one");
    while !spare_work::is_busy() {
        assert!(start.pass().is_none());
    }
    let old = frames();
    drop(start);
    assert_eq!(
        (old.len(), frames()),
        (3, old.clone()),
        "the memory went back before the core left it"
    );
    // The person opens another program.
    let mut start = begin_start("two");
    for _ in 0..20 {
        assert!(start.pass().is_none());
    }
    assert!(
        frames().len() == 6 && frames().iter().filter(|frame| old.contains(frame)).count() == 3
    );
    core_works();
    assert_eq!(start.pass(), Some(Some(7)));
    assert!(frames().is_empty());
}

#[test]
fn a_copy_never_takes_the_place_of_a_starting_program() {
    let _lock = boot();
    save_large("one", 1, 20).unwrap();
    // The store has 62 MiB, so this copy needs the place of the first one.
    start_large("two", 2, 20);
    let mut start = begin_start("one");
    let memory = loop {
        if let Some(memory) = start.pass() {
            break memory;
        }
        // The copy would overtake the start if it did not wait.
        for _ in 0..200 {
            assert!(pass());
        }
    };
    assert_eq!(memory, Some(1));
    drop(start);
    while pass() {}
    assert_eq!(disk().removed, ["one"]);
    assert_eq!((load("one"), load("two")), (None, Some(2)));
    // A cancelled start holds nothing back.
    let mut start = begin_start("two");
    assert!(start.pass().is_none() && load_percent().is_some());
    drop(start);
    assert_eq!(load_percent(), None);
    save_large("one", 1, 20).unwrap();
}

#[test]
fn a_start_goes_on_after_a_reset_of_the_disk() {
    let _lock = boot();
    save_large("one", 1, 6).unwrap();
    disk().read_ns = 1_000_000;
    let mut start = begin_start("one");
    assert!(start.pass().is_none());
    disk().resets += 1;
    let memory = loop {
        if let Some(memory) = start.pass() {
            break memory;
        }
    };
    assert_eq!(memory, Some(1));
}

/// The panel of the restart shows these reasons.
#[test]
fn each_work_that_holds_a_restart_gives_its_reason() {
    let _lock = boot();
    assert!(save::holds(true).is_empty());
    prepare::RUNS.store(true, Ordering::Relaxed);
    let holds = [save::holds(true), save::holds(false)];
    prepare::RUNS.store(false, Ordering::Relaxed);
    assert_eq!(holds, [[Hold::Prepared], [Hold::Prepared]]);
    start("one", 1);
    start("two", 2);
    assert_eq!(
        save::holds(true),
        [Hold::Copy("ONE".into()), Hold::Copy("TWO".into())]
    );
    while pass() {}
    assert!(delete_slot("one"));
    assert_eq!(save::holds(true), [Hold::List]);
    while save::holds(true) == [Hold::List] {
        pass();
    }
    assert_eq!(save::holds(true), [Hold::OldMemory]);
    while pass() {}
    assert!(save::holds(true).is_empty());
    reset_probe();
    enable_service(1024, 320, true);
    start("one", 1);
    (0..10).for_each(|_| assert!(pass()));
    // The program starts again, and the work on the file goes on.
    save::cancel("one");
    assert_eq!(
        (save::holds(true), save::holds(false)),
        (vec![Hold::File], Vec::new())
    );
}

#[test]
fn a_restart_waits_only_for_a_storage_service_that_runs() {
    let _lock = boot();
    start("one", 1);
    assert!(holds_eject(false));
    disk().service_thinks = true;
    assert!(pass());
    assert!(holds_eject(true) && !holds_eject(false));
}

fn enable_service(total_mib: u64, free_mib: u64, rw: bool) {
    let mut d = disk();
    d.svc_enabled = true;
    d.svc_rw = rw;
    d.svc_total_bytes = total_mib * MIB as u64;
    d.svc_free_bytes = free_mib * MIB as u64;
    d.open_error = Some("path not found");
}

#[test]
fn missing_store_is_created_with_real_zero_writes_on_first_save() {
    let _lock = boot();
    // 1 GiB disk with 320 MiB free -> reserve 256 MiB -> creates 64 MiB store matching CAPACITY.
    enable_service(1024, 320, true);
    assert!(save("one", 7).is_ok());
    assert_eq!(load("one"), Some(7));
    let d = disk();
    assert_eq!(d.svc_fallocates, 0, "must never use OP_FALLOCATE");
    assert_eq!(
        d.svc_writes,
        64 * 2,
        "64 MiB / 512 KiB chunks = 128 real writes"
    );
    assert!(d.svc_syncs >= 3, "periodic + final + parent dir fsync");
    assert_eq!(d.svc_renames, 1);
    assert!(d.svc_files.contains_key("/vol0/cranos/snapshots.img"));
    assert!(!d.svc_files.contains_key("/vol0/cranos/.snapshots.img.tmp"));
    assert_eq!(d.svc_files["/vol0/cranos/snapshots.img"].len, CAPACITY);
    assert!(d.svc_files["/vol0/cranos/snapshots.img"].all_zero);
}

const STORE_FILE: &str = "/vol0/cranos/snapshots.img";

/// A computer with a small store file from an older CranOS. The service has the disk.
fn small_store(free_mib: u64) {
    enable_service(8 << 10, free_mib, true);
    let mut d = disk();
    d.svc_running = true;
    d.svc_gen = 1;
    d.svc_files
        .insert(STORE_FILE.into(), SvcFile::new_filled(0, CAPACITY));
}

/// Lets the desktop rest for this time. Returns the size of the file in MiB after each look.
fn rest(seconds: u64) -> Vec<usize> {
    let mut sizes = Vec::new();
    for _ in 0..seconds {
        disk().now += 1_000_000_000;
        for _ in 0..4000 {
            step_prefetch();
            if !pass() {
                break;
            }
        }
        let d = disk();
        assert_eq!(d.claims, 1, "the store is open after each piece");
        sizes.push(d.svc_files[STORE_FILE].len / MIB);
    }
    sizes
}

#[test]
fn a_small_store_grows_in_short_pieces_and_keeps_its_copies() {
    let _lock = boot();
    small_store(2 << 10);
    assert!(save("one", 7).is_ok());
    rest(3);
    let before = disk().svc_writes;
    assert_eq!(
        (before, svc_mib()),
        (0, 64),
        "the first minute belongs to the programs"
    );

    let sizes = rest(75);
    assert!(
        sizes.windows(2).all(|two| two[1] - two[0] <= 128),
        "{sizes:?}"
    );
    // Half of the usable space with the file: 8 GiB keep 819 MiB free.
    assert_eq!(svc_mib(), (2048 - 64 - 819 + 64) / 2);
    assert_eq!(load("one"), Some(7));
    assert!(
        status_json().contains(&format!("\"capacity_mib\":{}", svc_mib())),
        "{}",
        status_json()
    );
    assert_eq!(
        svm_uefi::AGAIN.swap(0, Ordering::Relaxed),
        1,
        "Windows gets its place again"
    );

    // It is large enough now, also after the next start of the computer.
    let writes = disk().svc_writes;
    rest(5);
    assert_eq!(disk().svc_writes, writes);
}

#[test]
fn a_store_grows_only_while_no_program_starts() {
    let _lock = boot();
    small_store(2 << 10);
    assert!(save("one", 7).is_ok());
    disk().now += 61_000_000_000;
    while disk().svc_writes < 10 {
        step_prefetch();
        pass();
    }
    // A start needs the store in the middle of a piece.
    disk().starting = true;
    let mut passes = 0;
    while disk().claims == 0 {
        pass();
        passes += 1;
    }
    assert!(passes < 20, "{passes}");
    assert_eq!(load("one"), Some(7));
    let writes = disk().svc_writes;
    rest(5);
    assert_eq!(disk().svc_writes, writes);
    disk().starting = false;
    rest(30);
    assert!(disk().svc_writes > writes);
}

/// A program closes, or its copy leaves, while the store is closed for a piece of the growth.
#[test]
fn a_piece_of_the_growth_ends_before_a_save_and_a_removal() {
    for (saves, removes) in [(true, false), (false, true), (true, true)] {
        let _lock = boot();
        small_store(2 << 10);
        save("early", 7).unwrap();
        save("later", 8).unwrap();
        disk().now += 61_000_000_000;
        while disk().svc_writes < 10 {
            step_prefetch();
            pass();
        }
        assert_eq!(disk().claims, 0);
        if saves {
            start("mine", 9);
        }
        if removes {
            vm_snapshot_store::delete_slot("later");
        }
        let mut passes = 0;
        while pass() || disk().claims == 0 {
            passes += 1;
            assert!(
                passes < 20_000,
                "{saves} {removes}: the store does not open"
            );
        }
        rest(1);
        assert_eq!(load("mine"), saves.then_some(9), "{removes}");
        assert_eq!(load("later"), (!removes).then_some(8), "{saves}");
        assert_eq!(load("early"), Some(7));
    }
}

#[test]
fn a_full_disk_stops_the_growth_and_the_store_goes_on() {
    let _lock = boot();
    small_store(2 << 10);
    assert!(save("one", 7).is_ok());
    disk().svc_fail_write_after = 300;
    rest(80);
    assert!(svc_mib() > 64 && svc_mib() < 256, "{}", svc_mib());
    assert_eq!(load("one"), Some(7));
    assert!(save("two", 8).is_ok());
}

fn svc_mib() -> usize {
    disk().svc_files[STORE_FILE].len / MIB
}

#[test]
fn full_disk_leaves_no_file_and_reports_clear_reason() {
    let _lock = boot();
    enable_service(700, 180, true);
    assert!(save("one", 1).is_err());
    let status = status_json();
    let d = disk();
    assert_eq!(d.svc_writes, 0);
    assert!(d.svc_files.is_empty());
    assert!(status.contains("\"state\":\"unavailable\""), "{status}");
    assert!(
        d.notices
            .iter()
            .any(|n| n.contains("Not enough free space")),
        "{:?}",
        d.notices
    );
    // Repeated saves do not spin-retry within the same service generation.
    drop(d);
    assert!(save("two", 2).is_err());
    assert_eq!(disk().svc_writes, 0);
}

#[test]
fn enospc_mid_write_removes_temp_file_and_leaves_no_store() {
    let _lock = boot();
    enable_service(1024, 320, true);
    disk().svc_fail_write_after = 5;
    assert!(save("one", 1).is_err());
    let d = disk();
    assert!(!d.svc_files.contains_key("/vol0/cranos/snapshots.img"));
    assert!(!d.svc_files.contains_key("/vol0/cranos/.snapshots.img.tmp"));
    assert!(
        d.notices.iter().any(|n| n.contains("ran out of space")),
        "{:?}",
        d.notices
    );
}

#[test]
fn abandoned_temp_file_from_power_cut_is_reclaimed_before_sizing() {
    let _lock = boot();
    // 320 MiB total free if the 64 MiB leftover temp file is deleted first; only 256 MiB if not!
    enable_service(1024, 320, true);
    disk().svc_files.insert(
        "/vol0/cranos/.snapshots.img.tmp".into(),
        SvcFile::new_filled(0xAA, CAPACITY),
    );
    assert!(save("one", 5).is_ok());
    assert_eq!(load("one"), Some(5));
    let d = disk();
    assert!(d.svc_files.contains_key("/vol0/cranos/snapshots.img"));
    assert!(!d.svc_files.contains_key("/vol0/cranos/.snapshots.img.tmp"));
}

#[test]
fn existing_store_in_service_is_untouched() {
    let _lock = boot();
    enable_service(1024, 320, true);
    disk().svc_files.insert(
        "/vol0/cranos/snapshots.img".into(),
        SvcFile::new_filled(0x5A, CAPACITY),
    );
    assert!(save("one", 9).is_ok());
    let d = disk();
    assert_eq!(
        d.svc_writes, 0,
        "must not overwrite an existing snapshots.img"
    );
    assert_eq!(d.svc_renames, 0);
    assert_eq!(d.svc_files["/vol0/cranos/snapshots.img"].first_byte, 0x5A);
}

#[test]
fn sleeping_linux_prevents_all_writes_and_reports_asleep() {
    let _lock = boot();
    enable_service(1024, 512, true);
    disk().svc_linux_asleep = true;
    assert!(save("one", 1).is_err());
    let d = disk();
    assert_eq!(d.svc_writes, 0);
    assert!(d.svc_files.is_empty());
    assert!(
        d.notices
            .iter()
            .any(|n| n == cranos_runtime::sleeping_linux::ASLEEP),
        "{:?}",
        d.notices
    );
}

#[test]
fn old_storage_service_does_not_write_store_file() {
    let _lock = boot();
    enable_service(1024, 512, true);
    disk().svc_protects_files = false;
    assert!(save("one", 1).is_err());
    let d = disk();
    assert_eq!(d.svc_writes, 0);
    assert!(d.svc_files.is_empty());
    assert!(
        d.notices
            .iter()
            .any(|n| n.contains("STORAGE.CPO is too old")),
        "{:?}",
        d.notices
    );
}

#[test]
fn unsettled_journal_triggers_service_and_opens_recovered_store() {
    let _lock = boot();
    enable_service(1024, 512, true);
    disk().svc_settled = false;
    // Before journal replay, raw ext4 cannot see snapshots.img; after mount, service sees it.
    disk().svc_files.insert(
        "/vol0/cranos/snapshots.img".into(),
        SvcFile::new_filled(0, CAPACITY),
    );
    idle(5);
    assert_eq!(disk().service_starts, 1);
    {
        let mut d = disk();
        d.svc_gen = 1;
        d.svc_running = true;
    }
    disk().now += 2_000_000_000;
    assert!(save("one", 4).is_ok());
    assert_eq!(
        disk().svc_writes,
        0,
        "must open recovered file without recreating"
    );
    assert_eq!(load("one"), Some(4));
}

#[test]
fn restart_anyway_abandons_creation_and_last_eject_blocks_new_creation() {
    let _lock = boot();
    enable_service(1024, 320, true);
    start("one", 3);
    // Advance until creation is actively writing chunks.
    for _ in 0..10 {
        assert!(pass());
    }
    assert!(holds_eject(true) && !holds_eject(false));
    save::abandon();
    assert!(!holds_eject(true) && !pass());

    // During a final shutdown eject, starting a save must not begin creating a store.
    reset_probe();
    enable_service(1024, 320, true);
    disk().svc_last_eject = true;
    let writes_before = disk().svc_writes;
    assert!(save("two", 4).is_err());
    assert_eq!(disk().svc_writes, writes_before);
}

/// The person sets the switch "Keep programs after a close" of these programs.
fn switch(rows: &[(&str, bool)]) {
    let rows = rows
        .iter()
        .map(|(key, keeps)| (key.to_string(), *keeps))
        .collect();
    vm_snapshot_store::wipe::set_rules(Rules::new(rows));
}

/// Every block of the store that belongs to no entry must be zero on the disk, also after a power cut.
fn check_free_blocks_are_zero(at: &str) {
    let disk = disk();
    assert_eq!(
        disk.unflushed.len(),
        0,
        "{at}: a power cut can take a write back"
    );
    let slots = entries_in(&disk.flushed);
    let min_off = START as usize + 2 * MIB;
    let max_off = START as usize + CAPACITY;
    for (word_idx, &word) in disk.dirty.iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let off = (word_idx * 64 + bit) * 4096;
            if off < min_off || off >= max_off {
                continue;
            }
            let place = off - START as usize;
            let used = |s: &&SnapshotStoreSlot| {
                (s.offset as usize..(s.offset + s.byte_len) as usize).contains(&place)
            };
            if slots.iter().find(used).is_none() {
                let block = &disk.flushed[off..off + 4096];
                assert!(block == [0; 4096], "{at}: old memory at {place}");
            }
        }
    }
}

/// The bytes that are not zero behind the index.
fn has_memory() -> bool {
    const EMPTY: [u8; 4096] = [0; 4096];
    let disk = disk();
    let min_off = START as usize + 2 * MIB;
    for (word_idx, &word) in disk.dirty.iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let off = (word_idx * 64 + bit) * 4096;
            if off < min_off || off >= DISK_BYTES {
                continue;
            }
            let end = (off + 4096).min(DISK_BYTES);
            if disk.flushed[off..end] != EMPTY[..end - off] {
                return true;
            }
        }
    }
    false
}

#[test]
fn the_memory_of_a_program_with_the_switch_off_leaves_the_disk() {
    let _lock = boot();
    // The first copy of the program lies in the free space after the second one.
    save_large("safe/safe", 1, 3).unwrap();
    save_large("notes/notes", 2, 2).unwrap();
    save_large("safe/safe", 3, 4).unwrap();
    // A copy that a start used has no entry any more.
    save_large("bank/bank", 4, 2).unwrap();
    assert!(forget("bank/bank"));
    let rows = [
        ("safe/safe", false),
        ("notes/notes", true),
        ("bank/bank", false),
    ];
    switch(&rows);
    assert!(status_json().contains("\"wipes\":true"));
    // Nobody can use the copy while it is still on the disk.
    assert!(!vm_snapshot_store::has_slot("safe/safe"));
    assert_eq!(load("safe/safe"), None);
    while pass() {}
    check_free_blocks_are_zero("after the wipe");
    assert_eq!(
        entries()
            .iter()
            .map(|s| s.app_key.as_str())
            .collect::<Vec<_>>(),
        ["notes/notes"]
    );
    assert_eq!(load("notes/notes"), Some(2));
    assert!(status_json().contains("\"wipes\":false"));

    // The next starts of the computer have nothing to do.
    for _ in 0..2 {
        restart();
        switch(&rows);
        disk().writes = 0;
        assert_eq!(load("notes/notes"), Some(2));
        while pass() {}
        assert_eq!(disk().writes, 0);
    }
    // The program closes again. Its memory reaches neither the RAM nor the disk.
    assert!(save("safe/safe", 5).is_err());
    assert_eq!(disk().writes, 0);

    // The person switches the copy on and off again.
    switch(&[
        ("safe/safe", true),
        ("notes/notes", true),
        ("bank/bank", false),
    ]);
    while pass() {}
    assert_eq!(disk().writes, 0);
    save("safe/safe", 6).unwrap();
    assert_eq!(load("safe/safe"), Some(6));
    switch(&rows);
    while pass() {}
    check_free_blocks_are_zero("after the second change");
    assert_eq!((load("safe/safe"), load("notes/notes")), (None, Some(2)));
}

/// The index has its first 16 entries at another place than the later ones. A packed copy ends in the middle
/// of its 2 MiB, and old memory can lie behind it.
#[test]
fn a_wipe_reaches_each_entry_and_the_rest_behind_a_packed_copy() {
    let _lock = boot();
    let key = |i: usize| format!("many/program{i}");
    let off = [3, 20];
    let set = |all: bool| {
        let rows = (0..24)
            .map(|i| (key(i), all || !off.contains(&i)))
            .collect();
        vm_snapshot_store::wipe::set_rules(Rules::new(rows));
    };
    // Old memory of the programs fills the store. Smaller copies take its place later.
    disk().flushed[START as usize + 2 * MIB..].fill(0xEE);
    disk()
        .edit(START as usize + 2 * MIB, CAPACITY - 2 * MIB)
        .fill(0xEE);
    set(true);
    for i in 0..24 {
        save(&key(i), SPARSE + i as u8).unwrap();
    }
    assert_eq!(entries().len(), 24);
    assert!(
        entries()
            .iter()
            .any(|slot| slot.byte_len % (2 * MIB as u64) != 0)
    );
    set(false);
    while pass() {}
    check_free_blocks_are_zero("after the wipe");
    restart();
    set(false);
    assert_eq!(entries().len(), 22);
    for i in 0..24 {
        assert_eq!(
            load(&key(i)),
            (!off.contains(&i)).then_some(SPARSE + i as u8),
            "program {i}"
        );
    }
}

#[test]
fn a_program_continued_before_the_update_leaves_no_memory_on_the_disk() {
    let _lock = boot();
    // The older version of CranOS keeps each program and writes no marks.
    switch(&[("safe/safe", true)]);
    save_large("safe/safe", 1, 4).unwrap();
    assert!(forget("safe/safe"));
    restart();
    assert!(entries().is_empty() && has_memory());
    switch(&[("safe/safe", false)]);
    assert_eq!(load("safe/safe"), None);
    while pass() {}
    assert!(!has_memory());
    check_free_blocks_are_zero("after the update");
}

#[test]
fn a_catalog_without_an_answer_destroys_no_copy() {
    let _lock = boot();
    switch(&[("safe/safe", true)]);
    save("safe/safe", 1).unwrap();
    restart();
    vm_snapshot_store::wipe::set_rules(Rules::unknown());
    disk().writes = 0;
    idle(2_000);
    assert_eq!((load("safe/safe"), disk().writes), (Some(1), 0));
}

#[test]
fn a_power_cut_during_a_wipe_leaves_the_old_memory_for_the_next_wipe() {
    let rows = [("safe/safe", false), ("notes/notes", true)];
    let base_snap = {
        let _lock = boot();
        save_large("safe/safe", 1, 3).unwrap();
        save_large("notes/notes", 2, 2).unwrap();
        save_large("safe/safe", 3, 4).unwrap();
        capture_flushed_snapshot(true)
    };
    for steps in (0..120).step_by(3) {
        let _lock = boot();
        restore_flushed_snapshot(&base_snap);
        switch(&rows);
        for _ in 0..steps {
            pass();
        }
        power_cut(|i, _| i % 2 == 0);
        // No boot can continue the half memory.
        switch(&rows);
        assert_eq!(
            (load("safe/safe"), load("notes/notes")),
            (None, Some(2)),
            "after {steps} steps"
        );
        while pass() {}
        check_free_blocks_are_zero(&format!("after {steps} steps"));
        assert_eq!(load("notes/notes"), Some(2), "after {steps} steps");
    }
}

#[test]
fn a_new_copy_during_a_wipe_keeps_all_of_its_blocks() {
    let base_snap = {
        let _lock = boot();
        save_large("safe/safe", 1, 5).unwrap();
        capture_flushed_snapshot(true)
    };
    for steps in 1..90 {
        let _lock = boot();
        restore_flushed_snapshot(&base_snap);
        switch(&[("safe/safe", false), ("notes/notes", true)]);
        for _ in 0..steps {
            pass();
        }
        // The copy goes to the place of the wipe at once. The answer of the disk can come late.
        disk().silent = steps % 2 == 0;
        start_large("notes/notes", 2, 6);
        for _ in 0..5 {
            pass();
        }
        disk().silent = false;
        while !save::is_saved("notes/notes") {
            assert!(pass(), "after {steps} steps");
        }
        assert_eq!(load("notes/notes"), Some(2), "after {steps} steps");
        let writes_before = disk().writes;
        while pass() {}
        if disk().writes != writes_before {
            assert_eq!(
                load("notes/notes"),
                Some(2),
                "after {steps} steps and the wipe"
            );
        }
        check_free_blocks_are_zero(&format!("after {steps} steps"));
    }
}

/// The drive can do some writes of an ended save late. The zeros and the next copy come after them.
#[test]
fn a_late_write_of_an_ended_save_lands_on_nothing_new() {
    let mut late = 0;
    for steps in 1..60 {
        for wipes in [true, false] {
            let _lock = boot();
            // One chunk takes 30 ms and a pass 1 ms.
            disk().read_ns = 30_000_000;
            start_large("safe/safe", 1, 5);
            (0..steps).for_each(|_| {
                let _ = pass();
            });
            late += usize::from(!disk().sent.is_empty());
            if wipes {
                switch(&[("safe/safe", false)]);
                while pass() {}
                check_free_blocks_are_zero(&format!("after {steps} steps"));
            } else {
                save::cancel("safe/safe");
                save_large("notes/notes", 2, 6).unwrap();
                (0..200).for_each(|_| {
                    let _ = pass();
                });
                assert_eq!(load("notes/notes"), Some(2), "after {steps} steps");
            }
        }
    }
    assert!(late > 40, "the drive had a late write only {late} times");
}

#[test]
fn a_new_copy_never_ends_a_second_wipe_too_early() {
    let base_snap = {
        let _lock = boot();
        save_large("safe/safe", 1, 2).unwrap();
        switch(&[
            ("safe/safe", false),
            ("bank/bank", true),
            ("notes/notes", true),
        ]);
        while pass() {}
        save_large("bank/bank", 2, 4).unwrap();
        capture_flushed_snapshot(true)
    };
    // The first wipe left its place at the end of the store. The second one stops after a few steps.
    for steps in 0..30 {
        let _lock = boot();
        restore_flushed_snapshot(&base_snap);
        switch(&[
            ("safe/safe", false),
            ("bank/bank", false),
            ("notes/notes", true),
        ]);
        for _ in 0..steps {
            pass();
        }
        start("notes/notes", 3);
        while pass() {}
        check_free_blocks_are_zero(&format!("after {steps} steps"));
        assert_eq!(
            (load("bank/bank"), load("notes/notes")),
            (None, Some(3)),
            "after {steps} steps"
        );
    }
}

#[test]
fn a_disk_that_refuses_the_zeros_gets_no_endless_work() {
    let _lock = boot();
    save("safe/safe", 1).unwrap();
    let writes = disk().writes;
    disk().failing_write = writes + 3;
    switch(&[("safe/safe", false)]);
    for _ in 0..5_000 {
        pass();
        disk().now += 100_000_000;
    }
    assert!(!pass());
    assert_eq!(load("safe/safe"), None);
    // The next boot tries again.
    disk().failing_write = usize::MAX;
    restart();
    switch(&[("safe/safe", false)]);
    idle(1);
    assert_eq!(load("safe/safe"), None);
    while pass() {}
    assert!(!has_memory());
}

#[test]
fn first_launch_never_waits_for_an_empty_store_to_be_created() {
    let _lock = boot();
    enable_service(1024, 320, true);
    start(cranos_runtime::linux_base::KEY, 3);
    for _ in 0..10 {
        assert!(pass());
    }
    assert!(holds_eject(true) && !holds_eject(false));
    // Creation pauses while a guest starts. This lookup must finish without another write.
    let mut opening = std::pin::pin!(vm_snapshot_store::opened());
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    assert!(opening.as_mut().poll(&mut cx).is_ready());
    while pass() {}
    assert_eq!(load(cranos_runtime::linux_base::KEY), Some(3));
}

const SYSTEM: &str = "base:@other";
/// How often the store asked for the chunk from many places.
static COLLECTED: AtomicUsize = AtomicUsize::new(0);

/// A started system: a chunk that LZ4 cannot pack, a chunk with much empty memory, and a chunk from many
/// places in the RAM.
struct System(u8);

impl System {
    fn wanted(&self, number: usize) -> Vec<u8> {
        let mut chunk = memory(if number == 1 { SPARSE } else { self.0 }).to_vec();
        chunk[1] = number as u8;
        chunk
    }
}

impl vm_snapshot_store::pack::Memory for System {
    fn chunks(&self) -> usize {
        3
    }
    fn chunk(&self, number: usize) -> Option<&[u8]> {
        static ALL: Mutex<Vec<(u8, usize, &[u8])>> = Mutex::new(Vec::new());
        let mut all = ALL.lock().unwrap();
        if number == 2 {
            return None;
        }
        if let Some((.., chunk)) = all
            .iter()
            .find(|(fill, n, _)| (*fill, *n) == (self.0, number))
        {
            return Some(chunk);
        }
        all.push((self.0, number, self.wanted(number).leak()));
        all.last().map(|(.., chunk)| *chunk)
    }
    fn collect(&self, number: usize) -> Vec<u8> {
        COLLECTED.fetch_add(1, Ordering::Relaxed);
        self.wanted(number)
    }
}

fn start_system(fill: u8) {
    start_system_in(fill, false);
}

fn start_system_in(fill: u8, only_free: bool) {
    let (memory, about) = (std::sync::Arc::new(System(fill)), vec![fill; 6000]);
    save::start_system(save::System {
        memory,
        key: SYSTEM,
        label: "Other",
        about,
        mem_mib: 6,
        vcpus: 2,
        only_free,
        ends_first: false,
    });
}

fn save_system(fill: u8) -> bool {
    start_system(fill);
    while pass() {}
    save::is_saved(SYSTEM)
}

/// Loads the system and compares each byte.
fn load_system() -> Result<u8, vm_snapshot_store::system::Missing> {
    let loaded = wait(vm_snapshot_store::system::load(
        SYSTEM,
        async |about, bytes| {
            assert_eq!((about.len(), bytes), (6000, 3 * 2 * MIB));
            Ok(())
        },
        || false,
    ))?;
    let fill = loaded.about[0];
    assert!(loaded.about.iter().all(|byte| *byte == fill));
    assert_eq!(loaded.frames.len(), 3);
    for (number, frame) in loaded.frames.iter().enumerate() {
        let chunk = unsafe { std::slice::from_raw_parts(*frame as *const u8, 2 * MIB) };
        assert!(
            chunk == System(fill).wanted(number),
            "chunk {number} of the system {fill} is wrong"
        );
    }
    mem::release_all_sparse_guest_frames(loaded.owner);
    Ok(fill)
}

/// How often the first bytes of the memory stand on the disk.
fn readable(fill: u8) -> usize {
    let p0 = u128::from_ne_bytes(memory(fill)[64..80].try_into().unwrap());
    let p1 = u128::from_ne_bytes(memory(SPARSE)[64..80].try_into().unwrap());
    let p2 = u128::from_ne_bytes([fill; 16]);
    let disk = disk();
    if fill == 0 {
        let mut count = 0usize;
        let (chunks, _) = disk.data.as_chunks::<16>();
        for &c in chunks {
            let v = u128::from_ne_bytes(c);
            count += usize::from(v == p0) + usize::from(v == p1) + usize::from(v == p2);
        }
        return count;
    }
    let mut count = 0usize;
    for (word_idx, &word) in disk.dirty.iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let off = (word_idx * 64 + bit) * 4096;
            let end = (off + 4096).min(DISK_BYTES);
            let (chunks, _) = disk.data[off..end].as_chunks::<16>();
            for &c in chunks {
                let v = u128::from_ne_bytes(c);
                count += usize::from(v == p0) + usize::from(v == p1) + usize::from(v == p2);
            }
        }
    }
    count
}

use vm_snapshot_store::system::Missing;

#[test]
fn a_started_system_comes_back_after_a_power_off() {
    let _lock = boot();
    save("mine", 9).unwrap();
    assert_eq!(load_system(), Err(Missing::NoCopy));
    assert!(save_system(5));
    power_cut(|_, _| false);
    assert_eq!(load_system(), Ok(5));
    assert_eq!(readable(5), 0, "the memory is readable on the disk");
    assert!(readable(9) > 0, "the test does not find open memory");
    // A newer copy replaces the older one.
    assert!(save_system(2));
    power_cut(|_, _| false);
    assert_eq!((load_system(), load("mine")), (Ok(2), Some(9)));
    let system = entries()
        .into_iter()
        .find(|entry| entry.app_key == SYSTEM)
        .unwrap();
    assert!(
        system.byte_len < 5 * MIB as u64,
        "the empty memory takes {} bytes",
        system.byte_len
    );
    assert_eq!(system.vcpu_count, 2);
}

#[test]
fn a_copy_of_another_computer_or_a_damaged_one_never_starts() {
    let _lock = boot();
    assert!(save_system(1));
    store_key::set_computer(2);
    assert!(matches!(load_system(), Err(Missing::Useless(_))));
    store_key::set_computer(1);
    let place = START + entries()[0].offset;
    let (head, end) = (8192, entries()[0].byte_len);
    // The key, the list, and a byte in each chunk.
    for at in [60, 200, head + 5000, head + 2 * MIB as u64 + 9, end - 4096] {
        disk().edit((place + at) as usize, 1)[0] ^= 1;
        assert!(
            matches!(load_system(), Err(Missing::Useless(_))),
            "byte {at}"
        );
        disk().edit((place + at) as usize, 1)[0] ^= 1;
    }
    assert_eq!(load_system(), Ok(1));
    assert_eq!(
        mem::RAM
            .lock()
            .unwrap()
            .owned
            .values()
            .map(Vec::len)
            .sum::<usize>(),
        0,
        "a load keeps frames"
    );
}

#[test]
fn a_copy_for_another_state_reads_no_memory() {
    let _lock = boot();
    assert!(save_system(1));
    disk().read_bytes = 0;
    let loaded = wait(vm_snapshot_store::system::load(
        SYSTEM,
        async |_, _| Err(Missing::Unfit),
        || true,
    ));
    assert_eq!(loaded.err(), Some(Missing::Unfit));
    assert_eq!(disk().read_bytes, 0);
}

/// The program "mine" and the system 1. A full store has no free place behind them.
fn mine_and_system(has_space: bool) {
    let copies = || {
        save("mine", 9).unwrap();
        assert!(save_system(1));
    };
    match has_space {
        true => copies(),
        false => full_store_after(copies),
    }
}

#[test]
fn a_small_copy_of_a_system_takes_only_a_free_place() {
    let _lock = boot();
    full_store_after(|| {
        save("mine", 9).unwrap();
        assert!(save_system(1));
        start_copy("spare", 5, 4, true);
        while pass() {}
    });
    let save_small = |fill| {
        start_system_in(fill, true);
        while pass() {}
        save::is_saved(SYSTEM)
    };
    assert!(!save_small(2));
    assert_eq!(
        (load_system(), load("mine")),
        (Ok(1), Some(9)),
        "the save took the place of another copy"
    );
    assert!(
        vm_snapshot_store::is_prepared("spare"),
        "the save took the place of a prepared program"
    );
    assert!(forget("spare"));
    while pass() {}
    assert!(save_small(2));
    assert_eq!((load_system(), load("mine")), (Ok(2), Some(9)));
}

/// With a place for both the disk has a whole system at any time, also when a prepared program gives this place. A
/// new system in the place of the old one can leave none. The next save then brings it.
#[test]
fn a_power_cut_leaves_the_old_system_or_the_new_one() {
    let beside_a_prepared_program = || {
        full_store_after(|| {
            save("mine", 9).unwrap();
            assert!(save_system(1));
            start_copy("spare", 5, 4, true);
            while pass() {}
            assert!(vm_snapshot_store::is_prepared("spare"));
        });
    };
    let kinds: [(&str, &dyn Fn(), bool, _); 3] = [
        (
            "free space",
            &|| mine_and_system(true),
            true,
            vec![Some(1), Some(2)],
        ),
        (
            "the place of a prepared program",
            &beside_a_prepared_program,
            false,
            vec![Some(1), Some(2)],
        ),
        (
            "only the place of the old one",
            &|| mine_and_system(false),
            false,
            vec![None, Some(1), Some(2)],
        ),
    ];
    for (space, fill, opens_store, wanted) in kinds {
        let base_snap = {
            let _lock = boot();
            fill();
            capture_flushed_snapshot(opens_store)
        };
        let mut results = std::collections::BTreeSet::new();
        for passes in 0.. {
            let _lock = boot();
            restore_flushed_snapshot(&base_snap);
            start_system(2);
            let ended = (0..passes).any(|_| !pass());
            let pre = capture_pre_cut();
            let mut verified: Vec<(Vec<u64>, Option<u8>)> = Vec::with_capacity(4);
            for order in 0..4 {
                let kept = |i: usize, count: usize| match order {
                    0 => true,
                    1 => i + 1 == count,
                    2 => i.is_multiple_of(2),
                    _ => false,
                };
                let mask = kept_mask(pre.writes.len(), kept);
                if let Some(&(_, res)) = verified.iter().find(|(m, _)| *m == mask) {
                    results.insert(res);
                    continue;
                }
                apply_pre_cut(&pre, kept);
                let loaded = load_system();
                assert!(
                    matches!(loaded, Ok(1 | 2) | Err(Missing::NoCopy)),
                    "{passes} {order}: {loaded:?}"
                );
                assert!(!ended || loaded == Ok(2), "{passes} {order}: {loaded:?}");
                assert_eq!(load("mine"), Some(9), "{passes} {order}");
                let ok_val = loaded.ok();
                results.insert(ok_val);
                if loaded.is_err() {
                    assert!(
                        save_system(3) && load_system() == Ok(3),
                        "{passes} {order}: no save after a power cut"
                    );
                }
                verified.push((mask, ok_val));
            }
            if ended {
                break;
            }
        }
        assert_eq!(results.into_iter().collect::<Vec<_>>(), wanted, "{space}");
    }
}

#[test]
fn a_save_with_free_space_packs_the_memory_once() {
    // 1. Pure free space -> single-pass streaming (1x collect).
    // 2. Tight store with ample heap -> cached exact-size path avoids double-packing (1x collect).
    // 3. Tight store with low heap (<= 512 MiB reserve) -> OOM-safe fallback repacks (2x collect).
    for (has_space, heap_free, wanted) in [
        (true, 4usize << 30, 1),
        (false, 4usize << 30, 1),
        (false, 256usize << 20, 2),
    ] {
        let _lock = boot();
        mem::FREE.store(heap_free, Ordering::Relaxed);
        mine_and_system(has_space);
        let before = COLLECTED.load(Ordering::Relaxed);
        start_system(2);
        let mut done = vec![0];
        while pass() {
            done.extend(save::busy().first().map(|copy| copy.done_mib));
        }
        mem::FREE.store(4 << 30, Ordering::Relaxed);
        assert_eq!(
            COLLECTED.load(Ordering::Relaxed) - before,
            wanted,
            "space={has_space} heap_free={heap_free}"
        );
        assert!(done.is_sorted() && done.contains(&6), "{done:?}");
        assert_eq!(load_system(), Ok(2));
        assert_eq!(load("mine"), Some(9));
        assert_eq!(
            entries()
                .iter()
                .filter(|slot| slot.app_key == SYSTEM)
                .count(),
            1
        );
    }

    // 4. Store whose free space is occupied by a reproducible Prepared slot >= most_bytes:
    //    single-pass reserves by evicting only the Prepared slot, packs/collects once (even with
    //    low heap budget = 0!), preserves old SYSTEM across power cuts, and releases the unused
    //    compressed tail back to free space.
    {
        let _lock = boot();
        mem::FREE.store(256 << 20, Ordering::Relaxed);
        full_store_after(|| {
            save("mine", 9).unwrap();
            assert!(save_system(1));
            start_copy("spare", 5, 8, true);
            while pass() {}
            assert!(vm_snapshot_store::is_prepared("spare"));
        });
        let before = COLLECTED.load(Ordering::Relaxed);
        start_system(2);
        while pass() {}
        mem::FREE.store(4 << 30, Ordering::Relaxed);
        assert_eq!(
            COLLECTED.load(Ordering::Relaxed) - before,
            1,
            "prepared-backed single-pass must pack once even when cache budget is 0"
        );
        assert_eq!(load_system(), Ok(2));
        assert_eq!(load("mine"), Some(9));
        assert!(!vm_snapshot_store::is_prepared("spare"));
        // Unused tail of the 8 MiB single-pass reservation (SYSTEM compressed to 4 MiB) is now free
        // for a new prepared program without evicting `mine` or `SYSTEM`.
        start_copy("tail_fit", 6, 2, true);
        while pass() {}
        assert!(vm_snapshot_store::is_prepared("tail_fit"));
        assert_eq!(load("mine"), Some(9));
        assert_eq!(load_system(), Ok(2));
    }
}

/// The memory is the same in all saves. So equal bytes on the disk mean that a key came twice.
#[test]
fn a_save_that_starts_again_never_uses_its_key_again() {
    let _lock = boot();
    let mut passes = 0;
    loop {
        start_system(1);
        let ended = (0..passes).any(|_| !pass());
        if passes % 2 == 0 {
            save::cancel(SYSTEM);
        } else {
            power_cut(|i, _| i % 2 == 0);
        }
        start_system(1);
        while pass() {}
        assert_eq!(load_system(), Ok(1));
        if ended {
            break;
        }
        passes += 1;
    }
    let heads = std::mem::take(&mut disk().heads);
    let different: std::collections::HashSet<_> = heads.iter().collect();
    assert!(
        heads.len() > 9 * passes,
        "{} writes in {passes} rounds",
        heads.len()
    );
    assert_eq!(
        different.len(),
        heads.len(),
        "two saves have the same bytes on the disk"
    );
}

#[test]
fn a_kept_program_never_evicts_a_stored_system_even_during_a_load() {
    let base_snap = {
        let _lock = boot();
        assert!(save_system(1));
        capture_flushed_snapshot(true)
    };
    let mut passes = 0;
    loop {
        let _lock = boot();
        restore_flushed_snapshot(&base_snap);
        disk().read_ns = 3_000_000;
        // A kept program requesting the entire store must fail closed rather than evict SYSTEM.
        let mut load = Box::pin(vm_snapshot_store::system::load(
            SYSTEM,
            async |_, _| Ok(()),
            || false,
        ));
        let mut poll = || {
            load.as_mut()
                .poll(&mut std::task::Context::from_waker(std::task::Waker::noop()))
        };
        let mut early = (0..passes).any(|_| {
            disk().now += 1_000_000;
            poll().is_ready()
        });
        if !early {
            start_large("mine", 9, 30);
            loop {
                let answer = poll();
                if let std::task::Poll::Ready(answer) = answer {
                    let loaded = answer.expect("base container must remain readable");
                    let first = unsafe {
                        std::slice::from_raw_parts(loaded.frames[0] as *const u8, 2 * MIB)
                    };
                    assert!(first == System(1).wanted(0));
                    mem::release_all_sparse_guest_frames(loaded.owner);
                    early = true;
                    break;
                }
                pass();
            }
        }
        drop(load);
        while pass() {}
        assert_eq!(self::load("mine"), None);
        assert_eq!(load_system(), Ok(1));
        assert!(disk().removed.is_empty());
        if early && passes >= 4 {
            break;
        }
        passes += 1;
    }
}

#[test]
fn a_refused_system_leaves_no_block_on_the_disk() {
    let _lock = boot();
    save("mine", 9).unwrap();
    assert!(save_system(1) && save_system(2));
    start_system(3);
    for _ in 0..9 {
        pass();
    }
    vm_snapshot_store::wipe::set_rules(Rules::unknown().without_system(SYSTEM));
    // CranOS saves the system again with another key at the end of this work. A power cut must find the end too.
    while vm_snapshot_store::wipe::is_due() {
        assert!(pass());
    }
    let banks = [BANK_A, BANK_B].map(|at| {
        disk().flushed[at as usize..at as usize + 4096]
            .try_into()
            .unwrap()
    });
    assert!(
        !newest_store_index(&banks).wiping,
        "the disk still waits for the end"
    );
    while pass() {}
    assert_eq!(load_system(), Err(Missing::NoCopy));
    let program = START + entries()[0].offset;
    let end = program + entries()[0].byte_len;
    let disk_now = disk().data.clone();
    let others =
        (START + 2 * MIB as u64..START + CAPACITY as u64).filter(|at| !(program..end).contains(at));
    assert_eq!(entries().len(), 1);
    assert!(
        others.step_by(512).all(|at| disk_now[at as usize] == 0),
        "a block of the system is on the disk"
    );
    assert!(!save_system(4), "a refused system goes to the disk");
    assert_eq!(load("mine"), Some(9));
}

const PASSWORD: &str = "open sesame";

/// The computer starts again with all that is on the disk.
fn start_computer() {
    power_cut(|_, _| false);
    store_key::restart();
    let mut disk = disk();
    (disk.unreadable, disk.closed) = (0, Vec::new());
}

fn key_comes(key: &str) -> Result<(), String> {
    wait(vm_snapshot_store::key_comes(key))
}

/// The programs that started new without a key and the number of the unreadable copies, as the person read it.
fn told() -> (Vec<String>, usize) {
    let disk = disk();
    (disk.closed.clone(), disk.unreadable)
}

/// The bytes of all copies in the store.
fn copies_on_disk() -> Vec<u8> {
    disk().data[START as usize + 2 * MIB..].to_vec()
}

#[test]
fn a_password_closes_the_memory_of_a_program() {
    let _lock = boot();
    save("before", 7).unwrap();
    store_key::change("", PASSWORD);
    let open = readable(7);
    assert!(open > 0, "the test does not find open memory");
    save_large("mine", 9, 3).unwrap();
    save("sparse", SPARSE).unwrap();
    assert!(save_system(5));
    start_computer();
    assert_eq!(
        (readable(9), readable(SPARSE), readable(5)),
        (0, 0, 0),
        "the memory is readable on the disk"
    );
    // A wrong password opens nothing and changes nothing.
    let on_disk = disk().data.clone();
    assert!(!store_key::unlock("sesame"));
    for key in ["mine", "sparse"] {
        assert_eq!(
            key_comes(key),
            Err(cranos_runtime::user_message::MEMORY_LOCKED.into())
        );
    }
    assert!(
        vm_snapshot_store::may_have_slot("mine") && !vm_snapshot_store::may_have_slot("nothing")
    );
    // This copy is older than the password. A program without a copy waits for nothing.
    assert_eq!(
        (key_comes("before"), key_comes("nothing")),
        (Ok(()), Ok(()))
    );
    assert!(matches!(load_system(), Err(Missing::NotNow(_))));
    idle(20);
    assert!(
        cached().is_empty(),
        "the preparation after the start does not wait for the password"
    );
    assert!(disk().data == on_disk);
    assert!(store_key::unlock(PASSWORD));
    assert_eq!(key_comes("mine"), Ok(()));
    idle(20);
    let mut found = cached();
    found.sort_unstable();
    assert_eq!(
        found,
        [
            ("before".into(), 7),
            ("mine".into(), 9),
            ("sparse".into(), SPARSE)
        ]
    );
    assert_eq!(
        (load("mine"), load("sparse"), load("before")),
        (Some(9), Some(SPARSE), Some(7))
    );
    assert_eq!(load_system(), Ok(5));
    assert_eq!(load_all("mine").unwrap(), memory(9).repeat(3));
    save("before", 6).unwrap();
    assert_eq!((readable(6), load("before")), (0, Some(6)));
}

fn slot(key: &str) -> SnapshotStoreSlot {
    entries()
        .into_iter()
        .find(|slot| slot.app_key == key)
        .unwrap()
}

/// CranOS does all its work without a person.
fn all_closed(at: &str) {
    // None of `all_closed`'s callers inspect `cached()`; avoid throwaway prefetch reads/hashing
    // of existing copies while letting `step_prefetch()` advance `PREFETCH_DONE` so `close` and
    // `wipe` run their full encrypt/zero state machines.
    let saved_free = mem::FREE.swap(0, Ordering::Relaxed);
    for turn in 0.. {
        idle(1);
        if !pass()
            && vm_snapshot_store::close::open_copies() == Some(0)
            && !vm_snapshot_store::wipe::is_due()
        {
            mem::FREE.store(saved_free, Ordering::Relaxed);
            return;
        }
        if turn >= 1000 {
            mem::FREE.store(saved_free, Ordering::Relaxed);
            panic!("{at}: the work does not end");
        }
    }
}

/// No free block has memory after the work, also no encrypted one.
fn check_free_blocks(at: &str) {
    disk().flush();
    check_free_blocks_are_zero(at);
}

/// The drive has these programs from the time before the password. Each one has a different memory.
const EARLY: [(&str, u8, usize); 3] = [("early", 7, 3), ("sparse", SPARSE, 1), ("later", 8, 1)];

fn save_early() {
    static EARLY_SNAP: std::sync::OnceLock<DiskSnapshot> = std::sync::OnceLock::new();
    let can_cache = disk().dirty.iter().all(|&w| w == 0) && store_key::snapshot_files().is_empty();
    if can_cache {
        if let Some(snap) = EARLY_SNAP.get() {
            restore_flushed_snapshot(snap);
            return;
        }
        EARLY
            .iter()
            .for_each(|&(key, fill, chunks)| save_large(key, fill, chunks).unwrap());
        let _ = EARLY_SNAP.set(capture_flushed_snapshot(true));
    } else {
        EARLY
            .iter()
            .for_each(|&(key, fill, chunks)| save_large(key, fill, chunks).unwrap());
    }
}

/// The computer has older copies and gets a password. The work on them begins with the next pass.
fn first_password() {
    save_early();
    // No caller of `first_password` inspects `cached()`, and `vm_snapshot_host::get_snapshot`
    // always returns `None`; skip reading & hashing 10 MiB into dropped cache frames while still
    // completing `step_prefetch()` to set `PREFETCH_DONE`.
    let saved_free = mem::FREE.swap(0, Ordering::Relaxed);
    while !vm_snapshot_store::prefetch_is_done() {
        idle(1);
    }
    mem::FREE.store(saved_free, Ordering::Relaxed);
    store_key::change("", PASSWORD);
}

fn check_early(at: &str) {
    for (key, fill, chunks) in EARLY {
        let snapshot = wait(load_snapshot(key, Expected::default(), |_| true))
            .unwrap_or_else(|| panic!("{at}: {key} missing"));
        assert_eq!(
            snapshot.chunk_frames.len(),
            chunks,
            "{at}: {key} chunk count"
        );
        let expected = memory(fill);
        for &(_, frame) in &snapshot.chunk_frames {
            let bytes = unsafe { core::slice::from_raw_parts(frame as *const u8, 2 * MIB) };
            assert!(bytes == expected, "{at}: {key} content mismatch");
        }
    }
}

fn readable_early() -> usize {
    EARLY.iter().map(|&(_, fill, _)| readable(fill)).sum()
}

#[test]
fn the_first_password_also_closes_the_older_copies() {
    use cranos_runtime::linux_base::KEY;
    let _lock = boot();
    save(KEY, 4).unwrap();
    save_early();
    prepare("prepared", 5).unwrap();
    // Without a password nothing happens.
    idle(20);
    let before = disk().data.clone();
    while pass() {}
    assert!(disk().data == before && vm_snapshot_store::close::open_copies().is_none());
    let says = || vm_snapshot_store::close::progress().map(|(word, _)| word);
    assert_eq!(says(), None);
    let order = entries();
    store_key::change("", PASSWORD);
    assert_eq!(says(), Some("Working"));
    while vm_snapshot_store::close::open_copies().is_none() {
        idle(1);
        pass();
    }
    // The old places still have the memory.
    assert_eq!((says(), readable_early() > 0), (Some("Working"), true));
    all_closed("the first password");
    assert_eq!(says(), Some("Encrypted"));
    check_free_blocks("the first password");
    assert_eq!((readable_early(), readable(5)), (0, 0));
    check_early("the first password");
    let ages = |slots: &[SnapshotStoreSlot]| -> Vec<_> {
        slots
            .iter()
            .map(|s| (s.app_key.clone(), s.generation))
            .collect()
    };
    assert_eq!(
        ages(&entries()),
        ages(&order),
        "the work changes the age of a copy"
    );
    assert!(vm_snapshot_store::is_prepared("prepared") && !vm_snapshot_store::is_prepared("early"));
    // The common Linux loads before the password.
    assert!(readable(4) > 0);
    start_computer();
    assert_eq!(load(KEY), Some(4));
    assert!(store_key::unlock(PASSWORD));
    idle(20);
    let now = disk().data.clone();
    all_closed("the next start");
    assert!(disk().data == now, "the next start does the work again");
    check_early("the next start");
}

/// The main key of the programs lies open after a removal of the password. The next password has another key.
#[test]
fn a_new_password_also_closes_the_copies_with_a_key_that_lay_open() {
    let _lock = boot();
    store_key::change("", PASSWORD);
    save_early();
    store_key::change(PASSWORD, "");
    save("open", 3).unwrap();
    while pass() {}
    let key = |name: &str| {
        let at = START as usize + slot(name).offset as usize;
        cranos_runtime::sealed::key_id(&disk().data[at..at + 4096])
    };
    let old = key("early");
    assert!(old.is_some() && key("open").is_none());
    store_key::change("", "tomorrow");
    all_closed("the new password");
    check_free_blocks("the new password");
    let new = key("early");
    assert!(
        new.is_some() && new != old,
        "the copy still has the key that lay open"
    );
    assert!(EARLY.iter().all(|&(name, ..)| key(name) == new) && key("open") == new);
    start_computer();
    assert!(store_key::unlock("tomorrow"));
    check_early("the new password");
    assert_eq!((load("open"), readable(3)), (Some(3), 0));
}

/// Does the work until nothing is left to do now.
fn work(at: &str) {
    idle(30);
    for turn in 0.. {
        idle(1);
        if !pass() {
            return;
        }
        assert!(turn < 1000, "{at}: the work does not end");
    }
}

/// A save ends the work at each step, and it begins again. A key that closes two different texts would open both.
#[test]
fn a_new_try_to_close_an_older_copy_takes_another_key() {
    let _lock = boot();
    first_password();
    disk().heads.clear();
    for steps in 1.. {
        // A program closes and ends the work.
        start("mine", 9);
        while !save::busy().is_empty() {
            pass();
        }
        if !(0..steps).all(|_| pass()) {
            break;
        }
        assert!(steps < 1000, "the work does not end");
    }
    all_closed("many tries");
    let mut heads = std::mem::take(&mut disk().heads);
    // The wipe writes zeros.
    heads.retain(|head| *head != [0; 32]);
    let different: std::collections::HashSet<_> = heads.iter().collect();
    assert!(
        heads.len() > 2 * EARLY.len(),
        "no try reached the disk before the last one: {}",
        heads.len()
    );
    assert_eq!(
        different.len(),
        heads.len(),
        "two tries have the same bytes on the disk"
    );
    check_early("many tries");
}

#[test]
fn an_older_copy_without_a_free_place_waits_for_one() {
    let _lock = boot();
    full_store();
    store_key::change("", PASSWORD);
    work("the full store");
    assert_eq!(vm_snapshot_store::close::open_copies(), Some(2));
    assert!(vm_snapshot_store::status_json().contains("\"open_copies\":2"));
    assert_eq!(
        vm_snapshot_store::close::progress().unwrap().0,
        "Not encrypted"
    );
    assert!(readable(1) > 0 && readable(2) > 0);
    assert_eq!((load("old"), load("other")), (Some(1), Some(2)));
    let before = disk().data.clone();
    work("the full store again");
    assert!(disk().data == before, "the work has no end without a place");
    assert!(forget("filler"));
    all_closed("the free place");
    assert_eq!(
        (readable(1), readable(2), load("old"), load("other")),
        (0, 0, Some(1), Some(2))
    );
}

/// CranOS makes a prepared program again, so its copy can leave.
#[test]
fn a_prepared_program_gives_its_place_to_an_older_copy() {
    let _lock = boot();
    save("old", 1).unwrap();
    full_store_after(|| prepare("prepared", 5).unwrap());
    store_key::change("", PASSWORD);
    all_closed("the store with a prepared program");
    assert_eq!((load("old"), load("prepared")), (Some(1), None));
    assert_eq!((readable(1), readable(5)), (0, 0));
    drop(_lock);
    // It also goes when it is the older copy itself.
    let _lock = boot();
    full_store_after(|| prepare("prepared", 5).unwrap());
    store_key::change("", PASSWORD);
    all_closed("the store with only a prepared program");
    assert_eq!((load("prepared"), readable(5)), (None, 0));
}

#[test]
fn a_person_goes_before_the_older_copies() {
    for steps in (0..).step_by(13) {
        let _lock = boot();
        first_password();
        let running = (0..steps).all(|_| pass());
        let at = format!("after {steps} steps");
        // A program starts while its copy moves. The work goes on beside it.
        let mut start = begin_start("early");
        let writes = disk().writes;
        let found = loop {
            if let Some(memory) = start.pass() {
                break memory;
            }
            (0..20).for_each(|_| _ = pass());
        };
        assert_eq!(found, Some(7), "{at}");
        assert!(
            disk().writes <= writes + 1,
            "{at}: the program shares the disk with the older copies"
        );
        (0..steps % 7).for_each(|_| _ = pass());
        // It uses up its copy. Another one closes.
        assert!(forget("early"));
        save("later", 6).unwrap();
        all_closed(&at);
        assert_eq!(
            (load("early"), load("later"), load("sparse")),
            (None, Some(6), Some(SPARSE)),
            "{at}"
        );
        assert_eq!((readable_early(), readable(6)), (0, 0), "{at}");
        if !running {
            assert!(steps > 40, "the work ends before its middle");
            break;
        }
        assert!(steps < 1000, "the work does not end");
    }
}

#[test]
fn a_damaged_older_copy_stays_and_stops_nothing() {
    let _lock = boot();
    save_early();
    let at = START as usize + slot("early").offset as usize;
    let hit = (at + 4096..).find(|&at| disk().data[at] == 7).unwrap();
    disk().edit(hit, 1)[0] = 8;
    disk().flush();
    store_key::change("", PASSWORD);
    work("a damaged copy");
    assert_eq!(vm_snapshot_store::close::open_copies(), Some(1));
    assert_eq!(
        (load("early"), load("later"), load("sparse")),
        (None, Some(8), Some(SPARSE))
    );
    assert_eq!((readable(8), readable(SPARSE)), (0, 0));
    // A change of the store does not bring a new look at the whole copy.
    let read = disk().read_bytes;
    save("mine", 9).unwrap();
    work("a damaged copy again");
    assert!(
        disk().read_bytes - read < MIB,
        "CranOS reads the damaged copy again and again"
    );
    save("early", 6).unwrap();
    all_closed("a new copy");
    assert_eq!(readable_early(), 0);
}

#[test]
fn a_disk_that_takes_no_write_keeps_the_older_copies() {
    for steps in (0..60).step_by(6) {
        let _lock = boot();
        first_password();
        (0..steps).for_each(|_| _ = pass());
        let now = disk().writes;
        disk().failing_write = now;
        work("a write fails");
        // Settings must not say that CranOS works on it.
        let says = vm_snapshot_store::close::progress().map(|(word, _)| word);
        assert_eq!(says, Some("Not finished"), "{steps}");
        power_cut(|_, _| true);
        store_key::restart();
        disk().failing_write = usize::MAX;
        assert!(store_key::unlock(PASSWORD));
        check_early("a write failed");
        all_closed("the next start");
        assert_eq!(readable_early(), 0);
        check_early("the next start");
    }
}

/// The older copies are closed, but the disk takes no zeros.
#[test]
fn settings_say_that_the_old_places_keep_their_memory() {
    let _lock = boot();
    first_password();
    let says = || vm_snapshot_store::close::progress().unwrap();
    while vm_snapshot_store::close::open_copies() != Some(0) {
        idle(1);
        pass();
    }
    assert!(says().0 == "Working" && says().1.contains("overwrites"));
    let writes = disk().writes;
    disk().failing_write = writes;
    work("the disk takes no zeros");
    assert!(says().0 == "Not finished" && says().1.contains("overwrite the old places"));
    power_cut(|_, _| true);
    store_key::restart();
    // Each start of CranOS reads the rules again.
    vm_snapshot_store::wipe::set_rules(cranos_runtime::kept_memory::Rules::unknown());
    disk().failing_write = usize::MAX;
    assert!(store_key::unlock(PASSWORD));
    work("the next start");
    assert_eq!((says().0, readable_early()), ("Encrypted", 0));
}

/// The store can close for a moment and open again. This is no fault, so the work begins again.
#[test]
fn a_store_that_opens_again_does_not_end_the_work() {
    use cranos_runtime::sealed::PREFIX;
    let opens_again = |steps, by_a_start: bool, in_a_wipe: bool| {
        // A wipe ends after fewer faults.
        for _ in 0..4 {
            let saved_free = mem::FREE.swap(0, Ordering::Relaxed);
            while !vm_snapshot_store::prefetch_is_done()
                || in_a_wipe && vm_snapshot_store::close::open_copies().is_none()
            {
                idle(1);
                pass();
            }
            mem::FREE.store(saved_free, Ordering::Relaxed);
            (0..steps).for_each(|_| _ = pass());
            disk().resets += 1;
            let mut opened = std::pin::pin!(vm_snapshot_store::opened());
            let mut context = std::task::Context::from_waker(std::task::Waker::noop());
            while by_a_start && opened.as_mut().poll(&mut context).is_pending() {
                disk().now += 1_000_000;
                nvme::background::poll();
            }
            pass();
        }
    };
    for (steps, by_a_start) in (1..60)
        .step_by(8)
        .flat_map(|steps| [(steps, false), (steps, true)])
    {
        let _lock = boot();
        first_password();
        opens_again(steps, by_a_start, false);
        opens_again(steps, by_a_start, true);
        all_closed("a store that opened again");
        assert_eq!((readable_early(), entries().len()), (0, 3), "{steps}");
        check_early("a store that opened again");
        // A wipe that lost its store does not stop the later work on the heads.
        let place = START as usize + slot("later").offset as usize;
        assert!(vm_snapshot_store::delete_slot("later"));
        work("the head");
        assert!(
            disk().flushed[place..place + PREFIX] == [0; PREFIX],
            "{steps}: the head stays"
        );
    }
}

/// The growth closes the store. It waits for the open copies, the zeros and the heads of removed copies.
#[test]
fn a_small_store_grows_after_the_work_of_the_password() {
    use cranos_runtime::sealed::PREFIX;
    for steps in (0..40).step_by(4) {
        let _lock = boot();
        small_store(2 << 10);
        first_password();
        // The time for the growth comes in the middle of the work.
        disk().now += 61_000_000_000;
        (0..steps).for_each(|_| _ = pass());
        disk().now += 61_000_000_000;
        let is_closed = || {
            vm_snapshot_store::close::open_copies() == Some(0) && !vm_snapshot_store::wipe::is_due()
        };
        while !is_closed() {
            assert_eq!(
                disk().svc_writes,
                0,
                "{steps}: the growth comes before the work"
            );
            step_prefetch();
            pass();
        }
        assert_eq!((readable_early(), svc_mib()), (0, 64), "{steps}");
        // A person quits a program at the same time.
        let place = START as usize + slot("later").offset as usize;
        assert!(vm_snapshot_store::delete_slot("later"));
        disk().now += 2_000_000_000;
        while svc_mib() == 64 {
            step_prefetch();
            pass();
        }
        assert!(
            disk().flushed[place..place + PREFIX] == [0; PREFIX],
            "{steps}: the head stays"
        );
        rest(75);
        assert_eq!(svc_mib(), (2048 - 64 - 819 + 64) / 2);
        assert_eq!(vm_snapshot_store::close::open_copies(), Some(0));
        assert_eq!(load_all("early").unwrap(), memory(7).repeat(3));
    }
}

/// A program closes and another one leaves while the store is closed for a piece of the growth.
#[test]
fn a_save_and_a_removal_wait_for_the_piece_of_the_growth() {
    use cranos_runtime::sealed::PREFIX;
    for (saves, removes) in [(true, false), (false, true), (true, true)] {
        let _lock = boot();
        small_store(2 << 10);
        store_key::change("", PASSWORD);
        all_closed("an empty store");
        save("early", 7).unwrap();
        save("later", 8).unwrap();
        let place = START as usize + slot("later").offset as usize;
        disk().now += 61_000_000_000;
        while disk().svc_writes < 10 {
            step_prefetch();
            pass();
        }
        assert_eq!(disk().claims, 0);
        if saves {
            start("mine", 9);
        }
        if removes {
            vm_snapshot_store::delete_slot("later");
        }
        let mut passes = 0;
        while pass() || disk().claims == 0 {
            passes += 1;
            assert!(
                passes < 20_000,
                "{saves} {removes}: the store does not open"
            );
        }
        rest(1);
        assert_eq!(load("mine"), saves.then_some(9), "{removes}");
        assert_eq!(load("later"), (!removes).then_some(8), "{saves}");
        let is_reused = saves && START as usize + slot("mine").offset as usize == place;
        assert!(
            !removes || is_reused || disk().flushed[place..place + PREFIX] == [0; PREFIX],
            "{saves}: the head stays"
        );
        assert_eq!(load("early"), Some(7));
    }
}

#[test]
fn a_removal_of_the_password_ends_the_work() {
    for steps in (0..60).step_by(6) {
        let _lock = boot();
        first_password();
        (0..steps).for_each(|_| _ = pass());
        store_key::change(PASSWORD, "");
        work("the removal");
        check_early("the removal");
        assert_eq!(vm_snapshot_store::close::open_copies(), None);
        store_key::change("", "tomorrow");
        all_closed("the new password");
        check_early("the new password");
        assert_eq!(readable_early(), 0);
    }
}

/// The head of a copy has its key. Without the head nobody opens the rest, also with the password.
#[test]
fn a_copy_that_leaves_the_store_loses_its_head() {
    let _lock = boot();
    store_key::change("", PASSWORD);
    all_closed("an empty store");
    save("mine", 9).unwrap();
    save("other", 8).unwrap();
    let place = |key| START as usize + slot(key).offset as usize;
    let is_empty = |at: usize| disk().flushed[at..at + 4096] == [0; 4096];
    let (mine, other) = (place("mine"), place("other"));
    assert!(!is_empty(mine) && !is_empty(other));
    // The next close takes another place, and a person quits the other program.
    save("mine", 7).unwrap();
    assert!(vm_snapshot_store::delete_slot("other"));
    while !is_empty(other) {
        assert!(holds_eject(true), "a power-off does not wait for the heads");
        pass();
    }
    work("the heads");
    assert!(!holds_eject(true));
    assert!(
        place("mine") == other || is_empty(other),
        "the head of a removed copy is on the disk"
    );
    assert!(
        place("mine") == mine || is_empty(mine),
        "the head of a replaced copy is on the disk"
    );
    start_computer();
    assert!(store_key::unlock(PASSWORD));
    assert_eq!((load("mine"), load("other")), (Some(7), None));
}

/// The passes of the main loop until nothing holds the restart. `None`: it waits for ever.
fn passes_until_the_restart() -> Option<usize> {
    disk().svc_last_eject = true;
    let passes = (0..1000).find(|_| {
        let holds = holds_eject(true);
        pass();
        !holds
    });
    disk().svc_last_eject = false;
    passes
}

/// The end of a session quits a program or saves it at another place. The restart waits for the old heads.
#[test]
fn a_restart_ends_after_copies_left_the_store() {
    for has_password in [false, true] {
        let ends: [(&str, fn()); 3] = [
            ("one program quits", || assert!(delete_slot("mine"))),
            ("two programs quit", || {
                assert!(delete_slot("mine") && delete_slot("other"))
            }),
            ("a program saves again", || start("mine", 7)),
        ];
        for (name, end) in ends {
            let _lock = boot();
            if has_password {
                store_key::change("", PASSWORD);
                all_closed("an empty store");
            }
            save("mine", 9).unwrap();
            save("other", 8).unwrap();
            work("before the end");
            let old = entries();
            end();
            let passes = passes_until_the_restart();
            assert!(
                passes.is_some(),
                "{name}, password: {has_password}: the restart waits for ever"
            );
            let now = entries_in(&disk().flushed);
            assert_eq!(
                now.iter().map(|slot| &slot.app_key).collect::<Vec<_>>(),
                entries()
                    .iter()
                    .map(|slot| &slot.app_key)
                    .collect::<Vec<_>>()
            );
            for slot in old
                .iter()
                .filter(|slot| now.iter().all(|new| new.offset != slot.offset))
            {
                let at = START as usize + slot.offset as usize;
                assert!(
                    disk().flushed[at..at + 4096] == [0; 4096],
                    "{name}: the head of a removed copy stays"
                );
            }
        }
    }
}

/// The computer restarts in the middle of the work after the first password. The rest comes in the next boot.
#[test]
fn a_restart_during_the_work_of_the_password_leaves_no_open_memory() {
    for steps in (0..360).step_by(24) {
        for quits in [false, true] {
            let _lock = boot();
            first_password();
            (0..steps).for_each(|_| _ = pass());
            assert!(!quits || delete_slot("later"));
            let at = format!("a restart after {steps} steps, a program quits: {quits}");
            let passes =
                passes_until_the_restart().unwrap_or_else(|| panic!("{at}: it never comes"));
            assert!(passes < 20, "{at}: it waits for the long work");
            start_computer();
            assert!(store_key::unlock(PASSWORD));
            all_closed(&at);
            assert_eq!(readable_early(), 0, "{at}");
            check_free_blocks(&at);
            assert_eq!(
                (load("early"), load("later")),
                (Some(7), (!quits).then_some(8)),
                "{at}"
            );
        }
    }
}

/// The passes after which this work waits for a write of the index. One pass later it waits for the flush.
fn index_writes(begin: fn()) -> Vec<usize> {
    let _lock = boot();
    begin();
    let mut found = Vec::new();
    for passes in 1.. {
        if !pass() {
            break;
        }
        if matches!(&disk().in_flight, Some(Some(parts)) if parts.iter().any(|part| part.0 <= BANK_B))
        {
            found.push(passes);
        }
    }
    found
}

/// The disk refuses the zeros, or the person does not wait for them. The restart comes in both cases.
#[test]
fn a_restart_does_not_need_the_zeros() {
    for clicks in [false, true] {
        let _lock = boot();
        save("mine", 9).unwrap();
        assert!(delete_slot("mine"));
        while save::holds(true) != [Hold::OldMemory] {
            pass();
        }
        let writes = disk().writes;
        if clicks {
            save::abandon();
            assert!(
                save::holds(true).is_empty(),
                "the click does not end the wait"
            );
        } else {
            disk().failing_write = writes;
        }
        assert!(
            passes_until_the_restart().is_some(),
            "the restart waits for ever"
        );
        assert!(!clicks || disk().writes == writes);
    }
}

/// Such a work has the turn for the index while it waits. A removal comes at that moment.
#[test]
fn a_removal_ends_during_each_write_of_the_index() {
    let works: [(&str, fn()); 3] = [
        ("the older copies close", first_password),
        ("the head of another copy goes away", || {
            save_early();
            assert!(delete_slot("early"));
        }),
        ("a wipe", || {
            save_early();
            switch(&[("early", false), ("sparse", true), ("later", true)]);
        }),
    ];
    let mut waits = Vec::new();
    for (name, begin) in works {
        let writes = index_writes(begin);
        assert!(
            !writes.is_empty(),
            "{name}: the test finds no write of the index"
        );
        for passes in writes.into_iter().flat_map(|passes| [passes, passes + 1]) {
            let _lock = boot();
            begin();
            (0..passes).for_each(|_| _ = pass());
            assert!(delete_slot("later"));
            if !(0..1000).any(|_| !pass()) {
                waits.push((name, passes));
            }
        }
    }
    assert!(
        waits.is_empty(),
        "the removal waits for ever after so many passes: {waits:?}"
    );
}

/// The work on the older copies stands still while a program reads its memory.
#[test]
fn a_removal_during_a_load_ends_after_it() {
    for steps in 0..8 {
        let _lock = boot();
        first_password();
        (0..steps).for_each(|_| _ = pass());
        disk().read_ns = 100_000_000;
        let mut load = begin_start("early");
        assert!(load.pass().is_none());
        assert!(delete_slot("later"));
        (0..200).for_each(|_| _ = pass());
        let memory = (0..1000).find_map(|_| {
            pass();
            load.pass()
        });
        assert_eq!(memory, Some(Some(7)), "after {steps} steps");
        assert!(
            (0..1000).any(|_| !pass()),
            "the removal waits for ever after {steps} steps"
        );
    }
}

#[test]
fn a_power_cut_while_older_copies_close_loses_none() {
    type LossProbe<'a> = (&'a str, fn(usize, usize) -> bool);
    let lost: [LossProbe<'_>; 3] = [
        ("no write", |_, _| false),
        ("all writes", |_, _| true),
        ("the last write", |i, len| i + 1 == len),
    ];
    for (begin, (name, kept)) in lost.into_iter().enumerate() {
        let mut steps = 1 + 3 * begin;
        loop {
            let _lock = boot();
            first_password();
            let running = (0..steps).all(|_| pass());
            // The wipe after the last copy has many equal steps.
            let next = steps
                + if vm_snapshot_store::close::open_copies().is_some() {
                    60
                } else {
                    11
                };
            let at = format!("{name} after {steps} steps");
            power_cut(kept);
            store_key::restart();
            assert!(store_key::unlock(PASSWORD));
            check_early(&at);
            let writes_before = disk().writes;
            all_closed(&at);
            assert_eq!(readable_early(), 0, "{at}");
            check_free_blocks(&at);
            if disk().writes != writes_before {
                check_early(&at);
            }
            if !running {
                assert!(steps > 40, "the work ends before its middle");
                break;
            }
            assert!(steps < 1000, "the work does not end");
            steps = next;
        }
    }
}

/// A program that starts with CranOS asks before the first answer of the disk.
#[test]
fn a_disk_without_an_answer_can_have_the_memory_of_each_program() {
    let _lock = boot();
    save("mine", 1).unwrap();
    restart();
    assert!(vm_snapshot_store::may_have_slot("nothing"));
    idle(20);
    assert!(
        vm_snapshot_store::may_have_slot("mine") && !vm_snapshot_store::may_have_slot("nothing")
    );
}

#[test]
fn the_common_linux_needs_no_password() {
    use cranos_runtime::linux_base::KEY;
    let _lock = boot();
    store_key::change("", PASSWORD);
    save(KEY, 4).unwrap();
    start_computer();
    assert_eq!(load(KEY), Some(4));
    // Before the unlock CranOS can also make it again. A program of a person goes nowhere.
    save(KEY, 3).unwrap();
    assert_eq!(load(KEY), Some(3));
    assert!(
        save("mine", 9).is_err(),
        "a program reached the disk without a key"
    );
    assert_eq!(readable(9), 0);
}

#[test]
fn a_start_after_the_unlock_waits_for_the_second_calculation() {
    let _lock = boot();
    store_key::change("", PASSWORD);
    save("mine", 9).unwrap();
    start_computer();
    store_key::unlock_slowly(PASSWORD);
    let mut comes = Box::pin(vm_snapshot_store::key_comes("mine"));
    let mut poll = || {
        pass();
        comes
            .as_mut()
            .poll(&mut std::task::Context::from_waker(std::task::Waker::noop()))
    };
    assert!((0..50).all(|_| poll().is_pending()));
    // A program that closes now waits too.
    start("other", 2);
    assert!((0..50).all(|_| poll().is_pending()) && !save::is_saved("other"));
    store_key::works();
    assert!((0..50).any(|_| poll() == std::task::Poll::Ready(Ok(()))));
    assert_eq!(load("mine"), Some(9));
    while pass() {}
    assert_eq!((load("other"), readable(2)), (Some(2), 0));
}

#[test]
fn the_memory_stays_after_a_change_and_a_removal_of_the_password() {
    let _lock = boot();
    store_key::change("", PASSWORD);
    save("mine", 9).unwrap();
    let on_disk = copies_on_disk();
    store_key::change(PASSWORD, "tomorrow");
    start_computer();
    assert!(!store_key::unlock(PASSWORD) && store_key::unlock("tomorrow"));
    assert_eq!(load("mine"), Some(9));
    store_key::change("tomorrow", "");
    start_computer();
    assert_eq!((key_comes("mine"), load("mine")), (Ok(()), Some(9)));
    assert!(
        copies_on_disk() == on_disk,
        "a change of the password wrote a copy again"
    );
    // Without a password the next copy lies open, as before.
    save("mine", 8).unwrap();
    assert!(readable(8) > 0 && load("mine") == Some(8));
}

/// The files with the keys are gone. The memory stays on the disk, because the files can come back.
#[test]
fn a_missing_key_leaves_the_memory_on_the_disk() {
    let _lock = boot();
    store_key::change("", PASSWORD);
    save("old", 1).unwrap();
    prepare("ready", 4).unwrap();
    // The rest of the store has the memory of another person.
    full_store_after(|| save("other", 2).unwrap());
    let place = |key: &str| entries().into_iter().find(|entry| entry.app_key == key);
    let bytes = |entry: &SnapshotStoreSlot| {
        let at = (START + entry.offset) as usize;
        disk().data[at..at + entry.byte_len as usize].to_vec()
    };
    let (old, other) = (place("old").unwrap(), place("other").unwrap());
    let before = (bytes(&old), bytes(&other));
    let mut files = Vec::new();
    store_key::exchange_files(&mut files);
    start_computer();
    assert!(store_key::unlock(PASSWORD));
    // The program does not start before the answer of the person. No password can help.
    assert_eq!(
        key_comes("old"),
        Err(cranos_runtime::user_message::MEMORY_NO_KEY.into())
    );
    while pass() {}
    assert_eq!(
        without_key(),
        [("old".to_string(), false), ("other".into(), false)]
    );
    assert_eq!((load("old"), told()), (None, (vec!["old".to_string()], 0)));
    // Nothing takes the place of the memory, also not the next memory of the same program.
    for (key, chunks) in [("old", 1), ("new", 1), ("large", 9), ("big", 40)] {
        // The entry of the test that fills the store may leave.
        assert_eq!(
            save_large(key, 3, chunks).is_ok(),
            key == "new" || key == "large",
            "{key}"
        );
    }
    assert!(prepare("other", 5).is_err());
    wait(vm_snapshot_store::look_now());
    let version = SnapshotImage {
        size: 1,
        superblock_sha256: [1; 32],
    }
    .version();
    assert!(!vm_snapshot_store::can_prepare("old", version + 1));
    assert_eq!(
        (place("old"), place("other")),
        (Some(old.clone()), Some(other.clone()))
    );
    assert!((bytes(&old), bytes(&other)) == before);
    // CranOS prepares a program again and keeps no place for the useless copy.
    assert_eq!(place("ready"), None);
    // The file comes back.
    store_key::exchange_files(&mut files);
    start_computer();
    assert!(store_key::unlock(PASSWORD));
    assert_eq!((load("old"), load("other")), (Some(1), Some(2)));
    // The person quits the program. This is the only way that takes the memory away.
    store_key::exchange_files(&mut files);
    start_computer();
    assert!(store_key::unlock(PASSWORD));
    wait(vm_snapshot_store::look_now());
    delete_slot("old");
    while pass() {}
    assert_eq!(place("old"), None);
    save("old", 3).unwrap();
    assert_eq!(load("old"), Some(3));
}

/// The programs in the question of the desktop. The second value says that a password from before can help.
fn without_key() -> Vec<(String, bool)> {
    vm_snapshot_store::without_key().expect("CranOS does not know the copies")
}

/// Two programs closed behind the password. Somebody removes it with another system. `present`: the next password.
fn old_password(present: &str) {
    store_key::change("", PASSWORD);
    save("mine", 9).unwrap();
    save("other", 8).unwrap();
    prepare("ready", 4).unwrap();
    store_key::remove_lock();
    start_again("");
    if !present.is_empty() {
        store_key::change("", present);
    }
    save("new", 7).unwrap();
    while pass() {}
}

fn start_again(present: &str) {
    start_computer();
    if !present.is_empty() {
        // The question waits for the keys of the present password, also with an open store.
        idle(5);
        assert!(status_json().contains(r#""mounted":true"#));
        assert_eq!(vm_snapshot_store::without_key(), None);
        assert!(store_key::unlock(present));
    }
    idle(30);
    while pass() {}
}

#[test]
fn a_password_from_before_brings_the_programs_back() {
    use cranos_runtime::user_message::MEMORY_NO_KEY;
    for present in ["", "tomorrow"] {
        let _lock = boot();
        old_password(present);
        let both = [("mine".to_string(), true), ("other".into(), true)];
        // No answer is "Later". The question comes again after the next start of the computer, with the same copies.
        for _ in 0..2 {
            assert_eq!(without_key(), both, "{present}");
            assert_eq!(
                (key_comes("mine"), key_comes("new")),
                (Err(MEMORY_NO_KEY.into()), Ok(()))
            );
            assert_eq!((load("mine"), load("new")), (None, Some(7)));
            // CranOS prepares a program again without a question.
            assert_eq!((key_comes("ready"), load("ready")), (Ok(()), None));
            start_again(present);
        }
        let before = disk().data.clone();
        assert!(!store_key::type_old("wrong"));
        while pass() {}
        assert!(
            without_key() == both && disk().data == before,
            "a wrong password changes something"
        );
        assert!(store_key::type_old(PASSWORD));
        // The next start of a program finds its key at once.
        assert_eq!((key_comes("mine"), load("mine")), (Ok(()), Some(9)));
        while pass() {}
        assert_eq!(without_key(), []);
        if !present.is_empty() {
            all_closed("after the password from before");
        }
        for _ in 0..2 {
            assert_eq!(
                (load("mine"), load("other"), load("new")),
                (Some(9), Some(8), Some(7)),
                "{present}"
            );
            assert!(present.is_empty() || (readable(9), readable(8), readable(7)) == (0, 0, 0));
            start_again(present);
        }
    }
}

#[test]
fn one_failed_read_does_not_hide_a_copy_without_a_key() {
    let _lock = boot();
    old_password("");
    let both = without_key();
    for before in 0.. {
        start_computer();
        disk().broken = vec![START + slot("mine").offset];
        disk().broken_once = Some(before);
        idle(30);
        while pass() {}
        assert_eq!(without_key(), both, "{before}");
        if !disk().broken.is_empty() {
            assert!(before > 0, "nobody read the copy");
            break;
        }
    }
}

/// The start of a program can still look at the copies when their key comes.
#[test]
fn the_question_names_no_copy_whose_key_came_during_the_look() {
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    for turns in 0..1000 {
        let _lock = boot();
        old_password("");
        start_computer();
        idle(30);
        let mut look = std::pin::pin!(vm_snapshot_store::look_now());
        let mut is_done = false;
        for _ in 0..=turns {
            nvme::background::poll();
            is_done = is_done || look.as_mut().poll(&mut context).is_ready();
            disk().now += 20_000;
        }
        assert!(store_key::type_old(PASSWORD));
        while !is_done && look.as_mut().poll(&mut context).is_pending() {
            nvme::background::poll();
            disk().now += 20_000;
        }
        while pass() {}
        assert_eq!(without_key(), [], "{turns}");
        assert_eq!((load("mine"), load("other")), (Some(9), Some(8)));
        if is_done {
            assert!(turns > 1, "the look needs no disk");
            return;
        }
    }
    panic!("the look has no end");
}

/// With a password the copies also get its main key, so nobody needs the key from before any more.
#[test]
fn copies_from_before_get_the_key_of_the_present_password() {
    let _lock = boot();
    old_password("tomorrow");
    let key = |name: &str| {
        let at = START as usize + slot(name).offset as usize;
        cranos_runtime::sealed::key_id(&disk().data[at..at + 4096])
    };
    let (old, new) = (key("mine"), key("new"));
    assert!(old.is_some() && old != new);
    assert!(store_key::type_old(PASSWORD));
    all_closed("after the password from before");
    assert_eq!((key("mine"), key("other"), key("new")), (new, new, new));
    // The next close of the program replaces its copy again.
    save("mine", 5).unwrap();
    assert_eq!(load("mine"), Some(5));
}

/// A click can come before CranOS looked at the copies.
#[test]
fn a_prepared_program_without_its_key_starts_at_once() {
    let _lock = boot();
    store_key::change("", PASSWORD);
    prepare("ready", 4).unwrap();
    store_key::remove_lock();
    start_computer();
    assert_eq!(key_comes("ready"), Ok(()));
    assert!(
        vm_snapshot_store::is_prepared("ready"),
        "CranOS looked at the copies before the click"
    );
    assert_eq!(load("ready"), None);
}

#[test]
fn a_deletion_takes_the_copies_and_the_door_away() {
    for present in ["", "tomorrow"] {
        for is_cut in [true, false] {
            let _lock = boot();
            old_password(present);
            let place = |name: &str| START as usize + slot(name).offset as usize;
            let places = [place("mine"), place("other")];
            for name in ["mine", "other"] {
                assert!(delete_slot(name));
            }
            // The question goes away at once.
            assert_eq!(without_key(), []);
            while pass() {}
            for at in places {
                assert_eq!(
                    disk().flushed[at..at + 4096],
                    [0; 4096],
                    "the head of a deleted copy is on the disk"
                );
            }
            // The power fails here, or CranOS also removes the door of the older password.
            if is_cut {
                power_cut(|_, _| false);
            } else {
                assert!(store_key::forget_old());
            }
            start_again(present);
            assert_eq!(without_key(), [], "{present}");
            for name in ["mine", "other"] {
                assert_eq!((key_comes(name), load(name)), (Ok(()), None));
            }
            assert_eq!(load("new"), Some(7));
            // The door without a copy hurts nobody, and the next deletion takes it away.
            assert_eq!(store_key::forget_old(), is_cut);
            assert!(!store_key::type_old(PASSWORD));
            save("mine", 6).unwrap();
            assert_eq!((load("mine"), load("new")), (Some(6), Some(7)));
        }
    }
}

/// The disk does not give the start of one copy. This copy can still need the password from before.
#[test]
fn a_deletion_leaves_the_door_for_a_copy_that_nobody_can_read_now() {
    let _lock = boot();
    old_password("");
    start_computer();
    disk().broken = vec![START + slot("mine").offset];
    idle(30);
    while pass() {}
    assert_eq!(without_key(), [("other".to_string(), true)]);
    assert!(delete_slot("other"));
    while pass() {}
    assert!(!store_key::forget_old());
    disk().broken.clear();
    start_again("");
    assert_eq!(without_key(), [("mine".to_string(), true)]);
    assert!(store_key::type_old(PASSWORD));
    assert_eq!(load("mine"), Some(9));
}

/// The person starts one program new. The other one waits for its password.
#[test]
fn one_program_starts_new_and_the_other_one_stays() {
    let _lock = boot();
    old_password("tomorrow");
    assert!(delete_slot("mine"));
    assert!(
        !store_key::forget_old(),
        "the other program needs the password from before"
    );
    assert_eq!(
        (key_comes("mine"), without_key()),
        (Ok(()), vec![("other".to_string(), true)])
    );
    save("mine", 6).unwrap();
    while pass() {}
    assert!(store_key::type_old(PASSWORD));
    while pass() {}
    assert_eq!((load("mine"), load("other")), (Some(6), Some(8)));
}

#[test]
fn a_disk_that_does_not_give_the_key_ends_the_start() {
    use cranos_runtime::user_message::{KEY_UNREADABLE, MEMORY_LOCKED};
    let _lock = boot();
    store_key::change("", PASSWORD);
    save("mine", 9).unwrap();
    prepare("ready", 4).unwrap();
    store_key::set_unreadable(true);
    start_computer();
    assert!(store_key::unlock(PASSWORD));
    assert_eq!(key_comes("mine"), Err(KEY_UNREADABLE.into()));
    // Nothing leaves the store in this time.
    wait(vm_snapshot_store::look_now());
    assert!(save("other", 2).is_err() && prepare("ready", 5).is_err());
    assert_eq!(entries().len(), 2);
    store_key::set_unreadable(false);
    // The next try finds the file, and the key needs the password.
    assert_eq!(key_comes("mine"), Err(MEMORY_LOCKED.into()));
    assert!(store_key::unlock(PASSWORD));
    assert_eq!(
        (key_comes("mine"), load("mine"), load("ready")),
        (Ok(()), Some(9), Some(4))
    );
}

#[test]
fn a_damaged_closed_copy_does_not_continue() {
    let _lock = boot();
    store_key::change("", PASSWORD);
    save_large("mine", 9, 3).unwrap();
    save("other", 2).unwrap();
    let entry = entries()
        .into_iter()
        .find(|entry| entry.app_key == "mine")
        .unwrap();
    let place = START + entry.offset;
    // The number of the key, the key, the list, and a byte in each chunk.
    let chunk = |n: u64| entry.byte_len - n * 2 * MIB as u64 + 77;
    let flip = |at: u64| {
        let mut disk = disk();
        disk.edit((place + at) as usize, 1)[0] ^= 1;
        disk.flush();
    };
    for at in [17, 90, 300, chunk(3), chunk(2), chunk(1)] {
        flip(at);
        start_computer();
        assert!(store_key::unlock(PASSWORD));
        assert_eq!(load("mine"), None, "byte {at}");
        // The person reads one of the two messages.
        let (closed, unreadable) = told();
        assert_eq!(
            (closed.len(), unreadable),
            if at == 17 { (1, 0) } else { (0, 1) },
            "byte {at}"
        );
        assert_eq!((load("other"), entries().len()), (Some(2), 2), "byte {at}");
        flip(at);
    }
    start_computer();
    assert!(store_key::unlock(PASSWORD));
    assert_eq!(load("mine"), Some(9));
}

#[test]
fn two_saves_of_a_program_never_have_the_same_key() {
    let _lock = boot();
    store_key::change("", PASSWORD);
    let mut passes = 0;
    loop {
        start_large("mine", 9, 3);
        let ended = (0..passes).any(|_| !pass());
        if passes % 2 == 0 {
            save::cancel("mine");
        }
        save_large("mine", 9, 3).unwrap();
        assert_eq!(load("mine"), Some(9));
        if ended {
            break;
        }
        passes += 1;
    }
    let heads = std::mem::take(&mut disk().heads);
    let different: std::collections::HashSet<_> = heads.iter().collect();
    assert_eq!(
        different.len(),
        heads.len(),
        "two saves have the same bytes on the disk"
    );
}
