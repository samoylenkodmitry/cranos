//! Runs the snapshot store of the kernel on a model of a disk. The model fails chosen reads after a
//! controller reset. The store must not write before it knows its index again.
#![allow(dead_code)] // The kernel uses the rest.
extern crate alloc;

use cranos_runtime::vm_snapshot::{
    DeviceSnapshot, PlatformSnapshot, SnapshotChunkDesc, SnapshotImage, SnapshotManifest, VcpuSnapshot,
    sha256_chunk,
};
use std::sync::Mutex;
use vm_snapshot_host::LiveVmSnapshot;

macro_rules! kprintln {
    ($($arg:tt)*) => { println!($($arg)*) };
}
pub(crate) use kprintln;

#[path = "../../cranos-kernel/src/sync.rs"]
mod sync;
#[path = "../../cranos-kernel/src/vm_snapshot_store.rs"]
mod vm_snapshot_store;
use vm_snapshot_store::{delete_slot, forget, load_snapshot, reset_probe, save_snapshot, step_prefetch};

const MIB: usize = 1 << 20;
const CAPACITY: usize = 64 * MIB;
/// The place of the store file on the disk.
const START: u64 = MIB as u64;
const BANK_A: u64 = START;
const BANK_B: u64 = START + 4096;

struct Disk {
    data: Vec<u8>,
    resets: usize,
    /// No read of these offsets gets an answer.
    broken: Vec<u64>,
    /// Such a read ends with a reset of the controller.
    broken_resets: bool,
    open_error: Option<&'static str>,
    opens: usize,
    writes: usize,
    claims: usize,
    takes: usize,
    claim_error: Option<&'static str>,
    /// The storage service has not answered yet.
    service_thinks: bool,
    service_starts: usize,
    write_error: Option<&'static str>,
    /// The first byte of each program in the memory cache.
    cached: Vec<(String, u8)>,
    now: u64,
}

static DISK: Mutex<Disk> = Mutex::new(Disk {
    data: Vec::new(),
    resets: 0,
    broken: Vec::new(),
    broken_resets: false,
    open_error: None,
    opens: 0,
    writes: 0,
    claims: 0,
    takes: 0,
    claim_error: None,
    service_thinks: false,
    service_starts: 0,
    write_error: None,
    cached: Vec::new(),
    now: 0,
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
    pub fn physical_cores() -> usize {
        1
    }
    pub fn parallel_run(_: usize, work: &(dyn Fn(usize, usize) + Sync)) {
        work(0, 1);
    }
}

mod mem {
    use cranos_runtime::frame_pool::SparseVmId;
    pub fn next_sparse_vm_id() -> SparseVmId {
        SparseVmId(1)
    }
    pub fn alloc_sparse_guest_frame(_: SparseVmId) -> Option<u64> {
        Some(vec![0u8; 2 * super::MIB].leak().as_ptr() as u64)
    }
    pub fn release_all_sparse_guest_frames(_: SparseVmId) -> usize {
        0
    }
}

mod file_claim {
    use super::{START, disk};
    use cranos_runtime::block_volume::PhysicalExtent;
    use std::task::Poll;
    pub const LATER: &str = "later";
    pub const NEEDS_SERVICE: &str = "needs the storage service";
    pub const UNSUITABLE: &str = "a file with holes";
    pub struct FileClaim {
        pub disk: usize,
        pub extents: Vec<PhysicalExtent>,
    }
    impl FileClaim {
        pub async fn take(_: &str, len: u64) -> Result<Self, &'static str> {
            std::future::poll_fn(|_| if disk().service_thinks { Poll::Pending } else { Poll::Ready(()) }).await;
            let mut disk = disk();
            disk.takes += 1;
            if let Some(error) = disk.claim_error {
                return Err(error);
            }
            disk.claims += 1;
            Ok(Self { disk: 0, extents: vec![PhysicalExtent { log_start: 0, phys_start: START, len }] })
        }
    }
    impl Drop for FileClaim {
        fn drop(&mut self) {
            disk().claims -= 1;
        }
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
    pub struct OpenDisk(usize);
    impl OpenDisk {
        pub fn new(_: usize) -> Result<Self> {
            Ok(Self(disk().resets))
        }
        pub fn check(&self) -> Result<()> {
            if self.0 == disk().resets { Ok(()) } else { Err("the disk was reset") }
        }
        pub fn read(&self, at: u64, dst: &mut [u8]) -> Result<()> {
            self.check()?;
            let mut disk = disk();
            if disk.broken.contains(&at) {
                disk.resets += disk.broken_resets as usize;
                return Err("the NVMe controller is in recovery");
            }
            dst.copy_from_slice(&disk.data[at as usize..at as usize + dst.len()]);
            Ok(())
        }
        pub fn read_phys(&self, at: u64, dst: u64, len: usize) -> Result<()> {
            self.read(at, unsafe { std::slice::from_raw_parts_mut(dst as *mut u8, len) })
        }
        pub fn write(&mut self, at: u64, src: &[u8]) -> Result<()> {
            self.check()?;
            let mut disk = disk();
            disk.writes += 1;
            if let Some(error) = disk.write_error {
                return Err(error);
            }
            disk.data[at as usize..at as usize + src.len()].copy_from_slice(src);
            Ok(())
        }
        pub fn flush(&mut self) -> Result<()> {
            self.check()
        }
    }
}

mod vm_snapshot_host {
    use cranos_runtime::{frame_pool::SparseVmId, vm_snapshot::SnapshotManifest};
    use std::sync::Arc;
    pub struct LiveVmSnapshot {
        pub manifest: SnapshotManifest,
        pub chunk_frames: Vec<(usize, u64)>,
    }
    impl LiveVmSnapshot {
        pub fn from_loaded_parts(
            _: String,
            _: usize,
            manifest: SnapshotManifest,
            _: usize,
            _: SparseVmId,
            chunk_frames: Vec<(usize, u64)>,
        ) -> Self {
            Self { manifest, chunk_frames }
        }
    }
    pub fn get_snapshot(_: &str) -> Option<Arc<LiveVmSnapshot>> {
        None
    }
    pub fn insert_snapshot(snapshot: Arc<LiveVmSnapshot>) {
        let first = unsafe { *(snapshot.chunk_frames[0].1 as *const u8) };
        super::disk().cached.push((snapshot.manifest.name.clone(), first));
    }
}

/// A program with a memory of 12 MiB. One turn of the desktop loads 8 MiB of it.
fn save(key: &str, fill: u8) -> Result<(u64, u64), String> {
    const CHUNKS: usize = 6;
    let memory = vec![fill; 2 * MIB];
    let platform = PlatformSnapshot {
        app_key: key.into(),
        image: SnapshotImage { size: 1, superblock_sha256: [1; 32] },
        ..Default::default()
    };
    let manifest = SnapshotManifest {
        name: key.into(),
        mem_mib: 2 * CHUNKS as u32,
        tsc_hz: 1,
        vcpus: vec![VcpuSnapshot::default()],
        device: DeviceSnapshot::default(),
        chunks: (0..CHUNKS)
            .map(|i| SnapshotChunkDesc {
                chunk_idx: i as u32,
                gpa: (i * 2 * MIB) as u64,
                byte_len: 2 * MIB as u32,
                sha256: sha256_chunk(&memory),
            })
            .collect(),
        platform: Some(platform),
    };
    let chunk_frames = (0..CHUNKS).map(|i| (i, memory.as_ptr() as u64)).collect();
    save_snapshot(&LiveVmSnapshot { manifest, chunk_frames }, key, 0, 0)
}

/// The first byte of a saved snapshot. The store has checked its SHA-256.
fn load(key: &str) -> Option<u8> {
    let snapshot = load_snapshot(key, 0, 0, 0, 0, |_| true)?;
    Some(unsafe { *(snapshot.chunk_frames[0].1 as *const u8) })
}

/// The store has global state. One test uses it at a time.
fn boot() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    let lock = LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    reset_probe();
    let mut disk = disk();
    disk.data = vec![0; START as usize + CAPACITY];
    (disk.broken, disk.open_error, disk.opens, disk.writes) = (Vec::new(), None, 0, 0);
    (disk.takes, disk.claim_error, disk.service_thinks, disk.service_starts) = (0, None, false, 0);
    (disk.write_error, disk.broken_resets) = (None, false);
    disk.cached.clear();
    lock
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
            assert_eq!(disk().writes, 0, "{broken:?}: a write without a known index");
            assert_eq!(disk().claims, 0, "{broken:?}: the closed store keeps its claim");
            disk().now += 2_000_000_000;
        }
        disk().broken.clear();
        save("three", 3).unwrap();
        assert_eq!([load("one"), load("two"), load("three")], [Some(1), Some(2), Some(3)]);
        assert_eq!(disk().claims, 1);
    }
}

#[test]
fn a_failed_open_is_tried_again() {
    let _lock = boot();
    save("one", 1).unwrap();
    disk().resets += 1;
    disk().open_error = Some("NVMe command timeout");
    assert!(save("two", 2).is_err());
    // The store does not ask the disk again in each call.
    let opens = disk().opens;
    assert!(save("two", 2).is_err());
    assert_eq!(disk().opens, opens);
    disk().open_error = None;
    disk().now += 2_000_000_000;
    save("two", 2).unwrap();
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
    disk().data[BANK_A as usize] ^= 1;
    disk().resets += 1;
    assert_eq!((load("one"), load("two")), (Some(1), None));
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
    save("one", 1).unwrap();
    restart();
    // Only the header of the program is readable. A read of the rest resets the controller.
    let header = START + 2 * MIB as u64;
    disk().broken = (header + 4096..header + 16 * MIB as u64).step_by(4096).collect();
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
    save("one", 1).unwrap();
    restart();
    idle(1);
    // Another program has the same place now.
    save("one", 7).unwrap();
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
    disk().write_error = Some("the disk is full of errors");
    assert!(!forget("one"));
    disk().write_error = None;
    // The store read its index again, so the next start can delete the copy.
    assert_eq!(load("one"), Some(1));
    assert!(forget("one"));
    restart();
    assert_eq!(load("one"), None);

    // The store is there, but nobody can use it now. It can still hold the copy.
    save("one", 1).unwrap();
    restart();
    for error in [file_claim::UNSUITABLE, file_claim::LATER, "NVMe command timeout"] {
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
