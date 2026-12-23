//! Runs the snapshot store of the kernel on a model of a disk. The model fails chosen reads after a
//! controller reset. The store must not write before it knows its index again.
#![allow(dead_code)] // The kernel uses the rest.
extern crate alloc;

use cranos_runtime::vm_snapshot::{
    DeviceSnapshot, SnapshotChunkDesc, SnapshotManifest, VcpuSnapshot, sha256_chunk,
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
use vm_snapshot_store::{load_snapshot, reset_probe, save_snapshot};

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
    open_error: Option<&'static str>,
    opens: usize,
    writes: usize,
    claims: usize,
    now: u64,
}

static DISK: Mutex<Disk> = Mutex::new(Disk {
    data: Vec::new(),
    resets: 0,
    broken: Vec::new(),
    open_error: None,
    opens: 0,
    writes: 0,
    claims: 0,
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

mod storage_bridge {
    pub fn claim_legacy_range(_: usize, _: u64, _: u64) -> Result<(), &'static str> {
        super::disk().claims += 1;
        Ok(())
    }
    pub fn release_legacy_range(_: usize, _: u64, _: u64) {
        super::disk().claims -= 1;
    }
}

mod ext4 {
    use super::{CAPACITY, START, disk};
    use cranos_runtime::block_volume::PhysicalExtent;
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
        pub fn verified_nvme_extents(
            &mut self,
            len: u64,
        ) -> Result<(usize, usize, Vec<PhysicalExtent>), &'static str> {
            Ok((0, 512, vec![PhysicalExtent { log_start: 0, phys_start: START, len }]))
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
            let disk = disk();
            if disk.broken.contains(&at) {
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
    pub fn insert_snapshot(_: Arc<LiveVmSnapshot>) {}
}

fn save(key: &str, fill: u8) -> Result<(u64, u64), String> {
    let memory = vec![fill; 2 * MIB];
    let manifest = SnapshotManifest {
        name: key.into(),
        mem_mib: 2,
        tsc_hz: 1,
        vcpus: vec![VcpuSnapshot::default()],
        device: DeviceSnapshot::default(),
        chunks: vec![SnapshotChunkDesc {
            chunk_idx: 0,
            gpa: 0,
            byte_len: 2 * MIB as u32,
            sha256: sha256_chunk(&memory),
        }],
        platform: None,
    };
    let chunk_frames = vec![(0, memory.as_ptr() as u64)];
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
