#![forbid(unsafe_code)]
//! Single-owner multi-filesystem storage lease table and filesystem signature prober.
//!
//! Guarantees that no physical disk partition is ever mounted read-write by two kernels
//! simultaneously (eliminating dual-mount corruption across `ext4`, `ntfs3`, `btrfs`, `xfs`,
//! `exfat`, `vfat`, `f2fs`, and `iso9660`) while allowing arbitrary concurrent containers
//! and CranOS native apps to share files safely through one isolated `storage-service` VM.

use alloc::string::String;
use alloc::vec::Vec;

use crate::block_volume::PhysicalExtent;
use crate::disk_look::{DiskPartition, Look};
use crate::sleeping_linux::{ASLEEP, Closed, OnDisk, Place};
use crate::unsaved_files::{Time, Unsaved};
use crate::volume_identity::{DiskIdentity, VolumeIdentity, VolumeIdentityMap};
use crate::windows_disk::WindowsDisk;

/// Maximum simultaneous physical partitions exposed to `storage-service` (`0xD000_8000..0xD000_F000`).
pub const MAX_STORAGE_PARTITIONS: usize = 8;

/// Base guest physical address for `storage-service` VirtIO-blk partition devices (stride `0x1000`).
pub const STORAGE_PART_MMIO_BASE: u64 = 0xD000_8000;
/// Stride in bytes between consecutive `storage-service` VirtIO-blk MMIO windows.
pub const STORAGE_PART_MMIO_STRIDE: u64 = 0x1000;
/// Maximum VirtIO-blk serial ID length per VirtIO 1.2 §5.2.6 (`VIRTIO_BLK_ID_BYTES`).
pub const VIRTIO_BLK_ID_BYTES: usize = 20;

/// Supported on-disk filesystems managed by the isolated multi-FS storage provider.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FsKind {
    Ext4,
    Ntfs,
    Btrfs,
    Xfs,
    Exfat,
    Vfat,
    F2fs,
    Iso9660,
    Unknown,
}

impl FsKind {
    /// Linux kernel `mount(2)` filesystem type string.
    pub const fn linux_mount_type(self) -> Option<&'static str> {
        match self {
            Self::Ext4 => Some("ext4"),
            Self::Ntfs => Some("ntfs3"),
            Self::Btrfs => Some("btrfs"),
            Self::Xfs => Some("xfs"),
            Self::Exfat => Some("exfat"),
            Self::Vfat => Some("vfat"),
            Self::F2fs => Some("f2fs"),
            Self::Iso9660 => Some("iso9660"),
            Self::Unknown => None,
        }
    }

    /// Short canonical prefix used for CranOS mount names (`vol`, `ntfs`, `btrfs`, `xfs`, ...).
    pub const fn vol_prefix(self) -> &'static str {
        match self {
            Self::Ext4 => "vol",
            Self::Ntfs => "ntfs",
            Self::Btrfs => "btrfs",
            Self::Xfs => "xfs",
            Self::Exfat => "exfat",
            Self::Vfat => "vfat",
            Self::F2fs => "f2fs",
            Self::Iso9660 => "iso",
            Self::Unknown => "part",
        }
    }

    /// Display name for telemetry and UI.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Ext4 => "ext4",
            Self::Ntfs => "ntfs3",
            Self::Btrfs => "btrfs",
            Self::Xfs => "xfs",
            Self::Exfat => "exfat",
            Self::Vfat => "vfat",
            Self::F2fs => "f2fs",
            Self::Iso9660 => "iso9660",
            Self::Unknown => "unknown",
        }
    }

    /// Whether the filesystem supports native read-write mounting.
    pub const fn supports_rw(self) -> bool {
        matches!(
            self,
            Self::Ext4
                | Self::Ntfs
                | Self::Btrfs
                | Self::Xfs
                | Self::Exfat
                | Self::Vfat
                | Self::F2fs
        )
    }
}

/// The first bytes of a partition at the places where file systems keep their names.
pub struct FsProbe {
    pub off_0: [u8; 512],
    /// The whole superblock of an ext4 volume.
    pub off_1024: [u8; 1024],
    pub off_32768: [u8; 16],
    pub off_65536: [u8; 128],
}

impl FsProbe {
    pub const EMPTY: Self = Self {
        off_0: [0; 512],
        off_1024: [0; 1024],
        off_32768: [0; 16],
        off_65536: [0; 128],
    };

    pub fn kind(&self) -> FsKind {
        detect_fs_from_probe(
            &self.off_0,
            &self.off_1024,
            &self.off_32768,
            &self.off_65536,
        )
    }

    /// The number that the format of this volume gave to it. It stays when the disks change their
    /// order. A volume without a number gives an empty slice.
    pub fn volume_id(&self) -> &[u8] {
        match self.kind() {
            FsKind::Ext4 => &self.off_1024[0x68..0x78],
            FsKind::F2fs => &self.off_1024[0x6c..0x7c],
            FsKind::Btrfs => &self.off_65536[0x20..0x30],
            FsKind::Xfs => &self.off_0[0x20..0x30],
            FsKind::Ntfs => &self.off_0[0x48..0x50],
            FsKind::Exfat => &self.off_0[0x64..0x68],
            FsKind::Vfat if &self.off_0[82..87] == b"FAT32" => &self.off_0[0x43..0x47],
            FsKind::Vfat => &self.off_0[0x27..0x2b],
            FsKind::Iso9660 | FsKind::Unknown => &[],
        }
    }
}

/// Identifies the filesystem on a partition from its standard superblock windows:
/// - `off_0`: bytes `[0..512]` (boot sector / XFS superblock / NTFS / exFAT / FAT BPB)
/// - `off_1024`: bytes `[1024..2048]` (ext2/3/4 magic at `+56`, F2FS magic at `+0`)
/// - `off_32768`: bytes `[32768..32776]` (ISO-9660 PVD `"\x01CD001"`)
/// - `off_65536`: bytes `[65536..65616]` (Btrfs magic `"_BHRfS_M"` at `+64`)
pub fn detect_fs_from_probe(
    off_0: &[u8],
    off_1024: &[u8],
    off_32768: &[u8],
    off_65536: &[u8],
) -> FsKind {
    // Btrfs superblock at 64 KiB (`+0x40 = "_BHRfS_M"`).
    if off_65536.len() >= 72 && &off_65536[64..72] == b"_BHRfS_M" {
        return FsKind::Btrfs;
    }
    // ext2/3/4 superblock at 1 KiB (`+0x38 = 0xEF53` LE).
    if off_1024.len() >= 58 && u16::from_le_bytes([off_1024[56], off_1024[57]]) == 0xEF53 {
        return FsKind::Ext4;
    }
    // F2FS superblock at 1 KiB (`+0x00 = 0xF2F52010` LE).
    if off_1024.len() >= 4
        && u32::from_le_bytes([off_1024[0], off_1024[1], off_1024[2], off_1024[3]]) == 0xF2F5_2010
    {
        return FsKind::F2fs;
    }
    // XFS superblock at byte 0 (`"XFSB"` BE).
    if off_0.len() >= 4 && &off_0[0..4] == b"XFSB" {
        return FsKind::Xfs;
    }
    // NTFS boot sector (`+3 = "NTFS    "`).
    if off_0.len() >= 11 && &off_0[3..11] == b"NTFS    " {
        return FsKind::Ntfs;
    }
    // exFAT boot sector (`+3 = "EXFAT   "`).
    if off_0.len() >= 11 && &off_0[3..11] == b"EXFAT   " {
        return FsKind::Exfat;
    }
    // ISO-9660 primary volume descriptor at 32 KiB.
    if off_32768.len() >= 6 && &off_32768[0..6] == b"\x01CD001" {
        return FsKind::Iso9660;
    }
    // FAT32 / FAT16 / FAT12 boot sector (`55 AA` signature + FS type string).
    if off_0.len() >= 512
        && off_0[510] == 0x55
        && off_0[511] == 0xAA
        && (&off_0[82..87] == b"FAT32"
            || &off_0[54..59] == b"FAT16"
            || &off_0[54..59] == b"FAT12"
            || &off_0[54..57] == b"FAT")
    {
        return FsKind::Vfat;
    }
    FsKind::Unknown
}

/// Discovered physical disk partition eligible for storage-service ownership.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartitionDesc {
    pub vol_name: String,
    pub disk_idx: usize,
    pub part_num: usize,
    pub byte_start: u64,
    pub byte_len: u64,
    pub sector_size: usize,
    pub fs_kind: FsKind,
    pub is_esp: bool,
    pub writable_backing: bool,
    /// See [`FsProbe::volume_id`].
    pub volume_id: Vec<u8>,
}

impl PartitionDesc {
    /// End byte offset (exclusive) on the physical disk.
    pub const fn byte_end(&self) -> u64 {
        self.byte_start.saturating_add(self.byte_len)
    }

    fn holds(&self, file: &FileClaim) -> bool {
        file.overlaps(self.disk_idx, self.byte_start, self.byte_end())
    }

    /// Formats the compact VirtIO-blk serial (`<= 20` bytes) into `out` without extra allocations.
    pub fn write_virtio_serial(&self, slot: usize, rw: bool, claimed: bool, out: &mut String) {
        let mode = match (rw, claimed) {
            (false, _) => "ro",
            (true, false) => "rw",
            (true, true) => "rc",
        };
        let fs = self.fs_kind.linux_mount_type().unwrap_or("auto");
        let mut slot_buf = [0u8; 20];
        let slot_str = format_decimal_usize(slot, &mut slot_buf);
        let full_len = 1 + slot_str.len() + 1 + self.vol_name.len() + 1 + fs.len() + 1 + 2;
        out.clear();
        if full_len <= VIRTIO_BLK_ID_BYTES {
            out.reserve(full_len);
            out.push('p');
            out.push_str(slot_str);
            out.push(':');
            out.push_str(&self.vol_name);
            out.push(':');
            out.push_str(fs);
            out.push(':');
            out.push_str(mode);
            return;
        }
        // Preserve slot, vol_name, and mode within 20 bytes if a future label is long.
        let short_len = 1 + slot_str.len() + 1 + self.vol_name.len() + 1 + 2;
        out.reserve(short_len.min(VIRTIO_BLK_ID_BYTES));
        let mut rem = VIRTIO_BLK_ID_BYTES;
        push_limited_chars(out, &mut rem, "p");
        push_limited_chars(out, &mut rem, slot_str);
        push_limited_chars(out, &mut rem, ":");
        push_limited_chars(out, &mut rem, &self.vol_name);
        push_limited_chars(out, &mut rem, ":");
        push_limited_chars(out, &mut rem, mode);
    }

    /// Formats the compact VirtIO-blk serial (`<= 20` bytes): `"p{slot}:{vol}:{fs}:{rw|rc|ro}"`.
    /// `rc` is a writable volume with a claimed file. A service that knows no claims reads it as `ro`.
    pub fn virtio_serial(&self, slot: usize, rw: bool, claimed: bool) -> String {
        let mut out = String::new();
        self.write_virtio_serial(slot, rw, claimed, &mut out);
        out
    }
}

/// Exclusive ownership state of one physical partition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartitionOwner {
    /// CranOS host bootstrap drivers may read-only scan this partition.
    HostReadOnly,
    /// Reserved by a legacy `CRANVOL1` block-volume writer; `storage-service` cannot mount it.
    LegacyCranvol,
    /// Exclusively owned by `storage-service` generation `generation`; host RO caches bypassed.
    StorageService {
        generation: u64,
        rw: bool,
        mounted: bool,
    },
    /// `storage-service` is flushing journals and unmounting prior to handback or reboot.
    Unmounting {
        generation: u64,
        rw: bool,
        mounted: bool,
    },
}

impl PartitionOwner {
    // The start of the storage service that has the partition.
    const fn generation(self) -> Option<u64> {
        match self {
            Self::StorageService { generation, .. } | Self::Unmounting { generation, .. } => {
                Some(generation)
            }
            Self::HostReadOnly | Self::LegacyCranvol => None,
        }
    }
}

/// Active VirtIO-blk partition slot exposed to a running `storage-service` instance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeasedPartitionSlot {
    pub slot: usize,
    pub mmio_base: u64,
    pub desc: PartitionDesc,
    pub rw: bool,
    pub serial: String,
}

#[derive(Clone, Debug)]
struct PartitionEntry {
    desc: PartitionDesc,
    owner: PartitionOwner,
    service_slot: Option<usize>,
    // A service that could write ended without an unmount. The next mount repairs the disk.
    needs_mount: bool,
    // The starts of the service that ended like this, and the times.
    crashes: Vec<(u64, Time)>,
}

/// If CranOS can read the files of a volume without the storage service.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirectRead {
    Allowed,
    /// The service writes its last changes to the disk now.
    AfterUnmount,
    /// The journal of the disk has changes that only the next mount brings to their place.
    AfterMount,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LegacyRange {
    disk_idx: usize,
    byte_start: u64,
    byte_end: u64,
}

fn ranges_overlap(a_start: u64, a_end: u64, b_start: u64, b_end: u64) -> bool {
    a_start < b_end && b_start < a_end
}

/// The error of a write of the service into a claimed file. See [`StorageLeaseTable::claim_file`].
pub const CLAIMED_WRITE: &str = "the storage service wrote into a file that CranOS uses";
// The largest number of parts of a claimed file.
const MAX_PARTS: usize = 4096;
// CranOS and the storage service exchange the place and the length of each part.
const PART_BYTES: usize = 16;

// The place of a part without data. It reads as zeros.
const HOLE: u64 = u64::MAX;

// A file that CranOS reads or writes past its file system.
#[derive(Clone, Debug)]
struct FileClaim {
    id: u64,
    // CranOS never writes this file. It can have holes.
    only_reads: bool,
    bytes: u64,
    disk_idx: usize,
    // The path in the storage service, like `/vol0/cranos/snapshots.img`.
    path: String,
    // The parts in the order of the file.
    extents: Vec<PhysicalExtent>,
    // The start and the end of the parts in the order of the disk.
    spans: Vec<(u64, u64)>,
    min_start: u64,
    max_end: u64,
}

impl FileClaim {
    #[inline]
    fn overlaps(&self, disk_idx: usize, start: u64, end: u64) -> bool {
        if self.disk_idx != disk_idx || start >= self.max_end || end <= self.min_start {
            return false;
        }
        let next = self.spans.partition_point(|span| span.1 <= start);
        self.spans.get(next).is_some_and(|span| span.0 < end)
    }
}

/// Who can tell the blocks of a file on a partition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileMap {
    /// CranOS reads the file system by itself.
    Host,
    /// The storage service has the volume mounted for writing. Each start of it has another number.
    Service(u64),
    /// The service starts or stops.
    Later,
    /// The service could mount the volume only for reading.
    ReadOnly,
}

/// Decides when the storage service starts again by itself after a crash.
#[derive(Debug, Default)]
pub struct Restarts {
    crashes: Vec<u64>,
}

impl Restarts {
    const SECOND: u64 = 1_000_000_000;
    // The waits before the next starts. After more crashes one more start does not help.
    const WAITS: [u64; 3] = [0, 2 * Self::SECOND, 8 * Self::SECOND];
    // An older crash does not count.
    const PERIOD: u64 = 600 * Self::SECOND;

    pub const fn new() -> Self {
        Self {
            crashes: Vec::new(),
        }
    }

    /// Returns the time of the next start, or `None` when the service stays off.
    pub fn after_crash(&mut self, now_ns: u64) -> Option<u64> {
        self.crashes
            .retain(|at| now_ns.saturating_sub(*at) < Self::PERIOD);
        self.crashes.push(now_ns);
        Self::WAITS
            .get(self.crashes.len() - 1)
            .map(|wait| now_ns + wait)
    }
}

/// Returns true when each change of an ext4 file system is in its place. After a loss of power the
/// journal can hold newer places of files. `superblock` starts at byte 1024 of the partition.
pub fn ext4_is_settled(superblock: &[u8; 1024]) -> bool {
    const UNMOUNTED: u16 = 1;
    const NEEDS_JOURNAL: u32 = 0x4;
    const HAS_ORPHANS: u32 = 0x1_0000;
    let le32 = |at: usize| u32::from_le_bytes([0, 1, 2, 3].map(|i| superblock[at + i]));
    let state = u16::from_le_bytes([superblock[0x3A], superblock[0x3B]]);
    let first_orphan = le32(0xE8);
    state & UNMOUNTED != 0
        && le32(0x60) & NEEDS_JOURNAL == 0
        && le32(0x64) & HAS_ORPHANS == 0
        && first_orphan == 0
}

/// Encodes the parts of a file for the storage service into caller-owned `out` without reallocating.
pub fn parts_to_bytes_into(
    partition: &PartitionDesc,
    extents: &[PhysicalExtent],
    out: &mut Vec<u8>,
) {
    out.clear();
    out.reserve(extents.len().saturating_mul(PART_BYTES));
    for extent in extents {
        let rel = extent.phys_start.wrapping_sub(partition.byte_start);
        out.extend_from_slice(&rel.to_le_bytes());
        out.extend_from_slice(&extent.len.to_le_bytes());
    }
}

/// Writes the parts of a file for the storage service. It counts from the start of the partition.
pub fn parts_to_bytes(partition: &PartitionDesc, extents: &[PhysicalExtent]) -> Vec<u8> {
    let mut out = Vec::new();
    parts_to_bytes_into(partition, extents, &mut out);
    out
}

/// Decodes and validates the parts of the first `bytes` of a file into `out` without reallocating.
pub fn parts_from_bytes_into(
    partition: &PartitionDesc,
    bytes: u64,
    reply: &[u8],
    out: &mut Vec<PhysicalExtent>,
) -> bool {
    out.clear();
    if !reply.len().is_multiple_of(PART_BYTES) || reply.len() / PART_BYTES > MAX_PARTS {
        return false;
    }
    let count = reply.len() / PART_BYTES;
    out.reserve(count);
    let mut done = 0u64;
    let (chunks, _) = reply.as_chunks::<PART_BYTES>();
    for part in chunks {
        let at = u64::from_le_bytes([
            part[0], part[1], part[2], part[3], part[4], part[5], part[6], part[7],
        ]);
        let len = u64::from_le_bytes([
            part[8], part[9], part[10], part[11], part[12], part[13], part[14], part[15],
        ]);
        let whole = len != 0 && at.is_multiple_of(4096) && len.is_multiple_of(4096);
        let Some(end) = at.checked_add(len) else {
            out.clear();
            return false;
        };
        if !whole || end > partition.byte_len {
            out.clear();
            return false;
        }
        out.push(PhysicalExtent {
            log_start: done,
            phys_start: partition.byte_start + at,
            len,
        });
        let Some(next_done) = done.checked_add(len) else {
            out.clear();
            return false;
        };
        done = next_done;
    }
    if done == bytes && done != 0 {
        true
    } else {
        out.clear();
        false
    }
}

/// Reads the parts of the first `bytes` of a file. The storage service reads disks that nobody
/// checked, so its reply is checked here.
pub fn parts_from_bytes(
    partition: &PartitionDesc,
    bytes: u64,
    reply: &[u8],
) -> Option<Vec<PhysicalExtent>> {
    let mut extents = Vec::new();
    parts_from_bytes_into(partition, bytes, reply, &mut extents).then_some(extents)
}

/// Reads the parts of the first `bytes` of a file that CranOS only reads. A hole is a gap between two parts.
pub fn parts_with_holes(
    partition: &PartitionDesc,
    bytes: u64,
    reply: &[u8],
) -> Option<Vec<PhysicalExtent>> {
    let (parts, rest) = reply.as_chunks::<PART_BYTES>();
    if !rest.is_empty() || parts.len() > MAX_PARTS {
        return None;
    }
    let (mut extents, mut done) = (Vec::with_capacity(parts.len()), 0u64);
    for part in parts {
        let [at, len] = [0, 8].map(|i| {
            let mut number = [0; 8];
            number.copy_from_slice(&part[i..i + 8]);
            u64::from_le_bytes(number)
        });
        if len == 0 || !len.is_multiple_of(4096) {
            return None;
        }
        if at != HOLE {
            if !at.is_multiple_of(4096) || at.checked_add(len)? > partition.byte_len {
                return None;
            }
            extents.push(PhysicalExtent {
                log_start: done,
                phys_start: partition.byte_start + at,
                len,
            });
        }
        done = done.checked_add(len)?;
    }
    (done == bytes && done != 0).then_some(extents)
}

fn parts_with_holes_to_bytes(
    partition: &PartitionDesc,
    bytes: u64,
    extents: &[PhysicalExtent],
) -> Vec<u8> {
    let mut out = Vec::with_capacity((extents.len() * 2 + 1) * PART_BYTES);
    let mut done = 0;
    let mut put = |at: u64, len: u64| {
        if len != 0 {
            out.extend_from_slice(&at.to_le_bytes());
            out.extend_from_slice(&len.to_le_bytes());
        }
    };
    for extent in extents {
        put(HOLE, extent.log_start - done);
        put(extent.phys_start - partition.byte_start, extent.len);
        done = extent.log_start + extent.len;
    }
    put(HOLE, bytes - done);
    out
}

/// A file that CranOS only reads. The storage service must protect it again after a start.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadFile {
    pub id: u64,
    pub path: String,
    pub bytes: u64,
    /// The only good answer of the service.
    pub parts: Vec<u8>,
}

/// An ext4 volume with the name `vol<number>`.
pub struct Ext4Part {
    pub number: usize,
    pub disk: usize,
    pub part: DiskPartition,
    pub superblock: [u8; 1024],
}

/// An NTFS volume with the name `ntfs<number>` assigned by [`StorageLeaseTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NtfsPart {
    pub number: usize,
    pub disk: usize,
    pub part: DiskPartition,
}

/// An exFAT volume with the name `exfat<number>` assigned by [`StorageLeaseTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExfatPart {
    pub number: usize,
    pub disk: usize,
    pub part: DiskPartition,
}

/// Kernel-readable volumes discovered and canonically numbered in one pass by [`StorageLeaseTable`].
#[derive(Default)]
pub struct NamedVolumes {
    pub ext4: Vec<Ext4Part>,
    pub ntfs: Vec<NtfsPart>,
    pub exfat: Vec<ExfatPart>,
}

impl NamedVolumes {
    pub fn extend(&mut self, other: Self) {
        self.ext4.extend(other.ext4);
        self.ntfs.extend(other.ntfs);
        self.exfat.extend(other.exfat);
    }
}

/// Plain-language reason why a partition on an acknowledged faulted disk remains read-only.
pub const FAULTED_DISK_READ_ONLY: &str =
    "This disk had a read fault, so CranOS keeps its volumes read-only.";

/// Single-owner partition lease table preventing dual-mount corruption between CranOS,
/// legacy `CRANVOL1` volumes, and the isolated multi-FS `storage-service` VM.
pub struct StorageLeaseTable {
    entries: Vec<PartitionEntry>,
    legacy_ranges: Vec<LegacyRange>,
    files: Vec<FileClaim>,
    last_file: u64,
    last_generation: u64,
    // The starts of the service that refuse requests for claimed files.
    protectors: Vec<u64>,
    /// Closes all partitions of the computer for changes.
    pub closed: Closed,
    // The last look at each disk for a sleeping Linux.
    memory: Vec<Option<OnDisk>>,
    // Repeated failed look counts per disk (distinguishes permanent read faults).
    read_fault_counts: Vec<u16>,
    // Disks explicitly acknowledged by the user as unreadable/faulted so healthy disks may write.
    acknowledged_unknown: Vec<usize>,
    // Unstarted hardware places explicitly acknowledged by the user so healthy disks may write.
    acknowledged_not_started: Vec<Place>,
    // See [`Closed::Renamed`].
    renamed: Option<usize>,
    // Persistent disk-identity -> canonical volume-name bindings.
    identities: VolumeIdentityMap,
    // Enabled when CranOS has an identity store (e.g. boot ESP `VOLUMES.MAP`).
    identity_store_enabled: bool,
    /// The NTFS volumes and what Windows left there. See [`crate::windows_disk`].
    pub windows: Vec<(String, WindowsDisk)>,
}

impl Default for StorageLeaseTable {
    fn default() -> Self {
        Self::new()
    }
}

impl StorageLeaseTable {
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
            legacy_ranges: Vec::new(),
            files: Vec::new(),
            last_file: 0,
            last_generation: 0,
            protectors: Vec::new(),
            closed: Closed::No,
            renamed: None,
            memory: Vec::new(),
            read_fault_counts: Vec::new(),
            acknowledged_unknown: Vec::new(),
            acknowledged_not_started: Vec::new(),
            identities: VolumeIdentityMap::new(),
            identity_store_enabled: false,
            windows: Vec::new(),
        }
    }

    /// Loads persisted physical disk-identity -> volume-name bindings (e.g. `/EFI/cranos/VOLUMES.MAP`)
    /// and activates identity-pinned volume naming.
    pub fn load_volume_identities(&mut self, bytes: &[u8]) {
        self.identities = VolumeIdentityMap::decode(bytes);
        self.identity_store_enabled = true;
    }

    /// Activates identity-pinned volume naming when persistent storage is available even before
    /// the first map file has been created.
    pub fn enable_identity_store(&mut self) {
        self.identity_store_enabled = true;
    }

    /// Returns `(revision, encoded_bytes)` when new or updated volume-identity bindings need to be
    /// saved to persistent storage.
    pub fn encode_dirty_volume_identities(&self) -> Option<(u64, Vec<u8>)> {
        if !self.identity_store_enabled || !self.identities.is_dirty() {
            return None;
        }
        Some((self.identities.revision(), self.identities.encode()))
    }

    /// Records that all volume-identity bindings up to `flushed_rev` were durably persisted.
    pub fn mark_volume_identities_persisted(&mut self, flushed_rev: u64) {
        self.identities.mark_persisted_through(flushed_rev);
    }

    /// Current volume-identity registry.
    pub fn volume_identities(&self) -> &VolumeIdentityMap {
        &self.identities
    }

    #[inline]
    fn windows_close_reason(
        windows: &[(String, WindowsDisk)],
        desc: &PartitionDesc,
    ) -> Option<&'static str> {
        windows
            .iter()
            .find_map(|(name, state)| state.closes(desc.fs_kind, *name == desc.vol_name))
    }

    /// Reason why Windows closes this volume for changes.
    pub fn closed_by_windows(&self, vol: &str) -> Option<&'static str> {
        let desc = &self
            .entries
            .iter()
            .find(|entry| entry.desc.vol_name == vol)?
            .desc;
        Self::windows_close_reason(&self.windows, desc)
    }

    /// Populates `out` with the volumes that Windows did not close, reusing `out` element capacities.
    pub fn looked_at_into(
        &mut self,
        disk: usize,
        memory: Option<OnDisk>,
        windows: &[(u64, WindowsDisk)],
        out: &mut Vec<(String, WindowsDisk)>,
    ) {
        let mut written = 0usize;
        if self.memory.len() <= disk {
            self.memory.resize(disk + 1, None);
        }
        if self.read_fault_counts.len() <= disk {
            self.read_fault_counts.resize(disk + 1, 0);
        }
        if memory.is_some() {
            self.read_fault_counts[disk] = 0;
            self.acknowledged_unknown.retain(|&d| d != disk);
        } else {
            self.read_fault_counts[disk] = self.read_fault_counts[disk].saturating_add(1);
        }
        // A look without an answer keeps the look before.
        self.memory[disk] = memory.or(self.memory[disk]);
        for &(start, state) in windows {
            let Some(entry) = self
                .entries
                .iter()
                .find(|e| e.desc.disk_idx == disk && e.desc.byte_start == start)
            else {
                continue;
            };
            let vol = &entry.desc.vol_name;
            let known = self.windows.iter().position(|(name, _)| name == vol);
            if known.map(|at| self.windows[at].1) != Some(state) && state != WindowsDisk::Closed {
                if let Some((dst_vol, dst_state)) = out.get_mut(written) {
                    dst_vol.clear();
                    dst_vol.push_str(vol);
                    *dst_state = state;
                } else {
                    out.push((vol.clone(), state));
                }
                written += 1;
            }
            match known {
                Some(at) => self.windows[at].1 = state,
                None => self.windows.push((vol.clone(), state)),
            }
        }
        out.truncate(written);
    }

    /// Keeps what a look at a disk found: the memory of a sleeping Linux and the state of each NTFS volume by
    /// its first byte. Returns the volumes that Windows did not close.
    pub fn looked_at(
        &mut self,
        disk: usize,
        memory: Option<OnDisk>,
        windows: &[(u64, WindowsDisk)],
    ) -> Vec<(String, WindowsDisk)> {
        let mut open = Vec::new();
        self.looked_at_into(disk, memory, windows, &mut open);
        open
    }

    /// Number of consecutive incomplete looks recorded for `disk`.
    pub fn disk_read_fault_count(&self, disk: usize) -> u16 {
        self.read_fault_counts.get(disk).copied().unwrap_or(0)
    }

    /// Decides if a Linux can sleep on one of the first `disks` disks, or on one that did not start. Returns true
    /// when this is new.
    pub fn look_for_linux(
        &mut self,
        variable: Option<&str>,
        disks: usize,
        not_started: Option<Place>,
    ) -> bool {
        let mut places = [Place {
            pci: (0, 0, 0),
            sata_port: None,
        }; 1];
        let slice = match not_started {
            Some(place) => {
                places[0] = place;
                &places[..]
            }
            None => &[],
        };
        self.look_for_linux_places(variable, disks, slice)
    }

    /// Like [`Self::look_for_linux`], evaluating all unstarted hardware places and honoring
    /// explicit user acknowledgments for unreadable/unstarted disks.
    pub fn look_for_linux_places(
        &mut self,
        variable: Option<&str>,
        disks: usize,
        not_started: &[Place],
    ) -> bool {
        self.memory.resize(self.memory.len().max(disks), None);
        let closed = match (
            Closed::new_with_acknowledged(
                variable,
                &self.memory[..disks],
                not_started,
                &self.acknowledged_unknown,
                &self.acknowledged_not_started,
            ),
            self.renamed,
        ) {
            (Closed::No, Some(disk)) => Closed::Renamed(disk),
            (closed, _) => closed,
        };
        core::mem::replace(&mut self.closed, closed) != closed
    }

    /// Explicitly acknowledges `disk` as unreadable/faulted for this session so healthy disks may
    /// become writable while keeping `disk`'s own partitions strictly read-only.
    pub fn acknowledge_unknown_disk(&mut self, disk: usize) {
        if !self.acknowledged_unknown.contains(&disk) {
            self.acknowledged_unknown.push(disk);
        }
    }

    /// Explicitly acknowledges an unstarted hardware `place` for this session so healthy disks may
    /// become writable.
    pub fn acknowledge_not_started(&mut self, place: Place) {
        if !self.acknowledged_not_started.contains(&place) {
            self.acknowledged_not_started.push(place);
        }
    }

    /// Explicitly acknowledges all currently unreadable disks and unstarted hardware places so
    /// healthy disks can transition to read-write.
    ///
    /// Fails closed (rolling back any acknowledgment) if a real sleeping Linux was detected or if
    /// an unrefuted UEFI `HibernateLocation` variable is present.
    pub fn acknowledge_unreadable_disks(
        &mut self,
        variable: Option<&str>,
        disks: usize,
        not_started: &[Place],
    ) -> Result<bool, &'static str> {
        self.look_for_linux_places(variable, disks, not_started);
        match self.closed {
            Closed::No => return Ok(false),
            Closed::Asleep => return Err(ASLEEP),
            Closed::Renamed(_) => {
                return Err(self
                    .closed
                    .why()
                    .unwrap_or("A disk answered too late, so CranOS only reads the disks."));
            }
            Closed::NotStarted(_) | Closed::Unknown(_) => {}
        }
        let prev_unknown = self.acknowledged_unknown.len();
        let prev_places = self.acknowledged_not_started.len();
        for &place in not_started {
            self.acknowledge_not_started(place);
        }
        for disk in 0..disks {
            if self.memory.get(disk).copied().flatten().is_none() {
                self.acknowledge_unknown_disk(disk);
            }
        }
        let next = Closed::new_with_acknowledged(
            variable,
            &self.memory[..disks],
            not_started,
            &self.acknowledged_unknown,
            &self.acknowledged_not_started,
        );
        if next == Closed::Asleep {
            self.acknowledged_unknown.truncate(prev_unknown);
            self.acknowledged_not_started.truncate(prev_places);
            return Err(ASLEEP);
        }
        let final_closed = match (next, self.renamed) {
            (Closed::No, Some(disk)) => Closed::Renamed(disk),
            (closed, _) => closed,
        };
        let changed = core::mem::replace(&mut self.closed, final_closed) != final_closed;
        Ok(changed)
    }

    /// Returns `true` when `disk` was explicitly acknowledged as unreadable/faulted and has still
    /// not completed a clean look (its own partitions remain read-only).
    pub fn is_disk_acknowledged_faulted(&self, disk: usize) -> bool {
        self.acknowledged_unknown.contains(&disk)
            && self.memory.get(disk).copied().flatten().is_none()
    }

    /// Disks currently acknowledged as unreadable/faulted.
    pub fn acknowledged_faulted_disks(&self) -> &[usize] {
        &self.acknowledged_unknown
    }

    /// Unstarted hardware places currently acknowledged.
    pub fn acknowledged_not_started_places(&self) -> &[Place] {
        &self.acknowledged_not_started
    }

    /// Plain-language reason when `vol` belongs to an acknowledged faulted disk and stays read-only.
    pub fn closed_by_faulted_disk(&self, vol: &str) -> Option<&'static str> {
        let entry = self.entries.iter().find(|e| e.desc.vol_name == vol)?;
        self.is_disk_acknowledged_faulted(entry.desc.disk_idx)
            .then_some(FAULTED_DISK_READ_ONLY)
    }

    /// The first one of these disks without a whole look since the power-on.
    pub fn unknown_disk(&self, disks: usize) -> Option<usize> {
        (0..disks).find(|&disk| self.memory.get(disk).is_none_or(Option::is_none))
    }

    /// Like [`Self::unknown_disk`], skipping disks the user already acknowledged as permanently
    /// unreadable/faulted.
    pub fn unacknowledged_unknown_disk(&self, disks: usize) -> Option<usize> {
        (0..disks).find(|&disk| {
            self.memory.get(disk).is_none_or(Option::is_none)
                && !self.acknowledged_unknown.contains(&disk)
        })
    }

    /// Gives the new volumes of a disk their names after a look. Returns the ext4 volumes with the numbers in their
    /// names, so the reader of the kernel and the service mean the same volume.
    pub fn name_volumes(
        &mut self,
        disk: usize,
        found: &Look,
        sector_size: usize,
        is_writable: bool,
    ) -> Vec<Ext4Part> {
        self.name_volumes_with_identity(
            disk,
            &DiskIdentity::Slot(disk),
            false,
            found,
            sector_size,
            is_writable,
        )
        .ext4
    }

    /// Names every newly discovered volume on `disk` using its physical [`DiskIdentity`] (when the
    /// identity store is enabled) and returns canonical `ext4`, `ntfs`, and `exfat` descriptors for
    /// kernel direct readers so they never diverge from `storage-service`.
    pub fn name_volumes_with_identity(
        &mut self,
        disk: usize,
        disk_id: &DiskIdentity,
        serial_is_unique: bool,
        found: &Look,
        sector_size: usize,
        is_writable: bool,
    ) -> NamedVolumes {
        let was_read = self.memory.get(disk).is_some_and(Option::is_some);
        if !was_read
            && found
                .parts
                .iter()
                .filter(|(part, _)| !part.is_esp)
                .any(|(part, probe)| {
                    let fs_kind = probe.kind();
                    if self.identity_store_enabled && fs_kind != FsKind::Unknown {
                        let identity = VolumeIdentity {
                            disk: disk_id.clone(),
                            part_num: part.part_num,
                            byte_start: part.byte_start,
                            fs_kind,
                            volume_id: probe.volume_id().to_vec(),
                        };
                        if self
                            .identities
                            .has_persisted_match(&identity, serial_is_unique)
                        {
                            return false;
                        }
                    }
                    self.check_late_part(disk, part.part_num, fs_kind)
                })
        {
            self.renamed = Some(disk);
            return NamedVolumes::default();
        }
        let mut named = NamedVolumes::default();
        for (part, probe) in found
            .parts
            .iter()
            .filter(|(_, probe)| probe.kind() != FsKind::Unknown)
        {
            let fs_kind = probe.kind();
            let existing = self.entries.iter().any(|e| {
                e.desc.disk_idx == disk
                    && ranges_overlap(
                        e.desc.byte_start,
                        e.desc.byte_end(),
                        part.byte_start,
                        part.byte_start.saturating_add(part.byte_len),
                    )
            });
            if existing {
                continue;
            }
            let vol_id_bytes = probe.volume_id().to_vec();
            let vol_name = if part.is_esp {
                String::from("esp0")
            } else if self.identity_store_enabled {
                let identity = VolumeIdentity {
                    disk: disk_id.clone(),
                    part_num: part.part_num,
                    byte_start: part.byte_start,
                    fs_kind,
                    volume_id: vol_id_bytes.clone(),
                };
                let entries = &self.entries;
                self.identities
                    .resolve_or_assign(&identity, serial_is_unique, |candidate| {
                        entries.iter().any(|e| e.desc.vol_name == candidate)
                    })
            } else {
                self.free_name(fs_kind)
            };
            let parsed_number = vol_name
                .strip_prefix(fs_kind.vol_prefix())
                .and_then(|number| number.parse::<usize>().ok());
            let is_new = self.register_partition(PartitionDesc {
                vol_name,
                disk_idx: disk,
                part_num: part.part_num,
                byte_start: part.byte_start,
                byte_len: part.byte_len,
                sector_size,
                fs_kind,
                is_esp: part.is_esp,
                writable_backing: is_writable,
                volume_id: vol_id_bytes,
            });
            if let (true, Some(number)) = (is_new, parsed_number) {
                match fs_kind {
                    FsKind::Ext4 => named.ext4.push(Ext4Part {
                        number,
                        disk,
                        part: *part,
                        superblock: probe.off_1024,
                    }),
                    FsKind::Ntfs => named.ntfs.push(NtfsPart {
                        number,
                        disk,
                        part: *part,
                    }),
                    FsKind::Exfat => named.exfat.push(ExfatPart {
                        number,
                        disk,
                        part: *part,
                    }),
                    _ => {}
                }
            }
        }
        named
    }

    /// The disk with this number gives no answer now. An NTFS volume without an earlier look counts as
    /// unknown.
    pub fn note_silence(&mut self, disk: usize) {
        for entry in self
            .entries
            .iter()
            .filter(|e| e.desc.disk_idx == disk && e.desc.fs_kind == FsKind::Ntfs)
        {
            let vol = &entry.desc.vol_name;
            if !self.windows.iter().any(|(name, _)| name == vol) {
                self.windows.push((vol.clone(), WindowsDisk::Unknown));
            }
        }
    }

    /// Zero-allocation counterpart of [`Self::open_late`], writing volume name and serial into
    /// caller-owned buffers.
    pub fn open_late_into(
        &mut self,
        generation: u64,
        slot: usize,
        vol_out: &mut String,
        serial_out: &mut String,
    ) -> bool {
        let Some(at) = self
            .entries
            .iter()
            .position(|e| e.service_slot == Some(slot))
        else {
            return false;
        };
        let may_write = !self.closed.is_closed()
            && !self.is_disk_acknowledged_faulted(self.entries[at].desc.disk_idx)
            && self
                .closed_by_windows(&self.entries[at].desc.vol_name)
                .is_none();
        let claimed = self
            .files
            .iter()
            .any(|file| !file.only_reads && self.entries[at].desc.holds(file));
        let entry = &mut self.entries[at];
        let PartitionOwner::StorageService {
            generation: owner,
            rw,
            mounted: false,
        } = &mut entry.owner
        else {
            return false;
        };
        if *owner != generation {
            return false;
        }
        *rw &= may_write;
        vol_out.clear();
        vol_out.push_str(&entry.desc.vol_name);
        entry
            .desc
            .write_virtio_serial(slot, *rw, claimed, serial_out);
        true
    }

    /// The disk of this place of the service answers again. Returns the name of the volume and the new serial
    /// text for the service. The volume never gets more rights than at the start.
    pub fn open_late(&mut self, generation: u64, slot: usize) -> Option<(String, String)> {
        let mut vol = String::new();
        let mut serial = String::new();
        if !self.open_late_into(generation, slot, &mut vol, &mut serial) {
            return None;
        }
        Some((vol, serial))
    }

    /// Writes all service slot indices mounted by `generation` into `out` without allocating.
    pub fn mounted_slots_into(&self, generation: u64, out: &mut Vec<usize>) {
        out.clear();
        for entry in &self.entries {
            if matches!(
                entry.owner,
                PartitionOwner::StorageService {
                    generation: owner,
                    mounted: true,
                    ..
                } if owner == generation
            ) && let Some(slot) = entry.service_slot
            {
                out.push(slot);
            }
        }
    }

    /// The place of each volume that this start of the service mounted.
    pub fn mounted_slots(&self, generation: u64) -> Vec<usize> {
        let mut out = Vec::new();
        self.mounted_slots_into(generation, &mut out);
        out
    }

    /// A new look at a disk found these partitions: their numbers and their file systems. Returns true when no look
    /// before could read one of them and a volume behind it already got its name. The new volumes of this disk then
    /// stay unknown.
    pub fn answers_too_late(&mut self, disk: usize, parts: &[(usize, FsKind)]) -> bool {
        // A partition that comes after a whole look is a new one, so it takes the next name.
        let was_read = self.memory.get(disk).is_some_and(Option::is_some);
        let is_late = !was_read
            && parts
                .iter()
                .any(|&(part, kind)| self.check_late_part(disk, part, kind));
        if is_late {
            self.renamed = Some(disk);
        }
        is_late
    }

    fn check_late_part(&self, disk: usize, part: usize, kind: FsKind) -> bool {
        let is_known = |desc: &PartitionDesc| (desc.disk_idx, desc.part_num) == (disk, part);
        let took_name = |desc: &PartitionDesc| {
            (desc.disk_idx, desc.part_num) > (disk, part)
                && desc.fs_kind == kind
                && desc.vol_name.starts_with(kind.vol_prefix())
                && !self.identities.is_persisted(&desc.vol_name)
        };
        self.entries.iter().all(|entry| !is_known(&entry.desc))
            && self.entries.iter().any(|entry| took_name(&entry.desc))
    }

    /// Writes the first unused volume name for `kind` into `out` without allocating a `String`.
    pub fn free_name_into(&self, kind: FsKind, out: &mut String) {
        out.clear();
        let prefix = kind.vol_prefix();
        let mut stack = [0u8; 32];
        let p_len = prefix.len().min(stack.len());
        stack[..p_len].copy_from_slice(&prefix.as_bytes()[..p_len]);
        let mut num_buf = [0u8; 20];
        for number in 0.. {
            let digits = format_decimal_usize(number, &mut num_buf);
            let total = p_len + digits.len();
            if total <= stack.len() {
                stack[p_len..total].copy_from_slice(digits.as_bytes());
                if let Ok(candidate) = core::str::from_utf8(&stack[..total])
                    && !self.identities.reserves(candidate)
                    && self
                        .entries
                        .iter()
                        .all(|entry| entry.desc.vol_name != candidate)
                {
                    out.push_str(candidate);
                    return;
                }
            }
        }
    }

    /// The first name that no volume of this file system has.
    pub fn free_name(&self, kind: FsKind) -> String {
        let mut out = String::new();
        self.free_name_into(kind, &mut out);
        out
    }

    /// First unused numeric suffix for `kind` (skipping both registered volumes and persisted
    /// volume-identity reservations).
    pub fn free_number(&self, kind: FsKind) -> Option<usize> {
        let name = self.free_name(kind);
        name.strip_prefix(kind.vol_prefix())?.parse().ok()
    }

    /// Registers a discovered physical partition (ignores duplicates or invalid ranges).
    pub fn register_partition(&mut self, desc: PartitionDesc) -> bool {
        if desc.vol_name.is_empty()
            || desc.byte_len == 0
            || desc.byte_start.checked_add(desc.byte_len).is_none()
            || desc.sector_size < 512
        {
            return false;
        }
        if self.entries.iter().any(|e| {
            e.desc.vol_name == desc.vol_name
                || (e.desc.disk_idx == desc.disk_idx
                    && ranges_overlap(
                        e.desc.byte_start,
                        e.desc.byte_end(),
                        desc.byte_start,
                        desc.byte_end(),
                    ))
        }) {
            return false;
        }
        let collides_legacy = self.legacy_ranges.iter().any(|r| {
            r.disk_idx == desc.disk_idx
                && ranges_overlap(r.byte_start, r.byte_end, desc.byte_start, desc.byte_end())
        });
        self.entries.push(PartitionEntry {
            desc,
            owner: if collides_legacy {
                PartitionOwner::LegacyCranvol
            } else {
                PartitionOwner::HostReadOnly
            },
            service_slot: None,
            needs_mount: false,
            crashes: Vec::new(),
        });
        true
    }

    #[inline]
    fn entry_file_map_kind(entry: &PartitionEntry) -> FileMap {
        match entry.owner {
            PartitionOwner::HostReadOnly | PartitionOwner::LegacyCranvol => FileMap::Host,
            PartitionOwner::StorageService {
                mounted: true,
                rw: true,
                generation,
            } => FileMap::Service(generation),
            PartitionOwner::StorageService {
                mounted: true,
                rw: false,
                ..
            } => FileMap::ReadOnly,
            _ => FileMap::Later,
        }
    }

    /// Borrowed zero-allocation lookup equivalent to [`Self::file_map`].
    pub fn file_map_ref(
        &self,
        disk_idx: usize,
        byte_start: u64,
    ) -> Option<(&PartitionDesc, FileMap)> {
        let entry = self
            .entries
            .iter()
            .find(|e| e.desc.disk_idx == disk_idx && e.desc.byte_start == byte_start)?;
        Some((&entry.desc, Self::entry_file_map_kind(entry)))
    }

    /// Borrowed zero-allocation lookup equivalent to [`Self::file_map_by_vol`].
    pub fn file_map_by_vol_ref(&self, vol_name: &str) -> Option<(&PartitionDesc, FileMap)> {
        let entry = self.entries.iter().find(|e| e.desc.vol_name == vol_name)?;
        Some((&entry.desc, Self::entry_file_map_kind(entry)))
    }

    /// Returns the partition that starts at this byte and who can tell the blocks of its files.
    pub fn file_map(&self, disk_idx: usize, byte_start: u64) -> Option<(PartitionDesc, FileMap)> {
        let (desc, map) = self.file_map_ref(disk_idx, byte_start)?;
        Some((desc.clone(), map))
    }

    /// Returns the partition named `vol_name` (such as `"vol0"`) and who can tell the blocks of its files.
    pub fn file_map_by_vol(&self, vol_name: &str) -> Option<(PartitionDesc, FileMap)> {
        let (desc, map) = self.file_map_by_vol_ref(vol_name)?;
        Some((desc.clone(), map))
    }

    /// Notes that CranOS writes these blocks of a file past its file system, like Linux writes a swap
    /// file. The storage service can mount the partition meanwhile. It refuses each request that reads,
    /// changes or moves the file. Returns the number of the claim.
    pub fn claim_file(
        &mut self,
        disk_idx: usize,
        path: &str,
        extents: Vec<PhysicalExtent>,
    ) -> Result<u64, &'static str> {
        let bytes = extents.iter().map(|e| e.len).sum();
        self.add_claim(disk_idx, path, bytes, false, extents)
    }

    /// Notes that CranOS reads the blocks of the first `bytes` of a file past its file system. The storage service
    /// lets others read the file, and it refuses each change.
    pub fn claim_for_reading(
        &mut self,
        disk_idx: usize,
        path: &str,
        bytes: u64,
        extents: Vec<PhysicalExtent>,
    ) -> Result<u64, &'static str> {
        self.add_claim(disk_idx, path, bytes, true, extents)
    }

    fn add_claim(
        &mut self,
        disk_idx: usize,
        path: &str,
        bytes: u64,
        only_reads: bool,
        extents: Vec<PhysicalExtent>,
    ) -> Result<u64, &'static str> {
        if extents.is_empty() {
            return Err("the file has no clear place on the disk");
        }
        if self.has_file(path) {
            return Err("the file is already in use");
        }
        let mut spans = Vec::with_capacity(extents.len());
        let mut sorted = true;
        let mut prev_end = 0u64;
        for e in &extents {
            let start = e.phys_start;
            let end = start + e.len;
            if !spans.is_empty() && start < prev_end {
                sorted = false;
            }
            prev_end = end;
            spans.push((start, end));
        }
        if !sorted {
            spans.sort_unstable();
            if spans.windows(2).any(|pair| pair[0].1 > pair[1].0) {
                return Err("the file has no clear place on the disk");
            }
        }
        let in_use = |&(start, end): &(u64, u64)| {
            self.files
                .iter()
                .any(|file| file.overlaps(disk_idx, start, end))
                || self.legacy_ranges.iter().any(|r| {
                    r.disk_idx == disk_idx && ranges_overlap(r.byte_start, r.byte_end, start, end)
                })
        };
        if spans.iter().any(in_use) {
            return Err("the file is already in use");
        }
        self.last_file += 1;
        let id = self.last_file;
        let min_start = spans[0].0;
        let max_end = spans[spans.len() - 1].1;
        self.files.push(FileClaim {
            id,
            only_reads,
            bytes,
            disk_idx,
            path: String::from(path),
            extents,
            spans,
            min_start,
            max_end,
        });
        Ok(id)
    }

    /// Ends a claim and returns the path of the file.
    pub fn release_file(&mut self, id: u64) -> Option<String> {
        let at = self.files.iter().position(|file| file.id == id)?;
        Some(self.files.swap_remove(at).path)
    }

    pub fn has_file(&self, path: &str) -> bool {
        self.files.iter().any(|file| file.path == path)
    }

    /// Returns false when the places of this claim are not safe any more.
    pub fn holds_claim(&self, id: u64) -> bool {
        self.files.iter().any(|file| file.id == id)
    }

    /// Populates `out` with claimed files belonging to `generation`, reusing existing element
    /// `String` and `Vec<u8>` capacities for zero steady-state allocations.
    pub fn files_of_service_into(&self, generation: u64, out: &mut Vec<(String, u64, Vec<u8>)>) {
        let mut written = 0usize;
        for entry in self
            .entries
            .iter()
            .filter(|e| e.owner.generation() == Some(generation))
        {
            for file in self
                .files
                .iter()
                .filter(|file| !file.only_reads && entry.desc.holds(file))
            {
                let bytes = file.bytes;
                if let Some((dst_path, dst_bytes, dst_parts)) = out.get_mut(written) {
                    dst_path.clear();
                    dst_path.push_str(&file.path);
                    *dst_bytes = bytes;
                    parts_to_bytes_into(&entry.desc, &file.extents, dst_parts);
                } else {
                    out.push((
                        file.path.clone(),
                        bytes,
                        parts_to_bytes(&entry.desc, &file.extents),
                    ));
                }
                written += 1;
            }
        }
        out.truncate(written);
    }

    /// Returns the path, the size and the parts of each claimed file on the volumes of this start of
    /// the service.
    pub fn files_of_service(&self, generation: u64) -> Vec<(String, u64, Vec<u8>)> {
        let mut found = Vec::new();
        self.files_of_service_into(generation, &mut found);
        found
    }

    /// Returns each file on the volumes of this start of the service that CranOS only reads.
    pub fn read_files_of_service(&self, generation: u64) -> Vec<ReadFile> {
        let mut found = Vec::new();
        for entry in &self.entries {
            if entry.owner.generation() != Some(generation) {
                continue;
            }
            for file in &self.files {
                if file.only_reads && entry.desc.holds(file) {
                    found.push(ReadFile {
                        id: file.id,
                        path: file.path.clone(),
                        bytes: file.bytes,
                        parts: parts_with_holes_to_bytes(&entry.desc, file.bytes, &file.extents),
                    });
                }
            }
        }
        found
    }

    /// Notes that this start of the service protects claimed files until it ends.
    pub fn add_protector(&mut self, generation: u64) {
        // A service can report twice.
        if !self.protects_files(generation) {
            self.protectors.push(generation);
        }
    }

    pub fn protects_files(&self, generation: u64) -> bool {
        self.protectors.contains(&generation)
    }

    pub fn has_protector(&self) -> bool {
        !self.protectors.is_empty()
    }

    /// Returns the start of the service that has the volume of this path and protects claimed files.
    pub fn protector_of(&self, path: &str) -> Option<u64> {
        let vol = path.split('/').nth(1)?;
        let entry = self.entries.iter().find(|e| e.desc.vol_name == vol)?;
        entry
            .owner
            .generation()
            .filter(|&generation| self.protects_files(generation))
    }

    /// Reserves a legacy `CRANVOL1` byte range; fails if `storage-service` owns an overlapping partition.
    pub fn claim_legacy_range(
        &mut self,
        disk_idx: usize,
        byte_start: u64,
        byte_len: u64,
    ) -> Result<(), &'static str> {
        let byte_end = byte_start
            .checked_add(byte_len)
            .ok_or("legacy range overflow")?;
        if byte_len == 0 {
            return Err("empty legacy range");
        }
        for entry in &self.entries {
            if entry.desc.disk_idx == disk_idx
                && ranges_overlap(
                    entry.desc.byte_start,
                    entry.desc.byte_end(),
                    byte_start,
                    byte_end,
                )
            {
                match entry.owner {
                    PartitionOwner::StorageService { .. } | PartitionOwner::Unmounting { .. } => {
                        return Err("partition is exclusively leased to storage-service");
                    }
                    PartitionOwner::HostReadOnly | PartitionOwner::LegacyCranvol => {}
                }
            }
        }
        self.legacy_ranges.push(LegacyRange {
            disk_idx,
            byte_start,
            byte_end,
        });
        for entry in &mut self.entries {
            if entry.desc.disk_idx == disk_idx
                && ranges_overlap(
                    entry.desc.byte_start,
                    entry.desc.byte_end(),
                    byte_start,
                    byte_end,
                )
            {
                entry.owner = PartitionOwner::LegacyCranvol;
            }
        }
        Ok(())
    }

    /// Releases a previously claimed legacy `CRANVOL1` byte range.
    pub fn release_legacy_range(&mut self, disk_idx: usize, byte_start: u64, byte_len: u64) {
        let byte_end = byte_start.saturating_add(byte_len);
        if let Some(pos) = self.legacy_ranges.iter().position(|r| {
            r.disk_idx == disk_idx && r.byte_start == byte_start && r.byte_end == byte_end
        }) {
            self.legacy_ranges.swap_remove(pos);
        }
        for entry in &mut self.entries {
            if entry.owner == PartitionOwner::LegacyCranvol {
                let still_claimed = self.legacy_ranges.iter().any(|r| {
                    r.disk_idx == entry.desc.disk_idx
                        && ranges_overlap(
                            r.byte_start,
                            r.byte_end,
                            entry.desc.byte_start,
                            entry.desc.byte_end(),
                        )
                });
                if !still_claimed {
                    entry.owner = PartitionOwner::HostReadOnly;
                }
            }
        }
    }

    /// Returns true when this start of the service has a volume open.
    pub fn has_mounted(&self, generation: u64) -> bool {
        self.entries.iter().any(|entry| {
            matches!(entry.owner, PartitionOwner::StorageService { generation: g, mounted: true, .. } if g == generation)
        })
    }

    /// Forgets the partitions of a disk that is gone. Its service gets an error for each request.
    pub fn remove_disk(&mut self, disk_idx: usize) {
        self.entries.retain(|entry| entry.desc.disk_idx != disk_idx);
    }

    /// Starts a new `storage-service` generation, leasing up to `MAX_STORAGE_PARTITIONS`
    /// eligible physical partitions exclusively (skipping ESP RW, `LegacyCranvol`, and unknown FS).
    /// The service gets only the partitions of the disks that `takes` names.
    pub fn claim_partitions_for_service(
        &mut self,
        takes: impl Fn(usize) -> bool,
    ) -> (u64, Vec<LeasedPartitionSlot>) {
        self.last_generation = self.last_generation.wrapping_add(1).max(1);
        let generation = self.last_generation;
        let max_slots = self.entries.len().min(MAX_STORAGE_PARTITIONS);
        let mut slots = Vec::with_capacity(max_slots);
        let closed = self.closed.is_closed();
        for entry in &mut self.entries {
            if slots.len() >= MAX_STORAGE_PARTITIONS {
                break;
            }
            if entry.owner != PartitionOwner::HostReadOnly || !takes(entry.desc.disk_idx) {
                continue;
            }
            if entry.desc.fs_kind.linux_mount_type().is_none() {
                continue;
            }
            // Protect UEFI boot ESP from storage-service ownership; CranOS FAT32 owns ESP config.
            if entry.desc.is_esp {
                continue;
            }
            let by_windows = Self::windows_close_reason(&self.windows, &entry.desc).is_some();
            let faulted_disk = self.acknowledged_unknown.contains(&entry.desc.disk_idx)
                && self
                    .memory
                    .get(entry.desc.disk_idx)
                    .copied()
                    .flatten()
                    .is_none();
            let rw = entry.desc.writable_backing
                && entry.desc.fs_kind.supports_rw()
                && !closed
                && !faulted_disk
                && !by_windows;
            let slot = slots.len();
            let claimed = self
                .files
                .iter()
                .any(|file| !file.only_reads && entry.desc.holds(file));
            let serial = entry.desc.virtio_serial(slot, rw, claimed);
            entry.owner = PartitionOwner::StorageService {
                generation,
                rw,
                mounted: false,
            };
            entry.service_slot = Some(slot);
            slots.push(LeasedPartitionSlot {
                slot,
                mmio_base: STORAGE_PART_MMIO_BASE + (slot as u64) * STORAGE_PART_MMIO_STRIDE,
                desc: entry.desc.clone(),
                rw,
                serial,
            });
        }
        (generation, slots)
    }

    /// Records the actual mount outcome reported by `storage-service` (`OP_HELLO`).
    /// Never upgrades an `ro` lease to `rw`, and cleanly downgrades `rw -> ro` when the
    /// filesystem driver falls back to read-only (e.g. dirty NTFS hibernation flag).
    pub fn confirm_mounted(&mut self, generation: u64, vol_name: &str, actual_rw: bool) -> bool {
        let Some(entry) = self
            .entries
            .iter_mut()
            .find(|e| e.desc.vol_name == vol_name)
        else {
            return false;
        };
        let PartitionOwner::StorageService {
            generation: g,
            rw: leased_rw,
            ..
        } = entry.owner
        else {
            return false;
        };
        if g != generation {
            return false;
        }
        entry.owner = PartitionOwner::StorageService {
            generation,
            rw: leased_rw && actual_rw,
            mounted: true,
        };
        entry.needs_mount = false;
        true
    }

    /// Marks all partitions owned by `generation` as `Unmounting` before flush/umount.
    pub fn begin_unmount(&mut self, generation: u64) -> usize {
        let mut count = 0;
        for entry in &mut self.entries {
            if let PartitionOwner::StorageService {
                generation: g,
                rw,
                mounted,
            } = entry.owner
                && g == generation
            {
                entry.owner = PartitionOwner::Unmounting {
                    generation,
                    rw,
                    mounted,
                };
                count += 1;
            }
        }
        count
    }

    /// Takes [`Self::begin_unmount`] back when the service never got the request.
    pub fn cancel_unmount(&mut self, generation: u64) {
        for entry in &mut self.entries {
            if let PartitionOwner::Unmounting {
                generation: g,
                rw,
                mounted,
            } = entry.owner
                && g == generation
            {
                entry.owner = PartitionOwner::StorageService {
                    generation,
                    rw,
                    mounted,
                };
            }
        }
    }

    /// The service unmounted each volume, so the disks have all changes.
    pub fn unmounted(&mut self, generation: u64) {
        for entry in &mut self.entries {
            if let PartitionOwner::Unmounting {
                generation: g,
                mounted,
                ..
            } = &mut entry.owner
                && *g == generation
            {
                *mounted = false;
            }
            // The guest can end before CranOS reads its answer.
            if entry
                .crashes
                .pop_if(|(crashed, _)| *crashed == generation)
                .is_some()
            {
                entry.needs_mount = false;
            }
        }
    }

    /// Returns true when somebody asked the service of this start to end.
    pub fn is_asked_to_end(&self, generation: u64) -> bool {
        self.entries.iter().any(|entry| {
            matches!(entry.owner, PartitionOwner::Unmounting { generation: g, .. } if g == generation)
        })
    }

    /// Returns true when a disk has changes that only the next mount brings to their place.
    pub fn needs_mount(&self) -> bool {
        self.entries.iter().any(|entry| entry.needs_mount)
    }

    /// The guest of this start ended. A disk without [`Self::unmounted`] needs the next mount. The lease
    /// goes on until [`Self::release_service_generation`], because CranOS can have open work for the disk.
    pub fn service_ended(&mut self, generation: u64, now: Time) {
        for entry in &mut self.entries {
            let known = entry
                .crashes
                .last()
                .is_some_and(|(crashed, _)| *crashed == generation);
            if let PartitionOwner::StorageService {
                generation: g,
                rw: true,
                mounted: true,
            }
            | PartitionOwner::Unmounting {
                generation: g,
                rw: true,
                mounted: true,
            } = entry.owner
                && g == generation
                && !known
            {
                entry.needs_mount = true;
                entry.crashes.push((generation, now));
            }
        }
    }

    /// Ends the lease of `generation`.
    pub fn release_service_generation(&mut self, generation: u64, now: Time) -> usize {
        self.service_ended(generation, now);
        self.protectors.retain(|&protector| protector != generation);
        let mut released = 0;
        for entry in &mut self.entries {
            if entry.owner.generation() == Some(generation) {
                entry.owner = PartitionOwner::HostReadOnly;
                entry.service_slot = None;
                released += 1;
            }
        }
        released
    }

    /// Returns `Some((generation, rw))` if `vol_name` is actively mounted by `storage-service`
    /// and ready to serve VFS2 RPCs.
    pub fn active_service_vol(&self, vol_name: &str) -> Option<(u64, bool)> {
        let entry = self.entries.iter().find(|e| e.desc.vol_name == vol_name)?;
        match entry.owner {
            PartitionOwner::StorageService {
                generation,
                rw,
                mounted: true,
            } => Some((generation, rw)),
            _ => None,
        }
    }

    /// A direct read of a disk with open changes could find an old file.
    pub fn direct_read(&self, vol_name: &str) -> DirectRead {
        let Some(entry) = self
            .entries
            .iter()
            .find(|entry| entry.desc.vol_name == vol_name)
        else {
            return DirectRead::Allowed;
        };
        match entry.owner {
            PartitionOwner::Unmounting { mounted: true, .. } => DirectRead::AfterUnmount,
            _ if entry.needs_mount => DirectRead::AfterMount,
            _ => DirectRead::Allowed,
        }
    }

    /// Returns true when a crash of the service can have taken one of these changes.
    pub fn lost_changes(&self, vol_name: &str, unsaved: Unsaved) -> bool {
        let entry = self
            .entries
            .iter()
            .find(|entry| entry.desc.vol_name == vol_name);
        entry.is_some_and(|entry| entry.crashes.iter().any(|(_, at)| unsaved.lost_at(*at)))
    }

    /// The time of the last crash of a service that could write this volume.
    pub fn last_crash(&self, vol_name: &str) -> Option<Time> {
        let entry = self
            .entries
            .iter()
            .find(|entry| entry.desc.vol_name == vol_name)?;
        entry.crashes.last().map(|(_, at)| *at)
    }

    /// Returns `true` when `vol_name` is leased to `storage-service` (mounted or unmounting)
    /// and host bootstrap RO caches must not serve stale direct reads from it.
    pub fn is_owned_by_service(&self, vol_name: &str) -> bool {
        self.entries.iter().any(|e| {
            e.desc.vol_name == vol_name
                && matches!(
                    e.owner,
                    PartitionOwner::StorageService { .. } | PartitionOwner::Unmounting { .. }
                )
        })
    }

    /// Validates a `storage-service` VirtIO-blk I/O request against the partition's exact physical
    /// bounds and RW permission, returning `(physical_disk_idx, physical_byte_offset)`.
    /// The service never writes into a claimed file. When it does, its view of the file system is
    /// wrong, so the volume becomes read-only.
    pub fn bounds_check_io(
        &mut self,
        generation: u64,
        slot: usize,
        part_byte_offset: u64,
        byte_len: usize,
        is_write: bool,
    ) -> Result<(usize, u64), &'static str> {
        let entry = self
            .entries
            .iter_mut()
            .find(|e| e.service_slot == Some(slot) && e.owner.generation() == Some(generation))
            .ok_or("this storage service has no such partition")?;
        let (PartitionOwner::StorageService { rw, .. } | PartitionOwner::Unmounting { rw, .. }) =
            entry.owner
        else {
            return Err("partition not owned by storage-service");
        };
        if is_write && !rw {
            return Err("write denied on read-only partition lease");
        }
        let end = part_byte_offset
            .checked_add(byte_len as u64)
            .ok_or("partition I/O offset overflow")?;
        if end > entry.desc.byte_len {
            return Err("partition I/O exceeds leased partition bounds");
        }
        let phys_off = entry
            .desc
            .byte_start
            .checked_add(part_byte_offset)
            .ok_or("physical disk offset overflow")?;
        let phys_end = phys_off + byte_len as u64;
        if is_write
            && self
                .files
                .iter()
                .any(|f| f.overlaps(entry.desc.disk_idx, phys_off, phys_end))
        {
            if let PartitionOwner::StorageService { rw, .. }
            | PartitionOwner::Unmounting { rw, .. } = &mut entry.owner
            {
                *rw = false;
            }
            return Err(CLAIMED_WRITE);
        }
        Ok((entry.desc.disk_idx, phys_off))
    }

    /// Snapshot of all registered partitions and their current ownership written into `out`,
    /// reusing existing `vol_name` and `volume_id` capacities for zero steady-state allocations.
    pub fn snapshot_into(&self, out: &mut Vec<(PartitionDesc, PartitionOwner)>) {
        let count = self.entries.len();
        out.truncate(count);
        for (dst, src) in out.iter_mut().zip(self.entries.iter()) {
            dst.0.vol_name.clear();
            dst.0.vol_name.push_str(&src.desc.vol_name);
            dst.0.disk_idx = src.desc.disk_idx;
            dst.0.part_num = src.desc.part_num;
            dst.0.byte_start = src.desc.byte_start;
            dst.0.byte_len = src.desc.byte_len;
            dst.0.sector_size = src.desc.sector_size;
            dst.0.fs_kind = src.desc.fs_kind;
            dst.0.is_esp = src.desc.is_esp;
            dst.0.writable_backing = src.desc.writable_backing;
            dst.0.volume_id.clear();
            dst.0.volume_id.extend_from_slice(&src.desc.volume_id);
            dst.1 = src.owner;
        }
        for e in &self.entries[out.len()..] {
            out.push((e.desc.clone(), e.owner));
        }
    }

    /// Snapshot of all registered partitions and their current ownership for telemetry/UI.
    pub fn snapshot(&self) -> Vec<(PartitionDesc, PartitionOwner)> {
        let mut out = Vec::with_capacity(self.entries.len());
        self.snapshot_into(&mut out);
        out
    }
}

#[inline]
fn format_decimal_usize(mut n: usize, buf: &mut [u8; 20]) -> &str {
    let mut idx = buf.len();
    loop {
        idx -= 1;
        buf[idx] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    // SAFETY-free ASCII digits always valid UTF-8.
    core::str::from_utf8(&buf[idx..]).unwrap_or("0")
}

#[inline]
fn push_limited_chars(out: &mut String, rem: &mut usize, s: &str) {
    for ch in s.chars() {
        if *rem == 0 {
            break;
        }
        out.push(ch);
        *rem -= 1;
    }
}
