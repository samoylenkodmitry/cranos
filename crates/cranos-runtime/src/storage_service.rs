//! Single-owner multi-filesystem storage lease table and filesystem signature prober.
//!
//! Guarantees that no physical disk partition is ever mounted read-write by two kernels
//! simultaneously (eliminating dual-mount corruption across `ext4`, `ntfs3`, `btrfs`, `xfs`,
//! `exfat`, `vfat`, `f2fs`, and `iso9660`) while allowing arbitrary concurrent containers
//! and CranOS native apps to share files safely through one isolated `storage-service` VM.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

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
            Self::Ext4 | Self::Ntfs | Self::Btrfs | Self::Xfs | Self::Exfat | Self::Vfat | Self::F2fs
        )
    }
}

/// Identifies the filesystem on a partition from its standard superblock windows:
/// - `off_0`: bytes `[0..512]` (boot sector / XFS superblock / NTFS / exFAT / FAT BPB)
/// - `off_1024`: bytes `[1024..1152]` (ext2/3/4 magic at `+56`, F2FS magic at `+0`)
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
}

impl PartitionDesc {
    /// End byte offset (exclusive) on the physical disk.
    pub const fn byte_end(&self) -> u64 {
        self.byte_start.saturating_add(self.byte_len)
    }

    /// Formats the compact VirtIO-blk serial (`<= 20` bytes): `"p{slot}:{vol}:{fs}:{rw|ro}"`.
    pub fn virtio_serial(&self, slot: usize, rw: bool) -> String {
        let mode = if rw { "rw" } else { "ro" };
        let fs = self.fs_kind.linux_mount_type().unwrap_or("auto");
        let full = format!("p{slot}:{}:{fs}:{mode}", self.vol_name);
        if full.len() <= VIRTIO_BLK_ID_BYTES {
            full
        } else {
            // Preserve slot, vol_name, and mode within 20 bytes if a future label is long.
            let short = format!("p{slot}:{}:{mode}", self.vol_name);
            short.chars().take(VIRTIO_BLK_ID_BYTES).collect()
        }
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

/// Single-owner partition lease table preventing dual-mount corruption between CranOS,
/// legacy `CRANVOL1` volumes, and the isolated multi-FS `storage-service` VM.
#[derive(Default)]
pub struct StorageLeaseTable {
    entries: Vec<PartitionEntry>,
    legacy_ranges: Vec<LegacyRange>,
    active_generation: u64,
}

impl StorageLeaseTable {
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
            legacy_ranges: Vec::new(),
            active_generation: 0,
        }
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
        });
        true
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

    /// Starts a new `storage-service` generation, leasing up to `MAX_STORAGE_PARTITIONS`
    /// eligible physical partitions exclusively (skipping ESP RW, `LegacyCranvol`, and unknown FS).
    pub fn claim_partitions_for_service(&mut self) -> (u64, Vec<LeasedPartitionSlot>) {
        self.active_generation = self.active_generation.wrapping_add(1).max(1);
        let generation = self.active_generation;
        let mut slots = Vec::new();
        for entry in &mut self.entries {
            if slots.len() >= MAX_STORAGE_PARTITIONS {
                break;
            }
            if entry.owner != PartitionOwner::HostReadOnly {
                continue;
            }
            if entry.desc.fs_kind.linux_mount_type().is_none() {
                continue;
            }
            // Protect UEFI boot ESP from storage-service ownership; CranOS FAT32 owns ESP config.
            if entry.desc.is_esp {
                continue;
            }
            let rw = entry.desc.writable_backing && entry.desc.fs_kind.supports_rw();
            let slot = slots.len();
            let serial = entry.desc.virtio_serial(slot, rw);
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
        let Some(entry) = self.entries.iter_mut().find(|e| e.desc.vol_name == vol_name) else {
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
        true
    }

    /// Marks all partitions owned by `generation` as `Unmounting` before flush/umount.
    pub fn begin_unmount(&mut self, generation: u64) -> usize {
        let mut count = 0;
        for entry in &mut self.entries {
            if let PartitionOwner::StorageService { generation: g, rw, mounted } = entry.owner
                && g == generation
            {
                entry.owner = PartitionOwner::Unmounting { generation, rw, mounted };
                count += 1;
            }
        }
        count
    }

    /// Takes [`Self::begin_unmount`] back when the service never got the request.
    pub fn cancel_unmount(&mut self, generation: u64) {
        for entry in &mut self.entries {
            if let PartitionOwner::Unmounting { generation: g, rw, mounted } = entry.owner
                && g == generation
            {
                entry.owner = PartitionOwner::StorageService { generation, rw, mounted };
            }
        }
    }

    /// Releases all partitions belonging to `generation` back to `HostReadOnly` after clean
    /// `storage-service` shutdown/unmount.
    pub fn release_service_generation(&mut self, generation: u64) -> usize {
        let mut released = 0;
        for entry in &mut self.entries {
            let owned_by_gen = matches!(
                entry.owner,
                PartitionOwner::StorageService { generation: g, .. }
                    | PartitionOwner::Unmounting { generation: g, .. }
                    if g == generation
            );
            if owned_by_gen {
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
    pub fn bounds_check_io(
        &self,
        generation: u64,
        slot: usize,
        part_byte_offset: u64,
        byte_len: usize,
        is_write: bool,
    ) -> Result<(usize, u64), &'static str> {
        let entry = self
            .entries
            .iter()
            .find(|e| e.service_slot == Some(slot))
            .ok_or("unknown storage partition slot")?;
        let (owner_gen, rw) = match entry.owner {
            PartitionOwner::StorageService { generation: g, rw, .. } => (g, rw),
            PartitionOwner::Unmounting { generation: g, rw, .. } => (g, rw),
            PartitionOwner::HostReadOnly | PartitionOwner::LegacyCranvol => {
                return Err("partition not owned by storage-service");
            }
        };
        if owner_gen != generation {
            return Err("stale storage-service generation");
        }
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
        Ok((entry.desc.disk_idx, phys_off))
    }

    /// Snapshot of all registered partitions and their current ownership for telemetry/UI.
    pub fn snapshot(&self) -> Vec<(PartitionDesc, PartitionOwner)> {
        self.entries
            .iter()
            .map(|e| (e.desc.clone(), e.owner))
            .collect()
    }
}
