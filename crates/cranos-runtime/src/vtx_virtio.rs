//! Pure-safe VirtIO 1.2 `virtio-mmio` v2 Block Device (`VIRTIO_ID_BLOCK = 2`) for Intel VT-x
//! guests (`#![forbid(unsafe_code)]`, `#![no_std]` + `alloc`).
//!
//! Reuses CranOS's [`crate::virtio_blk`] request validator and descriptor stepper so every block
//! request enforces sector alignment, read-only guards, disk bounds, and guest memory bounds
//! without duplicating protocol state machines, paired with a cycle-safe split-virtqueue walker,
//! CRC32-verified snapshot/restore (`CRNVTXV1`), and a verified 64-bit guest probe image.

#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;

use crate::npt_plan::{PAGE_2M, PAGE_4K};
use crate::virtio_blk::{
    Descriptor as BlkDescriptor, Disk as BlkDisk, Header as BlkHeader, IO_ERROR, OK,
    Request as BlkRequest, Step as BlkStep, UNSUPPORTED,
};
use crate::vtx_ept::{
    DEFAULT_GUEST_PAT, EFER_LMA, EFER_LME, VmcsGuestState, VmcsValidationError, VmxCapabilities,
};
use crate::vtx_mmio::crc32_ieee;
use crate::win_snapshot::bin::{BinReader, BinWriter};

// ============================================================================
// VirtIO 1.2 MMIO v2 Architectural Constants
// ============================================================================

/// VirtIO MMIO magic register value (`"virt"` little-endian).
pub const VIRTIO_MMIO_MAGIC: u32 = 0x7472_6976;
/// Modern VirtIO 1.2 MMIO transport version (`2`).
pub const VIRTIO_MMIO_VERSION_MODERN: u32 = 2;
/// VirtIO subsystem device ID for block devices (`2`).
pub const VIRTIO_DEVICE_ID_BLK: u32 = 2;
/// VirtIO MMIO vendor ID (`"QEMU"`).
pub const VIRTIO_VENDOR_ID_CRANOS: u32 = 0x554D_4551;

/// Default VirtIO-MMIO block device base GPA (`0xD000_0000`).
pub const VTX_VIRTIO_MMIO_GPA: u64 = 0xD000_0000;
/// VirtIO-MMIO register window size (4 KiB).
pub const VTX_VIRTIO_MMIO_SIZE: u64 = 0x1000;
/// Default IOAPIC GSI line assigned to the Intel VT-x VirtIO-MMIO block device.
pub const VTX_VIRTIO_GSI: u8 = 5;

/// Sector size in bytes (`512`).
pub const VIRTIO_BLK_SECTOR_BYTES: usize = 512;
/// Maximum supported queue size for Queue 0 (`128` descriptors).
pub const VTX_VIRTIO_QUEUE_MAX: u32 = 128;
/// Maximum descriptors permitted in a single virtqueue chain (cycle & DoS bound).
pub const VTX_VIRTIO_MAX_CHAIN_LEN: usize = 16;

/// Register offset `0x000`: Magic value (`0x7472_6976`).
pub const REG_MAGIC_VALUE: u64 = 0x000;
/// Register offset `0x004`: Transport version (`2`).
pub const REG_VERSION: u64 = 0x004;
/// Register offset `0x008`: VirtIO device ID (`2` = block).
pub const REG_DEVICE_ID: u64 = 0x008;
/// Register offset `0x00C`: Vendor ID.
pub const REG_VENDOR_ID: u64 = 0x00C;
/// Register offset `0x010`: Device feature word selected by `REG_DEVICE_FEATURES_SEL`.
pub const REG_DEVICE_FEATURES: u64 = 0x010;
/// Register offset `0x014`: Device feature word selector (`0` = low 32, `1` = high 32).
pub const REG_DEVICE_FEATURES_SEL: u64 = 0x014;
/// Register offset `0x020`: Driver feature word selected by `REG_DRIVER_FEATURES_SEL`.
pub const REG_DRIVER_FEATURES: u64 = 0x020;
/// Register offset `0x024`: Driver feature word selector (`0` = low 32, `1` = high 32).
pub const REG_DRIVER_FEATURES_SEL: u64 = 0x024;
/// Register offset `0x030`: Virtual queue index selector.
pub const REG_QUEUE_SEL: u64 = 0x030;
/// Register offset `0x034`: Maximum queue size for `REG_QUEUE_SEL`.
pub const REG_QUEUE_NUM_MAX: u64 = 0x034;
/// Register offset `0x038`: Active queue size programmed by driver.
pub const REG_QUEUE_NUM: u64 = 0x038;
/// Register offset `0x044`: Queue ready flag (`1` when active).
pub const REG_QUEUE_READY: u64 = 0x044;
/// Register offset `0x050`: Queue notification doorbell.
pub const REG_QUEUE_NOTIFY: u64 = 0x050;
/// Register offset `0x060`: Interrupt status bitmask (bit 0 = used buffer notification).
pub const REG_INTERRUPT_STATUS: u64 = 0x060;
/// Register offset `0x064`: Interrupt acknowledge bitmask (write-1-to-clear).
pub const REG_INTERRUPT_ACK: u64 = 0x064;
/// Register offset `0x070`: Device status register (writing `0` resets device).
pub const REG_STATUS: u64 = 0x070;
/// Register offset `0x080`: Descriptor table GPA low 32 bits.
pub const REG_QUEUE_DESC_LOW: u64 = 0x080;
/// Register offset `0x084`: Descriptor table GPA high 32 bits.
pub const REG_QUEUE_DESC_HIGH: u64 = 0x084;
/// Register offset `0x090`: Available (driver) ring GPA low 32 bits.
pub const REG_QUEUE_DRIVER_LOW: u64 = 0x090;
/// Register offset `0x094`: Available (driver) ring GPA high 32 bits.
pub const REG_QUEUE_DRIVER_HIGH: u64 = 0x094;
/// Register offset `0x0A0`: Used (device) ring GPA low 32 bits.
pub const REG_QUEUE_DEVICE_LOW: u64 = 0x0A0;
/// Register offset `0x0A4`: Used (device) ring GPA high 32 bits.
pub const REG_QUEUE_DEVICE_HIGH: u64 = 0x0A4;
/// Register offset `0x0FC`: Configuration atomicity generation counter.
pub const REG_CONFIG_GENERATION: u64 = 0x0FC;
/// Register offset `0x100`: Start of VirtIO block device configuration space (`capacity: u64`).
pub const REG_CONFIG_BASE: u64 = 0x100;

/// Feature bit 1: maximum single segment size (`size_max`).
pub const VIRTIO_BLK_F_SIZE_MAX: u64 = 1 << 1;
/// Feature bit 2: maximum number of data segments (`seg_max`).
pub const VIRTIO_BLK_F_SEG_MAX: u64 = 1 << 2;
/// Feature bit 5: device is read-only (`VIRTIO_BLK_T_OUT` rejected).
pub const VIRTIO_BLK_F_RO: u64 = 1 << 5;
/// Feature bit 6: logical block size (`blk_size = 512`).
pub const VIRTIO_BLK_F_BLK_SIZE: u64 = 1 << 6;
/// Feature bit 9: cache flush command (`VIRTIO_BLK_T_FLUSH`) supported.
pub const VIRTIO_BLK_F_FLUSH: u64 = 1 << 9;
/// Mandatory VirtIO 1.0+ modern transport feature bit 32.
pub const VIRTIO_F_VERSION_1: u64 = 1 << 32;

/// Device status bit 0: guest OS found the device.
pub const VIRTIO_STATUS_ACKNOWLEDGE: u32 = 1 << 0;
/// Device status bit 1: guest OS knows how to drive the device.
pub const VIRTIO_STATUS_DRIVER: u32 = 1 << 1;
/// Device status bit 2: driver initialization complete.
pub const VIRTIO_STATUS_DRIVER_OK: u32 = 1 << 2;
/// Device status bit 3: feature negotiation acknowledged.
pub const VIRTIO_STATUS_FEATURES_OK: u32 = 1 << 3;
/// Device status bit 7: driver gave up on the device.
pub const VIRTIO_STATUS_FAILED: u32 = 1 << 7;

/// VirtIO block request type: read sectors from disk into guest RAM.
pub const VIRTIO_BLK_T_IN: u32 = 0;
/// VirtIO block request type: write sectors from guest RAM to disk.
pub const VIRTIO_BLK_T_OUT: u32 = 1;
/// VirtIO block request type: flush volatile writes.
pub const VIRTIO_BLK_T_FLUSH: u32 = 4;
/// VirtIO block request type: query ASCII device identifier.
pub const VIRTIO_BLK_T_GET_ID: u32 = 8;

/// VirtIO block completion status: success (`0`).
pub const VIRTIO_BLK_S_OK: u8 = OK;
/// VirtIO block completion status: device or guest-memory I/O error (`1`).
pub const VIRTIO_BLK_S_IOERR: u8 = IO_ERROR;
/// VirtIO block completion status: request unsupported (e.g. write on read-only disk) (`2`).
pub const VIRTIO_BLK_S_UNSUPP: u8 = UNSUPPORTED;

/// Virtqueue descriptor flag: buffer continues via `next` field.
pub const VIRTQ_DESC_F_NEXT: u16 = 1 << 0;
/// Virtqueue descriptor flag: buffer is device-writable (otherwise device-readable).
pub const VIRTQ_DESC_F_WRITE: u16 = 1 << 1;
/// Virtqueue descriptor flag: buffer contains an indirect descriptor table (unnegotiated).
pub const VIRTQ_DESC_F_INDIRECT: u16 = 1 << 2;

/// Magic header for serialized [`VtxVirtioBlkSnapshot`] payloads (`CRNVTXV1`).
pub const VTX_VIRTIO_SNAPSHOT_MAGIC: [u8; 8] = *b"CRNVTXV1";
/// Binary schema version for [`VtxVirtioBlkSnapshot`].
pub const VTX_VIRTIO_SNAPSHOT_VERSION: u32 = 1;

// ============================================================================
// Sector-Backed Safe In-Memory Disk (`VtxMemDisk`)
// ============================================================================

/// Pure-safe in-memory 512-byte sector disk with read-only enforcement and dirty-sector tracking.
#[derive(Clone, Debug)]
pub struct VtxMemDisk {
    data: Vec<u8>,
    read_only: bool,
    dirty_sectors: Vec<u64>,
    device_id: [u8; 20],
}

impl VtxMemDisk {
    /// Allocates a zeroed disk with `sectors` 512-byte sectors.
    pub fn new(sectors: u64, read_only: bool) -> Self {
        let byte_len = (sectors as usize).saturating_mul(VIRTIO_BLK_SECTOR_BYTES);
        let mut device_id = [0u8; 20];
        let tag = b"CRANOS-VTX-BLK0";
        device_id[..tag.len()].copy_from_slice(tag);
        Self {
            data: vec![0u8; byte_len],
            read_only,
            dirty_sectors: Vec::new(),
            device_id,
        }
    }

    /// Creates a disk backed by `data` (padded up to a 512-byte multiple when non-empty).
    pub fn from_bytes(mut data: Vec<u8>, read_only: bool) -> Self {
        let rem = data.len() % VIRTIO_BLK_SECTOR_BYTES;
        if rem != 0 {
            data.resize(data.len() + (VIRTIO_BLK_SECTOR_BYTES - rem), 0);
        }
        let mut device_id = [0u8; 20];
        let tag = b"CRANOS-VTX-BLK0";
        device_id[..tag.len()].copy_from_slice(tag);
        Self {
            data,
            read_only,
            dirty_sectors: Vec::new(),
            device_id,
        }
    }

    /// Overrides the 20-byte `VIRTIO_BLK_T_GET_ID` serial string reported to guest Linux.
    pub fn with_device_id(mut self, id: &str) -> Self {
        self.device_id = [0u8; 20];
        let raw = id.as_bytes();
        let n = raw.len().min(self.device_id.len());
        self.device_id[..n].copy_from_slice(&raw[..n]);
        self
    }

    /// Total capacity in 512-byte sectors.
    pub fn capacity_sectors(&self) -> u64 {
        (self.data.len() / VIRTIO_BLK_SECTOR_BYTES) as u64
    }

    /// Total capacity in bytes.
    pub fn byte_len(&self) -> u64 {
        self.data.len() as u64
    }

    /// Returns `true` when writes are rejected (`VIRTIO_BLK_F_RO`).
    pub const fn is_read_only(&self) -> bool {
        self.read_only
    }

    /// Read-only view of the raw backing disk bytes.
    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }

    /// Mutable view of a single 512-byte sector for host pre-population before guest boot.
    pub fn sector_mut(&mut self, sector: u64) -> Option<&mut [u8]> {
        let start = usize::try_from(sector.checked_mul(VIRTIO_BLK_SECTOR_BYTES as u64)?).ok()?;
        let end = start.checked_add(VIRTIO_BLK_SECTOR_BYTES)?;
        self.data.get_mut(start..end)
    }

    /// Sorted list of 512-byte sector indices written by the guest since creation/reset.
    pub fn dirty_sectors(&self) -> &[u64] {
        &self.dirty_sectors
    }

    /// Computes an IEEE 802.3 CRC32 over all dirty sector indices and their current 512-byte data.
    pub fn dirty_sector_digest(&self) -> u32 {
        let mut buf = Vec::with_capacity(self.dirty_sectors.len() * (8 + VIRTIO_BLK_SECTOR_BYTES));
        for &sec in &self.dirty_sectors {
            buf.extend_from_slice(&sec.to_le_bytes());
            let off = (sec as usize) * VIRTIO_BLK_SECTOR_BYTES;
            if let Some(slice) = self.data.get(off..off + VIRTIO_BLK_SECTOR_BYTES) {
                buf.extend_from_slice(slice);
            }
        }
        crc32_ieee(&buf)
    }

    /// Computes an IEEE 802.3 CRC32 over the entire backing disk image.
    pub fn full_disk_crc32(&self) -> u32 {
        crc32_ieee(&self.data)
    }

    fn read_range(&self, offset: u64, dst: &mut [u8]) -> bool {
        let Ok(start) = usize::try_from(offset) else {
            return false;
        };
        let Some(end) = start.checked_add(dst.len()) else {
            return false;
        };
        let Some(src) = self.data.get(start..end) else {
            return false;
        };
        dst.copy_from_slice(src);
        true
    }

    fn write_range(&mut self, offset: u64, src: &[u8]) -> bool {
        if self.read_only {
            return false;
        }
        let Ok(start) = usize::try_from(offset) else {
            return false;
        };
        let Some(end) = start.checked_add(src.len()) else {
            return false;
        };
        let Some(dst) = self.data.get_mut(start..end) else {
            return false;
        };
        dst.copy_from_slice(src);
        if !src.is_empty() {
            let first_sec = offset / (VIRTIO_BLK_SECTOR_BYTES as u64);
            let last_sec = (offset + src.len() as u64 - 1) / (VIRTIO_BLK_SECTOR_BYTES as u64);
            for sec in first_sec..=last_sec {
                if let Err(pos) = self.dirty_sectors.binary_search(&sec) {
                    self.dirty_sectors.insert(pos, sec);
                }
            }
        }
        true
    }
}

// ============================================================================
// VirtIO 1.2 MMIO v2 Block Device State Machine (`VtxVirtioBlk`)
// ============================================================================

/// Side effect returned by [`VtxVirtioBlk::mmio_write`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VirtioMmioWriteEffect {
    /// Queue index notified via `REG_QUEUE_NOTIFY` (`Some(0)` -> run `process_queue`).
    pub notify_queue: Option<u32>,
    /// Current level of the device's IOAPIC interrupt line after this register write.
    pub irq_level: bool,
}

/// Summary returned by [`VtxVirtioBlk::process_queue`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VirtioQueueResult {
    /// Number of available ring entries consumed and completed into the used ring.
    pub completed: u32,
    /// Number of malformed or out-of-bounds ring entries rejected cleanly.
    pub errors: u32,
    /// Current level of the device's IOAPIC interrupt line (`true` when `InterruptStatus != 0`).
    pub irq_level: bool,
}

/// Cumulative telemetry counters for [`VtxVirtioBlk`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxVirtioBlkStats {
    pub mmio_reads: u64,
    pub mmio_writes: u64,
    pub queue_notifies: u64,
    pub requests_ok: u64,
    pub requests_ioerr: u64,
    pub requests_unsupp: u64,
    pub sectors_read: u64,
    pub sectors_written: u64,
    pub flushes: u64,
    pub irqs_raised: u64,
    pub irqs_acked: u64,
}

/// Errors returned while decoding or restoring a [`VtxVirtioBlkSnapshot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VtxVirtioSnapshotError {
    TooShort,
    InvalidMagic,
    UnsupportedVersion(u32),
    LengthMismatch,
    ChecksumMismatch { expected: u32, actual: u32 },
    InvalidPayload(&'static str),
    ExcessiveDirtySectors(usize),
    CapacityMismatch { expected: u64, actual: u64 },
}

/// Storage backing interface consumed by [`VtxVirtioBlk`].
pub trait VtxBlkStorage {
    /// Total disk capacity in bytes (512-byte aligned).
    fn byte_len(&self) -> u64;
    /// Returns `true` when writes are rejected (`VIRTIO_BLK_F_RO`).
    fn is_read_only(&self) -> bool;
    /// 20-byte ASCII serial identifier returned for `VIRTIO_BLK_T_GET_ID`.
    fn device_id(&self) -> &[u8; 20];
    /// Reads `dst.len()` bytes starting at byte `offset`.
    fn read_range(&mut self, offset: u64, dst: &mut [u8]) -> bool;
    /// Writes `src.len()` bytes starting at byte `offset`.
    fn write_range(&mut self, offset: u64, src: &[u8]) -> bool;
    /// Flushes buffered writes to durable storage (`VIRTIO_BLK_T_FLUSH`).
    fn flush(&mut self) -> bool {
        true
    }
}

impl VtxBlkStorage for VtxMemDisk {
    fn byte_len(&self) -> u64 {
        VtxMemDisk::byte_len(self)
    }

    fn is_read_only(&self) -> bool {
        VtxMemDisk::is_read_only(self)
    }

    fn device_id(&self) -> &[u8; 20] {
        &self.device_id
    }

    fn read_range(&mut self, offset: u64, dst: &mut [u8]) -> bool {
        VtxMemDisk::read_range(self, offset, dst)
    }

    fn write_range(&mut self, offset: u64, src: &[u8]) -> bool {
        VtxMemDisk::write_range(self, offset, src)
    }
}

/// Modern VirtIO 1.2 `virtio-mmio` v2 Block Device for Intel VT-x guests.
#[derive(Clone, Debug)]
pub struct VtxVirtioBlk<S = VtxMemDisk> {
    mmio_base: u64,
    gsi: u8,
    read_only: bool,
    device_features_sel: u32,
    driver_features_sel: u32,
    driver_features: u64,
    queue_sel: u32,
    queue_num: u32,
    queue_ready: u32,
    interrupt_status: u32,
    status: u32,
    desc_addr: u64,
    avail_addr: u64,
    used_addr: u64,
    last_avail_idx: u16,
    config_generation: u32,
    disk: S,
    stats: VtxVirtioBlkStats,
}

impl VtxVirtioBlk<VtxMemDisk> {
    /// Creates a new modern VirtIO 1.2 block device at `mmio_base` wired to IOAPIC `gsi`.
    pub fn new(mmio_base: u64, gsi: u8, disk: VtxMemDisk) -> Self {
        Self::with_storage(mmio_base, gsi, disk)
    }

    /// Read-only access to the backing [`VtxMemDisk`].
    pub const fn disk(&self) -> &VtxMemDisk {
        &self.disk
    }

    /// Mutable access to the backing [`VtxMemDisk`].
    pub fn disk_mut(&mut self) -> &mut VtxMemDisk {
        &mut self.disk
    }

    /// Captures a serializable [`VtxVirtioBlkSnapshot`] (`CRNVTXV1`).
    pub fn capture_snapshot(&self) -> VtxVirtioBlkSnapshot {
        VtxVirtioBlkSnapshot {
            mmio_base: self.mmio_base,
            gsi: self.gsi,
            capacity_sectors: self.disk.capacity_sectors(),
            read_only: self.disk.is_read_only(),
            device_features_sel: self.device_features_sel,
            driver_features_sel: self.driver_features_sel,
            driver_features: self.driver_features,
            queue_sel: self.queue_sel,
            queue_num: self.queue_num,
            queue_ready: self.queue_ready,
            interrupt_status: self.interrupt_status,
            status: self.status,
            desc_addr: self.desc_addr,
            avail_addr: self.avail_addr,
            used_addr: self.used_addr,
            last_avail_idx: self.last_avail_idx,
            config_generation: self.config_generation,
            dirty_sectors: self.disk.dirty_sectors().to_vec(),
            dirty_sector_digest: self.disk.dirty_sector_digest(),
            full_disk_crc32: self.disk.full_disk_crc32(),
            stats: self.stats,
        }
    }

    /// Restores VirtIO transport registers, queue ring pointers/indices, and counters from `snap`.
    pub fn restore_snapshot(
        &mut self,
        snap: &VtxVirtioBlkSnapshot,
    ) -> Result<(), VtxVirtioSnapshotError> {
        if self.disk.capacity_sectors() != snap.capacity_sectors {
            return Err(VtxVirtioSnapshotError::CapacityMismatch {
                expected: snap.capacity_sectors,
                actual: self.disk.capacity_sectors(),
            });
        }
        self.mmio_base = snap.mmio_base;
        self.gsi = snap.gsi;
        self.read_only = self.disk.is_read_only();
        self.device_features_sel = snap.device_features_sel;
        self.driver_features_sel = snap.driver_features_sel;
        self.driver_features = snap.driver_features;
        self.queue_sel = snap.queue_sel;
        self.queue_num = snap.queue_num;
        self.queue_ready = snap.queue_ready;
        self.interrupt_status = snap.interrupt_status;
        self.status = snap.status;
        self.desc_addr = snap.desc_addr;
        self.avail_addr = snap.avail_addr;
        self.used_addr = snap.used_addr;
        self.last_avail_idx = snap.last_avail_idx;
        self.config_generation = snap.config_generation;
        self.stats = snap.stats;
        Ok(())
    }
}

impl<S: VtxBlkStorage> VtxVirtioBlk<S> {
    /// Creates a new modern VirtIO 1.2 block device backed by a custom [`VtxBlkStorage`].
    pub fn with_storage(mmio_base: u64, gsi: u8, disk: S) -> Self {
        let read_only = disk.is_read_only();
        Self {
            mmio_base,
            gsi,
            read_only,
            device_features_sel: 0,
            driver_features_sel: 0,
            driver_features: 0,
            queue_sel: 0,
            queue_num: 0,
            queue_ready: 0,
            interrupt_status: 0,
            status: 0,
            desc_addr: 0,
            avail_addr: 0,
            used_addr: 0,
            last_avail_idx: 0,
            config_generation: 0,
            disk,
            stats: VtxVirtioBlkStats::default(),
        }
    }

    /// Read-only access to the backing storage implementation.
    pub const fn storage(&self) -> &S {
        &self.disk
    }

    /// Mutable access to the backing storage implementation.
    pub fn storage_mut(&mut self) -> &mut S {
        &mut self.disk
    }

    /// Configured MMIO window base GPA (4 KiB wide).
    pub const fn mmio_base(&self) -> u64 {
        self.mmio_base
    }

    /// Assigned IOAPIC GSI line.
    pub const fn gsi(&self) -> u8 {
        self.gsi
    }

    /// Returns `true` if `gpa` lies within this device's 4 KiB MMIO window.
    pub const fn contains_gpa(&self, gpa: u64) -> bool {
        gpa >= self.mmio_base && gpa < self.mmio_base.saturating_add(VTX_VIRTIO_MMIO_SIZE)
    }

    /// Current VirtIO device status register (`REG_STATUS`).
    pub const fn status(&self) -> u32 {
        self.status
    }

    /// Current VirtIO interrupt status bitmask (`REG_INTERRUPT_STATUS`).
    pub const fn interrupt_status(&self) -> u32 {
        self.interrupt_status
    }

    /// Returns `true` when the device is asserting its IOAPIC interrupt line.
    pub const fn irq_asserted(&self) -> bool {
        self.interrupt_status != 0
    }

    /// Offered 64-bit VirtIO 1.2 feature mask.
    pub const fn device_features(&self) -> u64 {
        let ro_bit = if self.read_only { VIRTIO_BLK_F_RO } else { 0 };
        VIRTIO_F_VERSION_1
            | VIRTIO_BLK_F_SIZE_MAX
            | VIRTIO_BLK_F_SEG_MAX
            | VIRTIO_BLK_F_BLK_SIZE
            | VIRTIO_BLK_F_FLUSH
            | ro_bit
    }

    /// Cumulative MMIO, request, and interrupt counters.
    pub const fn stats(&self) -> VtxVirtioBlkStats {
        self.stats
    }

    /// Resets device transport registers and queue pointers while preserving disk contents.
    pub fn reset_device(&mut self) {
        self.device_features_sel = 0;
        self.driver_features_sel = 0;
        self.driver_features = 0;
        self.queue_sel = 0;
        self.queue_num = 0;
        self.queue_ready = 0;
        self.interrupt_status = 0;
        self.status = 0;
        self.desc_addr = 0;
        self.avail_addr = 0;
        self.used_addr = 0;
        self.last_avail_idx = 0;
    }

    /// Reads `width` bytes (`1`, `2`, or `4`) at `offset` within the 4 KiB MMIO window.
    pub fn mmio_read(&mut self, offset: u64, width: u8) -> u32 {
        self.stats.mmio_reads = self.stats.mmio_reads.saturating_add(1);
        if offset >= REG_CONFIG_BASE {
            return self.read_config(offset - REG_CONFIG_BASE, width.clamp(1, 4));
        }
        let aligned = offset & !3;
        let dword = match aligned {
            REG_MAGIC_VALUE => VIRTIO_MMIO_MAGIC,
            REG_VERSION => VIRTIO_MMIO_VERSION_MODERN,
            REG_DEVICE_ID => VIRTIO_DEVICE_ID_BLK,
            REG_VENDOR_ID => VIRTIO_VENDOR_ID_CRANOS,
            REG_DEVICE_FEATURES => {
                let feats = self.device_features();
                match self.device_features_sel {
                    0 => feats as u32,
                    1 => (feats >> 32) as u32,
                    _ => 0,
                }
            }
            REG_QUEUE_NUM_MAX => {
                if self.queue_sel == 0 {
                    VTX_VIRTIO_QUEUE_MAX
                } else {
                    0
                }
            }
            REG_QUEUE_READY => {
                if self.queue_sel == 0 {
                    self.queue_ready
                } else {
                    0
                }
            }
            REG_INTERRUPT_STATUS => self.interrupt_status,
            REG_STATUS => self.status,
            REG_CONFIG_GENERATION => self.config_generation,
            _ => 0,
        };
        extract_subword(dword, (offset & 3) as u32, width.clamp(1, 4))
    }

    /// Writes `val` (`width` bytes: `1`, `2`, or `4`) at `offset` within the 4 KiB MMIO window.
    pub fn mmio_write(&mut self, offset: u64, _width: u8, val: u32) -> VirtioMmioWriteEffect {
        self.stats.mmio_writes = self.stats.mmio_writes.saturating_add(1);
        let mut effect = VirtioMmioWriteEffect {
            notify_queue: None,
            irq_level: self.irq_asserted(),
        };
        if offset >= REG_CONFIG_BASE {
            return effect;
        }
        match offset & !3 {
            REG_DEVICE_FEATURES_SEL => self.device_features_sel = val,
            REG_DRIVER_FEATURES_SEL => self.driver_features_sel = val,
            REG_DRIVER_FEATURES => match self.driver_features_sel {
                0 => {
                    self.driver_features =
                        (self.driver_features & 0xFFFF_FFFF_0000_0000) | u64::from(val);
                }
                1 => {
                    self.driver_features =
                        (self.driver_features & 0x0000_0000_FFFF_FFFF) | (u64::from(val) << 32);
                }
                _ => {}
            },
            REG_QUEUE_SEL => self.queue_sel = val,
            REG_QUEUE_NUM => {
                if self.queue_sel == 0 && val <= VTX_VIRTIO_QUEUE_MAX {
                    self.queue_num = val;
                }
            }
            REG_QUEUE_READY => {
                if self.queue_sel == 0 {
                    let ready = val & 1;
                    if ready == 1 && self.queue_ready == 0 {
                        self.last_avail_idx = 0;
                    }
                    self.queue_ready = ready;
                }
            }
            REG_QUEUE_NOTIFY => {
                self.stats.queue_notifies = self.stats.queue_notifies.saturating_add(1);
                effect.notify_queue = Some(val);
            }
            REG_INTERRUPT_ACK => {
                let cleared = self.interrupt_status & val;
                if cleared != 0 {
                    self.stats.irqs_acked = self.stats.irqs_acked.saturating_add(1);
                }
                self.interrupt_status &= !val;
            }
            REG_STATUS => {
                if val == 0 {
                    self.reset_device();
                } else {
                    let mut next = val & 0xFF;
                    if (next & VIRTIO_STATUS_FEATURES_OK) != 0 {
                        let valid_features = (self.driver_features & VIRTIO_F_VERSION_1) != 0
                            && (self.driver_features & !self.device_features()) == 0;
                        if !valid_features {
                            next &= !VIRTIO_STATUS_FEATURES_OK;
                        }
                    }
                    self.status = next;
                }
            }
            REG_QUEUE_DESC_LOW => {
                if self.queue_sel == 0 {
                    self.desc_addr = (self.desc_addr & 0xFFFF_FFFF_0000_0000) | u64::from(val);
                }
            }
            REG_QUEUE_DESC_HIGH => {
                if self.queue_sel == 0 {
                    self.desc_addr =
                        (self.desc_addr & 0x0000_0000_FFFF_FFFF) | (u64::from(val) << 32);
                }
            }
            REG_QUEUE_DRIVER_LOW => {
                if self.queue_sel == 0 {
                    self.avail_addr = (self.avail_addr & 0xFFFF_FFFF_0000_0000) | u64::from(val);
                }
            }
            REG_QUEUE_DRIVER_HIGH => {
                if self.queue_sel == 0 {
                    self.avail_addr =
                        (self.avail_addr & 0x0000_0000_FFFF_FFFF) | (u64::from(val) << 32);
                }
            }
            REG_QUEUE_DEVICE_LOW => {
                if self.queue_sel == 0 {
                    self.used_addr = (self.used_addr & 0xFFFF_FFFF_0000_0000) | u64::from(val);
                }
            }
            REG_QUEUE_DEVICE_HIGH if self.queue_sel == 0 => {
                self.used_addr = (self.used_addr & 0x0000_0000_FFFF_FFFF) | (u64::from(val) << 32);
            }
            _ => {}
        }
        effect.irq_level = self.irq_asserted();
        effect
    }

    /// Walks all pending entries in Queue 0's split virtqueue using safe guest-RAM callbacks
    /// (`read_gpa`, `write_gpa`), executes each block request, updates the used ring, and asserts
    /// `InterruptStatus = 1` when any buffer completes.
    pub fn process_queue<R, W>(&mut self, mut read_gpa: R, mut write_gpa: W) -> VirtioQueueResult
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        let mut res = VirtioQueueResult {
            completed: 0,
            errors: 0,
            irq_level: self.irq_asserted(),
        };
        let qsize = self.queue_num;
        if self.queue_ready != 1
            || (self.status & VIRTIO_STATUS_DRIVER_OK) == 0
            || qsize == 0
            || qsize > VTX_VIRTIO_QUEUE_MAX
            || !qsize.is_power_of_two()
            || self.desc_addr == 0
            || self.avail_addr == 0
            || self.used_addr == 0
        {
            return res;
        }

        let Some(avail_idx) = read_guest_u16(&mut read_gpa, self.avail_addr.wrapping_add(2)) else {
            self.stats.requests_ioerr = self.stats.requests_ioerr.saturating_add(1);
            res.errors = 1;
            return res;
        };

        let pending = avail_idx.wrapping_sub(self.last_avail_idx);
        let budget = usize::from(pending).min(qsize as usize);
        let qmask = (qsize - 1) as u16;

        for _ in 0..budget {
            let ring_slot = u64::from(self.last_avail_idx & qmask);
            let Some(head_idx_addr) = self.avail_addr.checked_add(4 + ring_slot * 2) else {
                self.stats.requests_ioerr = self.stats.requests_ioerr.saturating_add(1);
                res.errors = res.errors.saturating_add(1);
                break;
            };
            let Some(head) = read_guest_u16(&mut read_gpa, head_idx_addr) else {
                self.stats.requests_ioerr = self.stats.requests_ioerr.saturating_add(1);
                res.errors = res.errors.saturating_add(1);
                break;
            };
            self.last_avail_idx = self.last_avail_idx.wrapping_add(1);

            let (written, ok_chain) =
                self.execute_chain(head, qsize as u16, &mut read_gpa, &mut write_gpa);
            if !ok_chain {
                res.errors = res.errors.saturating_add(1);
            }
            if !self.push_used(head, written, qmask, &mut read_gpa, &mut write_gpa) {
                self.stats.requests_ioerr = self.stats.requests_ioerr.saturating_add(1);
                res.errors = res.errors.saturating_add(1);
                break;
            }
            res.completed = res.completed.saturating_add(1);
        }

        if res.completed > 0 {
            if (self.interrupt_status & 1) == 0 {
                self.stats.irqs_raised = self.stats.irqs_raised.saturating_add(1);
            }
            self.interrupt_status |= 1;
        }
        res.irq_level = self.irq_asserted();
        res
    }

    fn execute_chain<R, W>(
        &mut self,
        head: u16,
        qsize: u16,
        read_gpa: &mut R,
        write_gpa: &mut W,
    ) -> (u32, bool)
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        let mut chain = Vec::with_capacity(4);
        let mut visited: u128 = 0;
        let mut cur = head;
        let mut chain_valid = true;
        let mut last_writable_addr: Option<u64> = None;

        loop {
            if cur >= qsize || chain.len() >= VTX_VIRTIO_MAX_CHAIN_LEN {
                chain_valid = false;
                break;
            }
            let bit = 1u128 << cur;
            if (visited & bit) != 0 {
                // Cycle detected in guest descriptor chain.
                chain_valid = false;
                break;
            }
            visited |= bit;

            let Some(desc_off) = self.desc_addr.checked_add(u64::from(cur) * 16) else {
                chain_valid = false;
                break;
            };
            let mut raw = [0u8; 16];
            if !read_gpa(desc_off, &mut raw) {
                chain_valid = false;
                break;
            }
            let addr = u64::from_le_bytes(raw[0..8].try_into().unwrap());
            let len = u32::from_le_bytes(raw[8..12].try_into().unwrap());
            let flags = u16::from_le_bytes([raw[12], raw[13]]);
            let next = u16::from_le_bytes([raw[14], raw[15]]);

            if (flags & VIRTQ_DESC_F_INDIRECT) != 0 {
                chain_valid = false;
                break;
            }
            let writable = (flags & VIRTQ_DESC_F_WRITE) != 0;
            if writable && len > 0 {
                last_writable_addr = Some(addr);
            }
            chain.push(BlkDescriptor {
                addr,
                len,
                writable,
            });
            if (flags & VIRTQ_DESC_F_NEXT) == 0 {
                break;
            }
            cur = next;
        }

        if !chain_valid {
            self.stats.requests_ioerr = self.stats.requests_ioerr.saturating_add(1);
            if let Some(status_gpa) = last_writable_addr {
                let _ = write_gpa(status_gpa, &[VIRTIO_BLK_S_IOERR]);
                return (1, false);
            }
            return (0, false);
        }

        let disk_info = BlkDisk {
            len: self.disk.byte_len(),
            writable: !self.disk.is_read_only(),
        };
        let mut req = BlkRequest::new(
            head,
            &chain,
            disk_info,
            |hdr_addr| {
                let mut hdr = [0u8; 16];
                if !read_gpa(hdr_addr, &mut hdr) {
                    return None;
                }
                Some(BlkHeader {
                    kind: u32::from_le_bytes(hdr[0..4].try_into().unwrap()),
                    sector: u64::from_le_bytes(hdr[8..16].try_into().unwrap()),
                })
            },
            |addr, len| addr.checked_add(len as u64).is_some(),
        );

        let mut bounce = Vec::new();
        while let Some(step) = req.step() {
            match step {
                BlkStep::Read { offset, len } => {
                    bounce.resize(len, 0);
                    let mut ok = self.disk.read_range(offset, &mut bounce);
                    if ok {
                        let mut pos = 0usize;
                        for (gpa, seg_len) in req.memory(len) {
                            if !write_gpa(gpa, &bounce[pos..pos + seg_len]) {
                                ok = false;
                                break;
                            }
                            pos += seg_len;
                        }
                    }
                    if ok {
                        self.stats.sectors_read = self
                            .stats
                            .sectors_read
                            .saturating_add((len / VIRTIO_BLK_SECTOR_BYTES) as u64);
                    }
                    req.advance(len, ok);
                }
                BlkStep::Write { offset, len } => {
                    bounce.resize(len, 0);
                    let mut ok = true;
                    let mut pos = 0usize;
                    for (gpa, seg_len) in req.memory(len) {
                        if !read_gpa(gpa, &mut bounce[pos..pos + seg_len]) {
                            ok = false;
                            break;
                        }
                        pos += seg_len;
                    }
                    if ok {
                        ok = self.disk.write_range(offset, &bounce);
                    }
                    if ok {
                        self.stats.sectors_written = self
                            .stats
                            .sectors_written
                            .saturating_add((len / VIRTIO_BLK_SECTOR_BYTES) as u64);
                    }
                    req.advance(len, ok);
                }
                BlkStep::Flush => {
                    let ok = self.disk.flush();
                    self.stats.flushes = self.stats.flushes.saturating_add(1);
                    req.advance(0, ok);
                }
                BlkStep::Identify { len } => {
                    let dev_id = *self.disk.device_id();
                    let take = len.min(dev_id.len());
                    let mut ok = true;
                    let mut pos = 0usize;
                    for (gpa, seg_len) in req.memory(len) {
                        let mut chunk = vec![0u8; seg_len];
                        if pos < take {
                            let n = (take - pos).min(seg_len);
                            chunk[..n].copy_from_slice(&dev_id[pos..pos + n]);
                        }
                        if !write_gpa(gpa, &chunk) {
                            ok = false;
                            break;
                        }
                        pos += seg_len;
                    }
                    req.advance(len, ok);
                }
            }
        }

        let mut final_ok = false;
        if let Some((status_gpa, status_byte)) = req.status() {
            let wrote_status = write_gpa(status_gpa, &[status_byte]);
            match (wrote_status, status_byte) {
                (true, VIRTIO_BLK_S_OK) => {
                    self.stats.requests_ok = self.stats.requests_ok.saturating_add(1);
                    final_ok = true;
                }
                (true, VIRTIO_BLK_S_UNSUPP) => {
                    self.stats.requests_unsupp = self.stats.requests_unsupp.saturating_add(1);
                }
                _ => {
                    self.stats.requests_ioerr = self.stats.requests_ioerr.saturating_add(1);
                }
            }
        } else {
            self.stats.requests_ioerr = self.stats.requests_ioerr.saturating_add(1);
        }
        (req.written(), final_ok)
    }

    fn push_used<R, W>(
        &self,
        head: u16,
        written: u32,
        qmask: u16,
        read_gpa: &mut R,
        write_gpa: &mut W,
    ) -> bool
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        let Some(used_idx_gpa) = self.used_addr.checked_add(2) else {
            return false;
        };
        let Some(used_idx) = read_guest_u16(read_gpa, used_idx_gpa) else {
            return false;
        };
        let slot = u64::from(used_idx & qmask);
        let Some(elem_gpa) = self.used_addr.checked_add(4 + slot * 8) else {
            return false;
        };
        let mut elem = [0u8; 8];
        elem[0..4].copy_from_slice(&u32::from(head).to_le_bytes());
        elem[4..8].copy_from_slice(&written.to_le_bytes());
        if !write_gpa(elem_gpa, &elem) {
            return false;
        }
        let next_idx = used_idx.wrapping_add(1);
        write_gpa(used_idx_gpa, &next_idx.to_le_bytes())
    }

    fn read_config(&self, cfg_off: u64, width: u8) -> u32 {
        let mut cfg = [0u8; 32];
        let capacity_sectors = self.disk.byte_len() / (VIRTIO_BLK_SECTOR_BYTES as u64);
        cfg[0..8].copy_from_slice(&capacity_sectors.to_le_bytes());
        cfg[8..12].copy_from_slice(&(65_536u32).to_le_bytes()); // size_max
        cfg[12..16].copy_from_slice(&((VTX_VIRTIO_MAX_CHAIN_LEN - 2) as u32).to_le_bytes()); // seg_max
        cfg[20..24].copy_from_slice(&(VIRTIO_BLK_SECTOR_BYTES as u32).to_le_bytes()); // blk_size
        let Ok(off) = usize::try_from(cfg_off) else {
            return 0;
        };
        let mut out = 0u32;
        for i in 0..usize::from(width) {
            if let Some(&b) = cfg.get(off + i) {
                out |= u32::from(b) << (i * 8);
            }
        }
        out
    }
}

fn read_guest_u16<R: FnMut(u64, &mut [u8]) -> bool>(read_gpa: &mut R, gpa: u64) -> Option<u16> {
    let mut buf = [0u8; 2];
    read_gpa(gpa, &mut buf).then(|| u16::from_le_bytes(buf))
}

fn extract_subword(dword: u32, byte_off: u32, width: u8) -> u32 {
    let shifted = dword >> (byte_off * 8);
    match width {
        1 => shifted & 0xFF,
        2 => shifted & 0xFFFF,
        _ => shifted,
    }
}

// ============================================================================
// CRC32-Verified Snapshot/Restore (`CRNVTXV1`)
// ============================================================================

const MAX_SNAPSHOT_DIRTY_SECTORS: usize = 65_536;

/// Serializable CRC32-verified snapshot of [`VtxVirtioBlk`] (`CRNVTXV1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxVirtioBlkSnapshot {
    pub mmio_base: u64,
    pub gsi: u8,
    pub capacity_sectors: u64,
    pub read_only: bool,
    pub device_features_sel: u32,
    pub driver_features_sel: u32,
    pub driver_features: u64,
    pub queue_sel: u32,
    pub queue_num: u32,
    pub queue_ready: u32,
    pub interrupt_status: u32,
    pub status: u32,
    pub desc_addr: u64,
    pub avail_addr: u64,
    pub used_addr: u64,
    pub last_avail_idx: u16,
    pub config_generation: u32,
    pub dirty_sectors: Vec<u64>,
    pub dirty_sector_digest: u32,
    pub full_disk_crc32: u32,
    pub stats: VtxVirtioBlkStats,
}

impl VtxVirtioBlkSnapshot {
    /// Serializes this snapshot into the `CRNVTXV1` binary format with trailing IEEE CRC32.
    pub fn encode(&self) -> Vec<u8> {
        let mut w = BinWriter::with_capacity(256 + self.dirty_sectors.len() * 8);
        w.put_u64(self.mmio_base);
        w.put_u8(self.gsi);
        w.put_bool(self.read_only);
        w.put_u64(self.capacity_sectors);
        w.put_u32(self.device_features_sel);
        w.put_u32(self.driver_features_sel);
        w.put_u64(self.driver_features);
        w.put_u32(self.queue_sel);
        w.put_u32(self.queue_num);
        w.put_u32(self.queue_ready);
        w.put_u32(self.interrupt_status);
        w.put_u32(self.status);
        w.put_u64(self.desc_addr);
        w.put_u64(self.avail_addr);
        w.put_u64(self.used_addr);
        w.put_u16(self.last_avail_idx);
        w.put_u32(self.config_generation);
        w.put_u32(self.dirty_sectors.len() as u32);
        for &sec in &self.dirty_sectors {
            w.put_u64(sec);
        }
        w.put_u32(self.dirty_sector_digest);
        w.put_u32(self.full_disk_crc32);
        for v in [
            self.stats.mmio_reads,
            self.stats.mmio_writes,
            self.stats.queue_notifies,
            self.stats.requests_ok,
            self.stats.requests_ioerr,
            self.stats.requests_unsupp,
            self.stats.sectors_read,
            self.stats.sectors_written,
            self.stats.flushes,
            self.stats.irqs_raised,
            self.stats.irqs_acked,
        ] {
            w.put_u64(v);
        }

        let payload = w.into_vec();
        let mut out = Vec::with_capacity(16 + payload.len() + 4);
        out.extend_from_slice(&VTX_VIRTIO_SNAPSHOT_MAGIC);
        out.extend_from_slice(&VTX_VIRTIO_SNAPSHOT_VERSION.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&payload);
        let crc = crc32_ieee(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    /// Decodes and CRC32-verifies a `CRNVTXV1` snapshot payload.
    pub fn decode(bytes: &[u8]) -> Result<Self, VtxVirtioSnapshotError> {
        if bytes.len() < 20 {
            return Err(VtxVirtioSnapshotError::TooShort);
        }
        if bytes[0..8] != VTX_VIRTIO_SNAPSHOT_MAGIC {
            return Err(VtxVirtioSnapshotError::InvalidMagic);
        }
        let version = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if version != VTX_VIRTIO_SNAPSHOT_VERSION {
            return Err(VtxVirtioSnapshotError::UnsupportedVersion(version));
        }
        let payload_len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        if bytes.len() != 16 + payload_len + 4 {
            return Err(VtxVirtioSnapshotError::LengthMismatch);
        }
        let crc_off = 16 + payload_len;
        let expected_crc = u32::from_le_bytes([
            bytes[crc_off],
            bytes[crc_off + 1],
            bytes[crc_off + 2],
            bytes[crc_off + 3],
        ]);
        let actual_crc = crc32_ieee(&bytes[..crc_off]);
        if actual_crc != expected_crc {
            return Err(VtxVirtioSnapshotError::ChecksumMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        let mut r = BinReader::new(&bytes[16..crc_off]);
        let err = VtxVirtioSnapshotError::InvalidPayload;
        let mmio_base = r.take_u64().map_err(err)?;
        let gsi = r.take_u8().map_err(err)?;
        let read_only = r.take_bool().map_err(err)?;
        let capacity_sectors = r.take_u64().map_err(err)?;
        let device_features_sel = r.take_u32().map_err(err)?;
        let driver_features_sel = r.take_u32().map_err(err)?;
        let driver_features = r.take_u64().map_err(err)?;
        let queue_sel = r.take_u32().map_err(err)?;
        let queue_num = r.take_u32().map_err(err)?;
        let queue_ready = r.take_u32().map_err(err)?;
        let interrupt_status = r.take_u32().map_err(err)?;
        let status = r.take_u32().map_err(err)?;
        let desc_addr = r.take_u64().map_err(err)?;
        let avail_addr = r.take_u64().map_err(err)?;
        let used_addr = r.take_u64().map_err(err)?;
        let last_avail_idx = r.take_u16().map_err(err)?;
        let config_generation = r.take_u32().map_err(err)?;
        let dirty_count = r.take_u32().map_err(err)? as usize;
        if dirty_count > MAX_SNAPSHOT_DIRTY_SECTORS {
            return Err(VtxVirtioSnapshotError::ExcessiveDirtySectors(dirty_count));
        }
        let mut dirty_sectors = Vec::with_capacity(dirty_count);
        for _ in 0..dirty_count {
            dirty_sectors.push(r.take_u64().map_err(err)?);
        }
        let dirty_sector_digest = r.take_u32().map_err(err)?;
        let full_disk_crc32 = r.take_u32().map_err(err)?;
        let stats = VtxVirtioBlkStats {
            mmio_reads: r.take_u64().map_err(err)?,
            mmio_writes: r.take_u64().map_err(err)?,
            queue_notifies: r.take_u64().map_err(err)?,
            requests_ok: r.take_u64().map_err(err)?,
            requests_ioerr: r.take_u64().map_err(err)?,
            requests_unsupp: r.take_u64().map_err(err)?,
            sectors_read: r.take_u64().map_err(err)?,
            sectors_written: r.take_u64().map_err(err)?,
            flushes: r.take_u64().map_err(err)?,
            irqs_raised: r.take_u64().map_err(err)?,
            irqs_acked: r.take_u64().map_err(err)?,
        };
        r.finish().map_err(err)?;

        Ok(Self {
            mmio_base,
            gsi,
            capacity_sectors,
            read_only,
            device_features_sel,
            driver_features_sel,
            driver_features,
            queue_sel,
            queue_num,
            queue_ready,
            interrupt_status,
            status,
            desc_addr,
            avail_addr,
            used_addr,
            last_avail_idx,
            config_generation,
            dirty_sectors,
            dirty_sector_digest,
            full_disk_crc32,
            stats,
        })
    }
}

// ============================================================================
// Verified 64-Bit VirtIO Block Probe Guest (`POST /vm/vtx_virtio_probe`)
// ============================================================================

/// Size of guest RAM used by `POST /vm/vtx_virtio_probe` (2 MiB).
pub const VTX_VIO_RAM_BYTES: usize = PAGE_2M as usize;
/// Guest PML4 GPA inside VirtIO probe RAM.
pub const VTX_VIO_PML4_GPA: u64 = 0x0000_1000;
/// Guest PDPT GPA inside VirtIO probe RAM.
pub const VTX_VIO_PDPT_GPA: u64 = 0x0000_2000;
/// Base GPA of 4 guest PD pages mapping `[0, 4 GiB)` via 2 MiB identity pages.
pub const VTX_VIO_PD_BASE_GPA: u64 = 0x0000_3000;
/// Guest 64-bit GDT GPA.
pub const VTX_VIO_GDT_GPA: u64 = 0x0000_8000;
/// Guest 64-bit Busy TSS GPA.
pub const VTX_VIO_TSS_GPA: u64 = 0x0000_9000;
/// Guest 64-bit IDT GPA.
pub const VTX_VIO_IDT_GPA: u64 = 0x0000_A000;
/// Guest scratch results page GPA (`[+0x00..+0x58]`).
pub const VTX_VIO_SCRATCH_GPA: u64 = 0x0000_B000;
/// Guest Queue 0 descriptor table GPA (`16 × 16 = 256` bytes).
pub const VTX_VIO_DESC_GPA: u64 = 0x0000_C000;
/// Guest Queue 0 available ring GPA.
pub const VTX_VIO_AVAIL_GPA: u64 = 0x0000_C200;
/// Guest Queue 0 used ring GPA.
pub const VTX_VIO_USED_GPA: u64 = 0x0000_C400;
/// Guest request headers (`0xD000`, `0xD020`, `0xD040`), status bytes (`0xD100..=0xD102`),
/// write payload (`0xD200`), sector-2 readback (`0xD400`), sector-0 readback (`0xD600`).
pub const VTX_VIO_REQ_HDR_GPA: u64 = 0x0000_D000;
/// Guest 512-byte write payload buffer GPA.
pub const VTX_VIO_WRITE_BUF_GPA: u64 = 0x0000_D200;
/// Guest 512-byte readback buffer GPA for sector 2.
pub const VTX_VIO_READ_SEC2_BUF_GPA: u64 = 0x0000_D400;
/// Guest 512-byte readback buffer GPA for sector 0.
pub const VTX_VIO_READ_SEC0_BUF_GPA: u64 = 0x0000_D600;
/// Entry point GPA for the VirtIO block probe guest code.
pub const VTX_VIO_CODE_GPA: u64 = 0x0001_0000;
/// Guest 64-bit ISR GPA for vector `0x55` (`VTX_VIO_IRQ_VECTOR`).
pub const VTX_VIO_ISR_GPA: u64 = 0x0001_0200;
/// Initial guest stack top GPA.
pub const VTX_VIO_STACK_TOP_GPA: u64 = 0x0002_0000;

/// IDT vector programmed on IOAPIC GSI 5 for VirtIO-MMIO block completion IRQs.
pub const VTX_VIO_IRQ_VECTOR: u8 = 0x55;
/// Capacity of the probe virtual disk in 512-byte sectors (16 sectors = 8 KiB).
pub const VTX_VIO_PROBE_DISK_SECTORS: u64 = 16;
/// Pre-populated 64-bit magic at byte 0 of sector 0 (`"VIRTDISK"` LE).
pub const VTX_VIO_SECTOR0_MAGIC: u64 = 0x4B53_4944_5452_4956;
/// Distinct 64-bit signature written by the guest to sector 2 (`"CRANVIO2"` LE).
pub const VTX_VIO_WRITE_SIGNATURE: u64 = 0x324F_4956_4E41_5243;
/// `VMCALL` number reporting `(rdi=irq_count, rsi=sec2_sig, rdx=sec0_magic)`.
pub const VTX_VIO_VMCALL_REPORT: u64 = 50;

/// Verified 64-bit guest ISR at `VTX_VIO_ISR_GPA` for vector `0x55`:
/// acknowledges VirtIO `InterruptAck` (`[0xD000_0064] = 1`), increments `[0xB000]`,
/// acknowledges LAPIC EOI (`[0xFEE0_00B0] = 0`), and returns via `iretq`.
pub const VTX_VIO_ISR_CODE: &[u8] = &[
    0x50, // push rax
    0xB8, 0x64, 0x00, 0x00, 0xD0, // mov eax, 0xD0000064 (InterruptAck)
    0xC7, 0x00, 0x01, 0x00, 0x00, 0x00, // mov dword ptr [rax], 1
    0x48, 0xFF, 0x04, 0x25, 0x00, 0xB0, 0x00, 0x00, // inc qword ptr [0x0000B000]
    0xB8, 0xB0, 0x00, 0xE0, 0xFE, // mov eax, 0xFEE000B0 (LAPIC EOI)
    0xC7, 0x00, 0x00, 0x00, 0x00, 0x00, // mov dword ptr [rax], 0
    0x58, // pop rax
    0x48, 0xCF, // iretq
];

/// Verified 64-bit guest micro-program exercising VirtIO 1.2 MMIO discovery (`0xD000_0000`),
/// feature negotiation, Queue 0 setup, interrupt-driven `VIRTIO_BLK_T_OUT` (sector 2) and
/// `VIRTIO_BLK_T_IN` (sectors 2 & 0) over IOAPIC GSI 5 -> vector `0x55`, readback verification,
/// `VMCALL(50)`, and clean `cli; hlt`.
pub const VTX_VIO_GUEST_CODE: &[u8] = &[
    // 1. Read VirtIO Magic, Version, DeviceID, and Block Capacity from 0xD000_0000.
    0xBB, 0x00, 0x00, 0x00, 0xD0, // mov ebx, 0xD0000000
    0x8B, 0x03, // mov eax, dword ptr [rbx] (Magic)
    0x48, 0x89, 0x04, 0x25, 0x08, 0xB0, 0x00, 0x00, // mov [0xB008], rax
    0x8B, 0x43, 0x04, // mov eax, dword ptr [rbx + 0x04] (Version)
    0x48, 0x89, 0x04, 0x25, 0x10, 0xB0, 0x00, 0x00, // mov [0xB010], rax
    0x8B, 0x43, 0x08, // mov eax, dword ptr [rbx + 0x08] (DeviceID)
    0x48, 0x89, 0x04, 0x25, 0x18, 0xB0, 0x00, 0x00, // mov [0xB018], rax
    0x8B, 0x83, 0x00, 0x01, 0x00, 0x00, // mov eax, dword ptr [rbx + 0x100] (Capacity lo)
    0x48, 0x89, 0x04, 0x25, 0x20, 0xB0, 0x00, 0x00, // mov [0xB020], rax
    // 2. Enable LAPIC SVR = 0x1FF and route IOAPIC GSI 5 -> vector 0x55 (level-triggered).
    0xBD, 0x00, 0x00, 0xE0, 0xFE, // mov ebp, 0xFEE00000
    0xC7, 0x85, 0xF0, 0x00, 0x00, 0x00, 0xFF, 0x01, 0x00, 0x00, // [rbp+0xF0] = 0x1FF
    0xBE, 0x00, 0x00, 0xC0, 0xFE, // mov esi, 0xFEC00000
    0xC7, 0x06, 0x1B, 0x00, 0x00, 0x00, // [rsi] = 0x1B (GSI 5 hi)
    0xC7, 0x46, 0x10, 0x00, 0x00, 0x00, 0x00, // [rsi+0x10] = 0
    0xC7, 0x06, 0x1A, 0x00, 0x00, 0x00, // [rsi] = 0x1A (GSI 5 lo)
    0xC7, 0x46, 0x10, 0x55, 0x80, 0x00, 0x00, // [rsi+0x10] = 0x00008055
    // 3. VirtIO 1.2 handshake + Queue 0 ring configuration.
    0xC7, 0x43, 0x70, 0x00, 0x00, 0x00, 0x00, // Status = 0 (Reset)
    0xC7, 0x43, 0x70, 0x01, 0x00, 0x00, 0x00, // Status = ACKNOWLEDGE
    0xC7, 0x43, 0x70, 0x03, 0x00, 0x00, 0x00, // Status = ACKNOWLEDGE | DRIVER
    0xC7, 0x43, 0x24, 0x01, 0x00, 0x00, 0x00, // DriverFeaturesSel = 1
    0xC7, 0x43, 0x20, 0x01, 0x00, 0x00, 0x00, // DriverFeatures[63:32] = VIRTIO_F_VERSION_1
    0xC7, 0x43, 0x70, 0x0B, 0x00, 0x00, 0x00, // Status |= FEATURES_OK
    0xC7, 0x43, 0x30, 0x00, 0x00, 0x00, 0x00, // QueueSel = 0
    0xC7, 0x43, 0x38, 0x10, 0x00, 0x00, 0x00, // QueueNum = 16
    0xC7, 0x83, 0x80, 0x00, 0x00, 0x00, 0x00, 0xC0, 0x00, 0x00, // QueueDescLow = 0xC000
    0xC7, 0x83, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // QueueDescHigh = 0
    0xC7, 0x83, 0x90, 0x00, 0x00, 0x00, 0x00, 0xC2, 0x00, 0x00, // QueueDriverLow = 0xC200
    0xC7, 0x83, 0x94, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // QueueDriverHigh = 0
    0xC7, 0x83, 0xA0, 0x00, 0x00, 0x00, 0x00, 0xC4, 0x00, 0x00, // QueueDeviceLow = 0xC400
    0xC7, 0x83, 0xA4, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // QueueDeviceHigh = 0
    0xC7, 0x43, 0x44, 0x01, 0x00, 0x00, 0x00, // QueueReady = 1
    0xC7, 0x43, 0x70, 0x0F, 0x00, 0x00, 0x00, // Status |= DRIVER_OK
    // 4. Submit WRITE sector 2 (desc head 0), notify Queue 0, wait for IOAPIC GSI 5 IRQ.
    0x66, 0xC7, 0x04, 0x25, 0x04, 0xC2, 0x00, 0x00, 0x00, 0x00, // avail.ring[0] = 0
    0x66, 0xC7, 0x04, 0x25, 0x02, 0xC2, 0x00, 0x00, 0x01, 0x00, // avail.idx = 1
    0xC7, 0x43, 0x50, 0x00, 0x00, 0x00, 0x00, // QueueNotify = 0
    0xFB, // sti
    0xF4, // hlt (IRQ 0x55 completes WRITE)
    0xFA, // cli
    // 5. Submit READ sector 2 (head 3) + READ sector 0 (head 6), notify, wait for IRQ 0x55.
    0x66, 0xC7, 0x04, 0x25, 0x06, 0xC2, 0x00, 0x00, 0x03, 0x00, // avail.ring[1] = 3
    0x66, 0xC7, 0x04, 0x25, 0x08, 0xC2, 0x00, 0x00, 0x06, 0x00, // avail.ring[2] = 6
    0x66, 0xC7, 0x04, 0x25, 0x02, 0xC2, 0x00, 0x00, 0x03, 0x00, // avail.idx = 3
    0xC7, 0x43, 0x50, 0x00, 0x00, 0x00, 0x00, // QueueNotify = 0
    0xFB, // sti
    0xF4, // hlt (IRQ 0x55 completes both READs)
    0xFA, // cli
    // 6. Store status bytes, readback signatures, and used.idx into scratch [0xB028..0xB058].
    0x0F, 0xB6, 0x04, 0x25, 0x00, 0xD1, 0x00, 0x00, // movzx eax, byte ptr [0xD100]
    0x48, 0x89, 0x04, 0x25, 0x28, 0xB0, 0x00, 0x00, // mov [0xB028], rax
    0x0F, 0xB6, 0x04, 0x25, 0x01, 0xD1, 0x00, 0x00, // movzx eax, byte ptr [0xD101]
    0x48, 0x89, 0x04, 0x25, 0x30, 0xB0, 0x00, 0x00, // mov [0xB030], rax
    0x0F, 0xB6, 0x04, 0x25, 0x02, 0xD1, 0x00, 0x00, // movzx eax, byte ptr [0xD102]
    0x48, 0x89, 0x04, 0x25, 0x38, 0xB0, 0x00, 0x00, // mov [0xB038], rax
    0x48, 0x8B, 0x04, 0x25, 0x00, 0xD4, 0x00, 0x00, // mov rax, qword ptr [0xD400]
    0x48, 0x89, 0x04, 0x25, 0x40, 0xB0, 0x00, 0x00, // mov [0xB040], rax
    0x48, 0x8B, 0x04, 0x25, 0x00, 0xD6, 0x00, 0x00, // mov rax, qword ptr [0xD600]
    0x48, 0x89, 0x04, 0x25, 0x48, 0xB0, 0x00, 0x00, // mov [0xB048], rax
    0x0F, 0xB7, 0x04, 0x25, 0x02, 0xC4, 0x00, 0x00, // movzx eax, word ptr [0xC402] (used.idx)
    0x48, 0x89, 0x04, 0x25, 0x50, 0xB0, 0x00, 0x00, // mov [0xB050], rax
    // 7. Report via VMCALL(50) and halt permanently with IF=0.
    0x48, 0x8B, 0x3C, 0x25, 0x00, 0xB0, 0x00, 0x00, // mov rdi, [0xB000] (irq_count)
    0x48, 0x8B, 0x34, 0x25, 0x40, 0xB0, 0x00, 0x00, // mov rsi, [0xB040] (sec2_sig)
    0x48, 0x8B, 0x14, 0x25, 0x48, 0xB0, 0x00, 0x00, // mov rdx, [0xB048] (sec0_magic)
    0xB8, 0x32, 0x00, 0x00, 0x00, // mov eax, 50 (REPORT)
    0x0F, 0x01, 0xC1, // vmcall
    0xF4, // hlt (IF=0 -> done)
    0xEB, 0xFD, // jmp short -3
];

/// Builds a 16-sector (8 KiB) writable [`VtxMemDisk`] with sector 0 pre-populated with
/// [`VTX_VIO_SECTOR0_MAGIC`] for `POST /vm/vtx_virtio_probe`.
pub fn build_vtx_virtio_probe_disk() -> VtxMemDisk {
    let mut disk = VtxMemDisk::new(VTX_VIO_PROBE_DISK_SECTORS, false);
    if let Some(sec0) = disk.sector_mut(0) {
        sec0[0..8].copy_from_slice(&VTX_VIO_SECTOR0_MAGIC.to_le_bytes());
        for (i, b) in sec0[8..].iter_mut().enumerate() {
            *b = ((i as u8).wrapping_mul(37)).wrapping_add(0x5A);
        }
    }
    disk
}

/// Populates a 2 MiB guest RAM buffer with 4-level identity page tables (`0..4 GiB`),
/// 64-bit GDT + Busy TSS, 64-bit IDT gate for vector `0x55`, pre-wired 3-request split-virtqueue
/// descriptors + headers + 512-byte sector-2 write payload, ISR, and [`VTX_VIO_GUEST_CODE`].
pub fn populate_vtx_virtio_probe_ram(buf: &mut [u8]) -> Result<(), VtxVirtioSnapshotError> {
    if buf.len() < VTX_VIO_RAM_BYTES {
        return Err(VtxVirtioSnapshotError::TooShort);
    }
    buf[..VTX_VIO_RAM_BYTES].fill(0);

    let write_u64 = |mem: &mut [u8], off: u64, val: u64| {
        let idx = off as usize;
        mem[idx..idx + 8].copy_from_slice(&val.to_le_bytes());
    };
    let write_u32 = |mem: &mut [u8], off: u64, val: u32| {
        let idx = off as usize;
        mem[idx..idx + 4].copy_from_slice(&val.to_le_bytes());
    };
    let write_u16 = |mem: &mut [u8], off: u64, val: u16| {
        let idx = off as usize;
        mem[idx..idx + 2].copy_from_slice(&val.to_le_bytes());
    };
    let write_desc = |mem: &mut [u8], idx: u64, addr: u64, len: u32, flags: u16, next: u16| {
        let off = VTX_VIO_DESC_GPA + idx * 16;
        write_u64(mem, off, addr);
        write_u32(mem, off + 8, len);
        write_u16(mem, off + 12, flags);
        write_u16(mem, off + 14, next);
    };

    // 4-level guest page tables identity-mapping [0, 4 GiB) via 2 MiB pages.
    write_u64(buf, VTX_VIO_PML4_GPA, VTX_VIO_PDPT_GPA | 0x3);
    for gib in 0u64..4 {
        let pd_gpa = VTX_VIO_PD_BASE_GPA + gib * PAGE_4K;
        write_u64(buf, VTX_VIO_PDPT_GPA + gib * 8, pd_gpa | 0x3);
        for pde_idx in 0u64..512 {
            let phys = (gib << 30) | (pde_idx << 21);
            write_u64(buf, pd_gpa + pde_idx * 8, phys | 0x83);
        }
    }

    // 64-bit guest GDT + Busy TSS.
    let tss_limit = 0x67u64;
    let tss_low = (tss_limit & 0xFFFF)
        | ((VTX_VIO_TSS_GPA & 0x00FF_FFFF) << 16)
        | (0x8Bu64 << 40)
        | (((tss_limit >> 16) & 0xF) << 48)
        | (((VTX_VIO_TSS_GPA >> 24) & 0xFF) << 56);
    let tss_high = VTX_VIO_TSS_GPA >> 32;
    write_u64(buf, VTX_VIO_GDT_GPA, 0);
    write_u64(buf, VTX_VIO_GDT_GPA + 8, 0x00AF_9B00_0000_FFFF);
    write_u64(buf, VTX_VIO_GDT_GPA + 16, 0x00CF_9300_0000_FFFF);
    write_u64(buf, VTX_VIO_GDT_GPA + 24, tss_low);
    write_u64(buf, VTX_VIO_GDT_GPA + 32, tss_high);
    write_u16(buf, VTX_VIO_TSS_GPA + 102, 0x0068);

    // 64-bit IDT Interrupt Gate for vector 0x55 -> VTX_VIO_ISR_GPA.
    let gate_off = (VTX_VIO_IDT_GPA as usize) + usize::from(VTX_VIO_IRQ_VECTOR) * 16;
    buf[gate_off..gate_off + 2].copy_from_slice(&((VTX_VIO_ISR_GPA & 0xFFFF) as u16).to_le_bytes());
    buf[gate_off + 2..gate_off + 4].copy_from_slice(&0x0008u16.to_le_bytes());
    buf[gate_off + 4] = 0;
    buf[gate_off + 5] = 0x8E;
    buf[gate_off + 6..gate_off + 8]
        .copy_from_slice(&(((VTX_VIO_ISR_GPA >> 16) & 0xFFFF) as u16).to_le_bytes());
    buf[gate_off + 8..gate_off + 12]
        .copy_from_slice(&((VTX_VIO_ISR_GPA >> 32) as u32).to_le_bytes());

    // Request 0: VIRTIO_BLK_T_OUT sector 2 (descs 0 -> 1 -> 2).
    write_u32(buf, VTX_VIO_REQ_HDR_GPA, VIRTIO_BLK_T_OUT);
    write_u64(buf, VTX_VIO_REQ_HDR_GPA + 8, 2);
    write_desc(buf, 0, VTX_VIO_REQ_HDR_GPA, 16, VIRTQ_DESC_F_NEXT, 1);
    write_desc(
        buf,
        1,
        VTX_VIO_WRITE_BUF_GPA,
        VIRTIO_BLK_SECTOR_BYTES as u32,
        VIRTQ_DESC_F_NEXT,
        2,
    );
    write_desc(buf, 2, 0x0000_D100, 1, VIRTQ_DESC_F_WRITE, 0);

    // Request 1: VIRTIO_BLK_T_IN sector 2 (descs 3 -> 4 -> 5).
    write_u32(buf, VTX_VIO_REQ_HDR_GPA + 0x20, VIRTIO_BLK_T_IN);
    write_u64(buf, VTX_VIO_REQ_HDR_GPA + 0x28, 2);
    write_desc(buf, 3, VTX_VIO_REQ_HDR_GPA + 0x20, 16, VIRTQ_DESC_F_NEXT, 4);
    write_desc(
        buf,
        4,
        VTX_VIO_READ_SEC2_BUF_GPA,
        VIRTIO_BLK_SECTOR_BYTES as u32,
        VIRTQ_DESC_F_NEXT | VIRTQ_DESC_F_WRITE,
        5,
    );
    write_desc(buf, 5, 0x0000_D101, 1, VIRTQ_DESC_F_WRITE, 0);

    // Request 2: VIRTIO_BLK_T_IN sector 0 (descs 6 -> 7 -> 8).
    write_u32(buf, VTX_VIO_REQ_HDR_GPA + 0x40, VIRTIO_BLK_T_IN);
    write_u64(buf, VTX_VIO_REQ_HDR_GPA + 0x48, 0);
    write_desc(buf, 6, VTX_VIO_REQ_HDR_GPA + 0x40, 16, VIRTQ_DESC_F_NEXT, 7);
    write_desc(
        buf,
        7,
        VTX_VIO_READ_SEC0_BUF_GPA,
        VIRTIO_BLK_SECTOR_BYTES as u32,
        VIRTQ_DESC_F_NEXT | VIRTQ_DESC_F_WRITE,
        8,
    );
    write_desc(buf, 8, 0x0000_D102, 1, VIRTQ_DESC_F_WRITE, 0);

    // Initialize status bytes to 0xFF so VIRTIO_BLK_S_OK (0) proves real device writes.
    buf[0xD100] = 0xFF;
    buf[0xD101] = 0xFF;
    buf[0xD102] = 0xFF;

    // Populate the 512-byte sector-2 write payload with deterministic signature + pattern.
    let woff = VTX_VIO_WRITE_BUF_GPA as usize;
    buf[woff..woff + 8].copy_from_slice(&VTX_VIO_WRITE_SIGNATURE.to_le_bytes());
    for (i, b) in buf[woff + 8..woff + VIRTIO_BLK_SECTOR_BYTES]
        .iter_mut()
        .enumerate()
    {
        *b = ((i as u8).wrapping_mul(19)).wrapping_add(0xA3);
    }

    // Copy main probe code and vector 0x55 ISR.
    let code_off = VTX_VIO_CODE_GPA as usize;
    buf[code_off..code_off + VTX_VIO_GUEST_CODE.len()].copy_from_slice(VTX_VIO_GUEST_CODE);
    let isr_off = VTX_VIO_ISR_GPA as usize;
    buf[isr_off..isr_off + VTX_VIO_ISR_CODE.len()].copy_from_slice(VTX_VIO_ISR_CODE);
    Ok(())
}

/// Builds the initial validated 64-bit [`VmcsGuestState`] for `POST /vm/vtx_virtio_probe`
/// with guest IDTR installed at [`VTX_VIO_IDT_GPA`].
pub fn virtio_probe_guest_state(
    caps: &VmxCapabilities,
) -> Result<VmcsGuestState, VmcsValidationError> {
    let mut state = VmcsGuestState::identity_long_mode_64(
        caps,
        VTX_VIO_PML4_GPA,
        VTX_VIO_GDT_GPA,
        VTX_VIO_TSS_GPA,
        VTX_VIO_CODE_GPA,
        VTX_VIO_STACK_TOP_GPA,
    )?;
    state.idtr_base = VTX_VIO_IDT_GPA;
    state.idtr_limit = 0x0FFF;
    state.ia32_pat = DEFAULT_GUEST_PAT;
    state.ia32_efer = EFER_LME | EFER_LMA;
    state.validate(caps)?;
    Ok(state)
}
