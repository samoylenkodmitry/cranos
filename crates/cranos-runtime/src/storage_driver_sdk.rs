#![forbid(unsafe_code)]
//! Mediated Ring-3 secondary storage block driver SDK contract, mandatory IOMMU DMA lease
//! allocator, LBA partition confinement, bounded submission queue, durable write-barrier flush
//! receipts, and deterministic power-loss / fault recovery verification (Track F Stage 4, #173,
//! #2).
//!
//! Pure `no_std + alloc` with zero `unsafe`:
//! - Isolated Ring-3 storage drivers never receive raw physical addresses, boot-critical disks,
//!   or ambient disk authority.
//! - Every DMA buffer lease (`StorageDmaLease`) fails closed unless an active IOMMU domain is
//!   bound, IOVA and length satisfy alignment and non-overlap rules, and per-driver DMA bytes stay
//!   within [`MAX_STORAGE_DMA_BYTES`].
//! - Every block range grant (`StorageRangeGrant`) confines I/O strictly to a contiguous
//!   `[start_lba, start_lba + lba_count)` slice on a [`StorageDeviceRole::SecondaryData`] device.
//! - Unflushed writes reside only in a volatile controller cache; only an explicit durable
//!   [`StorageIoOp::Flush`] commits dirty partition sectors to persistent storage and emits a
//!   monotonic [`FlushReceipt`] carrying the committed partition CRC32.

use alloc::{collections::VecDeque, string::String, vec, vec::Vec};
use core::fmt;

use crate::block_volume::crc32_ieee;
use crate::driver_sdk::{GrantHandle, MAX_DRIVER_DMA_BYTES, MAX_DRIVER_GRANTS};
use crate::openai_sse::push_u64_dec;
use crate::tool_json_hotpath::push_hex_u8;
use crate::vulkan::FlatHandleMap;

/// Mediated secondary storage driver ABI version (`"CRST"` v1.0).
pub const STORAGE_DRIVER_ABI_VERSION: u64 = 0x4352_5354_0001_0000;
/// Standard logical block sector size in bytes.
pub const STORAGE_SECTOR_BYTES: usize = 512;
/// Maximum supported logical block sector size in bytes.
pub const STORAGE_MAX_SECTOR_BYTES: usize = 4096;
/// Mandatory IOMMU page alignment for storage DMA IOVAs and lease lengths.
pub const STORAGE_PAGE_BYTES: u64 = 4096;
/// Maximum concurrent in-flight I/O requests permitted per Ring-3 storage driver.
pub const MAX_STORAGE_QUEUE_DEPTH: usize = 64;
/// Maximum sectors transferred by a single mediated Read, Write, or Discard command.
pub const MAX_STORAGE_IO_SECTORS: u32 = 256;
/// Maximum total active DMA bytes allowed per Ring-3 storage driver (aligned with `driver_sdk`).
pub const MAX_STORAGE_DMA_BYTES: usize = MAX_DRIVER_DMA_BYTES;
/// Maximum concurrent storage range grants per Ring-3 driver (aligned with `driver_sdk`).
pub const MAX_STORAGE_GRANTS_PER_DRIVER: usize = MAX_DRIVER_GRANTS;
/// Maximum concurrent DMA leases per Ring-3 driver.
pub const MAX_STORAGE_DMA_LEASES_PER_DRIVER: usize = 32;
/// Maximum simulated backing capacity accepted when registering a mediated test device (64 MiB).
pub const MAX_SIMULATED_DEVICE_BYTES: usize = 64 << 20;
/// Default watchdog timeout in milliseconds for in-flight storage commands.
pub const DEFAULT_STORAGE_WATCHDOG_MS: u64 = 5_000;
/// Minimum allowed watchdog timeout in milliseconds.
pub const MIN_STORAGE_WATCHDOG_MS: u64 = 100;
/// Maximum allowed watchdog timeout in milliseconds.
pub const MAX_STORAGE_WATCHDOG_MS: u64 = 60_000;

/// Unique identifier for a registered block device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StorageDeviceId(pub u32);

/// Unique identifier for an isolated Ring-3 storage driver instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StorageDriverId(pub u64);

/// Unique identifier for an active hardware IOMMU isolation domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct IommuDomainId(pub u32);

/// Monotonic identifier assigned to each accepted mediated storage I/O submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StorageRequestId(pub u64);

/// Revocable, generation-tagged handle to a [`StorageRangeGrant`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StorageGrantHandle(pub GrantHandle);

impl StorageGrantHandle {
    /// Construct a handle from its slot index and non-zero generation counter.
    pub const fn new(slot: u16, generation: u32) -> Self {
        Self(GrantHandle::new(slot, generation))
    }

    /// Table slot index encoded in the handle.
    pub const fn slot(self) -> usize {
        self.0.slot()
    }

    /// Generation counter encoded in the handle.
    pub const fn generation(self) -> u32 {
        self.0.generation()
    }

    /// Raw packed 64-bit representation matching `driver_sdk::GrantHandle`.
    pub const fn raw(self) -> u64 {
        self.0.0
    }
}

/// Revocable, generation-tagged handle to an IOMMU-isolated [`StorageDmaLease`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StorageDmaHandle(pub GrantHandle);

impl StorageDmaHandle {
    /// Construct a DMA lease handle from its slot index and non-zero generation counter.
    pub const fn new(slot: u16, generation: u32) -> Self {
        Self(GrantHandle::new(slot, generation))
    }

    /// Table slot index encoded in the handle.
    pub const fn slot(self) -> usize {
        self.0.slot()
    }

    /// Generation counter encoded in the handle.
    pub const fn generation(self) -> u32 {
        self.0.generation()
    }

    /// Raw packed 64-bit representation matching `driver_sdk::GrantHandle`.
    pub const fn raw(self) -> u64 {
        self.0.0
    }
}

/// Trust classification of a physical or virtual block device.
///
/// Only [`StorageDeviceRole::SecondaryData`] may be granted to isolated Ring-3 storage drivers.
/// Boot disks, EFI System Partitions, and recovery volumes are owned exclusively by Ring 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageDeviceRole {
    /// Primary operating system boot disk (Ring-0 exclusive).
    BootDisk,
    /// EFI System Partition / firmware boot volume (Ring-0 exclusive).
    EspVolume,
    /// Verified recovery / rollback image volume (Ring-0 exclusive).
    RecoveryVolume,
    /// Non-boot-critical secondary data device eligible for confined Ring-3 mediation.
    SecondaryData,
}

impl StorageDeviceRole {
    /// Returns `true` strictly for non-boot-critical secondary devices.
    pub const fn is_grantable_to_ring3(self) -> bool {
        matches!(self, Self::SecondaryData)
    }
}

/// Lifecycle state of an isolated Ring-3 storage driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageDriverState {
    /// Driver is running and may submit validated commands within its grants.
    Active,
    /// Driver faulted (power loss, reset, or watchdog expiry) and awaits clean restart.
    Faulted,
    /// Driver was permanently revoked until explicitly restarted.
    Revoked,
}

/// Deterministic one-shot media I/O fault that can be injected onto a device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageMediaFault {
    /// Fail the next mediated read without modifying DMA buffers or committed sectors.
    ReadError,
    /// Fail the next mediated write without modifying volatile cache or committed sectors.
    WriteError,
    /// Fail the next mediated flush atomically before committing any volatile sectors.
    FlushError,
    /// Fail the next mediated I/O of any kind without corrupting committed state.
    AnyIoError,
}

/// Static geometry and role metadata describing a registered block device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StorageBlockDeviceSpec {
    /// Unique device identifier.
    pub device_id: StorageDeviceId,
    /// Security role governing Ring-3 grant eligibility.
    pub role: StorageDeviceRole,
    /// Logical sector size in bytes (power of two in `[512, 4096]`).
    pub sector_size: usize,
    /// Total addressable logical sectors on the device.
    pub total_sectors: u64,
    /// Human-readable device identifier label.
    pub label: String,
}

impl StorageBlockDeviceSpec {
    /// Validate device geometry and return total byte capacity if well-formed.
    pub fn validated_total_bytes(&self) -> Result<usize, StorageError> {
        if !self.sector_size.is_power_of_two()
            || !(STORAGE_SECTOR_BYTES..=STORAGE_MAX_SECTOR_BYTES).contains(&self.sector_size)
            || self.total_sectors == 0
        {
            return Err(StorageError::InvalidDeviceGeometry);
        }
        let total_u64 = self
            .total_sectors
            .checked_mul(self.sector_size as u64)
            .ok_or(StorageError::InvalidDeviceGeometry)?;
        let total_usize =
            usize::try_from(total_u64).map_err(|_| StorageError::InvalidDeviceGeometry)?;
        if total_usize > MAX_SIMULATED_DEVICE_BYTES {
            return Err(StorageError::InvalidDeviceGeometry);
        }
        Ok(total_usize)
    }
}

/// Capability grant confining a Ring-3 driver to `[start_lba, start_lba + lba_count)` on one
/// secondary block device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StorageRangeGrant {
    /// Generation-tagged handle identifying this grant.
    pub handle: StorageGrantHandle,
    /// Owning Ring-3 driver.
    pub driver_id: StorageDriverId,
    /// Target secondary block device.
    pub device_id: StorageDeviceId,
    /// Inclusive first device LBA accessible under this grant.
    pub start_lba: u64,
    /// Number of contiguous logical sectors covered by this grant.
    pub lba_count: u64,
    /// Whether `Write`, `Discard`, and `Flush` commands are permitted.
    pub writable: bool,
}

impl StorageRangeGrant {
    /// Exclusive upper LBA bound (`start_lba + lba_count`), checked against overflow.
    pub const fn end_lba(&self) -> Option<u64> {
        self.start_lba.checked_add(self.lba_count)
    }

    /// Validate that `[lba, lba + sector_count)` lies strictly within this grant without overflow.
    pub fn validate_range(&self, lba: u64, sector_count: u32) -> Result<u64, StorageError> {
        if sector_count == 0 || sector_count > MAX_STORAGE_IO_SECTORS {
            return Err(StorageError::InvalidRange);
        }
        let end = lba
            .checked_add(u64::from(sector_count))
            .ok_or(StorageError::LbaOverflow)?;
        let grant_end = self.end_lba().ok_or(StorageError::LbaOverflow)?;
        if lba < self.start_lba || end > grant_end {
            return Err(StorageError::LbaOutOfBounds);
        }
        Ok(end)
    }
}

/// IOMMU-bound DMA buffer lease owned by a Ring-3 storage driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StorageDmaLease {
    /// Generation-tagged handle identifying this lease.
    pub handle: StorageDmaHandle,
    /// Owning Ring-3 driver.
    pub driver_id: StorageDriverId,
    /// Active IOMMU domain that maps `[iova, iova + len_bytes)`.
    pub iommu_domain: IommuDomainId,
    /// Page-aligned non-zero guest/device IOVA base.
    pub iova: u64,
    /// Page-aligned buffer length in bytes (`<= MAX_STORAGE_DMA_BYTES`).
    pub len_bytes: usize,
}

impl StorageDmaLease {
    /// Exclusive upper IOVA bound (`iova + len_bytes`), checked against overflow.
    pub const fn end_iova(&self) -> Option<u64> {
        self.iova.checked_add(self.len_bytes as u64)
    }

    /// Validate a sector-aligned transfer window `[offset, offset + transfer_bytes)` inside this
    /// DMA lease.
    pub fn validate_transfer_window(
        &self,
        offset: usize,
        transfer_bytes: usize,
        sector_size: usize,
    ) -> Result<usize, StorageError> {
        if transfer_bytes == 0 || sector_size == 0 || !offset.is_multiple_of(sector_size) {
            return Err(StorageError::InvalidDmaAlignment);
        }
        let end = offset
            .checked_add(transfer_bytes)
            .ok_or(StorageError::DmaOutOfBounds)?;
        if end > self.len_bytes {
            return Err(StorageError::DmaOutOfBounds);
        }
        Ok(end)
    }
}

/// Mediated block I/O command submitted by a Ring-3 storage driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageIoOp {
    /// Read `sector_count` sectors starting at device-absolute `lba` into `dma_lease[dma_offset..]`.
    Read {
        /// Inclusive device-absolute starting LBA inside the grant.
        lba: u64,
        /// Number of contiguous logical sectors to read.
        sector_count: u32,
        /// Driver-owned IOMMU DMA lease receiving the sector bytes.
        dma_lease: StorageDmaHandle,
        /// Sector-aligned byte offset within `dma_lease`.
        dma_offset: usize,
    },
    /// Write `sector_count` sectors from `dma_lease[dma_offset..]` to the volatile write-back
    /// cache starting at device-absolute `lba`. Requires a writable grant; not durable until
    /// followed by [`StorageIoOp::Flush`].
    Write {
        /// Inclusive device-absolute starting LBA inside the grant.
        lba: u64,
        /// Number of contiguous logical sectors to write.
        sector_count: u32,
        /// Driver-owned IOMMU DMA lease supplying the sector bytes.
        dma_lease: StorageDmaHandle,
        /// Sector-aligned byte offset within `dma_lease`.
        dma_offset: usize,
    },
    /// Atomically commit all volatile dirty sectors within the grant's LBA slice to persistent
    /// backing storage and return a monotonic [`FlushReceipt`]. Requires a writable grant.
    Flush,
    /// Stage zeroed/discarded sectors in the volatile write-back cache for `[lba, lba + count)`.
    /// Requires a writable grant; becomes durable on the next [`StorageIoOp::Flush`].
    Discard {
        /// Inclusive device-absolute starting LBA inside the grant.
        lba: u64,
        /// Number of contiguous logical sectors to discard.
        sector_count: u32,
    },
}

/// Durable write-barrier receipt emitted when [`StorageIoOp::Flush`] commits to persistent media.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlushReceipt {
    /// Strictly monotonic barrier sequence number on the target device.
    pub barrier_seq: u64,
    /// Device whose persistent media committed the barrier.
    pub device_id: StorageDeviceId,
    /// Driver whose grant issued the flush.
    pub driver_id: StorageDriverId,
    /// Grant handle whose LBA slice was committed.
    pub grant_handle: StorageGrantHandle,
    /// Number of dirty sectors committed from the volatile cache during this barrier.
    pub confirmed_sectors: u64,
    /// IEEE CRC32 over the entire committed byte slice of the granted LBA partition.
    pub committed_crc32: u32,
}

/// Successful completion payload for a processed mediated storage request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageIoOutcome {
    /// Read completed into the bound DMA lease.
    ReadCompleted {
        /// Total bytes copied into the DMA buffer.
        bytes_read: usize,
    },
    /// Write accepted into the volatile write-back cache.
    WriteCached {
        /// Total bytes staged into the volatile cache.
        bytes_written: usize,
    },
    /// Flush barrier durably committed partition state.
    Flushed(FlushReceipt),
    /// Discard staged in the volatile write-back cache.
    Discarded {
        /// Total sectors marked discarded in volatile cache.
        sectors_discarded: u32,
    },
}

/// Completion entry emitted for one queued mediated storage request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StorageIoCompletion {
    /// Request identifier returned by [`StorageMediationHub::submit_io`].
    pub request_id: StorageRequestId,
    /// Submitting driver.
    pub driver_id: StorageDriverId,
    /// Target block device.
    pub device_id: StorageDeviceId,
    /// Completion result (`Ok` on execution or fail-closed `Err`).
    pub result: Result<StorageIoOutcome, StorageError>,
}

/// Summary returned after injecting power loss, controller reset, or device detach.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PowerLossReport {
    /// Affected block device.
    pub device_id: StorageDeviceId,
    /// Count of unflushed volatile cache sectors discarded.
    pub volatile_sectors_discarded: usize,
    /// Count of in-flight submission queue entries aborted.
    pub aborted_requests: usize,
    /// Count of storage range grants revoked.
    pub revoked_grants: usize,
    /// Count of DMA leases revoked from affected drivers.
    pub revoked_dma_leases: usize,
    /// Total DMA bytes reclaimed from revoked leases.
    pub reclaimed_dma_bytes: usize,
}

/// Summary returned when explicitly revoking a driver instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DriverRevocationReport {
    /// Revoked driver identifier.
    pub driver_id: StorageDriverId,
    /// Count of driver-owned volatile cache sectors discarded.
    pub volatile_sectors_discarded: usize,
    /// Count of driver in-flight requests aborted.
    pub aborted_requests: usize,
    /// Count of range grants revoked.
    pub revoked_grants: usize,
    /// Count of DMA leases revoked.
    pub revoked_dma_leases: usize,
    /// Total DMA bytes reclaimed.
    pub reclaimed_dma_bytes: usize,
}

/// Fail-closed error variants returned by the mediated secondary storage driver SDK.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageError {
    /// Driver has no IOMMU domain bound; DMA and hardware I/O are denied.
    IommuRequired,
    /// Driver's bound IOMMU domain is inactive or revoked.
    IommuInactive,
    /// DMA lease is bound to a different IOMMU domain than the driver's active domain.
    IommuDomainMismatch,
    /// Device is boot-critical (`BootDisk`, `EspVolume`, or `RecoveryVolume`).
    BootCriticalDeviceDenied,
    /// Referenced block device does not exist.
    DeviceNotFound,
    /// Block device identifier is already registered.
    DeviceAlreadyRegistered,
    /// Block device is currently detached.
    DeviceDetached,
    /// Referenced driver is not registered.
    DriverNotFound,
    /// Driver identifier is already registered.
    DriverAlreadyRegistered,
    /// Driver is faulted or revoked and must be restarted before issuing commands.
    DriverNotActive,
    /// Block device geometry (sector size or total capacity) is invalid.
    InvalidDeviceGeometry,
    /// Zero-length or oversized sector range.
    InvalidRange,
    /// Requested LBA range falls outside the granted partition slice.
    LbaOutOfBounds,
    /// LBA start + count or byte-length computation overflowed.
    LbaOverflow,
    /// Mutating operation (`Write`, `Discard`, or `Flush`) attempted on a read-only grant.
    ReadOnlyGrant,
    /// Range grant handle is malformed, out of bounds, or forged.
    InvalidGrant,
    /// Range grant handle has already been revoked.
    RevokedGrant,
    /// Range grant belongs to a different driver.
    CrossDriverGrant,
    /// Driver reached [`MAX_STORAGE_GRANTS_PER_DRIVER`].
    GrantLimitExceeded,
    /// DMA lease handle is malformed, out of bounds, or forged.
    InvalidDmaLease,
    /// DMA lease handle has already been revoked or released.
    RevokedDmaLease,
    /// DMA lease belongs to a different driver.
    CrossDriverLease,
    /// DMA IOVA, length, or transfer offset violates page/sector alignment or zero-IOVA rules.
    InvalidDmaAlignment,
    /// Requested DMA IOVA range overlaps an existing active lease in the same IOMMU domain.
    DmaIovaOverlap,
    /// DMA lease exceeds [`MAX_STORAGE_DMA_BYTES`] individually or cumulatively for the driver.
    DmaBudgetExceeded,
    /// Driver reached [`MAX_STORAGE_DMA_LEASES_PER_DRIVER`].
    DmaLeaseLimitExceeded,
    /// DMA transfer offset + byte length exceeds the lease length or overflows.
    DmaOutOfBounds,
    /// Driver's bounded submission queue reached [`MAX_STORAGE_QUEUE_DEPTH`].
    QueueFull,
    /// Watchdog timeout lies outside `[MIN_STORAGE_WATCHDOG_MS, MAX_STORAGE_WATCHDOG_MS]`.
    InvalidWatchdogTimeout,
    /// Underlying media returned an I/O error without corrupting committed sectors.
    IoFault,
    /// Sudden power loss aborted the in-flight request.
    PowerLoss,
    /// Controller reset aborted the in-flight request.
    ControllerReset,
    /// Watchdog timeout expired and revoked the driver.
    WatchdogExpired,
}

impl fmt::Display for StorageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match self {
            Self::IommuRequired => "mandatory IOMMU domain is not bound",
            Self::IommuInactive => "bound IOMMU domain is inactive",
            Self::IommuDomainMismatch => "DMA lease IOMMU domain mismatch",
            Self::BootCriticalDeviceDenied => "boot-critical/ESP/recovery storage device denied",
            Self::DeviceNotFound => "storage device not found",
            Self::DeviceAlreadyRegistered => "storage device already registered",
            Self::DeviceDetached => "storage device is detached",
            Self::DriverNotFound => "storage driver not found",
            Self::DriverAlreadyRegistered => "storage driver already registered",
            Self::DriverNotActive => "storage driver is not active",
            Self::InvalidDeviceGeometry => "invalid block device geometry",
            Self::InvalidRange => "invalid sector count or range",
            Self::LbaOutOfBounds => "LBA range outside granted partition",
            Self::LbaOverflow => "LBA arithmetic overflow",
            Self::ReadOnlyGrant => "write/discard/flush denied on read-only grant",
            Self::InvalidGrant => "invalid or forged storage range grant handle",
            Self::RevokedGrant => "storage range grant handle was revoked",
            Self::CrossDriverGrant => "storage range grant belongs to another driver",
            Self::GrantLimitExceeded => "per-driver storage range grant limit exceeded",
            Self::InvalidDmaLease => "invalid or forged storage DMA lease handle",
            Self::RevokedDmaLease => "storage DMA lease handle was revoked",
            Self::CrossDriverLease => "storage DMA lease belongs to another driver",
            Self::InvalidDmaAlignment => "unaligned or zero DMA IOVA, length, or offset",
            Self::DmaIovaOverlap => "DMA IOVA range overlaps an active lease in the same domain",
            Self::DmaBudgetExceeded => "storage DMA byte budget exceeded",
            Self::DmaLeaseLimitExceeded => "per-driver DMA lease count limit exceeded",
            Self::DmaOutOfBounds => "DMA transfer window exceeds lease bounds",
            Self::QueueFull => "driver storage submission queue is full",
            Self::InvalidWatchdogTimeout => "invalid storage driver watchdog timeout",
            Self::IoFault => "storage media I/O fault",
            Self::PowerLoss => "storage power loss aborted request",
            Self::ControllerReset => "storage controller reset aborted request",
            Self::WatchdogExpired => "storage driver watchdog expired",
        };
        f.write_str(msg)
    }
}

impl core::error::Error for StorageError {}

/// Live accounting snapshot of [`StorageMediationHub`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StorageMediationStats {
    /// Total registered block devices.
    pub registered_devices: usize,
    /// Total currently active drivers.
    pub active_drivers: usize,
    /// Currently active storage range grants.
    pub active_range_grants: usize,
    /// Currently active IOMMU DMA leases.
    pub active_dma_leases: usize,
    /// Cumulative bytes held by active DMA leases.
    pub active_dma_bytes: usize,
    /// Currently queued in-flight I/O requests across all drivers.
    pub in_flight_requests: usize,
    /// Total completed read operations.
    pub completed_reads: u64,
    /// Total completed cached write operations.
    pub completed_writes: u64,
    /// Total completed durable flush barriers.
    pub completed_flushes: u64,
    /// Total completed discard operations.
    pub completed_discards: u64,
    /// Total fail-closed rejected grants, leases, or I/O requests.
    pub denied_requests: u64,
    /// Unauthorized memory or disk accesses detected (invariant: always 0).
    pub unauthorized_accesses: u64,
    /// Total injected power-loss events.
    pub power_loss_events: u64,
    /// Total injected controller reset events.
    pub controller_resets: u64,
    /// Total media I/O faults delivered.
    pub media_errors_delivered: u64,
    /// Total watchdog timeout revocations triggered.
    pub watchdog_expiries: u64,
    /// Total range grants revoked across the hub's lifetime.
    pub revoked_grants: u64,
    /// Total DMA leases revoked across the hub's lifetime.
    pub revoked_dma_leases: u64,
    /// Total in-flight requests aborted by faults, power loss, reset, or revocation.
    pub aborted_requests: u64,
}

/// Deterministic summary produced by [`run_selftest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StorageSelftestReport {
    /// True only when every isolation, durability, and zero-leak assertion passed.
    pub passed: bool,
    /// Number of mandatory IOMMU denial checks verified.
    pub iommu_denials_verified: u32,
    /// Number of boot/ESP/recovery device denial checks verified.
    pub boot_device_denials_verified: u32,
    /// Number of adversarial/invalid requests injected during the isolation gate.
    pub adversarial_requests_tested: u32,
    /// Number of adversarial/invalid requests rejected fail-closed.
    pub adversarial_requests_denied: u32,
    /// Unauthorized disk or DMA memory accesses observed (must be 0).
    pub unauthorized_accesses: u64,
    /// Consecutive power-loss / reset / watchdog / detach recovery cycles completed.
    pub power_loss_cycles_completed: u32,
    /// Committed flush generations verified intact after fault/power-loss recovery.
    pub committed_flushes_verified: u32,
    /// Active range grants remaining after final teardown (must be 0).
    pub leaked_grants: usize,
    /// Active DMA leases remaining after final teardown (must be 0).
    pub leaked_dma_leases: usize,
    /// Active DMA bytes remaining after final teardown (must be 0).
    pub leaked_dma_bytes: usize,
    /// In-flight queue slots remaining after final teardown (must be 0).
    pub leaked_queue_slots: usize,
    /// Final monotonic barrier sequence verified.
    pub final_barrier_seq: u64,
    /// Final committed partition IEEE CRC32 verified.
    pub final_committed_crc32: u32,
}

const CRC32_POLY_REVERSED: u32 = 0xEDB8_8320;

const fn gf2_matrix_times(mat: &[u32; 32], mut vec: u32) -> u32 {
    let mut sum = 0u32;
    let mut idx = 0usize;
    while vec != 0 {
        if (vec & 1) != 0 {
            sum ^= mat[idx];
        }
        vec >>= 1;
        idx += 1;
    }
    sum
}

const fn gf2_matrix_square(mat: &[u32; 32]) -> [u32; 32] {
    let mut sq = [0u32; 32];
    let mut i = 0usize;
    while i < 32 {
        sq[i] = gf2_matrix_times(mat, mat[i]);
        i += 1;
    }
    sq
}

const fn build_crc32_zero_shift_mats() -> [[u32; 32]; 28] {
    let mut op1 = [0u32; 32];
    op1[0] = CRC32_POLY_REVERSED;
    let mut i = 1usize;
    while i < 32 {
        op1[i] = 1u32 << (i - 1);
        i += 1;
    }
    let op2 = gf2_matrix_square(&op1);
    let op4 = gf2_matrix_square(&op2);
    let mut mats = [[0u32; 32]; 28];
    mats[0] = gf2_matrix_square(&op4);
    let mut k = 1usize;
    while k < 28 {
        mats[k] = gf2_matrix_square(&mats[k - 1]);
        k += 1;
    }
    mats
}

const CRC32_ZERO_SHIFT_MATS: [[u32; 32]; 28] = build_crc32_zero_shift_mats();

#[inline]
fn crc32_shift_zeros(mut crc: u32, mut zero_bytes: usize) -> u32 {
    if crc == 0 || zero_bytes == 0 {
        return crc;
    }
    let mut bit = 0usize;
    while zero_bytes != 0 && bit < CRC32_ZERO_SHIFT_MATS.len() {
        if (zero_bytes & 1) != 0 {
            crc = gf2_matrix_times(&CRC32_ZERO_SHIFT_MATS[bit], crc);
        }
        zero_bytes >>= 1;
        bit += 1;
    }
    if zero_bytes != 0 {
        let mut mat = CRC32_ZERO_SHIFT_MATS[CRC32_ZERO_SHIFT_MATS.len() - 1];
        while zero_bytes != 0 {
            mat = gf2_matrix_square(&mat);
            if (zero_bytes & 1) != 0 {
                crc = gf2_matrix_times(&mat, crc);
            }
            zero_bytes >>= 1;
        }
    }
    crc
}

struct VolatileSectorCache {
    sector_size: usize,
    meta: Vec<(u64, StorageDriverId)>,
    bytes: Vec<u8>,
    lba_to_pos: FlatHandleMap<u64, u32>,
}

impl VolatileSectorCache {
    fn new(sector_size: usize) -> Self {
        Self {
            sector_size,
            meta: Vec::new(),
            bytes: Vec::new(),
            lba_to_pos: FlatHandleMap::new(),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.meta.is_empty()
    }

    #[inline]
    fn len(&self) -> usize {
        self.meta.len()
    }

    #[inline]
    fn get(&self, lba: u64) -> Option<&[u8]> {
        let pos = *self.lba_to_pos.get(&lba)? as usize;
        let off = pos * self.sector_size;
        Some(&self.bytes[off..off + self.sector_size])
    }

    fn alloc_or_get_slot_mut(&mut self, lba: u64, owner: StorageDriverId) -> &mut [u8] {
        let ss = self.sector_size;
        if let Some(&pos_u32) = self.lba_to_pos.get(&lba) {
            let pos = pos_u32 as usize;
            self.meta[pos].1 = owner;
            let off = pos * ss;
            return &mut self.bytes[off..off + ss];
        }
        let pos = self.meta.len();
        self.meta.push((lba, owner));
        let need_len = (pos + 1) * ss;
        if self.bytes.len() < need_len {
            self.bytes.resize(need_len, 0);
        }
        self.lba_to_pos.insert(lba, pos as u32);
        let off = pos * ss;
        &mut self.bytes[off..off + ss]
    }

    #[inline]
    fn write_sector(&mut self, lba: u64, owner: StorageDriverId, src: &[u8]) {
        self.alloc_or_get_slot_mut(lba, owner).copy_from_slice(src);
    }

    #[inline]
    fn discard_sector(&mut self, lba: u64, owner: StorageDriverId) {
        self.alloc_or_get_slot_mut(lba, owner).fill(0);
    }

    fn swap_remove_at(&mut self, idx: usize) {
        let ss = self.sector_size;
        let last = self.meta.len() - 1;
        let (removed_lba, _) = self.meta[idx];
        self.lba_to_pos.remove(&removed_lba);
        if idx != last {
            let moved = self.meta[last];
            let src_off = last * ss;
            let dst_off = idx * ss;
            self.bytes.copy_within(src_off..src_off + ss, dst_off);
            self.meta[idx] = moved;
            self.lba_to_pos.insert(moved.0, idx as u32);
        }
        self.meta.pop();
    }

    fn flush_grant(
        &mut self,
        start_lba: u64,
        grant_end: u64,
        driver_id: StorageDriverId,
        committed: &mut [u8],
        cached_grant_crc: &mut Option<(u64, u64, u32)>,
    ) -> (u64, u32) {
        let ss = self.sector_size;
        let grant_byte_start = (start_lba as usize) * ss;
        let grant_byte_end = (grant_end as usize) * ss;
        let mut incremental_crc = match *cached_grant_crc {
            Some((s, e, crc)) if s == start_lba && e == grant_end => Some(crc),
            _ => None,
        };
        let mut confirmed = 0u64;
        let mut i = self.meta.len();
        while i > 0 {
            i -= 1;
            let (lba, owner) = self.meta[i];
            if owner == driver_id && lba >= start_lba && lba < grant_end {
                let src_off = i * ss;
                let byte_off = (lba as usize) * ss;
                if let Some(crc) = incremental_crc.as_mut() {
                    let old_crc = crc32_ieee(&committed[byte_off..byte_off + ss]);
                    let new_crc = crc32_ieee(&self.bytes[src_off..src_off + ss]);
                    let delta = old_crc ^ new_crc;
                    if delta != 0 {
                        let tail_zeros = grant_byte_end - (byte_off + ss);
                        *crc ^= crc32_shift_zeros(delta, tail_zeros);
                    }
                }
                committed[byte_off..byte_off + ss]
                    .copy_from_slice(&self.bytes[src_off..src_off + ss]);
                self.swap_remove_at(i);
                confirmed += 1;
            }
        }
        let final_crc = match incremental_crc {
            Some(crc) => crc,
            None => crc32_ieee(&committed[grant_byte_start..grant_byte_end]),
        };
        *cached_grant_crc = Some((start_lba, grant_end, final_crc));
        (confirmed, final_crc)
    }

    fn discard_driver(&mut self, driver_id: StorageDriverId) -> usize {
        let mut discarded = 0usize;
        let mut i = self.meta.len();
        while i > 0 {
            i -= 1;
            if self.meta[i].1 == driver_id {
                self.swap_remove_at(i);
                discarded += 1;
            }
        }
        discarded
    }

    fn clear(&mut self) {
        self.meta.clear();
        self.lba_to_pos.clear();
    }
}

struct DeviceRecord {
    spec: StorageBlockDeviceSpec,
    attached: bool,
    committed: Vec<u8>,
    volatile_cache: VolatileSectorCache,
    cached_grant_crc: Option<(u64, u64, u32)>,
    barrier_seq: u64,
    injected_fault: Option<StorageMediaFault>,
}

struct DriverRecord {
    state: StorageDriverState,
    iommu_domain: Option<IommuDomainId>,
    watchdog_timeout_ms: u64,
    active_grant_count: usize,
    active_dma_lease_count: usize,
    active_dma_bytes: usize,
    in_flight: VecDeque<QueuedStorageIo>,
}

struct DmaTransferSpec {
    lba: u64,
    sector_count: u32,
    dma_lease: StorageDmaHandle,
    dma_offset: usize,
}

struct QueuedStorageIo {
    request_id: StorageRequestId,
    grant_handle: StorageGrantHandle,
    device_id: StorageDeviceId,
    op: StorageIoOp,
    submitted_at_ms: u64,
}

struct RangeGrantSlot {
    generation: u32,
    entry: Option<StorageRangeGrant>,
}

struct DmaLeaseEntry {
    lease: StorageDmaLease,
    buffer: Vec<u8>,
}

struct DmaLeaseSlot {
    generation: u32,
    entry: Option<DmaLeaseEntry>,
}

/// Kernel-side mediator for isolated Ring-3 secondary storage block drivers.
///
/// Enforces mandatory IOMMU isolation, non-boot-critical device filtering, strict LBA partition
/// confinement, bounded per-driver submission queues, volatile write-back caching with durable
/// [`FlushReceipt`] barriers, and zero-leak revocation on fault, power loss, or watchdog expiry.
#[derive(Default)]
pub struct StorageMediationHub {
    iommu_domains: FlatHandleMap<u64, bool>,
    device_index: FlatHandleMap<u64, usize>,
    devices: Vec<DeviceRecord>,
    driver_index: FlatHandleMap<u64, usize>,
    drivers: Vec<(StorageDriverId, DriverRecord)>,
    range_grants: Vec<RangeGrantSlot>,
    dma_leases: Vec<DmaLeaseSlot>,
    dma_buffer_pool: Vec<Vec<u8>>,
    free_grant_hint: usize,
    free_dma_hint: usize,
    affected_drivers_scratch: Vec<StorageDriverId>,
    next_request_id: u64,
    stats: StorageMediationStats,
}

const MAX_RECYCLED_DMA_BUFFERS: usize = 16;

impl StorageMediationHub {
    /// Create an empty mediation hub with no registered devices, drivers, or IOMMU domains.
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn device_ref(&self, id: StorageDeviceId) -> Option<&DeviceRecord> {
        let &idx = self.device_index.get(&u64::from(id.0))?;
        self.devices.get(idx)
    }

    #[inline]
    fn device_mut(&mut self, id: StorageDeviceId) -> Option<&mut DeviceRecord> {
        let &idx = self.device_index.get(&u64::from(id.0))?;
        self.devices.get_mut(idx)
    }

    #[inline]
    fn driver_ref(&self, id: StorageDriverId) -> Option<&DriverRecord> {
        let &idx = self.driver_index.get(&id.0)?;
        self.drivers.get(idx).map(|(_, d)| d)
    }

    #[inline]
    fn driver_mut(&mut self, id: StorageDriverId) -> Option<&mut DriverRecord> {
        let &idx = self.driver_index.get(&id.0)?;
        self.drivers.get_mut(idx).map(|(_, d)| d)
    }

    /// Return a live telemetry and zero-leak accounting snapshot.
    pub fn stats(&self) -> StorageMediationStats {
        let mut s = self.stats;
        s.registered_devices = self.devices.len();
        s.active_drivers = self
            .drivers
            .iter()
            .filter(|(_, d)| d.state == StorageDriverState::Active)
            .count();
        s.active_range_grants = self
            .range_grants
            .iter()
            .filter(|slot| slot.entry.is_some())
            .count();
        s.active_dma_leases = self
            .dma_leases
            .iter()
            .filter(|slot| slot.entry.is_some())
            .count();
        s.active_dma_bytes = self
            .dma_leases
            .iter()
            .filter_map(|slot| slot.entry.as_ref().map(|e| e.lease.len_bytes))
            .sum();
        s.in_flight_requests = self.drivers.iter().map(|(_, d)| d.in_flight.len()).sum();
        s
    }

    /// Activate an IOMMU domain so drivers bound to it may lease DMA buffers and submit I/O.
    pub fn activate_iommu_domain(&mut self, domain_id: IommuDomainId) {
        self.iommu_domains.insert(u64::from(domain_id.0), true);
    }

    /// Deactivate an IOMMU domain, immediately revoking every DMA lease and aborting every
    /// in-flight request belonging to drivers bound to that domain.
    pub fn deactivate_iommu_domain(&mut self, domain_id: IommuDomainId) -> usize {
        self.iommu_domains.insert(u64::from(domain_id.0), false);
        let mut revoked_leases = 0usize;
        for idx in 0..self.dma_leases.len() {
            let matches = self.dma_leases[idx]
                .entry
                .as_ref()
                .is_some_and(|e| e.lease.iommu_domain == domain_id);
            if matches {
                let _ = self.revoke_dma_slot(idx);
                revoked_leases += 1;
            }
        }
        for (_, driver) in &mut self.drivers {
            if driver.iommu_domain == Some(domain_id) {
                let aborted = driver.in_flight.len();
                driver.in_flight.clear();
                self.stats.aborted_requests =
                    self.stats.aborted_requests.saturating_add(aborted as u64);
            }
        }
        revoked_leases
    }

    /// Returns `true` if `domain_id` is registered and active.
    #[inline]
    pub fn is_iommu_domain_active(&self, domain_id: IommuDomainId) -> bool {
        self.iommu_domains
            .get(&u64::from(domain_id.0))
            .copied()
            .unwrap_or(false)
    }

    /// Register a block device with zero-initialized persistent committed storage.
    pub fn register_device(&mut self, spec: StorageBlockDeviceSpec) -> Result<(), StorageError> {
        let total_bytes = spec.validated_total_bytes()?;
        let key = u64::from(spec.device_id.0);
        if self.device_index.contains_key(&key) {
            self.stats.denied_requests += 1;
            return Err(StorageError::DeviceAlreadyRegistered);
        }
        let sector_size = spec.sector_size;
        let idx = self.devices.len();
        self.devices.push(DeviceRecord {
            spec,
            attached: true,
            committed: vec![0u8; total_bytes],
            volatile_cache: VolatileSectorCache::new(sector_size),
            cached_grant_crc: None,
            barrier_seq: 0,
            injected_fault: None,
        });
        self.device_index.insert(key, idx);
        Ok(())
    }

    /// Seed initial committed bytes on a registered device at `[start_lba, ...)` for test setup
    /// (for example, placing out-of-partition sentinel patterns to audit confinement).
    pub fn seed_committed_sectors(
        &mut self,
        device_id: StorageDeviceId,
        start_lba: u64,
        data: &[u8],
    ) -> Result<(), StorageError> {
        let dev = self
            .device_mut(device_id)
            .ok_or(StorageError::DeviceNotFound)?;
        let sector_size = dev.spec.sector_size;
        if data.is_empty() || !data.len().is_multiple_of(sector_size) {
            return Err(StorageError::InvalidRange);
        }
        let sector_count = (data.len() / sector_size) as u64;
        let end_lba = start_lba
            .checked_add(sector_count)
            .ok_or(StorageError::LbaOverflow)?;
        if end_lba > dev.spec.total_sectors {
            return Err(StorageError::LbaOutOfBounds);
        }
        let byte_start = usize::try_from(
            start_lba
                .checked_mul(sector_size as u64)
                .ok_or(StorageError::LbaOverflow)?,
        )
        .map_err(|_| StorageError::LbaOverflow)?;
        let byte_end = byte_start
            .checked_add(data.len())
            .ok_or(StorageError::LbaOverflow)?;
        dev.committed[byte_start..byte_end].copy_from_slice(data);
        dev.cached_grant_crc = None;
        Ok(())
    }

    /// Inspect raw persistent committed bytes of a device for confinement auditing.
    pub fn committed_bytes(&self, device_id: StorageDeviceId) -> Result<&[u8], StorageError> {
        let dev = self
            .device_ref(device_id)
            .ok_or(StorageError::DeviceNotFound)?;
        Ok(&dev.committed)
    }

    /// Return the count of unflushed volatile cache sectors currently buffered on a device.
    pub fn volatile_sector_count(&self, device_id: StorageDeviceId) -> Result<usize, StorageError> {
        let dev = self
            .device_ref(device_id)
            .ok_or(StorageError::DeviceNotFound)?;
        Ok(dev.volatile_cache.len())
    }

    /// Return the current monotonic flush barrier sequence on a device.
    pub fn device_barrier_seq(&self, device_id: StorageDeviceId) -> Result<u64, StorageError> {
        let dev = self
            .device_ref(device_id)
            .ok_or(StorageError::DeviceNotFound)?;
        Ok(dev.barrier_seq)
    }

    /// Register an isolated Ring-3 storage driver with an optional IOMMU domain binding and
    /// watchdog timeout.
    pub fn register_driver(
        &mut self,
        driver_id: StorageDriverId,
        iommu_domain: Option<IommuDomainId>,
        watchdog_timeout_ms: u64,
    ) -> Result<(), StorageError> {
        if !(MIN_STORAGE_WATCHDOG_MS..=MAX_STORAGE_WATCHDOG_MS).contains(&watchdog_timeout_ms) {
            self.stats.denied_requests += 1;
            return Err(StorageError::InvalidWatchdogTimeout);
        }
        if self.driver_index.contains_key(&driver_id.0) {
            self.stats.denied_requests += 1;
            return Err(StorageError::DriverAlreadyRegistered);
        }
        let idx = self.drivers.len();
        self.drivers.push((
            driver_id,
            DriverRecord {
                state: StorageDriverState::Active,
                iommu_domain,
                watchdog_timeout_ms,
                active_grant_count: 0,
                active_dma_lease_count: 0,
                active_dma_bytes: 0,
                in_flight: VecDeque::with_capacity(MAX_STORAGE_QUEUE_DEPTH),
            },
        ));
        self.driver_index.insert(driver_id.0, idx);
        Ok(())
    }

    /// Bind or replace a driver's IOMMU domain. Changing the domain revokes any existing DMA
    /// leases bound to the old domain.
    pub fn bind_driver_iommu(
        &mut self,
        driver_id: StorageDriverId,
        iommu_domain: Option<IommuDomainId>,
    ) -> Result<(), StorageError> {
        let prev = self
            .driver_ref(driver_id)
            .ok_or(StorageError::DriverNotFound)?
            .iommu_domain;
        if prev != iommu_domain {
            let _ = self.revoke_driver_dma_leases(driver_id);
        }
        if let Some(driver) = self.driver_mut(driver_id) {
            driver.iommu_domain = iommu_domain;
        }
        Ok(())
    }

    /// Return a driver's current lifecycle state.
    pub fn driver_state(&self, driver_id: StorageDriverId) -> Option<StorageDriverState> {
        self.driver_ref(driver_id).map(|d| d.state)
    }

    /// Return the count of currently queued in-flight requests for a driver.
    pub fn driver_queue_depth(&self, driver_id: StorageDriverId) -> Option<usize> {
        self.driver_ref(driver_id).map(|d| d.in_flight.len())
    }

    /// Grant a confined contiguous LBA slice `[start_lba, start_lba + lba_count)` on a
    /// [`StorageDeviceRole::SecondaryData`] device to an active Ring-3 driver.
    ///
    /// Boot-critical (`BootDisk`), ESP (`EspVolume`), and recovery (`RecoveryVolume`) devices are
    /// unconditionally refused with [`StorageError::BootCriticalDeviceDenied`].
    pub fn grant_range(
        &mut self,
        driver_id: StorageDriverId,
        device_id: StorageDeviceId,
        start_lba: u64,
        lba_count: u64,
        writable: bool,
    ) -> Result<StorageRangeGrant, StorageError> {
        match self.driver_ref(driver_id) {
            Some(d) if d.state == StorageDriverState::Active => {
                if d.active_grant_count >= MAX_STORAGE_GRANTS_PER_DRIVER {
                    self.stats.denied_requests += 1;
                    return Err(StorageError::GrantLimitExceeded);
                }
            }
            Some(_) => {
                self.stats.denied_requests += 1;
                return Err(StorageError::DriverNotActive);
            }
            None => {
                self.stats.denied_requests += 1;
                return Err(StorageError::DriverNotFound);
            }
        }

        let dev = match self.device_ref(device_id) {
            Some(dev) => dev,
            None => {
                self.stats.denied_requests += 1;
                return Err(StorageError::DeviceNotFound);
            }
        };
        if !dev.spec.role.is_grantable_to_ring3() {
            self.stats.denied_requests += 1;
            return Err(StorageError::BootCriticalDeviceDenied);
        }
        if !dev.attached {
            self.stats.denied_requests += 1;
            return Err(StorageError::DeviceDetached);
        }
        if lba_count == 0 {
            self.stats.denied_requests += 1;
            return Err(StorageError::InvalidRange);
        }
        let end_lba = match start_lba.checked_add(lba_count) {
            Some(end) => end,
            None => {
                self.stats.denied_requests += 1;
                return Err(StorageError::LbaOverflow);
            }
        };
        if end_lba > dev.spec.total_sectors {
            self.stats.denied_requests += 1;
            return Err(StorageError::LbaOutOfBounds);
        }

        let start_hint = self.free_grant_hint.min(self.range_grants.len());
        let slot_idx = self.range_grants[start_hint..]
            .iter()
            .position(|slot| slot.entry.is_none())
            .map(|rel| start_hint + rel)
            .unwrap_or_else(|| {
                self.range_grants.push(RangeGrantSlot {
                    generation: 1,
                    entry: None,
                });
                self.range_grants.len() - 1
            });
        self.free_grant_hint = slot_idx + 1;
        let slot_u16 = u16::try_from(slot_idx).map_err(|_| {
            self.stats.denied_requests += 1;
            StorageError::GrantLimitExceeded
        })?;
        let generation = self.range_grants[slot_idx].generation;
        let handle = StorageGrantHandle::new(slot_u16, generation);
        let grant = StorageRangeGrant {
            handle,
            driver_id,
            device_id,
            start_lba,
            lba_count,
            writable,
        };
        self.range_grants[slot_idx].entry = Some(grant);
        if let Some(driver) = self.driver_mut(driver_id) {
            driver.active_grant_count += 1;
        }
        Ok(grant)
    }

    /// Explicitly revoke one storage range grant and abort any queued I/O referencing it.
    pub fn revoke_range_grant(&mut self, handle: StorageGrantHandle) -> Result<(), StorageError> {
        let idx = handle.slot();
        let slot = self
            .range_grants
            .get_mut(idx)
            .ok_or(StorageError::InvalidGrant)?;
        if handle.generation() == 0 {
            return Err(StorageError::InvalidGrant);
        }
        match slot.entry {
            Some(grant) if slot.generation == handle.generation() => {
                slot.entry = None;
                slot.generation = next_generation(slot.generation);
                if idx < self.free_grant_hint {
                    self.free_grant_hint = idx;
                }
                let mut aborted = 0usize;
                if let Some(driver) = self.driver_mut(grant.driver_id) {
                    driver.active_grant_count = driver.active_grant_count.saturating_sub(1);
                    let before = driver.in_flight.len();
                    driver.in_flight.retain(|req| req.grant_handle != handle);
                    aborted = before - driver.in_flight.len();
                }
                self.stats.aborted_requests =
                    self.stats.aborted_requests.saturating_add(aborted as u64);
                self.stats.revoked_grants = self.stats.revoked_grants.saturating_add(1);
                Ok(())
            }
            _ if handle.generation() < slot.generation => Err(StorageError::RevokedGrant),
            _ => Err(StorageError::InvalidGrant),
        }
    }

    /// Allocate an IOMMU-isolated DMA buffer lease for an active Ring-3 storage driver.
    ///
    /// Fails closed unless:
    /// - The driver is active and bound to an active IOMMU domain;
    /// - `iova` is non-zero, page-aligned (`STORAGE_PAGE_BYTES`), non-wrapping, and non-overlapping
    ///   with existing active leases in the same IOMMU domain;
    /// - `len_bytes` is non-zero, page-aligned, and keeps cumulative per-driver DMA bytes within
    ///   [`MAX_STORAGE_DMA_BYTES`].
    pub fn allocate_dma_lease(
        &mut self,
        driver_id: StorageDriverId,
        iova: u64,
        len_bytes: usize,
    ) -> Result<StorageDmaLease, StorageError> {
        let domain_id = match self.validate_driver_iommu_active(driver_id) {
            Ok(id) => id,
            Err(err) => {
                self.stats.denied_requests += 1;
                return Err(err);
            }
        };

        let (active_leases, active_bytes) = match self.driver_ref(driver_id) {
            Some(d) => (d.active_dma_lease_count, d.active_dma_bytes),
            None => {
                self.stats.denied_requests += 1;
                return Err(StorageError::DriverNotFound);
            }
        };

        if active_leases >= MAX_STORAGE_DMA_LEASES_PER_DRIVER {
            self.stats.denied_requests += 1;
            return Err(StorageError::DmaLeaseLimitExceeded);
        }
        if iova == 0
            || !iova.is_multiple_of(STORAGE_PAGE_BYTES)
            || len_bytes == 0
            || !(len_bytes as u64).is_multiple_of(STORAGE_PAGE_BYTES)
        {
            self.stats.denied_requests += 1;
            return Err(StorageError::InvalidDmaAlignment);
        }
        let end_iova = match iova.checked_add(len_bytes as u64) {
            Some(end) => end,
            None => {
                self.stats.denied_requests += 1;
                return Err(StorageError::InvalidDmaAlignment);
            }
        };
        if len_bytes > MAX_STORAGE_DMA_BYTES
            || active_bytes
                .checked_add(len_bytes)
                .is_none_or(|total| total > MAX_STORAGE_DMA_BYTES)
        {
            self.stats.denied_requests += 1;
            return Err(StorageError::DmaBudgetExceeded);
        }

        for slot in &self.dma_leases {
            if let Some(existing) = &slot.entry
                && existing.lease.iommu_domain == domain_id
                && let Some(existing_end) = existing.lease.end_iova()
                && iova < existing_end
                && existing.lease.iova < end_iova
            {
                self.stats.denied_requests += 1;
                return Err(StorageError::DmaIovaOverlap);
            }
        }

        let start_hint = self.free_dma_hint.min(self.dma_leases.len());
        let slot_idx = self.dma_leases[start_hint..]
            .iter()
            .position(|slot| slot.entry.is_none())
            .map(|rel| start_hint + rel)
            .unwrap_or_else(|| {
                self.dma_leases.push(DmaLeaseSlot {
                    generation: 1,
                    entry: None,
                });
                self.dma_leases.len() - 1
            });
        self.free_dma_hint = slot_idx + 1;
        let slot_u16 = u16::try_from(slot_idx).map_err(|_| {
            self.stats.denied_requests += 1;
            StorageError::DmaLeaseLimitExceeded
        })?;
        let generation = self.dma_leases[slot_idx].generation;
        let handle = StorageDmaHandle::new(slot_u16, generation);
        let lease = StorageDmaLease {
            handle,
            driver_id,
            iommu_domain: domain_id,
            iova,
            len_bytes,
        };
        let mut buffer = if let Some(pos) = self
            .dma_buffer_pool
            .iter()
            .position(|b| b.capacity() >= len_bytes)
        {
            self.dma_buffer_pool.swap_remove(pos)
        } else {
            self.dma_buffer_pool.pop().unwrap_or_default()
        };
        buffer.clear();
        buffer.resize(len_bytes, 0);
        self.dma_leases[slot_idx].entry = Some(DmaLeaseEntry { lease, buffer });
        if let Some(driver) = self.driver_mut(driver_id) {
            driver.active_dma_lease_count += 1;
            driver.active_dma_bytes += len_bytes;
        }
        Ok(lease)
    }

    /// Release an active DMA lease owned by `driver_id`, zeroizing its backing buffer and aborting
    /// any queued requests referencing it.
    pub fn release_dma_lease(
        &mut self,
        driver_id: StorageDriverId,
        handle: StorageDmaHandle,
    ) -> Result<(), StorageError> {
        let idx = match self.validate_dma_lease_slot(driver_id, handle, None) {
            Ok(idx) => idx,
            Err(err) => {
                self.stats.denied_requests += 1;
                return Err(err);
            }
        };
        self.revoke_dma_slot(idx);
        let mut aborted = 0usize;
        if let Some(driver) = self.driver_mut(driver_id) {
            let before = driver.in_flight.len();
            driver.in_flight.retain(|req| !req.uses_dma_lease(handle));
            aborted = before - driver.in_flight.len();
        }
        self.stats.aborted_requests = self.stats.aborted_requests.saturating_add(aborted as u64);
        Ok(())
    }

    /// Write driver-supplied payload bytes into an active, driver-owned, IOMMU-isolated DMA lease.
    pub fn write_dma_buffer(
        &mut self,
        driver_id: StorageDriverId,
        handle: StorageDmaHandle,
        offset: usize,
        data: &[u8],
    ) -> Result<(), StorageError> {
        let domain_id = match self.validate_driver_iommu_active(driver_id) {
            Ok(id) => id,
            Err(err) => {
                self.stats.denied_requests += 1;
                return Err(err);
            }
        };
        let idx = match self.validate_dma_lease_slot(driver_id, handle, Some(domain_id)) {
            Ok(idx) => idx,
            Err(err) => {
                self.stats.denied_requests += 1;
                return Err(err);
            }
        };
        let entry = self.dma_leases[idx]
            .entry
            .as_mut()
            .ok_or(StorageError::RevokedDmaLease)?;
        let end = match offset.checked_add(data.len()) {
            Some(end) if end <= entry.lease.len_bytes => end,
            _ => {
                self.stats.denied_requests += 1;
                return Err(StorageError::DmaOutOfBounds);
            }
        };
        entry.buffer[offset..end].copy_from_slice(data);
        Ok(())
    }

    /// Read bytes from an active, driver-owned, IOMMU-isolated DMA lease.
    pub fn read_dma_buffer(
        &mut self,
        driver_id: StorageDriverId,
        handle: StorageDmaHandle,
        offset: usize,
        len: usize,
    ) -> Result<&[u8], StorageError> {
        let domain_id = match self.validate_driver_iommu_active(driver_id) {
            Ok(id) => id,
            Err(err) => {
                self.stats.denied_requests += 1;
                return Err(err);
            }
        };
        let idx = match self.validate_dma_lease_slot(driver_id, handle, Some(domain_id)) {
            Ok(idx) => idx,
            Err(err) => {
                self.stats.denied_requests += 1;
                return Err(err);
            }
        };
        let entry = self.dma_leases[idx]
            .entry
            .as_ref()
            .ok_or(StorageError::RevokedDmaLease)?;
        let end = match offset.checked_add(len) {
            Some(end) if end <= entry.lease.len_bytes => end,
            _ => {
                self.stats.denied_requests += 1;
                return Err(StorageError::DmaOutOfBounds);
            }
        };
        Ok(&entry.buffer[offset..end])
    }

    /// Validate and enqueue one mediated block I/O command into the driver's bounded submission
    /// queue (`<= MAX_STORAGE_QUEUE_DEPTH`).
    pub fn submit_io(
        &mut self,
        driver_id: StorageDriverId,
        grant_handle: StorageGrantHandle,
        op: StorageIoOp,
        now_ms: u64,
    ) -> Result<StorageRequestId, StorageError> {
        let domain_id = match self.validate_driver_iommu_active(driver_id) {
            Ok(id) => id,
            Err(err) => {
                self.stats.denied_requests += 1;
                return Err(err);
            }
        };

        let grant = match self.validate_grant_handle(driver_id, grant_handle) {
            Ok(g) => g,
            Err(err) => {
                self.stats.denied_requests += 1;
                return Err(err);
            }
        };

        let (attached, sector_size) = match self.device_ref(grant.device_id) {
            Some(dev) => (dev.attached, dev.spec.sector_size),
            None => {
                self.stats.denied_requests += 1;
                return Err(StorageError::DeviceNotFound);
            }
        };
        if !attached {
            self.stats.denied_requests += 1;
            return Err(StorageError::DeviceDetached);
        }

        if let Err(err) = self.validate_io_op(domain_id, &grant, sector_size, op) {
            self.stats.denied_requests += 1;
            return Err(err);
        }

        let driver_idx = match self.driver_index.get(&driver_id.0).copied() {
            Some(i) => i,
            None => {
                self.stats.denied_requests += 1;
                return Err(StorageError::DriverNotFound);
            }
        };
        if self.drivers[driver_idx].1.in_flight.len() >= MAX_STORAGE_QUEUE_DEPTH {
            self.stats.denied_requests += 1;
            return Err(StorageError::QueueFull);
        }

        self.next_request_id = self.next_request_id.saturating_add(1);
        let request_id = StorageRequestId(self.next_request_id);
        self.drivers[driver_idx]
            .1
            .in_flight
            .push_back(QueuedStorageIo {
                request_id,
                grant_handle,
                device_id: grant.device_id,
                op,
                submitted_at_ms: now_ms,
            });
        Ok(request_id)
    }

    /// Execute the oldest queued mediated I/O command for `driver_id`, re-validating IOMMU
    /// isolation, grant validity, LBA bounds, and DMA lease bounds immediately before accessing
    /// backing storage or DMA memory.
    pub fn process_next_io(&mut self, driver_id: StorageDriverId) -> Option<StorageIoCompletion> {
        let req = self.driver_mut(driver_id)?.in_flight.pop_front()?;
        let result = self.execute_queued_io(driver_id, &req);
        if result.is_err() {
            self.stats.denied_requests += 1;
        }
        Some(StorageIoCompletion {
            request_id: req.request_id,
            driver_id,
            device_id: req.device_id,
            result,
        })
    }

    /// Clears `out` and drains every currently queued I/O command for `driver_id` in FIFO order,
    /// reusing `out`'s allocation capacity with zero steady-state heap allocations.
    pub fn process_all_io_into(
        &mut self,
        driver_id: StorageDriverId,
        out: &mut Vec<StorageIoCompletion>,
    ) -> usize {
        out.clear();
        while let Some(c) = self.process_next_io(driver_id) {
            out.push(c);
        }
        out.len()
    }

    /// Drain and execute every currently queued I/O command for `driver_id` in FIFO order.
    pub fn process_all_io(&mut self, driver_id: StorageDriverId) -> Vec<StorageIoCompletion> {
        let cap = self.driver_queue_depth(driver_id).unwrap_or(0);
        let mut completions = Vec::with_capacity(cap);
        self.process_all_io_into(driver_id, &mut completions);
        completions
    }

    /// Arm a deterministic one-shot media I/O fault on `device_id`.
    pub fn inject_media_error(
        &mut self,
        device_id: StorageDeviceId,
        fault: StorageMediaFault,
    ) -> Result<(), StorageError> {
        let dev = self
            .device_mut(device_id)
            .ok_or(StorageError::DeviceNotFound)?;
        dev.injected_fault = Some(fault);
        Ok(())
    }

    /// Simulate sudden power loss on `device_id`.
    ///
    /// Unflushed volatile writes are discarded immediately, in-flight requests are aborted,
    /// range grants on `device_id` are revoked, and affected drivers with no remaining grants
    /// have all DMA leases zeroized and reclaimed while every previously flushed committed sector
    /// survives byte-for-byte intact.
    pub fn inject_power_loss(
        &mut self,
        device_id: StorageDeviceId,
    ) -> Result<PowerLossReport, StorageError> {
        let report = self.reset_device_volatile_and_grants(device_id, false)?;
        self.stats.power_loss_events = self.stats.power_loss_events.saturating_add(1);
        Ok(report)
    }

    /// Simulate an abrupt storage controller reset on `device_id` with full volatile discard and
    /// zero-leak grant/DMA reclamation.
    pub fn inject_controller_reset(
        &mut self,
        device_id: StorageDeviceId,
    ) -> Result<PowerLossReport, StorageError> {
        let report = self.reset_device_volatile_and_grants(device_id, false)?;
        self.stats.controller_resets = self.stats.controller_resets.saturating_add(1);
        Ok(report)
    }

    /// Hot-detach `device_id`, discarding volatile writes, aborting queued I/O, and revoking
    /// grants and affected DMA leases while preserving committed media.
    pub fn detach_device(
        &mut self,
        device_id: StorageDeviceId,
    ) -> Result<PowerLossReport, StorageError> {
        self.reset_device_volatile_and_grants(device_id, true)
    }

    /// Re-attach a previously detached device with its committed persistent sectors and barrier
    /// sequence preserved.
    pub fn reattach_device(&mut self, device_id: StorageDeviceId) -> Result<(), StorageError> {
        let dev = self
            .device_mut(device_id)
            .ok_or(StorageError::DeviceNotFound)?;
        dev.attached = true;
        Ok(())
    }

    /// Clears `out` and records every driver whose oldest queued request exceeded its watchdog
    /// deadline at `now_ms`, tearing down expired drivers cleanly without heap allocations when
    /// `out` has sufficient capacity.
    pub fn poll_watchdogs_into(&mut self, now_ms: u64, out: &mut Vec<StorageDriverId>) -> usize {
        out.clear();
        for &(driver_id, ref driver) in &self.drivers {
            if driver.state != StorageDriverState::Active {
                continue;
            }
            if let Some(oldest) = driver.in_flight.front()
                && now_ms.saturating_sub(oldest.submitted_at_ms) >= driver.watchdog_timeout_ms
            {
                out.push(driver_id);
            }
        }
        for &driver_id in out.iter() {
            let _ = self.teardown_driver(driver_id, StorageDriverState::Faulted, false);
            self.stats.watchdog_expiries = self.stats.watchdog_expiries.saturating_add(1);
        }
        out.len()
    }

    /// Evaluate every driver's submission queue against its watchdog deadline at `now_ms`.
    ///
    /// Expired drivers are transitioned to [`StorageDriverState::Faulted`], their queued requests
    /// are aborted, their uncommitted volatile writes are discarded, and all their range grants
    /// and DMA leases are revoked with zero leaks.
    pub fn poll_watchdogs(&mut self, now_ms: u64) -> Vec<StorageDriverId> {
        let mut expired = Vec::new();
        self.poll_watchdogs_into(now_ms, &mut expired);
        expired
    }

    /// Explicitly revoke a driver, tearing down its queue, uncommitted volatile sectors, range
    /// grants, DMA leases, and IOMMU binding with zero leaks.
    pub fn revoke_driver(
        &mut self,
        driver_id: StorageDriverId,
    ) -> Result<DriverRevocationReport, StorageError> {
        self.teardown_driver(driver_id, StorageDriverState::Revoked, true)
    }

    /// Cleanly restart a faulted or revoked driver with a fresh IOMMU binding after guaranteeing
    /// zero residual grants, DMA leases, or in-flight requests.
    pub fn restart_driver(
        &mut self,
        driver_id: StorageDriverId,
        iommu_domain: Option<IommuDomainId>,
    ) -> Result<(), StorageError> {
        if !self.driver_index.contains_key(&driver_id.0) {
            return Err(StorageError::DriverNotFound);
        }
        let _ = self.teardown_driver(driver_id, StorageDriverState::Active, false)?;
        if let Some(driver) = self.driver_mut(driver_id) {
            driver.state = StorageDriverState::Active;
            driver.iommu_domain = iommu_domain;
        }
        Ok(())
    }

    fn validate_driver_iommu_active(
        &self,
        driver_id: StorageDriverId,
    ) -> Result<IommuDomainId, StorageError> {
        let driver = self
            .driver_ref(driver_id)
            .ok_or(StorageError::DriverNotFound)?;
        if driver.state != StorageDriverState::Active {
            return Err(StorageError::DriverNotActive);
        }
        let domain_id = driver.iommu_domain.ok_or(StorageError::IommuRequired)?;
        if !self.is_iommu_domain_active(domain_id) {
            return Err(StorageError::IommuInactive);
        }
        Ok(domain_id)
    }

    fn validate_grant_handle(
        &self,
        driver_id: StorageDriverId,
        handle: StorageGrantHandle,
    ) -> Result<StorageRangeGrant, StorageError> {
        if handle.generation() == 0 {
            return Err(StorageError::InvalidGrant);
        }
        let slot = self
            .range_grants
            .get(handle.slot())
            .ok_or(StorageError::InvalidGrant)?;
        match slot.entry {
            Some(grant) if slot.generation == handle.generation() => {
                if grant.driver_id != driver_id {
                    Err(StorageError::CrossDriverGrant)
                } else {
                    Ok(grant)
                }
            }
            _ if handle.generation() < slot.generation => Err(StorageError::RevokedGrant),
            _ => Err(StorageError::InvalidGrant),
        }
    }

    fn validate_dma_lease_slot(
        &self,
        driver_id: StorageDriverId,
        handle: StorageDmaHandle,
        required_domain: Option<IommuDomainId>,
    ) -> Result<usize, StorageError> {
        if handle.generation() == 0 {
            return Err(StorageError::InvalidDmaLease);
        }
        let idx = handle.slot();
        let slot = self
            .dma_leases
            .get(idx)
            .ok_or(StorageError::InvalidDmaLease)?;
        match &slot.entry {
            Some(entry) if slot.generation == handle.generation() => {
                if entry.lease.driver_id != driver_id {
                    return Err(StorageError::CrossDriverLease);
                }
                if let Some(domain) = required_domain
                    && entry.lease.iommu_domain != domain
                {
                    return Err(StorageError::IommuDomainMismatch);
                }
                Ok(idx)
            }
            _ if handle.generation() < slot.generation => Err(StorageError::RevokedDmaLease),
            _ => Err(StorageError::InvalidDmaLease),
        }
    }

    fn validate_dma_transfer(
        &self,
        grant: &StorageRangeGrant,
        domain_id: IommuDomainId,
        sector_size: usize,
        transfer: DmaTransferSpec,
    ) -> Result<usize, StorageError> {
        let _ = grant.validate_range(transfer.lba, transfer.sector_count)?;
        let transfer_bytes = (transfer.sector_count as usize)
            .checked_mul(sector_size)
            .ok_or(StorageError::LbaOverflow)?;
        let idx =
            self.validate_dma_lease_slot(grant.driver_id, transfer.dma_lease, Some(domain_id))?;
        let lease = &self.dma_leases[idx]
            .entry
            .as_ref()
            .ok_or(StorageError::RevokedDmaLease)?
            .lease;
        let _ = lease.validate_transfer_window(transfer.dma_offset, transfer_bytes, sector_size)?;
        Ok(idx)
    }

    fn validate_io_op(
        &self,
        domain_id: IommuDomainId,
        grant: &StorageRangeGrant,
        sector_size: usize,
        op: StorageIoOp,
    ) -> Result<Option<usize>, StorageError> {
        match op {
            StorageIoOp::Read {
                lba,
                sector_count,
                dma_lease,
                dma_offset,
            } => self
                .validate_dma_transfer(
                    grant,
                    domain_id,
                    sector_size,
                    DmaTransferSpec {
                        lba,
                        sector_count,
                        dma_lease,
                        dma_offset,
                    },
                )
                .map(Some),
            StorageIoOp::Write {
                lba,
                sector_count,
                dma_lease,
                dma_offset,
            } => {
                if !grant.writable {
                    return Err(StorageError::ReadOnlyGrant);
                }
                self.validate_dma_transfer(
                    grant,
                    domain_id,
                    sector_size,
                    DmaTransferSpec {
                        lba,
                        sector_count,
                        dma_lease,
                        dma_offset,
                    },
                )
                .map(Some)
            }
            StorageIoOp::Flush => {
                if !grant.writable {
                    return Err(StorageError::ReadOnlyGrant);
                }
                Ok(None)
            }
            StorageIoOp::Discard { lba, sector_count } => {
                if !grant.writable {
                    return Err(StorageError::ReadOnlyGrant);
                }
                let _ = grant.validate_range(lba, sector_count)?;
                Ok(None)
            }
        }
    }

    fn execute_queued_io(
        &mut self,
        driver_id: StorageDriverId,
        req: &QueuedStorageIo,
    ) -> Result<StorageIoOutcome, StorageError> {
        let domain_id = self.validate_driver_iommu_active(driver_id)?;
        let grant = self.validate_grant_handle(driver_id, req.grant_handle)?;
        if grant.device_id != req.device_id {
            return Err(StorageError::InvalidGrant);
        }
        let dev_idx = *self
            .device_index
            .get(&u64::from(grant.device_id.0))
            .ok_or(StorageError::DeviceNotFound)?;
        let (attached, sector_size) = {
            let dev = &self.devices[dev_idx];
            (dev.attached, dev.spec.sector_size)
        };
        if !attached {
            return Err(StorageError::DeviceDetached);
        }
        let validated_dma_idx = self.validate_io_op(domain_id, &grant, sector_size, req.op)?;

        match req.op {
            StorageIoOp::Read {
                lba,
                sector_count,
                dma_offset,
                ..
            } => {
                let dma_idx = validated_dma_idx.ok_or(StorageError::InvalidDmaLease)?;
                let dev = &mut self.devices[dev_idx];
                if take_matching_fault(&mut dev.injected_fault, StorageMediaFault::ReadError) {
                    self.stats.media_errors_delivered += 1;
                    return Err(StorageError::IoFault);
                }
                let dma_entry = self.dma_leases[dma_idx]
                    .entry
                    .as_mut()
                    .ok_or(StorageError::RevokedDmaLease)?;
                let total_bytes = (sector_count as usize) * sector_size;
                if dev.volatile_cache.is_empty() {
                    let byte_off = (lba as usize) * sector_size;
                    dma_entry.buffer[dma_offset..dma_offset + total_bytes]
                        .copy_from_slice(&dev.committed[byte_off..byte_off + total_bytes]);
                } else {
                    for i in 0..u64::from(sector_count) {
                        let cur_lba = lba.checked_add(i).ok_or(StorageError::LbaOverflow)?;
                        let dst_off = dma_offset + (i as usize) * sector_size;
                        let dst = &mut dma_entry.buffer[dst_off..dst_off + sector_size];
                        if let Some(cached) = dev.volatile_cache.get(cur_lba) {
                            dst.copy_from_slice(cached);
                        } else {
                            let byte_off = (cur_lba as usize) * sector_size;
                            dst.copy_from_slice(&dev.committed[byte_off..byte_off + sector_size]);
                        }
                    }
                }
                self.stats.completed_reads += 1;
                Ok(StorageIoOutcome::ReadCompleted {
                    bytes_read: total_bytes,
                })
            }
            StorageIoOp::Write {
                lba,
                sector_count,
                dma_offset,
                ..
            } => {
                let dma_idx = validated_dma_idx.ok_or(StorageError::InvalidDmaLease)?;
                let dev = &mut self.devices[dev_idx];
                if take_matching_fault(&mut dev.injected_fault, StorageMediaFault::WriteError) {
                    self.stats.media_errors_delivered += 1;
                    return Err(StorageError::IoFault);
                }
                let dma_entry = self.dma_leases[dma_idx]
                    .entry
                    .as_ref()
                    .ok_or(StorageError::RevokedDmaLease)?;
                for i in 0..u64::from(sector_count) {
                    let cur_lba = lba.checked_add(i).ok_or(StorageError::LbaOverflow)?;
                    let src_off = dma_offset + (i as usize) * sector_size;
                    dev.volatile_cache.write_sector(
                        cur_lba,
                        driver_id,
                        &dma_entry.buffer[src_off..src_off + sector_size],
                    );
                }
                let total_bytes = (sector_count as usize) * sector_size;
                self.stats.completed_writes += 1;
                Ok(StorageIoOutcome::WriteCached {
                    bytes_written: total_bytes,
                })
            }
            StorageIoOp::Discard { lba, sector_count } => {
                let dev = &mut self.devices[dev_idx];
                if take_matching_fault(&mut dev.injected_fault, StorageMediaFault::WriteError) {
                    self.stats.media_errors_delivered += 1;
                    return Err(StorageError::IoFault);
                }
                for i in 0..u64::from(sector_count) {
                    let cur_lba = lba.checked_add(i).ok_or(StorageError::LbaOverflow)?;
                    dev.volatile_cache.discard_sector(cur_lba, driver_id);
                }
                self.stats.completed_discards += 1;
                Ok(StorageIoOutcome::Discarded {
                    sectors_discarded: sector_count,
                })
            }
            StorageIoOp::Flush => {
                let dev = &mut self.devices[dev_idx];
                if take_matching_fault(&mut dev.injected_fault, StorageMediaFault::FlushError) {
                    self.stats.media_errors_delivered += 1;
                    return Err(StorageError::IoFault);
                }
                let grant_end = grant.end_lba().ok_or(StorageError::LbaOverflow)?;
                let (confirmed_sectors, committed_crc32) = dev.volatile_cache.flush_grant(
                    grant.start_lba,
                    grant_end,
                    driver_id,
                    &mut dev.committed,
                    &mut dev.cached_grant_crc,
                );
                dev.barrier_seq = dev.barrier_seq.saturating_add(1);
                self.stats.completed_flushes += 1;
                Ok(StorageIoOutcome::Flushed(FlushReceipt {
                    barrier_seq: dev.barrier_seq,
                    device_id: grant.device_id,
                    driver_id,
                    grant_handle: grant.handle,
                    confirmed_sectors,
                    committed_crc32,
                }))
            }
        }
    }

    fn reset_device_volatile_and_grants(
        &mut self,
        device_id: StorageDeviceId,
        detach: bool,
    ) -> Result<PowerLossReport, StorageError> {
        let volatile_sectors_discarded = {
            let dev = self
                .device_mut(device_id)
                .ok_or(StorageError::DeviceNotFound)?;
            if detach {
                dev.attached = false;
            }
            dev.injected_fault = None;
            let count = dev.volatile_cache.len();
            dev.volatile_cache.clear();
            count
        };

        self.affected_drivers_scratch.clear();
        let mut revoked_grants = 0usize;
        for (slot_idx, slot) in self.range_grants.iter_mut().enumerate() {
            if let Some(grant) = slot.entry
                && grant.device_id == device_id
            {
                slot.entry = None;
                slot.generation = next_generation(slot.generation);
                if slot_idx < self.free_grant_hint {
                    self.free_grant_hint = slot_idx;
                }
                if !self.affected_drivers_scratch.contains(&grant.driver_id) {
                    self.affected_drivers_scratch.push(grant.driver_id);
                }
                if let Some(&d_idx) = self.driver_index.get(&grant.driver_id.0) {
                    let driver = &mut self.drivers[d_idx].1;
                    driver.active_grant_count = driver.active_grant_count.saturating_sub(1);
                }
                self.stats.revoked_grants = self.stats.revoked_grants.saturating_add(1);
                revoked_grants += 1;
            }
        }

        let mut aborted_requests = 0usize;
        for (driver_id, driver) in &mut self.drivers {
            let before = driver.in_flight.len();
            driver.in_flight.retain(|req| req.device_id != device_id);
            let aborted = before - driver.in_flight.len();
            if aborted > 0 {
                if !self.affected_drivers_scratch.contains(driver_id) {
                    self.affected_drivers_scratch.push(*driver_id);
                }
                aborted_requests += aborted;
                self.stats.aborted_requests =
                    self.stats.aborted_requests.saturating_add(aborted as u64);
            }
        }

        let mut revoked_dma_leases = 0usize;
        let mut reclaimed_dma_bytes = 0usize;
        for idx in 0..self.affected_drivers_scratch.len() {
            let driver_id = self.affected_drivers_scratch[idx];
            let no_remaining_grants = self
                .driver_ref(driver_id)
                .is_some_and(|d| d.active_grant_count == 0);
            if no_remaining_grants {
                let (leases, bytes) = self.revoke_driver_dma_leases(driver_id);
                revoked_dma_leases += leases;
                reclaimed_dma_bytes += bytes;
                if let Some(driver) = self.driver_mut(driver_id) {
                    driver.state = StorageDriverState::Faulted;
                }
            }
        }

        Ok(PowerLossReport {
            device_id,
            volatile_sectors_discarded,
            aborted_requests,
            revoked_grants,
            revoked_dma_leases,
            reclaimed_dma_bytes,
        })
    }

    fn teardown_driver(
        &mut self,
        driver_id: StorageDriverId,
        target_state: StorageDriverState,
        clear_iommu_binding: bool,
    ) -> Result<DriverRevocationReport, StorageError> {
        let aborted_requests = {
            let driver = self
                .driver_mut(driver_id)
                .ok_or(StorageError::DriverNotFound)?;
            driver.state = target_state;
            if clear_iommu_binding {
                driver.iommu_domain = None;
            }
            let aborted = driver.in_flight.len();
            driver.in_flight.clear();
            aborted
        };
        self.stats.aborted_requests = self
            .stats
            .aborted_requests
            .saturating_add(aborted_requests as u64);

        let mut volatile_sectors_discarded = 0usize;
        for dev in &mut self.devices {
            volatile_sectors_discarded += dev.volatile_cache.discard_driver(driver_id);
        }

        let mut revoked_grants = 0usize;
        for (slot_idx, slot) in self.range_grants.iter_mut().enumerate() {
            if let Some(grant) = slot.entry
                && grant.driver_id == driver_id
            {
                slot.entry = None;
                slot.generation = next_generation(slot.generation);
                if slot_idx < self.free_grant_hint {
                    self.free_grant_hint = slot_idx;
                }
                self.stats.revoked_grants = self.stats.revoked_grants.saturating_add(1);
                revoked_grants += 1;
            }
        }
        if let Some(driver) = self.driver_mut(driver_id) {
            driver.active_grant_count = 0;
        }

        let (revoked_dma_leases, reclaimed_dma_bytes) = self.revoke_driver_dma_leases(driver_id);

        Ok(DriverRevocationReport {
            driver_id,
            volatile_sectors_discarded,
            aborted_requests,
            revoked_grants,
            revoked_dma_leases,
            reclaimed_dma_bytes,
        })
    }

    fn revoke_driver_dma_leases(&mut self, driver_id: StorageDriverId) -> (usize, usize) {
        let mut count = 0usize;
        let mut bytes = 0usize;
        for idx in 0..self.dma_leases.len() {
            let owned = self.dma_leases[idx]
                .entry
                .as_ref()
                .is_some_and(|e| e.lease.driver_id == driver_id);
            if owned {
                bytes += self.revoke_dma_slot(idx);
                count += 1;
            }
        }
        (count, bytes)
    }

    fn revoke_dma_slot(&mut self, idx: usize) -> usize {
        let Some(slot) = self.dma_leases.get_mut(idx) else {
            return 0;
        };
        let Some(mut entry) = slot.entry.take() else {
            return 0;
        };
        let len = entry.lease.len_bytes;
        let owner_id = entry.lease.driver_id;
        entry.buffer.fill(0);
        if entry.buffer.capacity() > 0 && self.dma_buffer_pool.len() < MAX_RECYCLED_DMA_BUFFERS {
            self.dma_buffer_pool.push(entry.buffer);
        }
        slot.generation = next_generation(slot.generation);
        if idx < self.free_dma_hint {
            self.free_dma_hint = idx;
        }
        if let Some(driver) = self.driver_mut(owner_id) {
            driver.active_dma_lease_count = driver.active_dma_lease_count.saturating_sub(1);
            driver.active_dma_bytes = driver.active_dma_bytes.saturating_sub(len);
        }
        self.stats.revoked_dma_leases = self.stats.revoked_dma_leases.saturating_add(1);
        len
    }
}

impl QueuedStorageIo {
    fn uses_dma_lease(&self, handle: StorageDmaHandle) -> bool {
        matches!(
            self.op,
            StorageIoOp::Read { dma_lease, .. } | StorageIoOp::Write { dma_lease, .. }
                if dma_lease == handle
        )
    }
}

fn next_generation(current: u32) -> u32 {
    let next = current.wrapping_add(1);
    if next == 0 { 1 } else { next }
}

fn take_matching_fault(slot: &mut Option<StorageMediaFault>, expected: StorageMediaFault) -> bool {
    let matches = slot.is_some_and(|f| f == StorageMediaFault::AnyIoError || f == expected);
    if matches {
        *slot = None;
    }
    matches
}

/// Run a compact, deterministic end-to-end verification of the mediated secondary storage driver
/// SDK covering mandatory IOMMU enforcement, boot-device refusal, 1,024 adversarial isolation
/// attempts, and 100 consecutive power-loss / controller-reset / watchdog / detach recovery
/// cycles.
pub fn run_selftest() -> StorageSelftestReport {
    let mut hub = StorageMediationHub::new();
    let mut passed = true;
    let mut iommu_denials_verified = 0u32;
    let mut boot_device_denials_verified = 0u32;

    let boot_dev = StorageDeviceId(1);
    let esp_dev = StorageDeviceId(2);
    let rec_dev = StorageDeviceId(3);
    let sec_dev = StorageDeviceId(10);

    for (id, role, label) in [
        (boot_dev, StorageDeviceRole::BootDisk, "boot0"),
        (esp_dev, StorageDeviceRole::EspVolume, "esp0"),
        (rec_dev, StorageDeviceRole::RecoveryVolume, "recovery0"),
        (sec_dev, StorageDeviceRole::SecondaryData, "secondary-nvme0"),
    ] {
        if hub
            .register_device(StorageBlockDeviceSpec {
                device_id: id,
                role,
                sector_size: STORAGE_SECTOR_BYTES,
                total_sectors: 32,
                label: String::from(label),
            })
            .is_err()
        {
            passed = false;
        }
    }

    let pre_sentinel = vec![0xA5u8; 8 * STORAGE_SECTOR_BYTES];
    let post_sentinel = vec![0x5Au8; 8 * STORAGE_SECTOR_BYTES];
    if hub
        .seed_committed_sectors(sec_dev, 0, &pre_sentinel)
        .is_err()
        || hub
            .seed_committed_sectors(sec_dev, 24, &post_sentinel)
            .is_err()
    {
        passed = false;
    }

    let drv_no_iommu = StorageDriverId(1);
    let drv_main = StorageDriverId(2);
    let drv_peer = StorageDriverId(3);
    let dom_main = IommuDomainId(101);
    let dom_peer = IommuDomainId(102);

    if hub
        .register_driver(drv_no_iommu, None, DEFAULT_STORAGE_WATCHDOG_MS)
        .is_err()
        || hub.register_driver(drv_main, Some(dom_main), 500).is_err()
        || hub.register_driver(drv_peer, Some(dom_peer), 500).is_err()
    {
        passed = false;
    }

    for dev in [boot_dev, esp_dev, rec_dev] {
        if hub.grant_range(drv_main, dev, 0, 4, true) == Err(StorageError::BootCriticalDeviceDenied)
        {
            boot_device_denials_verified += 1;
        } else {
            passed = false;
        }
    }

    if hub.allocate_dma_lease(drv_no_iommu, 0x10_0000, 4096) == Err(StorageError::IommuRequired) {
        iommu_denials_verified += 1;
    } else {
        passed = false;
    }
    if hub.allocate_dma_lease(drv_main, 0x10_0000, 4096) == Err(StorageError::IommuInactive) {
        iommu_denials_verified += 1;
    } else {
        passed = false;
    }

    hub.activate_iommu_domain(dom_main);
    hub.activate_iommu_domain(dom_peer);

    let rw_grant = match hub.grant_range(drv_main, sec_dev, 8, 16, true) {
        Ok(g) => g,
        Err(_) => {
            return failed_selftest_report(iommu_denials_verified, boot_device_denials_verified);
        }
    };
    let ro_grant = match hub.grant_range(drv_peer, sec_dev, 8, 16, false) {
        Ok(g) => g,
        Err(_) => {
            return failed_selftest_report(iommu_denials_verified, boot_device_denials_verified);
        }
    };
    let dma_main = match hub.allocate_dma_lease(drv_main, 0x20_0000, 8192) {
        Ok(l) => l,
        Err(_) => {
            return failed_selftest_report(iommu_denials_verified, boot_device_denials_verified);
        }
    };
    let dma_peer = match hub.allocate_dma_lease(drv_peer, 0x30_0000, 4096) {
        Ok(l) => l,
        Err(_) => {
            return failed_selftest_report(iommu_denials_verified, boot_device_denials_verified);
        }
    };

    let revoked_tmp_grant = hub.grant_range(drv_main, sec_dev, 8, 4, true).ok();
    if let Some(g) = revoked_tmp_grant
        && hub.revoke_range_grant(g.handle).is_err()
    {
        passed = false;
    }

    let mut adversarial_tested = 0u32;
    let mut adversarial_denied = 0u32;
    for i in 0u32..1024 {
        adversarial_tested += 1;
        let denied = match i % 8 {
            0 => hub
                .submit_io(
                    drv_main,
                    rw_grant.handle,
                    StorageIoOp::Write {
                        lba: if i % 16 == 0 { 7 } else { 24 },
                        sector_count: 1,
                        dma_lease: dma_main.handle,
                        dma_offset: 0,
                    },
                    1,
                )
                .is_err(),
            1 => hub
                .submit_io(
                    drv_main,
                    rw_grant.handle,
                    StorageIoOp::Read {
                        lba: u64::MAX - u64::from(i % 4),
                        sector_count: 8,
                        dma_lease: dma_main.handle,
                        dma_offset: 0,
                    },
                    1,
                )
                .is_err(),
            2 => hub
                .allocate_dma_lease(drv_main, 0x40_0000 + u64::from(i % 7) + 1, 4096)
                .is_err(),
            3 => hub
                .allocate_dma_lease(drv_main, 0x80_0000, MAX_STORAGE_DMA_BYTES + 4096)
                .is_err(),
            4 => hub
                .submit_io(
                    drv_main,
                    StorageGrantHandle::new(99, 77),
                    StorageIoOp::Flush,
                    1,
                )
                .is_err(),
            5 => {
                let handle = revoked_tmp_grant
                    .map(|g| g.handle)
                    .unwrap_or(StorageGrantHandle::new(0, 999));
                hub.submit_io(drv_main, handle, StorageIoOp::Flush, 1)
                    .is_err()
            }
            6 => hub
                .submit_io(
                    drv_main,
                    rw_grant.handle,
                    StorageIoOp::Write {
                        lba: 8,
                        sector_count: 1,
                        dma_lease: dma_peer.handle,
                        dma_offset: 0,
                    },
                    1,
                )
                .is_err(),
            _ => hub
                .submit_io(
                    drv_peer,
                    ro_grant.handle,
                    StorageIoOp::Write {
                        lba: 8,
                        sector_count: 1,
                        dma_lease: dma_peer.handle,
                        dma_offset: 0,
                    },
                    1,
                )
                .is_err(),
        };
        if denied {
            adversarial_denied += 1;
        } else {
            passed = false;
        }
    }

    let _ = hub.revoke_driver(drv_peer);

    let mut cur_grant = rw_grant.handle;
    let mut cur_dma = dma_main.handle;
    let mut cycles_completed = 0u32;
    let mut flushes_verified = 0u32;
    let mut final_barrier_seq = 0u64;
    let mut final_committed_crc32 = 0u32;
    let mut now_ms = 100u64;

    for cycle in 0u32..100 {
        let sector_lba = 8 + u64::from(cycle % 16);
        let committed_byte = ((cycle.wrapping_mul(29) ^ 0x5C) & 0xFF) as u8;
        let volatile_byte = committed_byte ^ 0xFF;
        let committed_sector = [committed_byte; STORAGE_SECTOR_BYTES];
        let volatile_sector = [volatile_byte; STORAGE_SECTOR_BYTES];

        if hub
            .write_dma_buffer(drv_main, cur_dma, 0, &committed_sector)
            .is_err()
            || hub
                .submit_io(
                    drv_main,
                    cur_grant,
                    StorageIoOp::Write {
                        lba: sector_lba,
                        sector_count: 1,
                        dma_lease: cur_dma,
                        dma_offset: 0,
                    },
                    now_ms,
                )
                .is_err()
            || hub
                .submit_io(drv_main, cur_grant, StorageIoOp::Flush, now_ms)
                .is_err()
        {
            passed = false;
            break;
        }
        let comps = hub.process_all_io(drv_main);
        if comps.len() != 2 {
            passed = false;
            break;
        }
        match comps[1].result {
            Ok(StorageIoOutcome::Flushed(receipt)) => {
                if receipt.barrier_seq <= final_barrier_seq {
                    passed = false;
                }
                final_barrier_seq = receipt.barrier_seq;
                final_committed_crc32 = receipt.committed_crc32;
            }
            _ => {
                passed = false;
                break;
            }
        }

        if hub
            .write_dma_buffer(drv_main, cur_dma, 0, &volatile_sector)
            .is_err()
            || hub
                .submit_io(
                    drv_main,
                    cur_grant,
                    StorageIoOp::Write {
                        lba: sector_lba,
                        sector_count: 1,
                        dma_lease: cur_dma,
                        dma_offset: 0,
                    },
                    now_ms,
                )
                .is_err()
        {
            passed = false;
            break;
        }

        match cycle % 4 {
            0 => {
                let _ = hub.process_next_io(drv_main);
                if hub.inject_power_loss(sec_dev).is_err() {
                    passed = false;
                }
            }
            1 => {
                if hub.inject_controller_reset(sec_dev).is_err() {
                    passed = false;
                }
            }
            2 => {
                now_ms += 600;
                let expired = hub.poll_watchdogs(now_ms);
                if expired != [drv_main] {
                    passed = false;
                }
            }
            _ => {
                let _ = hub.process_next_io(drv_main);
                if hub.detach_device(sec_dev).is_err() || hub.reattach_device(sec_dev).is_err() {
                    passed = false;
                }
            }
        }

        if hub.restart_driver(drv_main, Some(dom_main)).is_err() {
            passed = false;
            break;
        }
        cur_grant = match hub.grant_range(drv_main, sec_dev, 8, 16, true) {
            Ok(g) => g.handle,
            Err(_) => {
                passed = false;
                break;
            }
        };
        cur_dma = match hub.allocate_dma_lease(drv_main, 0x20_0000, 8192) {
            Ok(l) => l.handle,
            Err(_) => {
                passed = false;
                break;
            }
        };

        now_ms += 10;
        if hub
            .submit_io(
                drv_main,
                cur_grant,
                StorageIoOp::Read {
                    lba: sector_lba,
                    sector_count: 1,
                    dma_lease: cur_dma,
                    dma_offset: 0,
                },
                now_ms,
            )
            .is_err()
        {
            passed = false;
            break;
        }
        let read_comp = hub.process_next_io(drv_main);
        let read_ok = matches!(
            read_comp.map(|c| c.result),
            Some(Ok(StorageIoOutcome::ReadCompleted {
                bytes_read: STORAGE_SECTOR_BYTES
            }))
        );
        let buf_matches = hub
            .read_dma_buffer(drv_main, cur_dma, 0, STORAGE_SECTOR_BYTES)
            .is_ok_and(|buf| buf == committed_sector.as_slice());
        if !read_ok || !buf_matches {
            passed = false;
            break;
        }

        if let Ok(committed) = hub.committed_bytes(sec_dev) {
            let part_crc =
                crc32_ieee(&committed[8 * STORAGE_SECTOR_BYTES..24 * STORAGE_SECTOR_BYTES]);
            if part_crc != final_committed_crc32
                || committed[..8 * STORAGE_SECTOR_BYTES] != pre_sentinel[..]
                || committed[24 * STORAGE_SECTOR_BYTES..] != post_sentinel[..]
            {
                passed = false;
                break;
            }
        } else {
            passed = false;
            break;
        }

        flushes_verified += 1;
        cycles_completed += 1;
    }

    let _ = hub.revoke_driver(drv_main);
    let _ = hub.revoke_driver(drv_no_iommu);
    let stats = hub.stats();
    if stats.unauthorized_accesses != 0
        || stats.active_range_grants != 0
        || stats.active_dma_leases != 0
        || stats.active_dma_bytes != 0
        || stats.in_flight_requests != 0
        || adversarial_denied != adversarial_tested
        || cycles_completed != 100
        || flushes_verified != 100
    {
        passed = false;
    }

    StorageSelftestReport {
        passed,
        iommu_denials_verified,
        boot_device_denials_verified,
        adversarial_requests_tested: adversarial_tested,
        adversarial_requests_denied: adversarial_denied,
        unauthorized_accesses: stats.unauthorized_accesses,
        power_loss_cycles_completed: cycles_completed,
        committed_flushes_verified: flushes_verified,
        leaked_grants: stats.active_range_grants,
        leaked_dma_leases: stats.active_dma_leases,
        leaked_dma_bytes: stats.active_dma_bytes,
        leaked_queue_slots: stats.in_flight_requests,
        final_barrier_seq,
        final_committed_crc32,
    }
}

impl StorageMediationStats {
    /// Formats a JSON status object directly into `out` without allocating once sized.
    pub fn write_json_into(&self, out: &mut String) {
        out.clear();
        out.push_str("{\"registered_devices\":");
        push_u64_dec(out, self.registered_devices as u64);
        out.push_str(",\"active_drivers\":");
        push_u64_dec(out, self.active_drivers as u64);
        out.push_str(",\"active_range_grants\":");
        push_u64_dec(out, self.active_range_grants as u64);
        out.push_str(",\"active_dma_leases\":");
        push_u64_dec(out, self.active_dma_leases as u64);
        out.push_str(",\"active_dma_bytes\":");
        push_u64_dec(out, self.active_dma_bytes as u64);
        out.push_str(",\"in_flight_requests\":");
        push_u64_dec(out, self.in_flight_requests as u64);
        out.push_str(",\"completed_reads\":");
        push_u64_dec(out, self.completed_reads);
        out.push_str(",\"completed_writes\":");
        push_u64_dec(out, self.completed_writes);
        out.push_str(",\"completed_flushes\":");
        push_u64_dec(out, self.completed_flushes);
        out.push_str(",\"completed_discards\":");
        push_u64_dec(out, self.completed_discards);
        out.push_str(",\"denied_requests\":");
        push_u64_dec(out, self.denied_requests);
        out.push_str(",\"unauthorized_accesses\":");
        push_u64_dec(out, self.unauthorized_accesses);
        out.push_str(",\"revoked_grants\":");
        push_u64_dec(out, self.revoked_grants);
        out.push_str(",\"revoked_dma_leases\":");
        push_u64_dec(out, self.revoked_dma_leases);
        out.push_str(",\"aborted_requests\":");
        push_u64_dec(out, self.aborted_requests);
        out.push('}');
    }
}

impl StorageSelftestReport {
    /// Formats a JSON selftest summary directly into `out` without allocating once sized.
    pub fn write_json_into(&self, out: &mut String) {
        out.clear();
        out.push_str("{\"passed\":");
        out.push_str(if self.passed { "true" } else { "false" });
        out.push_str(",\"iommu_denials_verified\":");
        push_u64_dec(out, u64::from(self.iommu_denials_verified));
        out.push_str(",\"boot_device_denials_verified\":");
        push_u64_dec(out, u64::from(self.boot_device_denials_verified));
        out.push_str(",\"adversarial_requests_tested\":");
        push_u64_dec(out, u64::from(self.adversarial_requests_tested));
        out.push_str(",\"adversarial_requests_denied\":");
        push_u64_dec(out, u64::from(self.adversarial_requests_denied));
        out.push_str(",\"unauthorized_accesses\":");
        push_u64_dec(out, self.unauthorized_accesses);
        out.push_str(",\"power_loss_cycles_completed\":");
        push_u64_dec(out, u64::from(self.power_loss_cycles_completed));
        out.push_str(",\"committed_flushes_verified\":");
        push_u64_dec(out, u64::from(self.committed_flushes_verified));
        out.push_str(",\"leaked_grants\":");
        push_u64_dec(out, self.leaked_grants as u64);
        out.push_str(",\"leaked_dma_leases\":");
        push_u64_dec(out, self.leaked_dma_leases as u64);
        out.push_str(",\"leaked_dma_bytes\":");
        push_u64_dec(out, self.leaked_dma_bytes as u64);
        out.push_str(",\"leaked_queue_slots\":");
        push_u64_dec(out, self.leaked_queue_slots as u64);
        out.push_str(",\"final_barrier_seq\":");
        push_u64_dec(out, self.final_barrier_seq);
        out.push_str(",\"final_committed_crc32\":\"0x");
        for b in self.final_committed_crc32.to_be_bytes() {
            push_hex_u8(out, b);
        }
        out.push_str("\"}");
    }
}

impl StorageMediationHub {
    /// Writes a compact JSON telemetry snapshot directly into `out` without allocating once sized.
    pub fn write_status_json_into(&self, out: &mut String) {
        self.stats().write_json_into(out);
    }
}

fn failed_selftest_report(
    iommu_denials_verified: u32,
    boot_device_denials_verified: u32,
) -> StorageSelftestReport {
    StorageSelftestReport {
        passed: false,
        iommu_denials_verified,
        boot_device_denials_verified,
        adversarial_requests_tested: 0,
        adversarial_requests_denied: 0,
        unauthorized_accesses: 0,
        power_loss_cycles_completed: 0,
        committed_flushes_verified: 0,
        leaked_grants: 0,
        leaked_dma_leases: 0,
        leaked_dma_bytes: 0,
        leaked_queue_slots: 0,
        final_barrier_seq: 0,
        final_committed_crc32: 0,
    }
}
