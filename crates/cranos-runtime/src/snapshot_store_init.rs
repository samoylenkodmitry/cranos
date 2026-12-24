//! Sizing, validation, and chunked zero-write planning for creating `/cranos/snapshots.img`.
//!
//! CranOS writes saved program memory directly to the file's physical NVMe extents past the
//! filesystem. The file must therefore be created with real written zero blocks (never sparse
//! holes or `fallocate` unwritten extents), sized safely for the disk's free space, and published
//! atomically from a sibling temporary file so a power cut never leaves a torn store behind.

use alloc::format;
use alloc::string::String;

use crate::vm_snapshot::SnapshotStoreIndex;

/// Minimum usable size of `/cranos/snapshots.img` (64 MiB).
pub const MIN_STORE_BYTES: u64 = 64 << 20;
/// Slot alignment enforced on store capacity (2 MiB).
pub const SLOT_ALIGN: u64 = SnapshotStoreIndex::SLOT_ALIGN;
/// Minimum free space always left untouched on the target partition (256 MiB).
pub const MIN_FREE_RESERVE_BYTES: u64 = 256 << 20;
/// Upper bound on the percentage free-space reserve so large disks do not demand excessive slack (2 GiB).
pub const MAX_FREE_RESERVE_BYTES: u64 = 2 << 30;
/// Minimum automatic upper cap on created store size when host RAM is small (1 GiB).
pub const MIN_AUTO_CAP_BYTES: u64 = 1 << 30;
/// Maximum automatic upper cap on created store size (8 GiB).
pub const MAX_AUTO_CAP_BYTES: u64 = 8 << 30;
/// Default automatic cap when host RAM is unknown (4 GiB).
pub const DEFAULT_AUTO_CAP_BYTES: u64 = 4 << 30;
/// Real zero-fill write size per non-blocking `storage-service` RPC (512 KiB).
pub const WRITE_CHUNK_BYTES: usize = 512 << 10;
/// Periodic `fsync` cadence during creation so page cache stays bounded and `ENOSPC` surfaces early (32 MiB).
pub const SYNC_INTERVAL_BYTES: u64 = 32 << 20;
/// Target ext4 volume name in `storage-service`.
pub const STORE_VOL: &str = "vol0";
/// Relative path of the snapshot store inside `vol0`.
pub const STORE_REL_PATH: &str = "/cranos/snapshots.img";
/// Parent directory path inside `storage-service`.
pub const STORE_DIR: &str = "/vol0/cranos";
/// Final file path inside `storage-service`.
pub const STORE_PATH: &str = "/vol0/cranos/snapshots.img";
/// Atomic staging temporary file path inside `storage-service`.
pub const STORE_TMP_PATH: &str = "/vol0/cranos/.snapshots.img.tmp";
/// Linux `renameat2(2)` `RENAME_NOREPLACE` flag so an existing file is never overwritten.
pub const RENAME_NOREPLACE: u32 = 1;
/// Linux `O_TRUNC` flag passed in `OP_CREATE` `aux0`.
pub const LINUX_O_TRUNC: u32 = 0o1000;

/// Plain-language reason why `/cranos/snapshots.img` could not be created or opened.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StoreInitError {
    /// Free disk space after preserving the safety reserve is below [`MIN_STORE_BYTES`].
    InsufficientSpace { free_bytes: u64, needed_free_bytes: u64 },
    /// Disk ran out of space while writing the temporary store file.
    DiskFull,
    /// Target volume is read-only (including when a hibernated Linux system owns the disk).
    ReadOnly { reason: String },
    /// An existing `/cranos/snapshots.img` entry is too small or not a regular file; left untouched.
    UnsupportedExisting { reason: String },
    /// No writable NVMe ext4 partition is available to hold the store.
    NoWritableDisk,
    /// `storage-service` could not start or is too old to protect claimed files.
    ServiceUnavailable { reason: String },
    /// Underlying storage RPC or filesystem error.
    IoFailed { status: i16 },
}

impl StoreInitError {
    /// Returns a clear, plain-language explanation suitable for desktop notices and Settings.
    pub fn user_message(&self) -> String {
        match self {
            Self::InsufficientSpace { free_bytes, needed_free_bytes } => format!(
                "Not enough free space to save program memory ({} free; need at least {} free). Programs will start fresh after a restart.",
                format_size_human(*free_bytes),
                format_size_human(*needed_free_bytes),
            ),
            Self::DiskFull => String::from(
                "The disk ran out of space while preparing saved program memory. Free some space and try again.",
            ),
            Self::ReadOnly { reason } => reason.clone(),
            Self::UnsupportedExisting { reason } => reason.clone(),
            Self::NoWritableDisk => String::from(
                "No writable NVMe Linux disk was found to save program memory. Programs will start fresh after a restart.",
            ),
            Self::ServiceUnavailable { reason } => reason.clone(),
            Self::IoFailed { .. } => String::from(
                "CranOS could not prepare the saved-memory file on disk. Programs will start fresh after a restart.",
            ),
        }
    }
}

/// Lifecycle state of `/cranos/snapshots.img` creation for telemetry and Settings UI.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StoreInitPhase {
    /// Not yet needed on this boot; created automatically on the first saved program.
    Idle,
    /// Actively writing real zero blocks into the staging file in non-blocking chunks.
    Creating { done_bytes: u64, total_bytes: u64 },
    /// Store file is present and ready to be opened or already mounted.
    Ready { capacity_bytes: u64 },
    /// Creation or validation could not proceed; holds a plain-language explanation.
    Unavailable { message: String },
}

/// One step of the chunked zero-write creation loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkStep {
    /// Write `len` real zero bytes at `offset`.
    Write { offset: u64, len: usize },
    /// Flush written blocks to disk before continuing or renaming.
    Sync,
    /// All bytes have been written and flushed.
    Done,
}

/// Formats a byte count for plain-language user messages (`"64 MB"`, `"1.5 GB"`, etc.).
pub fn format_size_human(bytes: u64) -> String {
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    if bytes >= GIB {
        let tenths = bytes.saturating_mul(10).div_ceil(GIB);
        let whole = tenths / 10;
        let frac = tenths % 10;
        if frac == 0 {
            format!("{whole} GB")
        } else {
            format!("{whole}.{frac} GB")
        }
    } else {
        let mib = bytes.div_ceil(MIB).max(1);
        format!("{mib} MB")
    }
}

/// Computes the safety free-space reserve to leave untouched on a partition of `total_bytes`.
pub fn free_space_reserve(total_bytes: u64) -> u64 {
    (total_bytes / 10).clamp(MIN_FREE_RESERVE_BYTES, MAX_FREE_RESERVE_BYTES)
}

/// Computes the target size in bytes for a newly created `/cranos/snapshots.img`.
///
/// The result is always a multiple of [`SLOT_ALIGN`] (`2 MiB`), at least [`MIN_STORE_BYTES`]
/// (`64 MiB`), leaves at least [`free_space_reserve`] untouched on the partition, uses at most
/// half of the remaining usable space (unless clamping up to `64 MiB` still fits within usable
/// space), and caps automatically based on physical RAM (`[1 GiB, 8 GiB]`).
pub fn plan_store_size(
    free_bytes: u64,
    total_bytes: u64,
    host_ram_bytes: u64,
) -> Result<u64, StoreInitError> {
    let reserve = free_space_reserve(total_bytes);
    let needed_free_bytes = reserve.saturating_add(MIN_STORE_BYTES);
    let usable = free_bytes.saturating_sub(reserve);
    if usable < MIN_STORE_BYTES {
        return Err(StoreInitError::InsufficientSpace {
            free_bytes,
            needed_free_bytes,
        });
    }
    let auto_cap = if host_ram_bytes == 0 {
        DEFAULT_AUTO_CAP_BYTES
    } else {
        (host_ram_bytes / 4).clamp(MIN_AUTO_CAP_BYTES, MAX_AUTO_CAP_BYTES)
    };
    let desired = (usable / 2).max(MIN_STORE_BYTES).min(usable).min(auto_cap);
    let aligned = desired & !(SLOT_ALIGN - 1);
    if aligned < MIN_STORE_BYTES {
        return Err(StoreInitError::InsufficientSpace {
            free_bytes,
            needed_free_bytes,
        });
    }
    Ok(aligned)
}

/// Validates an already-existing `/cranos/snapshots.img` entry without ever modifying it.
///
/// Returns the usable 2 MiB-aligned capacity or a clear explanation when the existing file cannot
/// be used as a snapshot store.
pub fn validate_existing_store(
    is_dir: bool,
    is_symlink: bool,
    size_bytes: u64,
) -> Result<u64, StoreInitError> {
    if is_dir || is_symlink {
        return Err(StoreInitError::UnsupportedExisting {
            reason: String::from(
                "An existing /cranos/snapshots.img is not a regular file, so CranOS left it untouched.",
            ),
        });
    }
    let aligned = size_bytes & !(SLOT_ALIGN - 1);
    if aligned < MIN_STORE_BYTES {
        return Err(StoreInitError::UnsupportedExisting {
            reason: format!(
                "The existing /cranos/snapshots.img ({}) is smaller than 64 MB, so CranOS left it untouched.",
                format_size_human(size_bytes),
            ),
        });
    }
    Ok(aligned)
}

/// Returns the next operation for the non-blocking chunked zero-write loop.
pub fn next_chunk_step(written: u64, total: u64, since_sync: u64) -> ChunkStep {
    if written >= total {
        if since_sync > 0 {
            ChunkStep::Sync
        } else {
            ChunkStep::Done
        }
    } else if since_sync >= SYNC_INTERVAL_BYTES {
        ChunkStep::Sync
    } else {
        let rem = total - written;
        let len = rem.min(WRITE_CHUNK_BYTES as u64) as usize;
        ChunkStep::Write { offset: written, len }
    }
}
