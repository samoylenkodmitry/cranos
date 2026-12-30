//! Bare-metal FAT32 EFI System Partition (ESP) driver with safe backup-first rescue writes.
//!
//! Auto-mounts GPT `EFI System` partitions directly over NVMe via `cranos-fs` so CranOS can
//! inspect boot entries, kernel command lines, and loader configs—and safely repair broken
//! boot files with an automatic `.BAK` backup copy before every write.

use core::sync::atomic::Ordering;

pub(crate) use cranos_fs::fat32::{EXISTS, NOT_FOUND};
use cranos_fs::fat32::{
    FAT32_EOC, FAT32_MASK, Fat32Volume, FatDirEntry, MAX_SAFE_WRITE_BYTES, le32, split_name,
};

mod io;
mod mounts;
mod ops;
mod paths;
mod queue;
mod snapshot;

use io::{Io, REVISION, Result, now};
use paths::{full_path, resolve_esp};

pub(crate) use io::{revision, writes};
pub use mounts::{
    Sizes, data_count, data_mounts, esp_count, esp_total_bytes, init, sizes_later, summary_line,
};
pub(crate) use mounts::{holds, mounted_esp, preferred_data_mount, volume_free_bytes};
pub use ops::{ensure_dir, list_dir, read_file, stat_path, write_file_safe};
pub(crate) use ops::{
    read_complete, remove_file_sync, replace_only, replace_verified, write_blob_file,
};
pub(crate) use queue::{
    finish, is_saving, number, poll, remove_later, replace_only_later, replace_verified_later,
    result, save, save_new, settled, take_failure, wait_result, write_after_fault,
};
pub(crate) use snapshot::{Snapshot, read_complete_later};
