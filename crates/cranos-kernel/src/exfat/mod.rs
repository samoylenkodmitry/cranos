//! Pure-Rust bare-metal exFAT (Rev 1.00) reader over the unified `block` disk index.
//!
//! Uses canonical volume numbers assigned by `storage_bridge` / `StorageLeaseTable` for internal
//! NVMe/SATA drives so kernel reads and `storage-service` always agree on `exfat<N>` names, while
//! scanning additional removable USB drives starting after reserved internal indices.

mod discovery;
mod io;
mod volumes;

pub(crate) use cranos_fs::exfat::format_text_slice;
pub use discovery::{discover_models, discover_zims, find_cranos_isos};
pub use io::{
    ExfatFile, list_dir, open_file, open_on_disk_part, read_file_range, read_text_file, stat_path,
};
pub use volumes::{
    add_volumes, has_volume, init, scan_additional_disks, summary_line, volume_count,
};
