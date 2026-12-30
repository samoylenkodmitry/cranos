//! Pure-Rust bare-metal ISO 9660 Level-3 (multi-extent `> 4 GiB`) reader with Rock Ridge
//! `NM`/`CE` and Joliet UTF-16BE filenames, backed by Ventoy's `VentoyOsParam` disk-region
//! table, raw ISO 9660 block media, or `cranos*.iso` residing on mounted exFAT drives.

mod backing;
mod discovery;
mod io;
mod mount;

pub use discovery::{discover_models, discover_zims};
pub use io::{IsoFile, list_dir, open_file, read_file_range, read_text_file, stat_path};
pub use mount::{init, ventoy_status, volume_count};
