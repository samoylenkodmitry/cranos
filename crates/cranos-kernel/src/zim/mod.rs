//! Pure-Rust bare-metal Kiwix OpenZIM (v5 / v6.0 / v6.1) offline archive reader.
//!
//! Auto-discovers `.zim` archives across mounted `ext4`, `ntfs`, `exfat`, and `iso9660`
//! partitions via `cranos-fs`, combining embedded Xapian Glass B-tree search with O(log N)
//! title binary search.

mod archive;
mod catalog;
mod format;
mod query;

pub use cranos_fs::zim::{ZimArchiveInfo, ZimArticle, ZimSearchHit};

pub use catalog::{
    archive_count, discover, discover_later, is_scanned, is_scanning, off_ui_scan_count,
};
pub use format::{
    BROWSE_HTML, format_article_json, format_catalog_json, format_catalog_text, format_hits_json,
    format_hits_text,
};
pub use query::{read_article, read_article_later, search, search_later, search_later_borrowed};
