//! RAM-resident trigram substring and Okapi BM25 full-text NVMe search index.
//!
//! Indexes UTF-8 source, configuration, and log files from mounted `ext4` and Windows `NTFS`
//! partitions directly into RAM so subsequent agent queries run with zero disk I/O.

mod build;
mod format;
mod query;
mod store;

pub use build::{build_index, build_index_later};
pub use format::{format_hits_json, format_hits_text, format_stats_json};
pub use query::query;
pub use store::{IndexHit, IndexStats, stats};
