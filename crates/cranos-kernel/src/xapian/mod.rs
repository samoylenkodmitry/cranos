//! Pure-Rust read-only single-file Xapian Glass B-tree reader.
//!
//! Reads Kiwix `X/title/xapian` and `X/fulltext/xapian` uncompressed blobs directly off
//! NVMe or SATA AHCI block storage (including multi-gigabyte indices such as the 3.35 GB
//! Wikipedia and 11.2 GB StackOverflow title indices) using a bounded 512 KiB LRU block
//! cache and zero full-index scans.

mod btree;
mod postings;
mod search;

pub use btree::GlassIndex;
