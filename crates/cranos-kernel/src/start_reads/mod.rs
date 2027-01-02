//! Reads the image of a program before the program needs it.
//!
//! The first start after a power-on finds no file of its image in memory. The program reads about a thousand
//! small parts, and each one waits for the disk. CranOS keeps a list of these parts beside the image. At the
//! next start it asks the disk for large pieces and keeps them until the program reads them. See
//! [`cranos_runtime::start_reads`] for the list. Only the storage service writes the list.
//!
//! A read of the program waits for a few pieces at most. The data lives as long as the start.

mod cache;
mod runner;

pub use cranos_runtime::start_reads::{Answer, Bytes};
pub use runner::StartReads;
