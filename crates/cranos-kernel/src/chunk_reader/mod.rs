//! Reads chunks of guest memory from the drive. The drive works on several requests at a time.
//!
//! The desktop core only sends the requests and takes the answers. Adjacent contiguous chunk slices are
//! coalesced up to one NVMe bulk piece (`512 KiB`) so compressed snapshots issue full-size transfers
//! instead of short tail reads at every chunk boundary. A free processor copies an answer into
//! the memory of the guest, checks each chunk, decrypts it when the copy has a key, and unpacks it, see
//! [`crate::spare_work`]. Packed chunks reuse a bounded pool of scratch buffers without per-chunk locks
//! or repeated zero-fill. A reader that ends early drops its part. The memory goes back after the last
//! processor has left it, so no other guest gets it before.
//! The owner of the chunks knows their places on the disk and keeps them in its own file.

mod memory;
mod pipeline;
mod reader;
mod types;

pub use reader::ChunkReader;
pub use types::{CHUNK, ChunkPlaces, Fault};
