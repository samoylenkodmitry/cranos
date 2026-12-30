// Persistent writable builder scratch/cache disk & optional read-only offline toolchain volume.
//
// Auto-discovers optional volumes on NVMe data partitions (`vol0:`/`vol1:`) while preserving
// strict base-ISO independence: when absent, CranOS boots and executes disposable builds cleanly
// with zero errors.

#![forbid(unsafe_code)]

mod attach;
mod disk;
mod probe;

pub use attach::open_attachments_async;
#[cfg(feature = "wgpu-custom")]
pub use attach::open_attachments_sync;
pub use disk::BuilderScratchDisk;
pub use probe::{probe_offline_toolchain_status, probe_scratch_cache_status};
