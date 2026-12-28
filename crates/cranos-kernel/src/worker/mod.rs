//! Headless isolated Ring-3 worker process runner (Track F Stage 1, extends #2).
//!
//! Shares `process::Space` private PML4 page tables and LAPIC preemption with GUI processes,
//! adding `INT 0x81` host syscalls, dynamic anonymous `mmap`/`munmap`, `FS_BASE` TLS,
//! scoped workspace file I/O, bounded recursive child spawning, and leak-free drop cancellation.

mod exec;
mod http;
mod process;
mod syscalls;

pub use exec::{run_loaded_driver, run_loaded_worker};
pub use http::{cancel_json, poll_worker, start_json, stats_json, status_json};
pub(crate) use process::write_sized_reply;
pub use process::{
    DriverRunOutcome, HeadlessProcess, ServiceStepOutcome, WorkerConfig, WorkerOutcome,
};
