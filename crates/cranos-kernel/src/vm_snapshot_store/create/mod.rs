//! Non-blocking automatic creation and service-backed lookup of `/cranos/snapshots.img`.
//!
//! Creates `/vol0/cranos/snapshots.img` on first use through `storage-service` using real zero
//! writes in 512 KiB chunks (never `OP_FALLOCATE`, which leaves unwritten ext4 extents), periodic
//! `OP_FSYNC`, atomic `OP_RENAME` with `RENAME_NOREPLACE`, and parent-directory `OP_FSYNC`.
//! It never changes an existing file. [`super::grow`] enlarges a small one. Power cuts or full disks
//! leave no torn store behind.

mod activity;
mod driver;
mod service;
mod state;
mod writer;

pub(super) use activity::{file_transfer_busy, guest_samples, is_ending};
pub(super) use driver::{abandon, is_running, start, step};
pub(super) use service::{disk_space, map_write_status, open_via_service, service_owns_vol};
pub(super) use state::{
    note_ready, note_too_small, note_unavailable, progress_mib, reset, unavailable_reason,
    unmounted_status_json,
};
#[allow(unused_imports)] // Used by `cranos-kernel`, not `tests/vm_snapshot_store.rs`.
pub use state::{phase, take_ui_changed};
