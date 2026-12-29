//! Persistent extent-mapped NVMe store (`vol0:/cranos/snapshots.img`) for `CRANDSK3` live VM
//! snapshots across cold power-off reboots.
//!
//! Uses verified non-sparse ext4 extents directly over raw NVMe block I/O without ever mutating
//! host ext4 metadata (same safety contract as `guest_volume.rs`, see `file_claim.rs`). Metadata lives in two
//! alternating 4 KiB `CRANIDX1` SHA-256-verified header banks at offsets `0` and `4096`; snapshot
//! payloads occupy 2 MiB-aligned spans starting at `2 MiB`.

mod backing;
pub mod close;
mod closed;
pub mod create;
mod grow;
mod index_io;
mod load;
pub mod pack;
mod prefetch;
mod reader;
pub mod save;
mod slots;
pub mod system;
pub mod wipe;

pub use backing::opened;
#[allow(unused_imports)] // Used by `tests/vm_snapshot_store.rs`, not `cranos-kernel`.
pub use backing::reset_probe;
use backing::{
    LOADS, NEVER, NEXT_PROBE, NO_FILE, OPEN_WAIT_NS, PREFETCH_DONE, STEP_NS, STORE, STORE_COMES,
    STORE_FILE_PATH, StoreBacking, answered, changes_after_fault, ensure_store_open, find_lost,
};
#[allow(unused_imports)] // Used by `cranos-kernel`, not `tests/vm_snapshot_store.rs`.
pub use backing::{has_answered, is_open};
pub use closed::{key_comes, look_again, look_now, needed_keys, without_key};
use cranos_runtime::vm_snapshot::cache_name;
use index_io::{run, save_index, write_index};
use prefetch::cancel_prefetch_for;
pub use prefetch::{prefetch_is_done, step_prefetch};
#[allow(unused_imports)] // Used by `cranos-kernel`, not `tests/vm_snapshot_store.rs`.
pub use reader::load_percent_changed;
pub use reader::{Expected, load_percent, load_snapshot};
pub use slots::{
    can_prepare, change_note, delete_slot, forget, has_slot, is_prepared, may_have_slot, notes,
    status_json,
};
#[allow(unused_imports)] // Used by `cranos-kernel`, not `tests/vm_snapshot_store.rs`.
pub use slots::{change_notes, clear_slots, has_version, home_seq, ram_bytes, with_notes};
