//! Bare-metal AMD SVM VM Snapshot (`CRANSNP1`) & Hardware NPT Copy-on-Write Fork Host (Phase 5B).
//!
//! Owns immutable 2 MiB snapshot frames under dedicated [`cranos_runtime::frame_pool::SparseVmId`]
//! leases so multiple isolated VMs can restore from one warm snapshot in sub-millisecond time via
//! read-only 2 MiB AMD NPT leaves (`NPT_WRITABLE = 0`). Any guest write traps `VMEXIT_NPF`
//! (`P=1, W=1`), privatizes only the mutated 2 MiB chunk, upgrades the leaf to RW, and flushes the
//! vCPU ASID.

mod bench;
mod bench_parallel;
mod cache;
mod notices;
mod reclaim;
mod snapshot;
mod vmcb;

pub use bench::run_cow_snapshot_hardware_bench;
pub use cache::{
    bytes_on_disk, clear_snapshots, delete_snapshot, forget_prepared, get_snapshot,
    has_base_snapshot, has_copy, insert_snapshot, is_prepared, keep,
    load_or_get_app_snapshot_checked, saved_home_seq, saves_within, status_json,
};
pub use notices::{program_label, tell_closed, tell_lost_card, tell_removed, tell_unreadable};
pub use reclaim::{
    ClosedProgram, SAVE_WAIT_NS, closed_in_ram, drop_copies_without_card, has_room,
    has_room_for_linux, make_room, only_in_ram, spare_bytes, step,
};
pub use snapshot::LiveVmSnapshot;
pub(crate) use vmcb::{
    capture_vcpu_from_vmcb, capture_vcpu_from_vmcb_id, inject_cookie, make_fresh_cookie,
    restore_vcpu_to_vmcb_full,
};
