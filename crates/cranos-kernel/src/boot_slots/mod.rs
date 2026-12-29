//! Candidate B is always disposable. Successful trials publish to the inactive
//! stable bank. The EFI image retains its independent embedded recovery kernel.
//!
//! All disk reads, SHA-256 checks, and copy-on-write kernel writes run cooperatively
//! via `fat32::read_complete_later`, `fat32::Snapshot`, and `fat32::replace_verified_later`
//! so system updates never stall the desktop core on slow storage.

mod http;
mod ops;
mod state;
mod storage;
mod warm;

pub use http::{HttpOp, start_http, start_tool_http};
pub use ops::{
    arm_slot_b, clear_slot_b, existing_slot_b_sha256, promote_slot_b, stage_and_arm_slot_b,
    status_json,
};
pub(crate) use ops::{
    arm_slot_b_later, clear_slot_b_later, existing_slot_b_sha256_later, promote_slot_b_later,
    stage_and_arm_slot_b_later,
};
pub(crate) use state::enqueue_async;
pub use state::{
    active_slot_label, hibernate_location, init, is_busy, mounted, poll, record_health,
};
pub use warm::WarmTarget;
pub(crate) use warm::{commit_trial_debit_later, load_warm_handoff_target_later};
