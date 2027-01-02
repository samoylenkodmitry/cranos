//! Connects the programs with a home folder to the storage service. See
//! [`cranos_runtime::home_mark`] for the order of the steps.

mod orders;
mod rpc;
mod verify;
mod watch;

pub use orders::{guest_asks, save_order, write_files};
pub use verify::{forget, may_continue, start};
pub use watch::{Lease, can_keep, can_keep_over_restart, keep, poll, save, wait_ns, why_not};
