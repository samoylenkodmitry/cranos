//! The processors of a UEFI guest (#415 point 133).
//!
//! The pool runs each processor on a core of its own, and one lock covers everything else of the guest: its
//! memory, its devices and its interrupt controllers. A processor holds the lock between two runs of the guest
//! and never inside the guest. So a processor inside the guest always leaves, also while another one holds the
//! lock and waits for that.
//!
//! The holder of the lock can call the desktop core, see [`own_core::on_desktop`]. The desktop core never takes
//! this lock while the pool has the guest.

mod fast_loop;
mod policy;
mod pool;
mod run;
mod vcpu;

pub use policy::{Setting, setting};
pub(super) use policy::{count_for_firmware, poll_core_policy, with_status_json};
pub(super) use pool::PooledRun;
pub(super) use run::Run;
pub(super) use vcpu::{Processor, Processors};
