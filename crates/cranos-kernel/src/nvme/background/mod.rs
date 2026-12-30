//! Cooperative I/O on the desktop core. One outstanding command owns the
//! controller's queue, PRP list and bounce buffer. Only the controller sees
//! the DMA address. No reference to the submitter survives a poll.

mod controller_ops;
mod futures;
mod poller;
mod state;

pub(crate) use futures::transfer;
pub(super) use futures::{admin_log, command};
pub(crate) use poller::{is_busy, poll, ready_before_idle};
pub use state::WAIT;
pub(super) use state::{COMMAND_LIMIT, Request, Slot, set_busy, wake};
