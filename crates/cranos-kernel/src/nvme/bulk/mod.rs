//! Large requests of the store for saved memory. A second queue of the controller does several of them at a
//! time. The first queue stays for everything else, so a guest never waits behind a long line.
//!
//! The drive gets only the buffers of this file. A buffer takes the next command after both events:
//! 1. The drive has answered its last command, or a reset has stopped the drive. Only
//!    `NvmeController::reap` and [`Bulk::drive_stopped`] drop a command.
//! 2. No core uses the buffer. A `Blank` and a [`Piece`] on any core hold it.
//!
//! A user that ends early only drops its ticket. The late answer reaches nobody. A write without a user can
//! still change the disk, so no new write starts before its end.

mod controller_ops;
mod state;
mod stream;

pub use controller_ops::has_lost_write;
pub use state::Piece;
pub(super) use state::{Bulk, QUEUE};
#[allow(unused_imports)] // Used by the host `nvme_driver` integration test.
pub use state::{PLACES, PLACES_LATER};
pub use stream::{Stream, Ticket};
