//! One stored Windows for all Windows programs (#415 point 102).
//!
//! After the start of CranOS a Windows starts once and shows nothing. CranOS stores it when its agent is
//! ready and Windows is quiet, see [`super::stored`]. Programs open in a container that goes on from this
//! copy, so no program waits for a start of Windows. A click before that waits until the copy is there. This
//! early copy still has work of the start before it, and each container repeats this work. So CranOS prepares
//! Windows again when no Windows program is open. The new copy takes the place of the early one. A click ends
//! this second preparation and opens from the early copy.
//!
//! CranOS prepares Windows in the same way after the person changed its number of processors. The copy with the old
//! number stays in use until the new one is complete.
//!
//! The quiet copy also goes to the disk, see [`super::stored::disk`]. After the next power-on CranOS reads it
//! from there, and no Windows starts.

mod disk_load;
mod lifecycle;
mod poll;
mod state;

pub(super) use disk_load::is_loading;
pub use poll::poll;
pub(super) use state::{STANDS_STILL, ended, with_last_end};
pub use state::{State, open, state, stop};
