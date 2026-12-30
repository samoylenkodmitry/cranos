//! USB sticks for Files and programs. `cranos_runtime::sticks` has the rules, and
//! `cranos_runtime::stick` finds the volumes.
//!
//! Each open stick has a storage guest of its own. The guest gets only the blocks of its stick: no
//! network, no window and no other disk. So a broken file system on a foreign stick can stop only
//! this guest.

mod api;
mod discovery;
mod lifecycle;
mod state;

pub use api::{api, status_json};
pub use discovery::poll;
pub use lifecycle::{ended, open, start_eject};
pub use state::{is_busy, open_volumes, place, read_only, revision, rows, why_gone};
