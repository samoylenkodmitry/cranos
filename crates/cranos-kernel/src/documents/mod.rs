//! Documents that programs in guests can change. Open gives a program this right for one file and
//! one session. The rules for the names are in `cranos_runtime::document`.

mod access;
mod cleanup;
mod identity;

pub use access::{Access, access, status};
pub use cleanup::{has_room, poll, remove, search, tell_end, tell_old_bridge};
pub use identity::{number_of, place};
