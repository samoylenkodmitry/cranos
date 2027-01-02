//! The keys for saved memory on the disk. The rules are in [`cranos_runtime::store_keys`].
//!
//! Without a password the key for the started systems comes from a variable of the firmware, see
//! [`cranos_boot_info::board_key`]. With a password the file `STORE.KEY` has the keys, and the password opens
//! them. This needs a second PBKDF2. A free processor does it while the lock screen checks the password. A
//! computer without a free processor does it on the desktop core, a short part in each pass.

mod derive;
mod disk;
mod queries;
mod state;

pub use cranos_runtime::store_keys::{Kind, State};

pub use derive::{checked, drop_new, drop_old, typed, typed_new, typed_old};
pub use disk::{file, forget_old, read_again, restore, step, write};
pub use queries::{
    can_save, find, has_old_system, is_behind_old, is_ready, is_settled, new_save, old_end,
    old_system_left, open, program_key, state,
};
pub(crate) use state::move_to_handoff;
pub use state::{has_board_key, take};
