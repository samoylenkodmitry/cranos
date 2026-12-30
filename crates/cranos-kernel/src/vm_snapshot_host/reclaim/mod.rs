mod evict;
mod policy;
mod query;

pub use policy::{SAVE_WAIT_NS, drop_copies_without_card, make_room, step};
pub use query::{
    ClosedProgram, closed_in_ram, has_room, has_room_for_linux, only_in_ram, spare_bytes,
};
