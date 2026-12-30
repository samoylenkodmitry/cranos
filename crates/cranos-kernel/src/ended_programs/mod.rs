//! The panels for programs that ended without a wish of the person, for programs whose home is closed,
//! and for guests that wait for memory. See [`cranos_runtime::ended_program`].

mod events;
mod memory_wait;
mod panels;
mod state;

pub use events::{guest_ended, is_wanted, launch_ended, log_error};
pub use memory_wait::{MemoryQuestion, forget_refusal, refused, shows_programs};
pub use panels::{close, open_again, panels};
pub use state::Shown;
