//! The check of the free memory after the start. The desktop loop gives one block at a time to a core
//! that sleeps, directly before its own sleep. So the check stands still while the desktop, a guest,
//! a disk or the sound has work. The logic is in [`cranos_runtime::memory_check`].

mod api;
mod persistence;
mod progress;
mod worker;

pub use api::{again, poll, report, tell, turn};
pub use worker::{run, take_back, take_back_listed, waits_for};
