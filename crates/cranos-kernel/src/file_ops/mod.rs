//! Changes of files for the Files window and the desktop API.
//!
//! `cranos_runtime::file_ops` holds the rules and the steps. This module sends the requests to
//! `storage-service`. A change is a job of the main loop, so the desktop does not wait for a disk.
//! One change runs at a time. The others wait in a queue.

mod api;
mod live;
mod policy;
mod queue;
mod state;

pub use api::api;
pub use policy::{closed, closed_source, refusal, refuses_new};
pub use queue::{
    ask_look, date, is_busy, look_again, poll, running, start, stop, stop_all, wants_look,
};
pub use state::{Look, Running};
