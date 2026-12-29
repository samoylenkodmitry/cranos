//! Carries out [`cranos_runtime::session_end`]: finds the programs that run, asks them to end, ejects
//! the volumes and restarts the computer or turns it off. It also quits one program.

mod lifecycle;
mod memory;
mod panels;
mod programs;
mod quits;
mod state;

pub use lifecycle::{anyway, cancel, poll, remote, remote_answer, request, status_json};
pub use memory::{
    KeptMemory, delete_memory, memory_name, memory_names, own_name, start_fresh, temporary_name,
};
pub use panels::{panels, question_place, show, take_show};
pub use quits::{
    is_wanted, poll_quits, quit, quit_one_of, quit_windows, relaunch, start_after_quit,
};
pub use state::{
    SESSION, is_active, may_start, may_use_disks, open_programs, panel_was_read, session_view,
};
