//! Kernel intent router bridging CranOS Files, native CranOS apps, persistent
//! MIME/verb bindings in `/esp/CRANCFG.DAT`, and single-file capability handoffs
//! to isolated Linux containers.

mod container;
mod dispatch;
mod preview;
mod resolve;

pub use dispatch::{dispatch_open, dispatch_open_json, open_after_wait};
pub use preview::{Preview, read_preview};
pub use resolve::{
    apply_default_json, check_not_running, poll_kept_opens, resolution_json, resolve_folder,
    resolve_for_path,
};
