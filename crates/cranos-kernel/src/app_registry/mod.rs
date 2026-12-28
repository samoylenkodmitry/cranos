//! Unified application discovery, launch routing, and global screenshot handoff (`#3`, `#4`, `#9`, `#14`).
//!
//! Keeps **Apps** (Native, Linux/AUR, Windows) cleanly separated from **Containers**
//! (`ContainerProfile`), filters out all dev demos and `"x+y"` combo entries, auto-discovers
//! Linux container images and NTFS Windows/Steam apps, and lets each Windows app choose between
//! `Linux + Wine` and `Windows 11 VM`.

mod catalog;
mod discovery;
mod launch;
mod windows;

pub use catalog::{
    container_label, find_linux_install_app, has_installed_programs, install_target_profile,
    program_types, programs_for_image, refresh, shares_home, show, snapshot,
};
pub use discovery::{Found, find};
pub use launch::{launch_app, trigger_screenshot};
pub use windows::first_windows_container;
