//! Self-service Arch Linux Official & AUR App Installer for CranOS.
//!
//! Searches live Arch official repositories (`archlinux.org/packages/search/json/`) and
//! AUR RPC v5 (`aur.archlinux.org/rpc/v5/search/`) directly from bare-metal CranOS over
//! TLS 1.3 (`crate::web::fetch_url`), then dispatches a disposable `pkgbuilder` container
//! to package either a new isolated container image or add the package to an existing
//! user-selected container, and hot-reloads `LINUX.CFG`.
//!
//! A package can run foreign code in the builder. The builder reaches the internet and one empty
//! folder. The kernel checks the result, moves the image into place and registers it.

mod completion;
mod http;
mod install;
mod probe;
pub mod revisions;
mod search;
mod state;

pub use completion::{poll_install_completion, poll_progress_ui_tick};
pub use http::{answer_search, answer_status, http_install};
pub use install::{cancel_install, install_selected};
pub use probe::{
    empty_snapshot, poll, rescan_builder, select_package, set_target_container, snapshot,
    target_note, target_question, toggle_option,
};
pub use search::{begin_search, fetch_packages_async, finish_search};
pub use state::{
    BuilderRun, InstallerSnapshot, PackageSearchHit, PackageSource, builder_job_for_session,
    is_installing, observe_builder_serial_line,
};
