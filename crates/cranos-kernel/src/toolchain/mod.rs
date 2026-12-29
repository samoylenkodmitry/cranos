//! Explicit, cancellable scans of a pinned offline build volume. The desktop
//! polls one read at a time. Neither the ESP nor a Linux guest is involved.

mod cache;
mod disk;
mod frozen;
mod scan;
mod sysroot;

pub use cache::{
    active_backend_capabilities, active_pin, native_compiler_ready,
    record_active_backend_capabilities,
};
pub use disk::open_catalog;
pub use frozen::{FrozenInputs, Selection, load_frozen, open_frozen_volume};
pub use scan::{poll, start, status, terminal};
pub use sysroot::{NativeSysroot, SysrootGrant, load_native_step, load_native_sysroot};
