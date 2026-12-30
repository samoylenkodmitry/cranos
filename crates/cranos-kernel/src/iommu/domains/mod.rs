//! GPU and per-driver IOMMU isolation guards (`GpuIsolationGuard`, `GpuIsolationHandle`,
//! `DriverPciIsolationGuard`) plus active weights-only `ReadWindow` lifecycle management.

mod driver;
mod driver_attach;
mod gpu;

pub(super) use driver::DriverIsolationSession;
pub use driver::DriverPciIsolationGuard;
pub use gpu::{
    GpuIsolationGuard, active_gpu_read_window, close_gpu_read_window, open_gpu_read_window,
    shutdown_for_warm_handoff,
};
