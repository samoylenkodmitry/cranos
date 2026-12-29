mod backing;
mod dirty_cow;
mod linux_plan;
mod mapping;
mod sparse;
mod table;

pub(super) use backing::{GuestRam2M, GuestRamBacking, VmArenaGuard};
pub(super) use linux_plan::populate_linux_plan_into_sparse;
pub(super) use sparse::SparseVmFramesGuard;
pub use table::EptTable;
