mod boot_assets;
mod gpu_service;
mod workspace_api;
mod workspace_exec;
mod workspace_smp;

pub use boot_assets::GUEST_TOOLS;
pub(crate) use boot_assets::{GRAPHICS_IMAGE, GRAPHICS_KERNEL_PATH};
pub(super) use boot_assets::{
    KernelImage, OWN_KERNEL_ID, await_gsp_init_idle, own_kernel, read_guest_kernel,
    read_vm_boot_asset,
};
pub use gpu_service::run_gpu_service_vm;
pub(super) use workspace_api::{workspace_files, workspace_job_ex, workspace_job_with_blk};
pub use workspace_api::{workspace_job, workspace_job_with_volumes};
