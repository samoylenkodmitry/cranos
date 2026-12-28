//! Backend-independent build orchestration and artifact registry (Track F Stage 0a).
//!
//! Decouples build ID allocation, artifact pinning, workspace scoping, and build dispatch from
//! AMD SVM Linux virtualization. The Linux guest remains the default reference backend while
//! unavailable native backends fail explicitly without silent fallback or guest allocation.

mod cargo_probe;
mod exec;
mod provenance;
mod registry;

pub use cargo_probe::{run_native_cargo_pipeline_probe_json, run_stage3_frozen_verify_json};
pub use exec::run_workspace;
#[cfg(feature = "wgpu-custom")]
pub use exec::run_workspace_sync;
pub use provenance::{backend_capabilities_json, run_llvm_lld_shader_provenance_verify_json};
#[cfg(feature = "wgpu-custom")]
pub use registry::active_linux_builders;
pub use registry::{
    DEFAULT_LINUX_BLK, DEFAULT_LINUX_DISK_MIB, DEFAULT_LINUX_INITRD, DEFAULT_LINUX_KERNEL,
    DEFAULT_LINUX_MAX_EXITS, DEFAULT_LINUX_MEM_MIB, LinuxGuestConfig, WorkspaceRequest,
    active_linux_guest_backend, backend_status, backends_report, begin_build, build_output,
    default_backend, linux_guest_boots, pin_build, pinned_builds_report, publish_build,
    reserve_build_ids, status_json, unpin_build,
};
