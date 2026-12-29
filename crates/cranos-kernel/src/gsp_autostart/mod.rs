//! Capability-based asynchronous post-desktop GPU startup controller (`#5`, `#415`).
//!
//! Evaluates [`cranos_runtime::gpu_startup_policy`] once primary storage volumes are live
//! (0 ms blocking before `[DESKTOP_FRAME]`):
//! - On hosts with >= 16 GiB RAM, an installed `gpu-service` image + boot assets, AMD-Vi IVRS,
//!   and `GpuModePreference::Auto`, starts `gpu-service` asynchronously on dedicated APs so
//!   Venus apps and CranOS's offline LLM share the physical card immediately with zero handoff.
//! - On hosts with < 16 GiB RAM, missing `gpu-service` assets (Linux-free / recovery), explicit
//!   `GpuModePreference::NativeOnly`, or if shared-service bring-up fails, keeps bare-metal
//!   native GSP auto-start with durable ESP crash-mark protection (`/esp/EFI/cranos/GSP.TRY`).

mod controller;
mod native;
mod probe;
mod waiting;

pub use controller::GspAutoStart;
pub use probe::{
    current_shared_service_state, gpu_service_image_available, host_capabilities,
    preferred_startup_mode_sync, probe_gpu_service_assets_later, probe_gpu_service_assets_sync,
    set_gpu_service_image_available,
};
