mod alloc;
mod arena;
mod global;
mod mapping;
mod types;

pub(crate) use global::shared_bar0;
pub(super) use global::{COMPUTE, with_vas_manager};
pub use global::{
    begin_teardown_shared, install_shared_compute, is_compute_boost_active, is_compute_paused,
    is_compute_ready, is_llm_compute_ready, is_shared_compute_lost, is_shared_compute_ready,
    native_pstate, pause_compute, release_shared_weights_window, resume_compute, set_compute_boost,
    teardown_shared, try_attach_shared_compute, vas_clients_json, vas_selftest_json,
    vas_status_json, with_compute,
};
pub(super) use types::{ComputeBackend, NativeComputeState};
pub use types::{ComputeState, LoadedKernels};
