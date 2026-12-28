//! Shared-card compute backend over the GPU-service compute worker (`#415` point 117).
//!
//! Uses [`cranos_runtime::card_queue::CardQueue`] and [`crate::gpu_bridge`] so CranOS's local
//! LLM engine executes its precompiled `sm_75` Turing kernels alongside active Venus windows
//! with zero VM exits per launch/copy (direct `BAR0 + NV_USERMODE_DOORBELL` writes).
//!
//! All CPU accesses to GPU-service shared memory go through [`cranos_runtime::card_queue::SharedMemory::enter`]
//! so service death or worker loss never touches freed pages.

mod compute;
mod dma;
mod leave;
mod memory;
mod open;
mod smoke;
mod state;
mod sys_buf;

pub use leave::SharedCardLeaveJob;
pub use open::SharedCardOpenJob;
pub use smoke::run_card_link_smoke;
pub use state::{
    SharedCardState, clear_shared_card_unsupported, is_compute_paused, is_shared_card_unsupported,
    set_compute_paused,
};
pub use sys_buf::GpuSysBuf;
