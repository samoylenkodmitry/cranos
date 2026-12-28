//! Bare-metal Turing (TU106M, `sm_75`) 5-level `MMU VER2` page tables,
//! `TURING_CHANNEL_GPFIFO_A (0xC46F)`, `TURING_DMA_COPY_A (0xC5B5)`,
//! `TURING_COMPUTE_A (0xC5C0)` `QMDV02_03` hardware queue & P0 boost engine.

mod bench;
mod channel;
mod compute;
mod dma;
mod init;
mod mmu;
mod model_fence;
mod qmd;
mod state;
mod turing_3d;

pub use bench::run_bench;
pub use init::{init_compute, teardown};
pub use mmu::nvm_hdr;
pub use qmd::{QmdV203, init_cbuf0_header};
#[expect(
    unused_imports,
    reason = "retained public API from pre-split nvgpu_exec.rs"
)]
pub use state::teardown_shared;
pub use state::{
    ComputeState, LoadedKernels, begin_teardown_shared, install_shared_compute,
    is_compute_boost_active, is_compute_paused, is_compute_ready, is_llm_compute_ready,
    is_shared_compute_lost, is_shared_compute_ready, native_pstate, pause_compute,
    release_shared_weights_window, resume_compute, set_compute_boost, try_attach_shared_compute,
    vas_clients_json, vas_selftest_json, vas_status_json, with_compute,
};
pub use turing_3d::probe_turing_3d;

pub(crate) use compute::bounded_chunk_stats;
pub(crate) use state::shared_bar0;
