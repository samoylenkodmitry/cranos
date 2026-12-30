// Telemetry counters, global scratch/SLM/pool storage, and status JSON for `wgpu::custom`.

mod pools;
mod scratch;
mod stats;
mod telemetry;

pub(super) use pools::{
    block_ready, recycle_batch_scratch, recycle_byte_scratch, recycle_cmd_vec, recycle_ops_vec,
    recycle_pb_vec, take_batch_scratch, take_byte_scratch, take_cmd_vec, take_ops_vec, take_pb_vec,
};
pub use scratch::reset_gr_fault;
pub(super) use scratch::{GR_FAULTED, acquire_pass_scratch, acquire_slm_area};
pub(super) use stats::{
    GLOBAL_STATS, LAST_RENDER_ERR, record_backdrop_query_denial, record_backdrop_readback_denial,
    record_cross_surface_denial, record_pack_miss,
};
pub use telemetry::{clear_last_render_err, stats_counters, status_json};
#[cfg(feature = "desktop-demo")]
pub use telemetry::{clear_pack_miss_log, shader_pack_telemetry};
