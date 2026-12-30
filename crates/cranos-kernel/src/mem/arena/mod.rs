mod acquire;
mod reclaim;
mod state;
mod window;

pub use acquire::{acquire_model_arena, reserve_dense_kv, reserve_dense_kv_unzeroed};
pub use reclaim::{
    adopt_pending_leave_job, begin_release_model_arena, is_model_arena_release_pending,
    poll_pending_model_arena_release, release_model_arena,
};
pub(super) use state::{MODEL_ARENA_BASE, MODEL_ARENA_CAP, MODEL_ARENA_USED};
pub(super) use window::in_arena;
pub use window::{
    free_arena_range, model_arena_cap_range, model_weights_window, quarantine_model_weights,
};
