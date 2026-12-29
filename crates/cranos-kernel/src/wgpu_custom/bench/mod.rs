// Dry-run `0xC597` pushbuffer encoder and raw `wgpu` vs direct `0xC597` keyframe benchmarks.

mod direct_leg;
mod dry_run;
mod raw_wgpu_leg;

pub use direct_leg::bench_direct_0xc597_keys;
pub use dry_run::{BenchLegStats, set_dry_run_pb_encode, take_dry_run_pb_words};
pub(super) use dry_run::{DRY_RUN_PB_ENCODE, DRY_RUN_PB_WORDS, emit_pass_dry_run_0xc597};
pub use raw_wgpu_leg::bench_raw_wgpu_keys;
