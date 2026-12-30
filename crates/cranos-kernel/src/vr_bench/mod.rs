//! Real hardware RTX NVENC benchmark state machine for CranVR's "Test for recommended settings".
//!
//! Drives the reserved host NVENC co-processor channel (`BENCH_CHANNEL = 3`) sequentially across
//! the canonical foveated and unfoveated stereo HEVC resolutions, measures real microsecond encode
//! latency and bitstream sizes on the physical GPU, and hands the resulting [`BenchmarkReport`]
//! straight to [`cranvr_host_core::recommend::choose`] so CranOS and macOS share one identical
//! recommendation engine.

mod events;
mod profiles;
mod runner;
mod scoring;

pub use profiles::BENCH_CHANNEL;
pub use runner::{BenchOutcome, RecommendBench};
