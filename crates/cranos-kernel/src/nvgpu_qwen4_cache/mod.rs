//! Zero-hash-table per-expert LFU-LRU VRAM slot cache across all 40 Qwen4-35B-A3B layers.
//!
//! Groups layers by `(gate_ty, up_ty, down_ty)` into contiguous zero-waste buckets inside
//! 2 MiB-aligned VRAM slabs. Supports native zero-repack `Q4_K`, `Q5_K`, `Q6_K`, `Q2_K`, and
//! raw `Q8_0` routed experts. Cold experts promote asynchronously over `TURING_DMA_COPY_A (0xC5B5)`
//! straight from the read-only mapped RAM Model Arena with zero CPU `memcpy` and zero stalls.
//!
//! All bucket/slab/slot eviction, shrink, and regrowth state lives in
//! [`cranos_runtime::expert_cache::ExpertCacheDirectory`] so host integration tests verify the
//! exact production code path.

mod build_plan;
mod build_step;
mod promote;
mod resize;
mod state;

pub use build_plan::ExpertCacheBuildJob;
pub use resize::ExpertCacheResizeJob;
pub use state::ExpertVramCache;
