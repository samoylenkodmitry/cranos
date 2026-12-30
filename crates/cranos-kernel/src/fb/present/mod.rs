mod bench;
mod shadow;
#[cfg(feature = "avx2")]
mod simd;
mod telemetry;

pub(crate) use bench::bench_cpu_present_bar1;
pub(crate) use shadow::{
    for_each_cursor_pixel, live_fb_info, mark_live_content_completed, snapshot_shadow_bytes,
    with_shadow_bytes, write_shadow_pixels_no_seq, write_shadow_pixels_strided,
};
#[cfg(feature = "avx2")]
pub(super) use simd::{convert_rgba_row_avx2, stream_u32_row_avx2};
pub use telemetry::{has_avx2, ui_present_stats};
