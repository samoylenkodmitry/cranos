use alloc::string::String;

use cranos_runtime::kernel_wregs_gsp_nvbg_vrb_hotpath::write_vr_bench_err_into;

/// Host NVENC channel shared with crop recording (mutually exclusive: benchmark refuses while recording).
pub const BENCH_CHANNEL: usize = 3;

pub(super) const WARMUP_FRAMES: usize = 2;
pub(super) const MEASURED_FRAMES: usize = 10;
pub(super) const TOTAL_FRAMES: usize = WARMUP_FRAMES + MEASURED_FRAMES;

const fn max_bench_frame_bytes() -> usize {
    let mut max_bytes = 0usize;
    let mut i = 0usize;
    while i < PROFILES.len() {
        let b = (PROFILES[i].enc_w as usize) * 4 * (PROFILES[i].enc_h as usize);
        if b > max_bytes {
            max_bytes = b;
        }
        i += 1;
    }
    max_bytes
}

pub(super) const MAX_BENCH_FRAME_BYTES: usize = max_bench_frame_bytes();

#[derive(Clone, Copy)]
pub(super) struct BenchProfileSpec {
    pub(super) id: &'static str,
    pub(super) foveation: &'static str,
    pub(super) eye_w: u32,
    pub(super) eye_h: u32,
    pub(super) enc_w: u32,
    pub(super) enc_h: u32,
    pub(super) bitrate_bps: u32,
}

pub(super) const PROFILES: [BenchProfileSpec; 4] = [
    BenchProfileSpec {
        id: "hevc_high_8",
        foveation: "high",
        eye_w: 1680,
        eye_h: 1760,
        enc_w: 2368,
        enc_h: 1232,
        bitrate_bps: 150_000_000,
    },
    BenchProfileSpec {
        id: "hevc_medium_10",
        foveation: "medium",
        eye_w: 1680,
        eye_h: 1760,
        enc_w: 2688,
        enc_h: 1408,
        bitrate_bps: 200_000_000,
    },
    BenchProfileSpec {
        id: "hevc_panel_medium_10",
        foveation: "medium",
        eye_w: 2064,
        eye_h: 2162,
        enc_w: 3328,
        enc_h: 1728,
        bitrate_bps: 200_000_000,
    },
    BenchProfileSpec {
        id: "hevc_off_8",
        foveation: "off",
        eye_w: 1680,
        eye_h: 1760,
        enc_w: 3360,
        enc_h: 1760,
        bitrate_bps: 200_000_000,
    },
];

pub(super) fn bench_err(prefix: &str, profile_id: Option<&str>, err: &str) -> String {
    let mut out =
        String::with_capacity(prefix.len() + profile_id.map_or(0, str::len) + err.len() + 4);
    write_vr_bench_err_into(&mut out, prefix, profile_id, err);
    out
}
