//! Pure-safe, zero-allocation hot-path helpers for `cranos-kernel`'s GPU 3D/passthrough/arbiter,
//! shader-pack verification, unified audio status, and session-end lifecycle subsystems.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

use crate::audio::{
    AudioConfig,
    gaps::{Cause, Causes, Gap},
    mixer::Source,
    spare_core::Counts as AudioSpareCounts,
};
use crate::gpu_driver_sdk::{
    GPU_DRIVER_ABI_VERSION, GPU_DRIVER_SDK_VERSION, GpuDriverLifecycle, GpuDriverTelemetry,
    GpuSdkProbeSummary, MAX_BAR0_SIZE, MAX_BAR1_SIZE, MAX_COMMAND_RING_ENTRIES,
    MAX_DMA_BUDGET_BYTES, MAX_FIRMWARE_RPC_PAYLOAD, MAX_INFLIGHT_SUBMISSIONS,
    MAX_VRAM_BUDGET_BYTES, RecoveryReport,
};
use crate::openai_sse::{push_json_escape_strict, push_u64_dec};
use crate::pci_passthrough::BarMapping;
use crate::session_end::Goal;

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";
const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";

const SUBC_3D: u32 = 0;
const NVC597_WAIT_FOR_IDLE: u32 = 0x0110;
const NVC597_SET_COLOR_TARGET_A_0: u32 = 0x0800;
const NVC597_SET_COLOR_TARGET_FORMAT_V_A8B8G8R8: u32 = 0x0000_00D5;
const NVC597_SET_COLOR_TARGET_MEMORY_LAYOUT_PITCH: u32 = 1 << 12;
const NVC597_SET_VIEWPORT_SCALE_X_0: u32 = 0x0A00;
const NVC597_SET_VIEWPORT_OFFSET_X_0: u32 = 0x0A0C;
const NVC597_SET_VIEWPORT_CLIP_HORIZONTAL_0: u32 = 0x0C00;
const NVC597_SET_COLOR_CLEAR_VALUE_0: u32 = 0x0D80;
const NVC597_SET_SCISSOR_ENABLE_0: u32 = 0x0E00;
const NVC597_SET_SURFACE_CLIP_HORIZONTAL: u32 = 0x0FF4;
const NVC597_SET_CLEAR_SURFACE_CONTROL: u32 = 0x10F8;
const NVC597_FLUSH_PENDING_WRITES: u32 = 0x1144;
const NVC597_SET_CT_SELECT: u32 = 0x121C;
const NVC597_SET_DEPTH_TEST: u32 = 0x12CC;
const NVC597_SET_DEPTH_WRITE: u32 = 0x12E8;
const NVC597_SET_BLEND_COLOR_SOURCE_COEFF: u32 = 0x1344;
const NVC597_SET_BLEND_0: u32 = 0x1360;
const NVC597_SET_ANTI_ALIAS: u32 = 0x15D0;
const NVC597_CLEAR_SURFACE: u32 = 0x19D0;
const OGL_SRC_ALPHA: u32 = 0x4302;
const OGL_ONE_MINUS_SRC_ALPHA: u32 = 0x4303;

#[inline]
fn push_bool(out: &mut String, v: bool) {
    out.push_str(if v { "true" } else { "false" });
}

#[inline]
fn push_i64_dec(out: &mut String, val: i64) {
    if val < 0 {
        out.push('-');
        push_u64_dec(out, val.unsigned_abs());
    } else {
        push_u64_dec(out, val as u64);
    }
}

#[inline]
fn push_opt_u64(out: &mut String, val: Option<u64>) {
    match val {
        Some(v) => push_u64_dec(out, v),
        None => out.push_str("null"),
    }
}

#[inline]
fn push_opt_i64(out: &mut String, val: Option<i64>) {
    match val {
        Some(v) => push_i64_dec(out, v),
        None => out.push_str("null"),
    }
}

#[inline]
fn push_hex_u8_lower(out: &mut String, v: u8) {
    let seq = [HEX_LOWER[(v >> 4) as usize], HEX_LOWER[(v & 0x0F) as usize]];
    if let Ok(s) = core::str::from_utf8(&seq) {
        out.push_str(s);
    }
}

#[inline]
fn push_hex_u16_upper(out: &mut String, v: u16) {
    let seq = [
        HEX_UPPER[((v >> 12) & 0x0F) as usize],
        HEX_UPPER[((v >> 8) & 0x0F) as usize],
        HEX_UPPER[((v >> 4) & 0x0F) as usize],
        HEX_UPPER[(v & 0x0F) as usize],
    ];
    if let Ok(s) = core::str::from_utf8(&seq) {
        out.push_str(s);
    }
}

#[inline]
fn push_hex_u64_prefixed(out: &mut String, mut v: u64) {
    out.push_str("0x");
    if v == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 16];
    let mut i = buf.len();
    while v > 0 {
        i -= 1;
        buf[i] = HEX_LOWER[(v & 0x0F) as usize];
        v >>= 4;
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

#[inline]
fn push_hex_u64_padded16(out: &mut String, v: u64) {
    let mut buf = [0u8; 18];
    buf[0] = b'0';
    buf[1] = b'x';
    for idx in 0..16 {
        let shift = (15 - idx) * 4;
        buf[2 + idx] = HEX_LOWER[((v >> shift) & 0x0F) as usize];
    }
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

#[inline]
fn push_rgba_array(out: &mut String, rgba: [u8; 4]) {
    out.push('[');
    push_u64_dec(out, u64::from(rgba[0]));
    out.push(',');
    push_u64_dec(out, u64::from(rgba[1]));
    out.push(',');
    push_u64_dec(out, u64::from(rgba[2]));
    out.push(',');
    push_u64_dec(out, u64::from(rgba[3]));
    out.push(']');
}

// ============================================================================
// 1. VRAM Arbiter Status JSON (`/gpu/vram_arbiter`)
// ============================================================================

/// Borrowed snapshot of bare-metal VRAM arbitration state for zero-allocation JSON streaming.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramArbiterStatusView<'a> {
    /// Active pool mode (`"llm_loaded"` or `"desktop_only"`).
    pub mode: &'a str,
    /// Whether an LLM model is resident.
    pub llm_loaded: bool,
    /// Whether the LLM is executing on GPU or hybrid GPU.
    pub gpu_attached: bool,
    /// Active inference backend label (`"none"`, `"cpu"`, `"gpu"`, `"hybrid"`).
    pub backend: &'a str,
    /// Resolved startup GPU policy string.
    pub startup_policy: &'a str,
    /// Live physical GPU owner string.
    pub gpu_owner: &'a str,
    /// Whether an LLM compute dispatch currently holds the engine.
    pub llm_compute_busy: bool,
    /// Active scanout width in pixels.
    pub scanout_width: u32,
    /// Active scanout height in pixels.
    pub scanout_height: u32,
    /// Number of connected displays.
    pub display_count: u32,
    /// Resolution-scaled UI VRAM reservation in MiB.
    pub ui_reserve_mib: u64,
    /// Remaining model VRAM budget in MiB.
    pub model_budget_mib: u64,
    /// Remaining KV-cache VRAM budget in MiB.
    pub kv_budget_mib: u64,
    /// Active interactive chunk deadline in microseconds.
    pub chunk_deadline_us: u64,
    /// Whether compositor/input activity is currently active.
    pub compositor_active: bool,
    /// Exponentially smoothed measured GPU latency per token in microseconds.
    pub measured_us_per_token: u64,
    /// Total inference chunks planned.
    pub chunks_planned: u64,
    /// Inference chunks clamped for compositor responsiveness.
    pub chunks_clamped: u64,
    /// End of GOP scanout region in KiB.
    pub gop_end_kib: u64,
    /// GPU virtual address of transient GOP scratch.
    pub gop_scratch_va: u64,
    /// Size of transient GOP scratch in KiB.
    pub gop_scratch_kib: u64,
    /// Bytes currently bumped in GOP scratch in KiB.
    pub gop_scratch_used_kib: u64,
    /// Persistent UI VRAM pool capacity in KiB.
    pub ui_pool_kib: u64,
    /// Persistent UI VRAM pool live bytes in KiB.
    pub ui_pool_live_kib: u64,
    /// Persistent UI VRAM pool pending retirement bytes in KiB.
    pub ui_pool_pending_retire_kib: u64,
    /// Persistent UI VRAM pool free bytes in KiB.
    pub ui_pool_free_kib: u64,
    /// Number of free fragments in the persistent UI VRAM pool.
    pub ui_pool_fragments: usize,
    /// Base offset of GPU page-table VRAM reservation in KiB.
    pub pt_vram_base_kib: u64,
    /// Base offset of main compute/LLM VRAM arena in KiB.
    pub arena_base_kib: u64,
    /// Optional extra UI pool subtracted from the LLM arena in MiB.
    pub opt_in_ui_pool_mib: u32,
    /// Bytes allocated by UI from the main arena in KiB.
    pub arena_ui_used_kib: u64,
    /// Free bytes remaining in the main compute arena in MiB.
    pub arena_free_mib: u64,
    /// Count of UI GPU submissions deferred while LLM compute was busy.
    pub yields_during_llm: u64,
}

/// Streams `/gpu/vram_arbiter` JSON directly into `out`, matching `vram_arbiter::status_json`
/// byte-for-byte with zero intermediate heap allocations.
pub fn write_vram_arbiter_status_json_into(out: &mut String, v: &VramArbiterStatusView<'_>) {
    out.push_str("{\"mode\":\"");
    push_json_escape_strict(out, v.mode);
    out.push_str("\",\"llm_loaded\":");
    push_bool(out, v.llm_loaded);
    out.push_str(",\"gpu_attached\":");
    push_bool(out, v.gpu_attached);
    out.push_str(",\"backend\":\"");
    push_json_escape_strict(out, v.backend);
    out.push_str("\",\"startup_policy\":\"");
    push_json_escape_strict(out, v.startup_policy);
    out.push_str("\",\"gpu_owner\":\"");
    push_json_escape_strict(out, v.gpu_owner);
    out.push_str("\",\"llm_compute_busy\":");
    push_bool(out, v.llm_compute_busy);
    out.push_str(",\"scanout_res\":\"");
    push_u64_dec(out, u64::from(v.scanout_width));
    out.push('x');
    push_u64_dec(out, u64::from(v.scanout_height));
    out.push_str("\",\"display_count\":");
    push_u64_dec(out, u64::from(v.display_count));
    out.push_str(",\"ui_reserve_mib\":");
    push_u64_dec(out, v.ui_reserve_mib);
    out.push_str(",\"model_budget_mib\":");
    push_u64_dec(out, v.model_budget_mib);
    out.push_str(",\"kv_budget_mib\":");
    push_u64_dec(out, v.kv_budget_mib);
    out.push_str(",\"chunk_deadline_us\":");
    push_u64_dec(out, v.chunk_deadline_us);
    out.push_str(",\"compositor_active\":");
    push_bool(out, v.compositor_active);
    out.push_str(",\"measured_us_per_token\":");
    push_u64_dec(out, v.measured_us_per_token);
    out.push_str(",\"chunks_planned\":");
    push_u64_dec(out, v.chunks_planned);
    out.push_str(",\"chunks_clamped\":");
    push_u64_dec(out, v.chunks_clamped);
    out.push_str(",\"gop_end_kib\":");
    push_u64_dec(out, v.gop_end_kib);
    out.push_str(",\"gop_scratch_va\":\"");
    push_hex_u64_prefixed(out, v.gop_scratch_va);
    out.push_str("\",\"gop_scratch_kib\":");
    push_u64_dec(out, v.gop_scratch_kib);
    out.push_str(",\"gop_scratch_used_kib\":");
    push_u64_dec(out, v.gop_scratch_used_kib);
    out.push_str(",\"ui_pool_kib\":");
    push_u64_dec(out, v.ui_pool_kib);
    out.push_str(",\"ui_pool_live_kib\":");
    push_u64_dec(out, v.ui_pool_live_kib);
    out.push_str(",\"ui_pool_pending_retire_kib\":");
    push_u64_dec(out, v.ui_pool_pending_retire_kib);
    out.push_str(",\"ui_pool_free_kib\":");
    push_u64_dec(out, v.ui_pool_free_kib);
    out.push_str(",\"ui_pool_fragments\":");
    push_u64_dec(out, v.ui_pool_fragments as u64);
    out.push_str(",\"pt_vram_base_kib\":");
    push_u64_dec(out, v.pt_vram_base_kib);
    out.push_str(",\"arena_base_kib\":");
    push_u64_dec(out, v.arena_base_kib);
    out.push_str(",\"opt_in_ui_pool_mib\":");
    push_u64_dec(out, u64::from(v.opt_in_ui_pool_mib));
    out.push_str(",\"arena_ui_used_kib\":");
    push_u64_dec(out, v.arena_ui_used_kib);
    out.push_str(",\"arena_free_mib\":");
    push_u64_dec(out, v.arena_free_mib);
    out.push_str(",\"yields_during_llm\":");
    push_u64_dec(out, v.yields_during_llm);
    out.push_str("}\n");
}

// ============================================================================
// 2. Turing 0xC597 3D Pushbuffer Stack Encoding & Probe JSON (`nvgpu_3d.rs`)
// ============================================================================

/// Encodes one NVIDIA Turing `INCR` pushbuffer method header word.
#[inline]
pub const fn turing_nvm_hdr(subc: u32, mthd: u32, count: u32) -> u32 {
    (2u32 << 28) | (count << 16) | (subc << 13) | (mthd >> 2)
}

/// Minimal Turing `0xC597` graphics pipeline state descriptor for stack pushbuffer encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TuringPipelineDesc {
    /// Viewport & scissor width in pixels.
    pub width: u32,
    /// Viewport & scissor height in pixels.
    pub height: u32,
    /// Enable ROP alpha blending.
    pub alpha_blend: bool,
    /// Enable depth testing.
    pub depth_test: bool,
    /// Enable depth writes.
    pub depth_write: bool,
    /// Hardware MSAA mode bits (`0` = 1x1).
    pub msaa_mode: u32,
}

/// Encodes baseline Turing `0xC597` viewport, scissor, depth, blend, and MSAA pushbuffer words
/// directly into caller-owned slice `out` with zero heap allocations.
pub fn encode_turing_pipeline_state_into(
    desc: TuringPipelineDesc,
    out: &mut [u32],
) -> Option<usize> {
    let need = if desc.alpha_blend { 26 } else { 23 };
    if out.len() < need {
        return None;
    }
    let half_w = (desc.width as f32) * 0.5;
    let half_h = (desc.height as f32) * 0.5;
    let wi = desc.width & 0xFFFF;
    let hi = desc.height & 0xFFFF;
    let base = [
        turing_nvm_hdr(SUBC_3D, NVC597_SET_VIEWPORT_SCALE_X_0, 3),
        half_w.to_bits(),
        (-half_h).to_bits(),
        1.0f32.to_bits(),
        turing_nvm_hdr(SUBC_3D, NVC597_SET_VIEWPORT_OFFSET_X_0, 3),
        half_w.to_bits(),
        half_h.to_bits(),
        0.0f32.to_bits(),
        turing_nvm_hdr(SUBC_3D, NVC597_SET_VIEWPORT_CLIP_HORIZONTAL_0, 2),
        wi << 16,
        hi << 16,
        turing_nvm_hdr(SUBC_3D, NVC597_SET_SCISSOR_ENABLE_0, 3),
        1,
        desc.width << 16,
        desc.height << 16,
        turing_nvm_hdr(SUBC_3D, NVC597_SET_DEPTH_TEST, 1),
        u32::from(desc.depth_test),
        turing_nvm_hdr(SUBC_3D, NVC597_SET_DEPTH_WRITE, 1),
        u32::from(desc.depth_write),
        turing_nvm_hdr(SUBC_3D, NVC597_SET_BLEND_0, 1),
        u32::from(desc.alpha_blend),
        turing_nvm_hdr(SUBC_3D, NVC597_SET_ANTI_ALIAS, 1),
        desc.msaa_mode & 0xF,
    ];
    out[..23].copy_from_slice(&base);
    if desc.alpha_blend {
        out[23] = turing_nvm_hdr(SUBC_3D, NVC597_SET_BLEND_COLOR_SOURCE_COEFF, 2);
        out[24] = OGL_SRC_ALPHA;
        out[25] = OGL_ONE_MINUS_SRC_ALPHA;
    }
    Some(need)
}

/// Parameters for encoding one Turing `0xC597` pitch-linear `RGBA8` `CLEAR_SURFACE` pushbuffer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TuringClearPitchDesc {
    /// Destination VRAM virtual address.
    pub dst_va: u64,
    /// Target width in pixels.
    pub width: u32,
    /// Target height in pixels.
    pub height: u32,
    /// Pitch stride in bytes.
    pub pitch_bytes: u32,
    /// Normalized RGBA clear color.
    pub rgba: [f32; 4],
}

/// Encodes optional `extra_setup` plus Turing `0xC597` pitch-linear `RGBA8` color-target bind,
/// `CLEAR_SURFACE`, `FLUSH_PENDING_WRITES`, and `WAIT_FOR_IDLE` words directly into `out` with
/// zero heap allocations.
pub fn encode_turing_clear_color_pitch_into(
    desc: TuringClearPitchDesc,
    extra_setup: &[u32],
    out: &mut [u32],
) -> Option<usize> {
    let total = extra_setup.len().checked_add(28)?;
    if out.len() < total {
        return None;
    }
    let mut off = extra_setup.len();
    out[..off].copy_from_slice(extra_setup);
    let tail = [
        turing_nvm_hdr(SUBC_3D, NVC597_SET_SURFACE_CLIP_HORIZONTAL, 2),
        (desc.width & 0xFFFF) << 16,
        (desc.height & 0xFFFF) << 16,
        turing_nvm_hdr(SUBC_3D, NVC597_SET_COLOR_TARGET_A_0, 9),
        (desc.dst_va >> 32) as u32,
        desc.dst_va as u32,
        desc.pitch_bytes,
        desc.height,
        NVC597_SET_COLOR_TARGET_FORMAT_V_A8B8G8R8,
        NVC597_SET_COLOR_TARGET_MEMORY_LAYOUT_PITCH,
        1,
        0,
        0,
        turing_nvm_hdr(SUBC_3D, NVC597_SET_CT_SELECT, 1),
        1,
        turing_nvm_hdr(SUBC_3D, NVC597_SET_CLEAR_SURFACE_CONTROL, 1),
        0,
        turing_nvm_hdr(SUBC_3D, NVC597_SET_COLOR_CLEAR_VALUE_0, 4),
        desc.rgba[0].to_bits(),
        desc.rgba[1].to_bits(),
        desc.rgba[2].to_bits(),
        desc.rgba[3].to_bits(),
        turing_nvm_hdr(SUBC_3D, NVC597_CLEAR_SURFACE, 1),
        (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5),
        turing_nvm_hdr(SUBC_3D, NVC597_FLUSH_PENDING_WRITES, 1),
        0,
        turing_nvm_hdr(SUBC_3D, NVC597_WAIT_FOR_IDLE, 1),
        0,
    ];
    out[off..off + tail.len()].copy_from_slice(&tail);
    off += tail.len();
    Some(off)
}

/// Encodes a 128-byte Turing SPH header followed by 128-byte-zero-padded `sm_75` SASS bytes into
/// caller-owned buffer `out` with zero heap allocations. Returns `None` when `out` is too small.
pub fn encode_shader_stage_blob_into(
    hdr: &[u32; 32],
    code: &[u8],
    out: &mut [u8],
) -> Option<usize> {
    let padded_code = code.len().checked_add(127)? & !127;
    let total = 128usize.checked_add(padded_code)?;
    if out.len() < total {
        return None;
    }
    for (i, w) in hdr.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    out[128..128 + code.len()].copy_from_slice(code);
    out[128 + code.len()..total].fill(0);
    Some(total)
}

/// Telemetry view for `nvgpu_3d::run_clear_and_tex_probe` JSON formatting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClearProbeView {
    /// Whether all readback pixels matched `want_rgba`.
    pub ok: bool,
    /// Render target width.
    pub width: u32,
    /// Render target height.
    pub height: u32,
    /// Completed hardware semaphore sequence.
    pub sem: u32,
    /// First readback pixel `[r, g, b, a]`.
    pub first_rgba: [u8; 4],
    /// Expected pixel `[r, g, b, a]`.
    pub want_rgba: [u8; 4],
    /// Number of mismatched pixels.
    pub mismatches: usize,
}

/// Streams `nvgpu_3d::run_clear_and_tex_probe` JSON directly into `out`.
pub fn write_nvgpu_3d_clear_probe_json_into(out: &mut String, v: &ClearProbeView) {
    out.push_str("{\"ok\":");
    push_bool(out, v.ok);
    out.push_str(",\"class\":\"0xC597\",\"size\":\"");
    push_u64_dec(out, u64::from(v.width));
    out.push('x');
    push_u64_dec(out, u64::from(v.height));
    out.push_str("\",\"tic_entries\":2,\"tsc_entries\":2,\"sem\":");
    push_u64_dec(out, u64::from(v.sem));
    out.push_str(",\"first_rgba\":");
    push_rgba_array(out, v.first_rgba);
    out.push_str(",\"want_rgba\":");
    push_rgba_array(out, v.want_rgba);
    out.push_str(",\"mismatches\":");
    push_u64_dec(out, v.mismatches as u64);
    out.push_str(",\"llm_vram_mib\":0}\n");
}

/// Telemetry view for `nvgpu_3d::run_triangle_probe` JSON formatting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TriangleProbeView {
    /// Overall probe pass status.
    pub ok: bool,
    /// Render target width.
    pub width: u32,
    /// Render target height.
    pub height: u32,
    /// Semaphore sequence for the `gl_VertexIndex` pass.
    pub sem_vid: u32,
    /// Semaphore sequence for the VB+UBO pass.
    pub sem_vb_ubo: u32,
    /// Count of shaded pixels differing from background.
    pub shaded_px: usize,
    /// Pixel diffs between pass 1 and pass 2.
    pub vb_ubo_diffs: usize,
    /// Sampled corner pixel.
    pub corner: [u8; 4],
    /// Sampled center pixel.
    pub center: [u8; 4],
    /// Sampled red-vertex pixel.
    pub near_r: [u8; 4],
    /// Sampled green-vertex pixel.
    pub near_g: [u8; 4],
    /// Sampled blue-vertex pixel.
    pub near_b: [u8; 4],
}

/// Streams `nvgpu_3d::run_triangle_probe` JSON directly into `out`.
pub fn write_nvgpu_3d_triangle_probe_json_into(out: &mut String, v: &TriangleProbeView) {
    out.push_str("{\"ok\":");
    push_bool(out, v.ok);
    out.push_str(",\"class\":\"0xC597\",\"compiler\":\"mesa-nak-26.0.1\",\"sm\":75,\"size\":\"");
    push_u64_dec(out, u64::from(v.width));
    out.push('x');
    push_u64_dec(out, u64::from(v.height));
    out.push_str("\",\"sem_vid\":");
    push_u64_dec(out, u64::from(v.sem_vid));
    out.push_str(",\"sem_vb_ubo\":");
    push_u64_dec(out, u64::from(v.sem_vb_ubo));
    out.push_str(",\"shaded_px\":");
    push_u64_dec(out, v.shaded_px as u64);
    out.push_str(",\"vb_ubo_diffs\":");
    push_u64_dec(out, v.vb_ubo_diffs as u64);
    out.push_str(",\"corner\":");
    push_rgba_array(out, v.corner);
    out.push_str(",\"center\":");
    push_rgba_array(out, v.center);
    out.push_str(",\"near_r\":");
    push_rgba_array(out, v.near_r);
    out.push_str(",\"near_g\":");
    push_rgba_array(out, v.near_g);
    out.push_str(",\"near_b\":");
    push_rgba_array(out, v.near_b);
    out.push_str(",\"llm_vram_mib\":0}\n");
}

/// Telemetry view for `nvgpu_3d::run_cranpose_wgsl_probe` JSON formatting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WgslProbeView {
    /// Overall probe pass status.
    pub ok: bool,
    /// Completed hardware semaphore sequence.
    pub sem: u32,
    /// Opaque pixel count.
    pub opaque_px: usize,
    /// Fully masked transparent pixel count.
    pub masked_px: usize,
    /// Top-left corner pixel.
    pub corner_tl: [u8; 4],
    /// Bottom-right corner pixel.
    pub corner_br: [u8; 4],
    /// Sampled left-half pixel.
    pub left: [u8; 4],
    /// Sampled right-half pixel.
    pub right: [u8; 4],
}

/// Streams `nvgpu_3d::run_cranpose_wgsl_probe` JSON directly into `out`.
pub fn write_nvgpu_3d_wgsl_probe_json_into(out: &mut String, v: &WgslProbeView) {
    out.push_str("{\"ok\":");
    push_bool(out, v.ok);
    out.push_str(
        ",\"shader\":\"cranpose/rounded_alpha_mask.wgsl\",\"indexed\":true,\"txq_and_bindless_tmu\":true,\"sem\":",
    );
    push_u64_dec(out, u64::from(v.sem));
    out.push_str(",\"opaque_px\":");
    push_u64_dec(out, v.opaque_px as u64);
    out.push_str(",\"masked_px\":");
    push_u64_dec(out, v.masked_px as u64);
    out.push_str(",\"corner_tl\":");
    push_rgba_array(out, v.corner_tl);
    out.push_str(",\"corner_br\":");
    push_rgba_array(out, v.corner_br);
    out.push_str(",\"left\":");
    push_rgba_array(out, v.left);
    out.push_str(",\"right\":");
    push_rgba_array(out, v.right);
    out.push_str(",\"llm_vram_mib\":0}\n");
}

// ============================================================================
// 3. Ring-3 GPU Driver SDK Status / Probe / Reset JSON (`gpu_driver_sdk.rs`)
// ============================================================================

/// Borrowed PCI display controller row for `/drivers/gpu/status` JSON streaming.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciDisplayControllerView<'a> {
    /// PCI bus number.
    pub bus: u8,
    /// PCI device number.
    pub dev: u8,
    /// PCI function number.
    pub func: u8,
    /// PCI vendor ID.
    pub vendor_id: u16,
    /// PCI device ID.
    pub device_id: u16,
    /// PCI subclass code.
    pub subclass: u8,
    /// Human-readable PCI class name.
    pub class_name: &'a str,
}

/// Borrowed Ring-3 GPU SDK receipt row for `/drivers/gpu/status` JSON streaming.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuReceiptView<'a> {
    /// Monotonic receipt sequence ID.
    pub id: u64,
    /// Driver lifecycle state name.
    pub lifecycle: &'a str,
    /// Receipt action label.
    pub action: &'a str,
    /// Diagnostic detail text.
    pub detail: &'a str,
}

/// Borrowed snapshot of Ring-3 GPU driver SDK state for zero-allocation JSON streaming.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuDriverSdkStatusView {
    /// Whether IOMMU hardware is present.
    pub iommu_hw_present: bool,
    /// Whether PCI isolation is available.
    pub iommu_pci_isolatable: bool,
    /// Whether a driver IOMMU domain is active.
    pub iommu_driver_domain_active: bool,
    /// Current driver lifecycle state.
    pub lifecycle: GpuDriverLifecycle,
    /// Live driver telemetry snapshot, when started.
    pub telemetry: Option<GpuDriverTelemetry>,
    /// Number of completed adversarial probe runs.
    pub probe_runs: u64,
    /// Most recent adversarial probe summary, if any.
    pub last_probe: Option<GpuSdkProbeSummary>,
    /// Number of completed operator reset runs.
    pub reset_runs: u64,
    /// FLR reset count from the last reset.
    pub last_reset_flr: u64,
    /// IOMMU TLB flushes from the last reset.
    pub last_reset_tlb_flushes: u64,
}

fn write_gpu_probe_summary_json_into(out: &mut String, s: GpuSdkProbeSummary) {
    out.push_str("{\"adversarial_probes\":");
    push_u64_dec(out, s.adversarial_probes);
    out.push_str(",\"fault_recovery_cycles\":");
    push_u64_dec(out, s.fault_recovery_cycles);
    out.push_str(",\"flr_resets\":");
    push_u64_dec(out, s.flr_resets);
    out.push_str(",\"iommu_tlb_flushes\":");
    push_u64_dec(out, s.iommu_tlb_flushes);
    out.push_str(",\"leaked_dma_bytes\":");
    push_u64_dec(out, s.leaked_dma_bytes);
    out.push_str(",\"leaked_handles\":");
    push_u64_dec(out, s.leaked_handles as u64);
    out.push_str(",\"leaked_vram_bytes\":");
    push_u64_dec(out, s.leaked_vram_bytes);
    out.push_str(",\"post_recovery_commands_completed\":");
    push_u64_dec(out, s.post_recovery_commands_completed);
    out.push_str(",\"unauthorized_blocked\":");
    push_u64_dec(out, s.unauthorized_blocked);
    out.push_str(",\"unauthorized_succeeded\":");
    push_u64_dec(out, s.unauthorized_succeeded);
    out.push('}');
}

fn write_gpu_telemetry_json_into(out: &mut String, t: GpuDriverTelemetry) {
    out.push_str("{\"active_allocations\":");
    push_u64_dec(out, t.active_allocations as u64);
    out.push_str(",\"active_doorbells\":");
    push_u64_dec(out, t.active_doorbells as u64);
    out.push_str(",\"active_grants\":");
    push_u64_dec(out, t.active_grants as u64);
    out.push_str(",\"bar_denied\":");
    push_u64_dec(out, t.bar_denied);
    out.push_str(",\"bar_reads\":");
    push_u64_dec(out, t.bar_reads);
    out.push_str(",\"bar_writes\":");
    push_u64_dec(out, t.bar_writes);
    out.push_str(",\"commands_cancelled\":");
    push_u64_dec(out, t.commands_cancelled);
    out.push_str(",\"commands_completed\":");
    push_u64_dec(out, t.commands_completed);
    out.push_str(",\"commands_submitted\":");
    push_u64_dec(out, t.commands_submitted);
    out.push_str(",\"current_dma_bytes\":");
    push_u64_dec(out, t.current_dma_bytes);
    out.push_str(",\"current_vram_bytes\":");
    push_u64_dec(out, t.current_vram_bytes);
    out.push_str(",\"fault_count\":");
    push_u64_dec(out, t.fault_count);
    out.push_str(",\"flr_resets\":");
    push_u64_dec(out, t.flr_resets);
    out.push_str(",\"inflight_fences\":");
    push_u64_dec(out, t.inflight_fences as u64);
    out.push_str(",\"iommu_tlb_flushes\":");
    push_u64_dec(out, t.iommu_tlb_flushes);
    out.push_str(",\"rpc_completed\":");
    push_u64_dec(out, t.rpc_completed);
    out.push_str(",\"rpc_sent\":");
    push_u64_dec(out, t.rpc_sent);
    out.push_str(",\"successful_recoveries\":");
    push_u64_dec(out, t.successful_recoveries);
    out.push_str(",\"total_unauthorized_denied\":");
    push_u64_dec(out, t.total_unauthorized_denied);
    out.push('}');
}

/// Streams `GET /drivers/gpu/status` JSON directly into `out` in alphabetical key order matching
/// `serde_json::json!` byte-for-byte with zero intermediate heap allocations.
pub fn write_gpu_driver_sdk_status_json_into<'a, G, R>(
    out: &mut String,
    v: &GpuDriverSdkStatusView,
    gpus: G,
    receipts: R,
) where
    G: IntoIterator<Item = PciDisplayControllerView<'a>>,
    R: IntoIterator<Item = GpuReceiptView<'a>>,
{
    out.push_str("{\"abi_version\":\"");
    push_hex_u64_padded16(out, GPU_DRIVER_ABI_VERSION);
    out.push_str("\",\"bounds\":{\"max_bar0_size\":");
    push_u64_dec(out, MAX_BAR0_SIZE);
    out.push_str(",\"max_bar1_size\":");
    push_u64_dec(out, MAX_BAR1_SIZE);
    out.push_str(",\"max_dma_budget_bytes\":");
    push_u64_dec(out, MAX_DMA_BUDGET_BYTES);
    out.push_str(",\"max_inflight_submissions\":");
    push_u64_dec(out, MAX_INFLIGHT_SUBMISSIONS as u64);
    out.push_str(",\"max_ring_entries\":");
    push_u64_dec(out, MAX_COMMAND_RING_ENTRIES as u64);
    out.push_str(",\"max_rpc_payload_bytes\":");
    push_u64_dec(out, MAX_FIRMWARE_RPC_PAYLOAD as u64);
    out.push_str(",\"max_vram_budget_bytes\":");
    push_u64_dec(out, MAX_VRAM_BUDGET_BYTES);
    out.push_str("},\"iommu_driver_domain_active\":");
    push_bool(out, v.iommu_driver_domain_active);
    out.push_str(",\"iommu_hw_present\":");
    push_bool(out, v.iommu_hw_present);
    out.push_str(",\"iommu_pci_isolatable\":");
    push_bool(out, v.iommu_pci_isolatable);
    out.push_str(",\"lifecycle\":\"");
    out.push_str(v.lifecycle.as_str());
    out.push_str("\",\"mediated_ring3_only\":true,\"ok\":true,\"pci_display_controllers\":[");
    for (i, d) in gpus.into_iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"bdf\":\"");
        push_hex_u8_lower(out, d.bus);
        out.push(':');
        push_hex_u8_lower(out, d.dev);
        out.push('.');
        let func_lo = d.func & 0x0F;
        if d.func >= 16 {
            push_hex_u8_lower(out, d.func);
        } else {
            out.push(HEX_LOWER[func_lo as usize] as char);
        }
        out.push_str("\",\"bus\":");
        push_u64_dec(out, u64::from(d.bus));
        out.push_str(",\"class_name\":\"");
        push_json_escape_strict(out, d.class_name);
        out.push_str("\",\"dev\":");
        push_u64_dec(out, u64::from(d.dev));
        out.push_str(",\"device_id\":");
        push_u64_dec(out, u64::from(d.device_id));
        out.push_str(",\"func\":");
        push_u64_dec(out, u64::from(d.func));
        out.push_str(",\"subclass\":");
        push_u64_dec(out, u64::from(d.subclass));
        out.push_str(",\"vendor_id\":");
        push_u64_dec(out, u64::from(d.vendor_id));
        out.push('}');
    }
    out.push_str("],\"probe\":{\"last\":");
    match v.last_probe {
        Some(s) => write_gpu_probe_summary_json_into(out, s),
        None => out.push_str("null"),
    }
    out.push_str(",\"runs\":");
    push_u64_dec(out, v.probe_runs);
    out.push_str("},\"recent_receipts\":[");
    for (i, r) in receipts.into_iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"action\":\"");
        push_json_escape_strict(out, r.action);
        out.push_str("\",\"detail\":\"");
        push_json_escape_strict(out, r.detail);
        out.push_str("\",\"id\":");
        push_u64_dec(out, r.id);
        out.push_str(",\"lifecycle\":\"");
        push_json_escape_strict(out, r.lifecycle);
        out.push_str("\"}");
    }
    out.push_str("],\"reset\":{\"flr_count\":");
    push_u64_dec(out, v.last_reset_flr);
    out.push_str(",\"iommu_tlb_flushes\":");
    push_u64_dec(out, v.last_reset_tlb_flushes);
    out.push_str(",\"runs\":");
    push_u64_dec(out, v.reset_runs);
    out.push_str("},\"sdk_version\":");
    push_u64_dec(out, u64::from(GPU_DRIVER_SDK_VERSION));
    out.push_str(",\"telemetry\":");
    match v.telemetry {
        Some(t) => write_gpu_telemetry_json_into(out, t),
        None => out.push_str("null"),
    }
    out.push_str("}\n");
}

/// Streams `POST /drivers/gpu/probe` JSON directly into `out` with zero intermediate allocations.
pub fn write_gpu_driver_sdk_probe_json_into(
    out: &mut String,
    probe_runs: u64,
    summary: GpuSdkProbeSummary,
) {
    out.push_str("{\"ok\":true,\"probe_runs\":");
    push_u64_dec(out, probe_runs);
    out.push_str(",\"sdk_version\":");
    push_u64_dec(out, u64::from(GPU_DRIVER_SDK_VERSION));
    out.push_str(",\"summary\":");
    write_gpu_probe_summary_json_into(out, summary);
    out.push_str("}\n");
}

/// Streams `POST /drivers/gpu/reset` JSON directly into `out` with zero intermediate allocations.
pub fn write_gpu_driver_sdk_reset_json_into(
    out: &mut String,
    reset_runs: u64,
    lifecycle: GpuDriverLifecycle,
    report: &RecoveryReport,
) {
    out.push_str("{\"cancelled_fences\":");
    push_u64_dec(out, report.cancelled_fences as u64);
    out.push_str(",\"cancelled_rpcs\":");
    push_u64_dec(out, report.cancelled_rpcs as u64);
    out.push_str(",\"flr_count\":");
    push_u64_dec(out, report.flr_count);
    out.push_str(",\"iommu_tlb_flushes\":");
    push_u64_dec(out, report.iommu_tlb_flushes);
    out.push_str(",\"leaked_dma_bytes\":");
    push_u64_dec(out, report.leaked_dma_bytes);
    out.push_str(",\"leaked_handles\":");
    push_u64_dec(out, report.leaked_handles as u64);
    out.push_str(",\"leaked_vram_bytes\":");
    push_u64_dec(out, report.leaked_vram_bytes);
    out.push_str(",\"lifecycle\":\"");
    out.push_str(lifecycle.as_str());
    out.push_str("\",\"new_doorbell\":");
    push_u64_dec(out, report.new_doorbell.0);
    out.push_str(",\"new_epoch\":");
    push_u64_dec(out, u64::from(report.new_token.epoch()));
    out.push_str(",\"ok\":true,\"reclaimed_vram_bytes\":");
    push_u64_dec(out, report.reclaimed_vram_bytes);
    out.push_str(",\"reset_runs\":");
    push_u64_dec(out, reset_runs);
    out.push_str(",\"sdk_version\":");
    push_u64_dec(out, u64::from(GPU_DRIVER_SDK_VERSION));
    out.push_str(",\"unmapped_dma_bytes\":");
    push_u64_dec(out, report.unmapped_dma_bytes);
    out.push_str("}\n");
}

// ============================================================================
// 4. Shader Pack Store Verification JSON (`shader_pack_store.rs`)
// ============================================================================

/// Summary of an optional `/EFI/cranos/SHADERS.CRNP` header on ESP.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EspCrnpPackView {
    /// CRNP pack header version (`1` or `2`).
    pub version: u32,
    /// Target NVIDIA SM architecture (e.g. `75`).
    pub sm: u32,
    /// Entry count in the pack.
    pub entries: u32,
    /// Pinned compiler ID recorded in CRNP v2 header.
    pub compiler_id: u64,
    /// Whether the header matches the kernel's pinned compiler ID.
    pub pin_aligned: bool,
}

/// Streams `shader_pack_store::verify_self_check_json` directly into `out`, matching the legacy
/// response byte-for-byte with zero intermediate heap allocations.
pub fn write_shader_verify_json_into(
    out: &mut String,
    esp_banks_present: usize,
    esp_banks_valid: usize,
    esp_pack: Option<EspCrnpPackView>,
    store_json: &str,
) {
    out.push_str(
        "{\"ok\":true,\"reproducibility_self_check\":true,\"rollback_self_check\":true,\"multi_sm_isolation\":true,\"esp_banks_present\":",
    );
    push_u64_dec(out, esp_banks_present as u64);
    out.push_str(",\"esp_banks_valid\":");
    push_u64_dec(out, esp_banks_valid as u64);
    out.push_str(",\"esp_pack\":");
    match esp_pack {
        Some(p) => {
            out.push_str("{\"present\":true,\"version\":");
            push_u64_dec(out, u64::from(p.version));
            out.push_str(",\"sm\":");
            push_u64_dec(out, u64::from(p.sm));
            out.push_str(",\"entries\":");
            push_u64_dec(out, u64::from(p.entries));
            out.push_str(",\"compiler_id\":\"");
            push_hex_u64_padded16(out, p.compiler_id);
            out.push_str("\",\"pin_aligned\":");
            push_bool(out, p.pin_aligned);
            out.push('}');
        }
        None => out.push_str("{\"present\":false}"),
    }
    out.push_str(",\"store\":");
    let trimmed = store_json.trim_end();
    if trimmed.starts_with('{') && trimmed.ends_with('}') {
        out.push_str(trimmed);
    } else {
        out.push('"');
        push_json_escape_strict(out, trimmed);
        out.push('"');
    }
    out.push_str("}\n");
}

// ============================================================================
// 5. Unified Audio Subsystem Status JSON (`audio.rs`)
// ============================================================================

/// Borrowed view of one active audio stream for `/api/audio` JSON streaming.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioStreamView<'a> {
    /// Stream owner kind (`"container"`, `"vr_game"`, `"system"`, `"native"`).
    pub kind: &'a str,
    /// Numeric stream/surface ID.
    pub id: u64,
    /// Per-stream software gain percentage (`0..=100`).
    pub gain_pct: u8,
    /// Whether this stream is muted.
    pub muted: bool,
    /// Currently queued PCM frames.
    pub queued_frames: usize,
    /// Cumulative underrun count for this stream.
    pub underruns: u64,
    /// Breakdown of underrun causes.
    pub causes: Causes,
    /// Cumulative dropped frames.
    pub dropped_frames: u64,
}

/// Borrowed snapshot of CranOS unified audio subsystem state for zero-allocation JSON streaming.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioStatusView<'a> {
    /// Active system audio configuration.
    pub cfg: AudioConfig,
    /// Whether local speakers are routed active.
    pub speakers_active: bool,
    /// Whether VR headset output is routed active.
    pub headset_active: bool,
    /// Whether Intel HDA hardware is ready.
    pub hda_ready: bool,
    /// Human-readable Intel HDA summary line.
    pub hda_summary: &'a str,
    /// Whether CranVR headset is connected.
    pub headset_connected: bool,
    /// Total microphone PCM packets ingested.
    pub mic_packets: u64,
    /// Currently buffered microphone bytes.
    pub mic_buffered_bytes: usize,
    /// Output meter peak percentage (`0..=100`).
    pub out_peak_pct: u8,
    /// Microphone meter peak percentage (`0..=100`).
    pub mic_peak_pct: u8,
    /// Global underrun counter.
    pub underruns: u64,
    /// Global underrun cause breakdown.
    pub causes: Causes,
    /// Spare-core audio refill telemetry.
    pub spare: AudioSpareCounts,
    /// Monotonic kernel timestamp in microseconds.
    pub now_us: u64,
    /// Global dropped frame count.
    pub dropped_frames: u64,
    /// Hardware stream lead at start, if known.
    pub start_ahead: Option<i64>,
    /// Output driver state (`"none"`, `"lost"`, `"idle"`, `"playing"`).
    pub output: &'a str,
    /// Output hardware disconnect / loss count.
    pub output_disconnects: u64,
    /// Output hardware restart count.
    pub output_restarts: u64,
    /// Number of currently open audio sources.
    pub active_sources: usize,
    /// Cumulative stereo frames mixed from active sources.
    pub frames_mixed: u64,
    /// Cumulative verified silent frames after the last active source closed.
    pub silence_frames_after_exit: u64,
    /// Number of deterministic post-exit DMA and headset flushes performed.
    pub exit_flushes: u64,
    /// True once the last source closed and output buffers were flushed to silence.
    pub post_exit_silent: bool,
}

fn write_audio_causes_json_into(out: &mut String, causes: &Causes) {
    out.push_str("{\"device_empty\":");
    push_u64_dec(out, causes.device_empty);
    out.push_str(",\"late_alone\":");
    push_u64_dec(out, causes.late_alone);
    out.push_str(",\"late_in_mix\":");
    push_u64_dec(out, causes.late_in_mix);
    out.push('}');
}

/// Streams `/api/audio` status JSON directly into `out` in alphabetical key order matching
/// `serde_json::json!` byte-for-byte with zero intermediate heap allocations.
pub fn write_audio_status_json_into<'a, G, S>(
    out: &mut String,
    v: &AudioStatusView<'_>,
    gaps: G,
    name_source: impl Fn(Source) -> (&'static str, u64),
    streams: S,
) where
    G: IntoIterator<Item = &'a Gap>,
    S: IntoIterator<Item = AudioStreamView<'a>>,
{
    out.push_str("{\"active_sources\":");
    push_u64_dec(out, v.active_sources as u64);
    out.push_str(",\"active_streams\":[");
    for (i, s) in streams.into_iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"causes\":");
        write_audio_causes_json_into(out, &s.causes);
        out.push_str(",\"dropped_frames\":");
        push_u64_dec(out, s.dropped_frames);
        out.push_str(",\"gain_pct\":");
        push_u64_dec(out, u64::from(s.gain_pct));
        out.push_str(",\"id\":");
        push_u64_dec(out, s.id);
        out.push_str(",\"kind\":\"");
        push_json_escape_strict(out, s.kind);
        out.push_str("\",\"muted\":");
        push_bool(out, s.muted);
        out.push_str(",\"queued_frames\":");
        push_u64_dec(out, s.queued_frames as u64);
        out.push_str(",\"underruns\":");
        push_u64_dec(out, s.underruns);
        out.push('}');
    }
    out.push_str("],\"causes\":");
    write_audio_causes_json_into(out, &v.causes);
    out.push_str(",\"dropped_frames\":");
    push_u64_dec(out, v.dropped_frames);
    out.push_str(",\"effective_headset_volume_pct\":");
    push_u64_dec(out, u64::from(v.cfg.effective_headset_volume_pct()));
    out.push_str(",\"effective_speakers_volume_pct\":");
    push_u64_dec(out, u64::from(v.cfg.effective_speakers_volume_pct()));
    out.push_str(",\"exit_flushes\":");
    push_u64_dec(out, v.exit_flushes);
    out.push_str(",\"frames_mixed\":");
    push_u64_dec(out, v.frames_mixed);
    out.push_str(",\"gaps\":[");
    for (i, gap) in gaps.into_iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"at_us\":");
        push_u64_dec(out, gap.moment.now / 1_000);
        out.push_str(",\"device_ahead_frames\":");
        push_opt_i64(out, gap.moment.device_ahead);
        out.push_str(",\"lead_frames\":");
        push_opt_u64(out, gap.moment.lead.map(|n| n as u64));
        out.push_str(",\"number\":");
        push_u64_dec(out, gap.number);
        out.push_str(",\"since_step_us\":");
        push_opt_u64(out, gap.moment.since_step_ns.map(|n| n / 1_000));
        out.push_str(",\"sources\":[");
        let mut first_src = true;
        for src in gap.sources.iter().flatten() {
            if !first_src {
                out.push(',');
            }
            first_src = false;
            let (kind, id) = name_source(src.owner);
            out.push_str("{\"cause\":");
            match src.cause.map(Cause::as_str) {
                Some(c) => {
                    out.push('"');
                    out.push_str(c);
                    out.push('"');
                }
                None => out.push_str("null"),
            }
            out.push_str(",\"id\":");
            push_u64_dec(out, id);
            out.push_str(",\"kind\":\"");
            push_json_escape_strict(out, kind);
            out.push_str("\",\"pause_us\":");
            push_opt_u64(out, src.pause_ns.map(|n| n / 1_000));
            out.push_str(",\"queued_frames\":");
            push_u64_dec(out, src.queued_frames as u64);
            out.push_str(",\"since_packet_us\":");
            push_opt_u64(out, src.since_packet_ns.map(|n| n / 1_000));
            out.push('}');
        }
        out.push_str("]}");
    }
    out.push_str("],\"hda_ready\":");
    push_bool(out, v.hda_ready);
    out.push_str(",\"hda_summary\":\"");
    push_json_escape_strict(out, v.hda_summary);
    out.push_str("\",\"headset_active\":");
    push_bool(out, v.headset_active);
    out.push_str(",\"headset_connected\":");
    push_bool(out, v.headset_connected);
    out.push_str(",\"headset_muted\":");
    push_bool(out, v.cfg.headset_muted);
    out.push_str(",\"headset_volume_pct\":");
    push_u64_dec(out, u64::from(v.cfg.headset_volume_pct));
    out.push_str(",\"mic_buffered_bytes\":");
    push_u64_dec(out, v.mic_buffered_bytes as u64);
    out.push_str(",\"mic_enabled\":");
    push_bool(out, v.cfg.mic_enabled);
    out.push_str(",\"mic_packets\":");
    push_u64_dec(out, v.mic_packets);
    out.push_str(",\"mic_peak_pct\":");
    push_u64_dec(out, u64::from(v.mic_peak_pct));
    out.push_str(",\"mic_source\":\"");
    out.push_str(v.cfg.mic_source.as_str());
    out.push_str("\",\"muted\":");
    push_bool(out, v.cfg.muted);
    out.push_str(",\"now_us\":");
    push_u64_dec(out, v.now_us);
    out.push_str(",\"ok\":true,\"out_peak_pct\":");
    push_u64_dec(out, u64::from(v.out_peak_pct));
    out.push_str(",\"output\":\"");
    push_json_escape_strict(out, v.output);
    out.push_str("\",\"output_disconnects\":");
    push_u64_dec(out, v.output_disconnects);
    out.push_str(",\"output_restarts\":");
    push_u64_dec(out, v.output_restarts);
    out.push_str(",\"output_sink\":\"");
    out.push_str(v.cfg.output_sink.as_str());
    out.push_str("\",\"post_exit_silent\":");
    push_bool(out, v.post_exit_silent);
    out.push_str(",\"silence_frames_after_exit\":");
    push_u64_dec(out, v.silence_frames_after_exit);
    out.push_str(",\"spare_core\":{\"locked\":");
    push_u64_dec(out, v.spare.locked);
    out.push_str(",\"longest_packet_us\":");
    push_u64_dec(out, v.spare.longest_packet_ns / 1_000);
    out.push_str(",\"longest_us\":");
    push_u64_dec(out, v.spare.longest_ns / 1_000);
    out.push_str(",\"missed\":");
    push_u64_dec(out, v.spare.missed);
    out.push_str(",\"refills\":");
    push_u64_dec(out, v.spare.refills);
    out.push_str(",\"turns\":");
    push_u64_dec(out, v.spare.turns);
    out.push_str("},\"speakers_active\":");
    push_bool(out, v.speakers_active);
    out.push_str(",\"speakers_muted\":");
    push_bool(out, v.cfg.speakers_muted);
    out.push_str(",\"speakers_volume_pct\":");
    push_u64_dec(out, u64::from(v.cfg.speakers_volume_pct));
    out.push_str(",\"start_ahead_frames\":");
    push_opt_i64(out, v.start_ahead);
    out.push_str(",\"underruns\":");
    push_u64_dec(out, v.underruns);
    out.push_str(",\"volume_pct\":");
    push_u64_dec(out, u64::from(v.cfg.volume_pct));
    out.push('}');
}

// ============================================================================
// 6. Session-End Remote Answer & Error JSON (`session_end.rs`)
// ============================================================================

/// Streams `session_end::remote_answer` JSON directly into `out` in alphabetical key order
/// matching `serde_json::json!` byte-for-byte with zero intermediate heap allocations.
pub fn write_session_remote_answer_json_into<'a, I>(
    out: &mut String,
    goal: Goal,
    waiting_empty: bool,
    waiting_names: I,
) where
    I: IntoIterator<Item = &'a str>,
{
    out.push('{');
    if let Goal::Restart { entry: Some(id) } = goal {
        out.push_str("\"boot_next\":\"");
        push_hex_u16_upper(out, id);
        out.push_str("\",");
    }
    out.push_str("\"ok\":true,\"");
    out.push_str(if goal == Goal::PowerOff {
        "powering_off"
    } else {
        "rebooting"
    });
    out.push_str("\":");
    push_bool(out, waiting_empty);
    if !waiting_empty {
        out.push_str(",\"status\":\"GET /reboot\",\"waiting_for\":[");
        for (i, name) in waiting_names.into_iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push('"');
            push_json_escape_strict(out, name);
            out.push('"');
        }
        out.push(']');
    }
    out.push_str("}\n");
}

/// Streams a `session_end::remote` error JSON response directly into `out`.
pub fn write_session_error_json_into(out: &mut String, error: &str) {
    out.push_str("{\"error\":\"");
    push_json_escape_strict(out, error);
    out.push_str("\",\"ok\":false}\n");
}

// ============================================================================
// 7. PCI Passthrough Active BAR Mapping Filter (`pci_passthrough.rs`)
// ============================================================================

/// Retains only active BAR mappings that do not overflow and do not overlap the virtual ECAM
/// window `[ecam_start .. ecam_end)`, operating in-place with zero heap allocations.
pub fn retain_non_ecam_bar_mappings(
    mappings: &mut Vec<BarMapping>,
    ecam_start: u64,
    ecam_end: u64,
) {
    mappings.retain(|m| {
        m.guest_base
            .checked_add(m.size)
            .is_some_and(|end| !(m.guest_base < ecam_end && ecam_start < end))
    });
}
