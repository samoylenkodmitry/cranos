#![forbid(unsafe_code)]

//! Pure-safe, `#![no_std]` zero-allocation hot-path helpers shared across `cranos-kernel`
//! (`live_window`, `app_views`, `gpu_bridge`, `vulkan_host`, `wgpu_custom`) and host
//! differential/benchmark verification.

use alloc::string::String;

use crate::kernel_gpu_vulkan_livewin_hotpath::write_u64_dec_into;
use crate::live_surface_batch::{
    LiveRenderJson, LiveTimingJson, write_live_render_json, write_live_timing_json,
};
use crate::vr_livewin_gpucomp_hotpath::write_unmap_cancel_json_into;
use crate::wgpu_batch::semantic_entry_key_into;

#[inline]
fn ensure_spare(out: &mut String, extra: usize) {
    if out.capacity().saturating_sub(out.len()) < extra {
        out.reserve(extra);
    }
}

/// Borrowed active header snapshot for `gpu_bridge::status_json` streaming.
#[derive(Clone, Copy, Debug)]
pub struct GpuServiceActiveHeaderView {
    /// Whether the GPU-service micro-VM is alive.
    pub alive: bool,
    /// Whether teardown is currently in progress.
    pub stopping: bool,
    /// Whether the Venus bridge is ready.
    pub ready: bool,
    /// Whether the service VM is parked resident-idle.
    pub resident_idle: bool,
    /// Whether hardware NVENC encoding is available.
    pub nvenc_available: bool,
    /// Active host VR client refcount.
    pub host_vr_refs: usize,
    /// Active pinned host NVENC spans.
    pub host_nvenc_pins: usize,
    /// Completed host NVENC frame count.
    pub host_nvenc_frames: u64,
    /// Whether the shared card link is open.
    pub card_open: bool,
    /// Whether the shared card link was lost.
    pub card_lost: bool,
    /// Total active service refcount.
    pub refcount: usize,
    /// Active connected Venus clients.
    pub clients: usize,
}

#[inline]
fn push_bool(out: &mut String, v: bool) {
    out.push_str(if v { "true" } else { "false" });
}

/// Writes the leading active-state fields of `gpu_bridge::status_json` up to `"kept":[`.
#[inline]
pub fn write_gpu_service_active_prefix_into(out: &mut String, v: &GpuServiceActiveHeaderView) {
    out.clear();
    ensure_spare(out, 256);
    out.push_str(r#"{"active":true,"alive":"#);
    push_bool(out, v.alive);
    out.push_str(r#","stopping":"#);
    push_bool(out, v.stopping);
    out.push_str(r#","ready":"#);
    push_bool(out, v.ready);
    out.push_str(r#","resident_idle":"#);
    push_bool(out, v.resident_idle);
    out.push_str(r#","nvenc_available":"#);
    push_bool(out, v.nvenc_available);
    out.push_str(r#","host_vr_refs":"#);
    write_u64_dec_into(out, v.host_vr_refs as u64);
    out.push_str(r#","host_nvenc_pins":"#);
    write_u64_dec_into(out, v.host_nvenc_pins as u64);
    out.push_str(r#","host_nvenc_frames":"#);
    write_u64_dec_into(out, v.host_nvenc_frames);
    out.push_str(r#","card_open":"#);
    push_bool(out, v.card_open);
    out.push_str(r#","card_lost":"#);
    push_bool(out, v.card_lost);
    out.push_str(r#","refcount":"#);
    write_u64_dec_into(out, v.refcount as u64);
    out.push_str(r#","clients":"#);
    write_u64_dec_into(out, v.clients as u64);
    out.push_str(r#","kept":["#);
}

/// Borrowed bridge queue and display copy counters for `gpu_bridge::status_json` streaming.
#[derive(Clone, Copy, Debug)]
pub struct GpuServiceActiveMetricsView {
    /// Active mapped guest page spans.
    pub active_spans: usize,
    /// Pending NPT revocation unmap spans.
    pub pending_unmaps: usize,
    /// Whether any fence waiters are pending.
    pub waiting_fences: bool,
    /// Inflight bridge operations.
    pub inflight: usize,
    /// Queued Venus commands.
    pub queued: usize,
    /// Buffered TX bytes queued for the service VM.
    pub tx_bytes: usize,
    /// Ready host completions awaiting guest dequeue.
    pub ready_completions: usize,
    /// Total display scanout copy operations completed.
    pub display_copies: u64,
}

/// Appends the middle metrics fields of `gpu_bridge::status_json` up to `"display_outputs":`.
#[inline]
pub fn write_gpu_service_active_metrics_into(out: &mut String, v: &GpuServiceActiveMetricsView) {
    ensure_spare(out, 192);
    out.push_str(r#"],"active_spans":"#);
    write_u64_dec_into(out, v.active_spans as u64);
    out.push_str(r#","pending_unmaps":"#);
    write_u64_dec_into(out, v.pending_unmaps as u64);
    out.push_str(r#","waiting_fences":"#);
    push_bool(out, v.waiting_fences);
    out.push_str(r#","inflight":"#);
    write_u64_dec_into(out, v.inflight as u64);
    out.push_str(r#","queued":"#);
    write_u64_dec_into(out, v.queued as u64);
    out.push_str(r#","tx_bytes":"#);
    write_u64_dec_into(out, v.tx_bytes as u64);
    out.push_str(r#","ready_completions":"#);
    write_u64_dec_into(out, v.ready_completions as u64);
    out.push_str(r#","display_copies":"#);
    write_u64_dec_into(out, v.display_copies);
    out.push_str(r#","display_outputs":"#);
}

/// Appends the fence counters, unmap cancel record, and telemetry header of `gpu_bridge::status_json`.
#[inline]
pub fn write_gpu_service_fence_tail_into(
    out: &mut String,
    service_fence_polls: u64,
    fence_notifications: u64,
    last_unmap_cancel: Option<(u64, u64, u64)>,
    telemetry_state: &str,
) {
    ensure_spare(out, 144 + telemetry_state.len());
    out.push_str(r#"],"service_fence_polls":"#);
    write_u64_dec_into(out, service_fence_polls);
    out.push_str(r#","fence_notifications":"#);
    write_u64_dec_into(out, fence_notifications);
    out.push_str(r#","last_unmap_cancel":"#);
    write_unmap_cancel_json_into(out, last_unmap_cancel);
    out.push_str(r#","gpu_telemetry_state":""#);
    out.push_str(telemetry_state);
    out.push_str(r#"","gpu_telemetry":"#);
}

/// Borrowed trailing status snapshot appended after `v2_windows` in `live_window::status_json`.
#[derive(Clone, Copy, Debug)]
pub struct LiveWindowStatusTailView<'a> {
    /// Whether the container launcher menu is open.
    pub menu: bool,
    /// Whether the foreground session keeps a persistent home.
    pub saved: bool,
    /// Foreground VM instance ID.
    pub instance: u64,
    /// Foreground surface ID.
    pub surface_id: u64,
    /// Whether the foreground guest surface holds input focus.
    pub focused: bool,
    /// Foreground frame width in pixels.
    pub width: u32,
    /// Foreground frame height in pixels.
    pub height: u32,
    /// Foreground host viewport width in pixels.
    pub viewport_w: u32,
    /// Foreground host viewport height in pixels.
    pub viewport_h: u32,
    /// Total produced guest frames.
    pub frames: u64,
    /// Rejected frames.
    pub rejected: u64,
    /// Last presented sequence number.
    pub presented: u64,
    /// Whether an unconsumed frame is pending.
    pub pending: bool,
    /// Latest RGBA frame buffer byte size.
    pub frame_bytes: u32,
    /// Pending input events queued for the guest.
    pub queued: usize,
    /// Total consumed frames.
    pub consumed: u64,
    /// Dropped frames.
    pub dropped: u64,
    /// GPU surface import count.
    pub gpu_imports: u64,
    /// CPU surface import count.
    pub cpu_imports: u64,
    /// Venus direct surface import count.
    pub venus_imports: u64,
    /// Direct GOP fast-blit count.
    pub fast_blits: u64,
    /// Whether the guest supports open-file inbox handoff.
    pub inbox_supported: bool,
    /// Duration of last frame import in microseconds.
    pub import_us: u64,
    /// Render backend telemetry, if any.
    pub render: Option<LiveRenderJson>,
    /// Pre-serialized guest web status JSON fragment.
    pub web_json: &'a str,
    /// Count of input-latency-tracked frames.
    pub input_frames: u64,
    /// Last measured input-to-present latency in microseconds.
    pub input_to_present_us: u64,
    /// Peak compositor tick interval in microseconds.
    pub max_tick_us: u64,
    /// End-to-end frame pipeline timing breakdown, if any.
    pub timing: Option<LiveTimingJson<'a>>,
}

/// Appends the trailing fields and closing `}` of `live_window::status_json` after `v2_windows`.
#[inline]
pub fn write_live_window_status_tail_into(out: &mut String, v: &LiveWindowStatusTailView<'_>) {
    ensure_spare(out, 460 + v.web_json.len());
    out.push_str(r#"],"menu":"#);
    push_bool(out, v.menu);
    out.push_str(r#","saved":"#);
    push_bool(out, v.saved);
    out.push_str(r#","instance":"#);
    write_u64_dec_into(out, v.instance);
    out.push_str(r#","surface_id":"#);
    write_u64_dec_into(out, v.surface_id);
    out.push_str(r#","focused":"#);
    push_bool(out, v.focused);
    out.push_str(r#","width":"#);
    write_u64_dec_into(out, u64::from(v.width));
    out.push_str(r#","height":"#);
    write_u64_dec_into(out, u64::from(v.height));
    out.push_str(r#","viewport":["#);
    write_u64_dec_into(out, u64::from(v.viewport_w));
    out.push(',');
    write_u64_dec_into(out, u64::from(v.viewport_h));
    out.push_str(r#"],"frames":"#);
    write_u64_dec_into(out, v.frames);
    out.push_str(r#","rejected":"#);
    write_u64_dec_into(out, v.rejected);
    out.push_str(r#","presented":"#);
    write_u64_dec_into(out, v.presented);
    out.push_str(r#","pending":"#);
    push_bool(out, v.pending);
    out.push_str(r#","frame_bytes":"#);
    write_u64_dec_into(out, u64::from(v.frame_bytes));
    out.push_str(r#","queued":"#);
    write_u64_dec_into(out, v.queued as u64);
    out.push_str(r#","consumed":"#);
    write_u64_dec_into(out, v.consumed);
    out.push_str(r#","dropped":"#);
    write_u64_dec_into(out, v.dropped);
    out.push_str(r#","gpu_imports":"#);
    write_u64_dec_into(out, v.gpu_imports);
    out.push_str(r#","cpu_imports":"#);
    write_u64_dec_into(out, v.cpu_imports);
    out.push_str(r#","venus_imports":"#);
    write_u64_dec_into(out, v.venus_imports);
    out.push_str(r#","fast_blits":"#);
    write_u64_dec_into(out, v.fast_blits);
    out.push_str(r#","inbox_supported":"#);
    push_bool(out, v.inbox_supported);
    out.push_str(r#","import_us":"#);
    write_u64_dec_into(out, v.import_us);
    out.push_str(r#","render":"#);
    write_live_render_json(out, v.render);
    out.push_str(r#","web":"#);
    out.push_str(v.web_json);
    out.push_str(r#","input_frames":"#);
    write_u64_dec_into(out, v.input_frames);
    out.push_str(r#","input_to_present_us":"#);
    write_u64_dec_into(out, v.input_to_present_us);
    out.push_str(r#","max_tick_us":"#);
    write_u64_dec_into(out, v.max_tick_us);
    out.push_str(r#","frame_timing":"#);
    write_live_timing_json(out, v.timing);
    out.push('}');
}

/// Formats the Vulkan slab OOM diagnostic without `core::fmt`.
#[inline]
pub fn write_vulkan_slab_oom_into(
    out: &mut String,
    need_kib: u64,
    free_kib: u64,
    largest_kib: u64,
) {
    out.clear();
    ensure_spare(out, 96);
    out.push_str("Vulkan slab OOM (need ");
    write_u64_dec_into(out, need_kib);
    out.push_str(" KiB, free ");
    write_u64_dec_into(out, free_kib);
    out.push_str(" KiB, largest ");
    write_u64_dec_into(out, largest_kib);
    out.push_str(" KiB)");
}

/// Formats the builder SM mismatch diagnostic without `core::fmt`.
#[inline]
pub fn write_nak_sm_mismatch_err_into(out: &mut String, emitted_sm: u32, target_sm: u32) {
    out.clear();
    ensure_spare(out, 72);
    out.push_str("builder guest emitted SM ");
    write_u64_dec_into(out, u64::from(emitted_sm));
    out.push_str(" instead of requested SM ");
    write_u64_dec_into(out, u64::from(target_sm));
}

/// Resolves a Wire ABI v2 window display label into `scratch` (when falling back to `"Window #N"`)
/// or borrows directly from `title` / `app_id` with zero heap allocations.
#[inline]
pub fn resolve_v2_display_title_slice<'a>(
    title: &'a str,
    app_id: &'a str,
    local_win_id: u32,
    scratch: &'a mut [u8; 28],
) -> &'a str {
    if !title.is_empty() {
        return title;
    }
    if !app_id.is_empty() {
        return app_id;
    }
    const PREFIX: &[u8] = b"Window #";
    scratch[..PREFIX.len()].copy_from_slice(PREFIX);
    let mut digits = [0u8; 10];
    let mut n = local_win_id;
    let mut pos = digits.len();
    loop {
        pos -= 1;
        digits[pos] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    let digit_slice = &digits[pos..];
    let total = PREFIX.len() + digit_slice.len();
    scratch[PREFIX.len()..total].copy_from_slice(digit_slice);
    core::str::from_utf8(&scratch[..total]).unwrap_or("Window")
}

/// Writes the resolved Wire ABI v2 display label into `out`, reusing existing `String` capacity.
#[inline]
pub fn resolve_v2_display_title_into(
    title: &str,
    app_id: &str,
    local_win_id: u32,
    out: &mut String,
) {
    let mut scratch = [0u8; 28];
    let chosen = resolve_v2_display_title_slice(title, app_id, local_win_id, &mut scratch);
    out.clear();
    out.push_str(chosen);
}

/// Borrows `input` directly when it contains no double quotes, or replaces every `"` with `'`
/// inside reusable `scratch` buffer with zero temporary allocations when capacity suffices.
#[inline]
pub fn quote_to_single_quote_cow<'a>(input: &'a str, scratch: &'a mut String) -> &'a str {
    if !input.as_bytes().contains(&b'"') {
        return input;
    }
    scratch.clear();
    scratch.reserve(input.len());
    for (idx, part) in input.split('"').enumerate() {
        if idx > 0 {
            scratch.push('\'');
        }
        scratch.push_str(part);
    }
    scratch.as_str()
}

/// Resolves the canonical shader stage entry key once, borrowing `entry` directly when
/// `constants` is empty or `entry == "fullscreen_vs"` and formatting into `scratch` otherwise.
#[inline]
pub fn resolve_stage_entry_key<'a>(
    entry: &'a str,
    constants: &[(&str, f64)],
    scratch: &'a mut String,
) -> &'a str {
    if constants.is_empty() || entry == "fullscreen_vs" {
        return entry;
    }
    semantic_entry_key_into(entry, constants, scratch);
    scratch.as_str()
}
