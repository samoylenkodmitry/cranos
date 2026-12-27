#![forbid(unsafe_code)]

//! Pass-2 zero-clone, stack-first, and streaming hot-path primitives shared across CranOS's
//! 60 Hz desktop compositors (`dock_ui`, `native`, `links`, `notices`), 120 Hz Quest VR runtime
//! bus (`vr_runtime`), and `VFS2` storage broker (`storage_bridge`).

use alloc::string::String;
use alloc::vec::Vec;

use crate::kernel_subsys_iommu_zygote_vr_hotpath::matches_u64_dec;
use crate::kernel_wifi_pci_naga_tls_hotpath::SmallItemList;
use crate::openai_sse::push_u64_dec;
use crate::storage_service::PartitionOwner;
use crate::storage_vfs_hotpath::iter_readdir_page;
use crate::vr_bus::{
    Codec as BusCodec, DEFAULT_UNFOVEATED_EYE_WIDTH, MAX_NVENC_EYE_HEIGHT, MAX_NVENC_EYE_WIDTH,
    SessionState as BusSessionState,
};
use crate::vr_host_hotpath::{write_json_opt_str, write_json_str};

const MAX_INLINE_GUESTS: usize = 16;

// ============================================================================
// 1. Shared Stack Helpers & Dock Geometry / Tag Matching (`dock_ui.rs`)
// ============================================================================

/// Copies a short slice `src` into a stack byte array `buf`, returning a borrowed `&str`
/// whenever `src.len() <= N`. Returns `None` if `src` does not fit on the stack.
#[inline]
pub fn copy_str_stack<'a, const N: usize>(src: &str, buf: &'a mut [u8; N]) -> Option<&'a str> {
    let bytes = src.as_bytes();
    if bytes.len() > N {
        return None;
    }
    buf[..bytes.len()].copy_from_slice(bytes);
    core::str::from_utf8(&buf[..bytes.len()]).ok()
}

/// Physical icon and spacing dimensions for dock layout math matching `cranos-shell::shell`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DockGeometrySpec {
    /// Square dock icon width/height in logical points (`cranos_shell::theme::metric::DOCK_ICON`).
    pub dock_icon: f32,
    /// Horizontal gap between adjacent dock icons (`cranos_shell::theme::metric::DOCK_GAP`).
    pub dock_gap: f32,
    /// Width of the separator group divider in logical points (`9.0`).
    pub separator_w: f32,
}

impl DockGeometrySpec {
    /// Canonical CranOS shell dock geometry (`46.0` icon, `8.0` gap, `9.0` separator).
    pub const DEFAULT: Self = Self {
        dock_icon: 46.0,
        dock_gap: 8.0,
        separator_w: 9.0,
    };

    /// Center-to-center pitch of one dock slot (`dock_icon + dock_gap`).
    #[inline]
    pub const fn step(self) -> f32 {
        self.dock_icon + self.dock_gap
    }

    /// Leading horizontal padding inside the dock box (`dock_gap * 0.5 + 1.0`).
    #[inline]
    pub const fn pad(self) -> f32 {
        self.dock_gap * 0.5 + 1.0
    }
}

/// Computes `(left_x, dock_width)` for a horizontal dock centered inside `screen_w` given per-group
/// icon counts, matching `dock_ui::place` + `cranos_shell::shell::dock_width` bit-for-bit without
/// allocating `Vec<Vec<DockItem>>`.
#[inline]
pub fn compute_dock_bounds(
    screen_w: f32,
    group_lens: &[usize],
    geom: DockGeometrySpec,
) -> (f32, f32) {
    let mut icons = 0usize;
    let mut non_empty = 0usize;
    for &len in group_lens {
        icons = icons.saturating_add(len);
        if len > 0 {
            non_empty += 1;
        }
    }
    let lines = non_empty.saturating_sub(1);
    let cells = icons as f32 * geom.step();
    let width = cells + lines as f32 * geom.separator_w + geom.dock_gap + 2.0;
    let left = libm::roundf((screen_w - width) * 0.5);
    (left, width)
}

/// Computes the exact screen X coordinate of the center of `(target_group, target_index)` inside a
/// centered dock with `group_lens`, matching `dock_ui::place` + `dock_label_str` bit-for-bit with
/// zero heap allocations. Returns `None` for out-of-range group or icon indices.
#[inline]
pub fn compute_dock_icon_center_x(
    screen_w: f32,
    group_lens: &[usize],
    target_group: usize,
    target_index: usize,
    geom: DockGeometrySpec,
) -> Option<f32> {
    if !screen_w.is_finite() {
        return None;
    }
    let target_len = *group_lens.get(target_group)?;
    if target_len == 0 || target_index >= target_len {
        return None;
    }
    let (dock_left, _) = compute_dock_bounds(screen_w, group_lens, geom);
    let step = geom.step();
    let mut next = geom.pad();
    for (gi, &len) in group_lens.iter().enumerate() {
        if len == 0 {
            continue;
        }
        if gi == target_group {
            let item_left = next + step * (target_index as f32);
            return Some(dock_left + (item_left + step * 0.5));
        }
        next += step * (len as f32) + geom.separator_w;
    }
    None
}

/// Collects candidate indices `0..count` filtered and sorted by `(surface, launch)` using stack
/// insertion sort for up to 16 entries before spilling to heap.
pub fn collect_sorted_guest_indices<F>(count: usize, mut key_at: F) -> SmallItemList<usize, 16>
where
    F: FnMut(usize) -> Option<(u64, Option<u32>)>,
{
    let mut stack = [(0u64, None::<u32>, 0usize); MAX_INLINE_GUESTS];
    let mut stack_len = 0usize;
    let mut overflow: Option<Vec<(u64, Option<u32>, usize)>> = None;

    for idx in 0..count {
        let Some((surface, launch)) = key_at(idx) else {
            continue;
        };
        let entry = (surface, launch, idx);
        if let Some(vec) = overflow.as_mut() {
            vec.push(entry);
        } else if stack_len < stack.len() {
            let mut pos = stack_len;
            while pos > 0 && (stack[pos - 1].0, stack[pos - 1].1) > (surface, launch) {
                stack[pos] = stack[pos - 1];
                pos -= 1;
            }
            stack[pos] = entry;
            stack_len += 1;
        } else {
            let mut vec = Vec::with_capacity(stack.len() + 8);
            vec.extend_from_slice(&stack);
            vec.push(entry);
            overflow = Some(vec);
        }
    }

    let mut out = SmallItemList::new();
    if let Some(mut vec) = overflow {
        vec.sort_unstable_by_key(|&(surface, launch, _)| (surface, launch));
        for &(_, _, idx) in &vec {
            out.push(idx);
        }
    } else {
        for &(_, _, idx) in &stack[..stack_len] {
            out.push(idx);
        }
    }
    out
}

/// Returns `true` iff `tag` equals `<prefix><val>` in canonical base-10 without allocating.
#[inline]
pub fn matches_prefixed_u64(tag: &str, prefix: &str, val: u64) -> bool {
    tag.strip_prefix(prefix)
        .is_some_and(|rest| matches_u64_dec(rest, val))
}

/// Writes `"Desktop {workspace + 1}"` directly into `out`, clearing `out` first.
#[inline]
pub fn write_dock_desktop_hint_into(workspace: usize, out: &mut String) {
    out.clear();
    let need = 28usize;
    if out.capacity() < need {
        out.reserve(need - out.capacity());
    }
    out.push_str("Desktop ");
    push_u64_dec(out, (workspace as u64).saturating_add(1));
}

// ============================================================================
// 2. Native Window Pointer Clamping & Placement Helpers (`native.rs`)
// ============================================================================

/// Safely clamps a pointer coordinate `(pos_x, pos_y)` into `[0, width - 1] x [0, height - 1]`.
/// Returns `None` if `width == 0 || height == 0`, preventing unsigned underflow panics.
#[inline]
pub fn clamp_native_pointer_pos(
    pos_x: f32,
    pos_y: f32,
    width: u32,
    height: u32,
) -> Option<(u32, u32)> {
    if width == 0 || height == 0 {
        return None;
    }
    let clamp_axis = |v: f32, limit: u32| -> u32 {
        if !v.is_finite() || v <= 0.0 {
            0
        } else {
            (v as u32).min(limit - 1)
        }
    };
    Some((clamp_axis(pos_x, width), clamp_axis(pos_y, height)))
}

/// Computes the stagger offset (`100.0 + index * 50.0`) for opening the `index`-th native window.
#[inline]
pub const fn native_window_place_step(index: usize) -> f32 {
    100.0 + (index as f32) * 50.0
}

// ============================================================================
// 3. Link Dialog Cache Identity & Placement (`links.rs`)
// ============================================================================

/// Lightweight borrowed metadata identifying the active cross-app link prompt state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinkDialogMeta<'a> {
    /// Sender container surface identifier.
    pub sender_surface: u64,
    /// Sender launch identifier within the container.
    pub launch_id: u32,
    /// Trusted sender display label.
    pub sender_name: &'a str,
    /// Selected destination handler display label.
    pub program: &'a str,
    /// Extracted host / recipient summary shown in header.
    pub place: &'a str,
    /// Full requested URL or mailto address.
    pub address: &'a str,
    /// Whether the 1-second click guard gate is open.
    pub ready: bool,
}

/// Computes the centered modal `(x, y, width, height)` for the link confirmation dialog.
#[inline]
pub fn compute_link_dialog_rect(
    screen_w: f32,
    screen_h: f32,
    width: f32,
    height: f32,
) -> (f32, f32, f32, f32) {
    let x = libm::roundf((screen_w - width) * 0.5);
    let y = libm::roundf((screen_h - height) * 0.38);
    (x, y, width, height)
}

/// Returns `true` when cached link dialog strings and gate state match `cur` bit-for-bit
/// without allocating.
#[inline]
pub fn link_dialog_cache_matches(
    cached_ids: (u64, u32, bool),
    cached_strings: (&str, &str, &str, &str),
    cur: &LinkDialogMeta<'_>,
) -> bool {
    cached_ids == (cur.sender_surface, cur.launch_id, cur.ready)
        && cached_strings == (cur.sender_name, cur.program, cur.place, cur.address)
}

// ============================================================================
// 4. Notice Display Cache Keys & Bounds (`notices.rs`)
// ============================================================================

/// Rendered relative-age equivalence bucket for [`crate::notices::age_into`], changing only when
/// the formatted string changes (`"now"`, minutes `1..=59`, hours `1..=23`, `"1 day ago"`, days).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NoticeAgeBucket {
    /// Display regime (`0` = now, `1` = mins, `2` = hours, `3` = 1 day, `4` = days).
    pub kind: u8,
    /// Quantized numeric count within the regime (`0` for fixed strings).
    pub value: u64,
}

/// Computes the exact display bucket of [`crate::notices::age_into`] with zero heap allocations
/// and overflow-safe saturating arithmetic.
#[inline]
pub const fn notice_age_display_bucket(at_ns: u64, now_ns: u64) -> NoticeAgeBucket {
    let minutes = now_ns.saturating_sub(at_ns) / 60_000_000_000;
    match minutes {
        0 => NoticeAgeBucket { kind: 0, value: 0 },
        1..=59 => NoticeAgeBucket {
            kind: 1,
            value: minutes,
        },
        60..=1439 => NoticeAgeBucket {
            kind: 2,
            value: minutes / 60,
        },
        1440..=2879 => NoticeAgeBucket { kind: 3, value: 1 },
        _ => NoticeAgeBucket {
            kind: 4,
            value: minutes / 1440,
        },
    }
}

/// Compact frame-coherency key verifying cached notice UI projections (`NoticeText` + bitmap).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NoticeProjectionKey {
    /// Immutable monotonic notice ID assigned by `NoticeList`.
    pub id: u64,
    /// Quantized age string bucket.
    pub age_bucket: NoticeAgeBucket,
    /// Whether clicking the notice can focus/open its source app or setting.
    pub has_open: bool,
    /// Whether an inline RGBA picture is attached.
    pub has_picture: bool,
    /// Picture width in pixels (`0` when absent).
    pub picture_w: u32,
    /// Picture height in pixels (`0` when absent).
    pub picture_h: u32,
}

impl NoticeProjectionKey {
    /// Returns `true` when the cached entry holds the same immutable notice image (`id` and image
    /// dimensions match), allowing zero-copy `ImageBitmap` `Arc` reuse even if `age_bucket` or
    /// `has_open` changed.
    #[inline]
    pub const fn same_picture(&self, other: &Self) -> bool {
        self.id == other.id
            && self.has_picture == other.has_picture
            && self.picture_w == other.picture_w
            && self.picture_h == other.picture_h
    }
}

/// Screen geometry inputs for [`compute_notice_panel_rect`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NoticePanelBoundsSpec {
    /// Desktop screen width in points.
    pub screen_w: f32,
    /// Desktop screen height in points.
    pub screen_h: f32,
    /// Panel width in points.
    pub width: f32,
    /// Menu bar height in points.
    pub top_bar_h: f32,
    /// Dock reserved bottom height in points.
    pub dock_area_h: f32,
    /// Outer spacing margin in points.
    pub gap: f32,
    /// Preferred maximum panel height in points.
    pub panel_max_h: f32,
}

/// Computes `(x, y, width, height)` for the top-right notifications panel.
#[inline]
pub fn compute_notice_panel_rect(spec: &NoticePanelBoundsSpec) -> (f32, f32, f32, f32) {
    let x = spec.screen_w - spec.width - spec.gap;
    let y = spec.top_bar_h + spec.gap;
    let avail_h = (spec.screen_h - spec.top_bar_h - spec.dock_area_h - 2.0 * spec.gap).max(0.0);
    let height = spec.panel_max_h.min(avail_h);
    (x, y, spec.width, height)
}

// ============================================================================
// 5. 120 Hz VR Runtime Bus State & Telemetry Serialization (`vr_runtime.rs`)
// ============================================================================

/// Compact Copy summary of stream parameters needed by [`compute_vr_bus_session_state`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VrStreamParamsSummary {
    /// Negotiated eye width in pixels.
    pub eye_w: u32,
    /// Negotiated eye height in pixels.
    pub eye_h: u32,
    /// Refresh rate in Hz.
    pub refresh_hz: f32,
    /// `true` when H.264 is active (`false` = HEVC).
    pub is_h264: bool,
    /// Target bitrate in bits per second.
    pub bitrate_bps: u64,
}

/// Disconnected idle [`BusSessionState`] constant.
pub const DISCONNECTED_VR_BUS_SESSION_STATE: BusSessionState = BusSessionState {
    connected: false,
    eye_w: 0,
    eye_h: 0,
    fps: 0,
    codec: BusCodec::Hevc,
    focus: false,
    max_bitrate_mbps: 0,
};

/// Computes [`BusSessionState`] for `vr_runtime::snapshot_for_bus` with clamped finite bounds
/// matching `vr_runtime::VrRuntimeState::bus_session_state` bit-for-bit.
#[inline]
pub fn compute_vr_bus_session_state(
    connected: bool,
    focus_focused: bool,
    base: Option<VrStreamParamsSummary>,
    active_bitrate_bps: Option<u64>,
) -> BusSessionState {
    if !connected {
        return DISCONNECTED_VR_BUS_SESSION_STATE;
    }
    let eye_w = base.map_or(DEFAULT_UNFOVEATED_EYE_WIDTH, |s| {
        s.eye_w.clamp(64, MAX_NVENC_EYE_WIDTH) & !1
    });
    let eye_h = base.map_or(1796, |s| s.eye_h.clamp(64, MAX_NVENC_EYE_HEIGHT) & !1);
    let fps = base.map_or(90, |s| {
        if !s.refresh_hz.is_finite() || s.refresh_hz <= 0.0 {
            1
        } else {
            (s.refresh_hz as u32).clamp(1, 360)
        }
    });
    let codec = match base {
        Some(s) if s.is_h264 => BusCodec::H264,
        _ => BusCodec::Hevc,
    };
    let eff_bps = active_bitrate_bps.or_else(|| base.map(|s| s.bitrate_bps));
    let max_bitrate_mbps = eff_bps
        .map_or(80, |bps| (bps / 1_000_000) as u32)
        .clamp(1, 500);
    BusSessionState {
        connected: true,
        eye_w,
        eye_h,
        fps,
        codec,
        focus: focus_focused,
        max_bitrate_mbps,
    }
}

/// Borrowed snapshot of `VrRuntimeSummary` metrics for zero-alloc JSON serialization.
#[derive(Clone, Copy, Debug)]
pub struct VrRuntimeSummaryView<'a> {
    /// `true` while an attached VR app is running.
    pub game_runs: bool,
    /// Number of dropped/superseded eye queue overflows.
    pub eye_queue_overflows: u64,
    /// Number of non-suppressed IDR requests issued.
    pub idr_requests_issued: u64,
    /// Number of duplicate/cooldown IDR requests suppressed.
    pub idr_requests_suppressed: u64,
    /// Skipped host loopback audio frames.
    pub host_audio_skipped_frames: u64,
    /// Game audio queue overflows.
    pub game_audio_queue_overflows: u64,
    /// Active VR app name, if attached.
    pub game_name: Option<&'a str>,
    /// Optional owning `(instance, surface)` binding ids.
    pub game_owner_ids: Option<(u64, u64)>,
    /// `true` when headset client is focused.
    pub focus: bool,
    /// Total tracking datagrams ingested.
    pub tracking_samples: u64,
    /// Total eye frames submitted to the bus.
    pub eye_frames_submitted: u64,
    /// Total headset microphone packets received.
    pub mic_packets_received: u64,
}

#[inline]
fn push_bool_lit(out: &mut String, v: bool) {
    out.push_str(if v { "true" } else { "false" });
}

/// Appends the `VrRuntimeSummaryView` JSON object onto `out` WITHOUT clearing `out`, safe for
/// embedding inside larger JSON payloads.
pub fn append_vr_runtime_summary_json_into(out: &mut String, view: &VrRuntimeSummaryView<'_>) {
    out.reserve(256 + view.game_name.map_or(0, str::len));
    out.push_str("{\"game_runs\":");
    push_bool_lit(out, view.game_runs);
    out.push_str(",\"eye_queue_overflows\":");
    push_u64_dec(out, view.eye_queue_overflows);
    out.push_str(",\"idr_requests_issued\":");
    push_u64_dec(out, view.idr_requests_issued);
    out.push_str(",\"idr_requests_suppressed\":");
    push_u64_dec(out, view.idr_requests_suppressed);
    out.push_str(",\"host_audio_skipped_frames\":");
    push_u64_dec(out, view.host_audio_skipped_frames);
    out.push_str(",\"game_audio_queue_overflows\":");
    push_u64_dec(out, view.game_audio_queue_overflows);
    out.push_str(",\"game_name\":");
    write_json_opt_str(out, view.game_name);
    out.push_str(",\"game_owner\":");
    match view.game_owner_ids {
        Some((instance, surface)) => {
            out.push_str("{\"instance\":");
            push_u64_dec(out, instance);
            out.push_str(",\"surface\":");
            push_u64_dec(out, surface);
            out.push('}');
        }
        None => out.push_str("null"),
    }
    out.push_str(",\"focus\":");
    push_bool_lit(out, view.focus);
    out.push_str(",\"tracking_samples\":");
    push_u64_dec(out, view.tracking_samples);
    out.push_str(",\"eye_frames_submitted\":");
    push_u64_dec(out, view.eye_frames_submitted);
    out.push_str(",\"mic_packets_received\":");
    push_u64_dec(out, view.mic_packets_received);
    out.push('}');
}

/// Clears `out` and writes the standalone `VrRuntimeSummaryView` JSON object into `out`.
pub fn write_vr_runtime_summary_json_into(out: &mut String, view: &VrRuntimeSummaryView<'_>) {
    out.clear();
    append_vr_runtime_summary_json_into(out, view);
}

// ============================================================================
// 6. Storage Bridge Partition Status & Streaming Readdir JSON (`storage_bridge.rs`)
// ============================================================================

/// Canonical `(owner_label, rw)` projection matching `storage_bridge::partitions`.
#[inline]
pub const fn partition_owner_status(owner: PartitionOwner) -> (&'static str, bool) {
    match owner {
        PartitionOwner::HostReadOnly => ("host_ro", false),
        PartitionOwner::LegacyCranvol => ("legacy_cranvol", true),
        PartitionOwner::StorageService { rw, mounted, .. } => {
            if mounted {
                ("storage_service", rw)
            } else {
                ("storage_mounting", rw)
            }
        }
        PartitionOwner::Unmounting { .. } => ("unmounting", false),
    }
}

/// Initializes a streaming `host_vfs_op("readdir", ...)` JSON object into `out`.
#[inline]
pub fn write_host_vfs_readdir_prefix_into(out: &mut String) {
    out.clear();
    if out.capacity() < 128 {
        out.reserve(128 - out.capacity());
    }
    out.push_str("{\"entries\":[");
}

/// Streams one packed `VFS2` `OP_READDIR` reply page straight into `out` as JSON objects without
/// intermediate `FsDirEntry` or `String` allocations, skipping entries where `is_restricted(name)`
/// holds. Matches `storage_vfs_hotpath::write_host_vfs_readdir_json` byte-for-byte.
pub fn append_host_vfs_readdir_page_into(
    out: &mut String,
    payload: &[u8],
    first: &mut bool,
    mut is_restricted: impl FnMut(&str) -> bool,
) {
    for e in iter_readdir_page(payload) {
        if is_restricted(e.name) {
            continue;
        }
        if !*first {
            out.push(',');
        }
        *first = false;
        out.reserve(32 + e.name.len());
        out.push_str("{\"is_dir\":");
        push_bool_lit(out, e.is_dir);
        out.push_str(",\"name\":");
        write_json_str(out, e.name);
        out.push_str(",\"size\":");
        push_u64_dec(out, e.size);
        out.push('}');
    }
}

/// Closes a streaming `host_vfs_op("readdir", ...)` JSON object into `out` WITHOUT clearing `out`.
#[inline]
pub fn append_host_vfs_readdir_footer_into(out: &mut String, vol: &str, rw: bool) {
    out.reserve(32 + vol.len());
    out.push_str("],\"ok\":true,\"rw\":");
    push_bool_lit(out, rw);
    out.push_str(",\"vol\":");
    write_json_str(out, vol);
    out.push('}');
}

/// Formats `"{parent_rel}/{entry_name}"` into `out` after clearing `out`, reusing `out`'s buffer.
#[inline]
pub fn write_guest_folder_child_rel_into(parent_rel: &str, entry_name: &str, out: &mut String) {
    out.clear();
    out.reserve(parent_rel.len() + 1 + entry_name.len());
    out.push_str(parent_rel);
    out.push('/');
    out.push_str(entry_name);
}
