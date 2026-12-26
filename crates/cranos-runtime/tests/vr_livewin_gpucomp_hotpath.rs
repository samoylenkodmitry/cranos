use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::vr_bus::Codec as BusCodec;
use cranos_runtime::vr_host_hotpath::write_ipv6_link_local;
use cranos_runtime::vr_livewin_gpucomp_hotpath::{
    DisplayCancelJsonView, GpuCompositorStatusSnapshot, V2DockTaskJsonView, V2ModalScopeView,
    V2WindowJsonView, VrHostStatusView, VrPendingApprovalView, VrRuntimeStatusView,
    VrSessionSotaView, VrSessionStatusView, VrStreamParamsView, VrTimingView,
    VulkanSelfTestSnapshot, VulkanStatusSnapshot, WgpuCustomStatusSnapshot, hex_matches_bytes,
    push_pte_kv_into, push_pte_tslot_into, write_colon_pair_into, write_display_cancel_json_into,
    write_gpu_compositor_status_json_into, write_guest_session_tag_into, write_guest_subtitle_into,
    write_hex_lower_into, write_invalid_connector_err_into, write_next_window_label_into,
    write_numbered_label_into, write_nvidia_adapter_name_into, write_nvidia_driver_info_into,
    write_pci_bus_id_into, write_shader_stage_tag_into, write_still_saving_notice_into,
    write_unmap_cancel_json_into, write_v2_dock_task_json_into, write_v2_window_json_into,
    write_venus_exec_json_prefix_into, write_virtio_adapter_name_into,
    write_vr_lifted_window_label_into, write_vr_menu_request_reply_json_into,
    write_vr_nvidia_nvenc_name_into, write_vr_pairing_code_into, write_vr_status_json_into,
    write_vr_stream_config_json_into, write_vr_stream_update_json_into,
    write_vulkan_selftest_json_into, write_vulkan_status_json_into,
    write_wgpu_custom_status_json_into,
};
use cranos_runtime::vr_presentation::StreamPreferences;

struct CountingAlloc;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
            }
        });
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
            }
        });
        out
    }
}

fn measure_allocs<F: FnOnce()>(f: F) -> usize {
    THREAD_ALLOCS.with(|c| c.set(0));
    TRACKING.with(|t| t.set(true));
    f();
    TRACKING.with(|t| t.set(false));
    THREAD_ALLOCS.with(|c| c.get())
}

// Reference DOM mirroring serde_json::Value (BTreeMap alphabetical keys) for byte-exact parity and
// legacy allocation benchmarking.
#[derive(Clone, Debug)]
enum RefJson {
    Null,
    Bool(bool),
    U64(u64),
    I64(i64),
    F32(f32),
    Str(String),
    Raw(String),
    Array(Vec<RefJson>),
    Object(BTreeMap<String, RefJson>),
}

impl RefJson {
    fn obj(entries: Vec<(&str, RefJson)>) -> Self {
        let mut map = BTreeMap::new();
        for (k, v) in entries {
            map.insert(String::from(k), v);
        }
        Self::Object(map)
    }

    fn encode(&self) -> String {
        let mut out = String::new();
        self.encode_into(&mut out);
        out
    }

    fn encode_into(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::U64(n) => {
                let _ = write!(out, "{n}");
            }
            Self::I64(n) => {
                let _ = write!(out, "{n}");
            }
            Self::F32(f) => {
                if !f.is_finite() {
                    out.push_str("null");
                } else {
                    let start = out.len();
                    let _ = write!(out, "{f}");
                    if !out.as_bytes()[start..]
                        .iter()
                        .any(|&b| b == b'.' || b == b'e' || b == b'E')
                    {
                        out.push_str(".0");
                    }
                }
            }
            Self::Str(s) => {
                out.push('"');
                for ch in s.chars() {
                    match ch {
                        '"' => out.push_str("\\\""),
                        '\\' => out.push_str("\\\\"),
                        '\x08' => out.push_str("\\b"),
                        '\x0c' => out.push_str("\\f"),
                        '\n' => out.push_str("\\n"),
                        '\r' => out.push_str("\\r"),
                        '\t' => out.push_str("\\t"),
                        c if (c as u32) < 0x20 => {
                            let _ = write!(out, "\\u{:04x}", c as u32);
                        }
                        c => out.push(c),
                    }
                }
                out.push('"');
            }
            Self::Raw(raw) => out.push_str(raw),
            Self::Array(items) => {
                out.push('[');
                for (idx, item) in items.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    item.encode_into(out);
                }
                out.push(']');
            }
            Self::Object(map) => {
                out.push('{');
                for (idx, (k, v)) in map.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    Self::Str(k.clone()).encode_into(out);
                    out.push(':');
                    v.encode_into(out);
                }
                out.push('}');
            }
        }
    }
}

fn legacy_to_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn legacy_format_code(code: u32) -> String {
    let s = format!("{code:06}");
    let mid = s.len() / 2;
    format!("{} {}", &s[..mid], &s[mid..])
}

fn legacy_stream_prefs(prefs: StreamPreferences) -> RefJson {
    RefJson::obj(vec![
        ("scale_pct", RefJson::U64(u64::from(prefs.scale_pct))),
        ("fps", RefJson::U64(u64::from(prefs.refresh_hz))),
        (
            "bitrate_mbps",
            prefs
                .bitrate_mbps
                .map_or(RefJson::Null, |b| RefJson::U64(u64::from(b))),
        ),
        (
            "codec",
            RefJson::Str(String::from(match prefs.preferred_codec {
                BusCodec::Hevc => "hevc",
                BusCodec::H264 => "h264",
            })),
        ),
        ("predict_poses", RefJson::Bool(prefs.predict_poses)),
    ])
}

fn legacy_stream_params(p: &VrStreamParamsView<'_>) -> RefJson {
    RefJson::obj(vec![
        (
            "eye_size",
            RefJson::Array(vec![
                RefJson::U64(u64::from(p.eye_size[0])),
                RefJson::U64(u64::from(p.eye_size[1])),
            ]),
        ),
        ("refresh_hz", RefJson::F32(p.refresh_hz)),
        ("bitrate_mbps", RefJson::U64(p.bitrate_mbps)),
        ("codec", RefJson::Str(String::from(p.codec))),
        ("flip_y", RefJson::Bool(p.flip_y)),
    ])
}

fn legacy_timing(t: &VrTimingView) -> RefJson {
    let opt_f32 = |v: Option<f32>| v.map_or(RefJson::Null, RefJson::F32);
    RefJson::obj(vec![
        ("samples", RefJson::U64(t.samples)),
        ("horizon_ms", opt_f32(t.horizon_ms)),
        ("decode_ms_mean", opt_f32(t.decode_ms_mean)),
        ("pose_to_decode_ms_mean", opt_f32(t.pose_to_decode_ms_mean)),
        (
            "pose_to_display_ms_mean",
            opt_f32(t.pose_to_display_ms_mean),
        ),
        ("pose_to_display_ms_min", opt_f32(t.pose_to_display_ms_min)),
        ("pose_to_display_ms_max", opt_f32(t.pose_to_display_ms_max)),
    ])
}

fn legacy_vr_status_json(v: &VrHostStatusView<'_>) -> String {
    let fp = legacy_to_hex(v.fingerprint);
    let usb_ip = v.usb_ipv6.map(|ip| {
        let mut s = String::with_capacity(28);
        write_ipv6_link_local(&mut s, ip);
        s
    });
    let pending = v.pending_approval.as_ref().map(|p| {
        RefJson::obj(vec![
            ("client", RefJson::Str(String::from(p.client))),
            ("code", RefJson::Str(legacy_format_code(p.code))),
            ("code_raw", RefJson::U64(u64::from(p.code))),
            ("key_hex", RefJson::Str(legacy_to_hex(p.client_key))),
        ])
    });
    let session = v.session.as_ref().map(|s| {
        RefJson::obj(vec![
            ("transport", RefJson::Str(String::from(s.transport))),
            ("running", RefJson::Bool(s.running)),
            (
                "client",
                s.client
                    .map_or(RefJson::Null, |c| RefJson::Str(String::from(c))),
            ),
            ("desktop_enabled", RefJson::Bool(s.desktop_enabled)),
            ("lifted_windows", RefJson::U64(s.lifted_windows as u64)),
            ("recording", RefJson::Bool(s.recording)),
            ("frames_sent", RefJson::U64(s.frames_sent)),
            ("eye_frames_sent", RefJson::U64(s.eye_frames_sent)),
            (
                "eye_packetization_errors",
                RefJson::U64(s.eye_packetization_errors),
            ),
            ("display_frames_sent", RefJson::U64(s.display_frames_sent)),
            (
                "display_packetization_errors",
                RefJson::U64(s.display_packetization_errors),
            ),
            ("fps", RefJson::F32(s.fps)),
            ("mbps", RefJson::F32(s.mbps)),
            (
                "stream",
                s.stream
                    .as_ref()
                    .map_or(RefJson::Null, legacy_stream_params),
            ),
            ("timing", legacy_timing(&s.timing)),
            (
                "capture_source",
                RefJson::Str(String::from(s.capture_source)),
            ),
            (
                "sync_headset_captures",
                RefJson::Bool(s.sync_headset_captures),
            ),
            (
                "sota",
                RefJson::obj(vec![
                    (
                        "adaptive_bitrate_bps",
                        s.sota
                            .adaptive_bitrate_bps
                            .map_or(RefJson::Null, RefJson::U64),
                    ),
                    (
                        "bitrate_ceiling_bps",
                        s.sota
                            .bitrate_ceiling_bps
                            .map_or(RefJson::Null, RefJson::U64),
                    ),
                    ("paced_drops", RefJson::U64(s.sota.paced_drops)),
                    ("ltr_refreshes", RefJson::U64(s.sota.ltr_refreshes)),
                    ("idr_recoveries", RefJson::U64(s.sota.idr_recoveries)),
                    (
                        "hand_fallback_frames",
                        RefJson::U64(s.sota.hand_fallback_frames),
                    ),
                ]),
            ),
        ])
    });
    let rt = &v.vr_runtime;
    RefJson::obj(vec![
        (
            "protocol_version",
            RefJson::U64(u64::from(v.protocol_version)),
        ),
        ("host_name", RefJson::Str(String::from(v.host_name))),
        ("fingerprint", RefJson::Str(fp)),
        ("paired_count", RefJson::U64(v.paired_count as u64)),
        ("usb_ipv6", usb_ip.map_or(RefJson::Null, RefJson::Str)),
        ("discovery_replies", RefJson::U64(v.discovery_replies)),
        ("sessions_accepted", RefJson::U64(v.sessions_accepted)),
        ("gpu_lease_held", RefJson::Bool(v.gpu_lease_held)),
        ("gpu_lease_acquiring", RefJson::Bool(v.gpu_lease_acquiring)),
        (
            "gpu_lease_error",
            v.gpu_lease_error
                .map_or(RefJson::Null, |e| RefJson::Str(String::from(e))),
        ),
        (
            "nvenc_active_channels",
            RefJson::U64(v.nvenc_active_channels as u64),
        ),
        ("captures_stored", RefJson::U64(v.captures_stored as u64)),
        ("stream_prefs", legacy_stream_prefs(v.stream_prefs)),
        (
            "recommend",
            RefJson::Raw(String::from(v.recommend_json_raw)),
        ),
        (
            "benchmark_report",
            v.benchmark_report_json_raw
                .map_or(RefJson::Null, |r| RefJson::Raw(String::from(r))),
        ),
        ("pending_approval", pending.unwrap_or(RefJson::Null)),
        ("session", session.unwrap_or(RefJson::Null)),
        (
            "vr_runtime",
            RefJson::obj(vec![
                ("game_runs", RefJson::Bool(rt.game_runs)),
                (
                    "game_name",
                    rt.game_name
                        .map_or(RefJson::Null, |n| RefJson::Str(String::from(n))),
                ),
                ("game_fps", RefJson::F32(rt.game_fps)),
                ("eye_queue_overflows", RefJson::U64(rt.eye_queue_overflows)),
                ("idr_requests_issued", RefJson::U64(rt.idr_requests_issued)),
                (
                    "idr_requests_suppressed",
                    RefJson::U64(rt.idr_requests_suppressed),
                ),
                ("ipv4_udp_attempted", RefJson::U64(rt.ipv4_udp_attempted)),
                ("ipv4_udp_rejected", RefJson::U64(rt.ipv4_udp_rejected)),
                ("usb_udp_attempted", RefJson::U64(rt.usb_udp_attempted)),
                ("usb_udp_rejected", RefJson::U64(rt.usb_udp_rejected)),
                ("ipv4_tcp_rejected", RefJson::U64(rt.ipv4_tcp_rejected)),
                ("usb_tcp_rejected", RefJson::U64(rt.usb_tcp_rejected)),
                ("focus", RefJson::Str(String::from(rt.focus))),
                ("tracking_samples", RefJson::U64(rt.tracking_samples)),
                (
                    "eye_frames_submitted",
                    RefJson::U64(rt.eye_frames_submitted),
                ),
                (
                    "mic_packets_received",
                    RefJson::U64(rt.mic_packets_received),
                ),
                (
                    "host_audio_skipped_frames",
                    RefJson::U64(rt.host_audio_skipped_frames),
                ),
                (
                    "game_audio_queue_overflows",
                    RefJson::U64(rt.game_audio_queue_overflows),
                ),
            ]),
        ),
    ])
    .encode()
}

fn legacy_v2_window_json(w: &V2WindowJsonView<'_>) -> String {
    let modal_scope = match w.modal_scope {
        V2ModalScopeView::None => String::from("none"),
        V2ModalScopeView::Window(owner) => format!("window:{owner}"),
        V2ModalScopeView::Run(run) => format!("run:{run}"),
    };
    RefJson::obj(vec![
        ("host_id", RefJson::U64(w.host_id)),
        ("local_win_id", RefJson::U64(u64::from(w.local_win_id))),
        (
            "parent_host_id",
            w.parent_host_id.map_or(RefJson::Null, RefJson::U64),
        ),
        ("modal_scope", RefJson::Str(modal_scope)),
        ("launch_id", RefJson::U64(u64::from(w.launch_id))),
        ("session_surface", RefJson::U64(w.session_surface)),
        ("app_id", RefJson::Str(String::from(w.app_id))),
        ("app_label", RefJson::Str(String::from(w.app_label))),
        ("title", RefJson::Str(String::from(w.title))),
        ("kind", RefJson::Str(String::from(w.kind))),
        ("has_frame", RefJson::Bool(w.has_frame)),
        ("focused", RefJson::Bool(w.focused)),
        ("hidden_by_recovery", RefJson::Bool(w.hidden_by_recovery)),
        ("minimized", RefJson::Bool(w.minimized)),
        ("x", RefJson::I64(i64::from(w.x))),
        ("y", RefJson::I64(i64::from(w.y))),
        ("w", RefJson::I64(i64::from(w.w))),
        ("h", RefJson::I64(i64::from(w.h))),
    ])
    .encode()
}

fn legacy_v2_dock_task_json(t: &V2DockTaskJsonView<'_>) -> String {
    RefJson::obj(vec![
        ("host_id", RefJson::U64(t.host_id)),
        ("effective_target_id", RefJson::U64(t.effective_target_id)),
        ("app_label", RefJson::Str(String::from(t.app_label))),
        ("title", RefJson::Str(String::from(t.title))),
        ("dock_badge", RefJson::Str(String::from(t.dock_badge))),
        ("dock_label", RefJson::Str(String::from(t.dock_label))),
        ("focused", RefJson::Bool(t.focused)),
        ("blocked_by_modal", RefJson::Bool(t.blocked_by_modal)),
    ])
    .encode()
}

fn legacy_gpu_compositor_status_json(s: &GpuCompositorStatusSnapshot<'_>) -> String {
    format!(
        "{{\"backend\":\"{}\",\"preferred_backend\":\"{}\",\"gpu_attached\":{},\"width\":{},\"height\":{},\"swap_slots\":{},\"front_slot\":{},\"visible_seq\":{},\"gpu_completed_fence\":{},\"windows\":{},\"retired_backings\":{},\"skipped_presents\":{},\"aborted_frames\":{},\"alloc_failures\":{},\"fallback_frames\":{},\"gpu_frames\":{},\"gpu_last_us\":{},\"gpu_avg_us\":{},\"gpu_p99_us\":{},\"gpu_damaged_px\":{},\"cpu_frames\":{},\"cpu_last_us\":{},\"cpu_avg_us\":{},\"cpu_p99_us\":{},\"cpu_redrawn_px\":{},\"wgpu_gpu_composites\":{},\"wgpu_cpu_composites\":{},\"wgpu_layers_composited\":{},\"wgpu_damaged_px\":{},\"wgpu_zero_damage_skips\":{},\"backdrop_grants\":{},\"backdrop_scratch_bytes\":{},\"backdrop_scratch_cap_bytes\":{},\"backdrop_protected_substitutions\":{},\"backdrop_denied_requests\":{},\"backdrop_client_reclaims\":{},\"ui_frames\":{},\"ui_last_us\":{},\"ui_total_us\":{},\"ui_p99_us\":{},\"ui_compositions\":{},\"uploads\":{},\"zero_upload_frames\":{},\"upload_kib\":{},\"capture_reads\":{},\"capture_cache_hits\":{},\"capture_pins\":[{},{},{}],\"ui_pool_kib\":{},\"ui_pool_live_kib\":{},\"ui_pool_pending_retire_kib\":{},\"ui_pool_free_kib\":{},\"ui_pool_fragments\":{}}}\n",
        s.backend,
        s.preferred_backend,
        s.gpu_attached,
        s.width,
        s.height,
        s.swap_slots,
        s.front_slot,
        s.visible_seq,
        s.gpu_completed_fence,
        s.windows,
        s.retired_backings,
        s.skipped_presents,
        s.aborted_frames,
        s.alloc_failures,
        s.fallback_frames,
        s.gpu_frames,
        s.gpu_last_us,
        s.gpu_avg_us,
        s.gpu_p99_us,
        s.gpu_damaged_px,
        s.cpu_frames,
        s.cpu_last_us,
        s.cpu_avg_us,
        s.cpu_p99_us,
        s.cpu_redrawn_px,
        s.wgpu_gpu_composites,
        s.wgpu_cpu_composites,
        s.wgpu_layers_composited,
        s.wgpu_damaged_px,
        s.wgpu_zero_damage_skips,
        s.backdrop_grants,
        s.backdrop_scratch_bytes,
        s.backdrop_scratch_cap_bytes,
        s.backdrop_protected_substitutions,
        s.backdrop_denied_requests,
        s.backdrop_client_reclaims,
        s.ui_frames,
        s.ui_last_us,
        s.ui_total_us,
        s.ui_p99_us,
        s.ui_compositions,
        s.uploads,
        s.zero_upload_frames,
        s.upload_kib,
        s.capture_reads,
        s.capture_cache_hits,
        s.capture_pins[0],
        s.capture_pins[1],
        s.capture_pins[2],
        s.ui_pool_kib,
        s.ui_pool_live_kib,
        s.ui_pool_pending_retire_kib,
        s.ui_pool_free_kib,
        s.ui_pool_fragments,
    )
}

fn legacy_wgpu_custom_status_json(s: &WgpuCustomStatusSnapshot) -> String {
    format!(
        "{{\"enabled\":true,\"buffers\":{},\"vram_buffers\":{},\"textures\":{},\"vram_textures\":{},\"shaders\":{},\"naga_shaders\":{},\"passthrough_shaders\":{},\"passthrough_words\":{},\"pack_count\":{},\"pack_entries\":{},\"pack_hits\":{},\"pack_misses\":{},\"shader_handles\":{},\"expected_compiler_id\":\"{:#018x}\",\"dma_copies\":{},\"cpu_copies\":{},\"compute_dispatches\":{},\"render_passes\":{},\"draws\":{},\"submits\":{},\"llm_yields\":{}}}\n",
        s.buffers,
        s.vram_buffers,
        s.textures,
        s.vram_textures,
        s.shaders,
        s.naga_shaders,
        s.passthrough_shaders,
        s.passthrough_words,
        s.pack_count,
        s.pack_entries,
        s.pack_hits,
        s.pack_misses,
        s.shader_handles,
        s.expected_compiler_id,
        s.dma_copies,
        s.cpu_copies,
        s.compute_dispatches,
        s.render_passes,
        s.draws,
        s.submits,
        s.llm_yields,
    )
}

fn legacy_vulkan_status_json(s: &VulkanStatusSnapshot<'_>) -> String {
    let mut out = String::with_capacity(384);
    let _ = write!(
        out,
        "{{\"ready\":{},\"gpu_service_active\":{},\"vram_mode\":{:?},\"slab_mib\":{},\"gop_size\":\"",
        s.ready, s.gpu_service_active, s.vram_mode, s.slab_mib,
    );
    match s.gop_dims {
        Some((w, h)) => {
            let _ = write!(out, "{w}x{h}");
        }
        None => out.push_str("none"),
    }
    let _ = write!(
        out,
        "\",\"pdisp_vline\":{},\"total_submits\":{},\"total_render_passes\":{},\"total_compute_dispatches\":{},\"total_dma_copies\":{},\"total_zero_copy_presents\":{},\"total_venus_cmds\":{},\"last_us\":{{\"render_3d\":{},\"compute\":{},\"dma_1mib\":{},\"present\":{},\"venus_roundtrip\":{}}}}}",
        s.pdisp_vline,
        s.total_submits,
        s.total_render_passes,
        s.total_compute_dispatches,
        s.total_dma_copies,
        s.total_zero_copy_presents,
        s.total_venus_cmds,
        s.last_render_us,
        s.last_compute_us,
        s.last_dma_us,
        s.last_present_us,
        s.last_venus_us,
    );
    out
}

fn legacy_vulkan_selftest_json(s: &VulkanSelfTestSnapshot<'_>) -> String {
    format!(
        "{{\"ok\":{},\"device\":{:?},\"linux_gpu_vm_used\":false,\"vram_mode\":{:?},\"init_us\":{},\"swapchain\":{{\"images\":2,\"indexed_quad\":true,\"tic_tsc_bound\":true,\"composite_ok\":{},\"composite_passes\":{},\"stereo_ok\":{}}},\"render_3d\":{{\"ok\":{},\"us\":{},\"size\":\"256x256\",\"corner_rgba\":[{},{},{},{}],\"center_rgba\":[{},{},{},{}],\"fnv1a64\":\"{:#018x}\"}},\"compute\":{{\"ok\":{},\"us\":{},\"size\":\"256x256\",\"fnv1a64\":\"{:#018x}\"}},\"dma_copy_1mib\":{{\"ok\":{},\"us\":{},\"approx_mib_s\":{}}},\"zero_copy_present\":{{\"ok\":{},\"us\":{},\"present_seq\":{},\"pdisp_vline\":{},\"cpu_bytes_copied\":0}},\"venus_native\":{{\"ok\":{},\"cmds\":{},\"replies\":{},\"us\":{}}},\"timeline_semaphore\":{},\"fence_signaled\":{},\"slab_used_kib\":{},\"vram_reclaimed\":{}}}\n",
        s.all_ok,
        s.device_name,
        s.vram_mode,
        s.init_us,
        s.composite_ok,
        s.composite_passes,
        s.stereo_ok,
        s.gfx_ok,
        s.render_3d_us,
        s.corner_px[0],
        s.corner_px[1],
        s.corner_px[2],
        s.corner_px[3],
        s.center_px[0],
        s.center_px[1],
        s.center_px[2],
        s.center_px[3],
        s.rt_fnv,
        s.comp_ok,
        s.compute_us,
        s.comp_fnv,
        s.dma_ok,
        s.dma_1mib_us,
        s.dma_mbs,
        s.present_ok,
        s.present_us,
        s.present_seq,
        s.head_vline,
        s.venus_ok,
        s.venus_cmds,
        s.venus_replies,
        s.venus_us,
        s.sem_val,
        s.fence_sig,
        s.peak_slab_used_kib,
        s.vram_reclaimed,
    )
}

fn sample_vr_status<'a>(fp: &'a [u8], key: &'a [u8]) -> VrHostStatusView<'a> {
    VrHostStatusView {
        protocol_version: 26,
        host_name: "CranOS",
        fingerprint: fp,
        paired_count: 3,
        usb_ipv6: Some([
            0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0x02, 0x11, 0x22, 0xff, 0xfe, 0x33, 0x44, 0x55,
        ]),
        discovery_replies: 42,
        sessions_accepted: 7,
        gpu_lease_held: true,
        gpu_lease_acquiring: false,
        gpu_lease_error: Some("transient \"busy\" retry\nline2"),
        nvenc_active_channels: 2,
        captures_stored: 11,
        stream_prefs: StreamPreferences {
            scale_pct: 100,
            refresh_hz: 120,
            bitrate_mbps: Some(250),
            preferred_codec: BusCodec::Hevc,
            predict_poses: true,
        },
        recommend_json_raw: "{\"state\":\"idle\",\"steps\":0}",
        benchmark_report_json_raw: Some("{\"fps\":120.0,\"ok\":true}"),
        pending_approval: Some(VrPendingApprovalView {
            client: "Quest 3 \"Dev\"\tUnit",
            code: 40_912,
            client_key: key,
        }),
        session: Some(VrSessionStatusView {
            transport: "usb",
            running: true,
            client: Some("Meta Quest 3"),
            desktop_enabled: true,
            lifted_windows: 2,
            recording: false,
            frames_sent: 14_400,
            eye_frames_sent: 14_000,
            eye_packetization_errors: 1,
            display_frames_sent: 400,
            display_packetization_errors: 0,
            fps: 119.94,
            mbps: 248.5,
            stream: Some(VrStreamParamsView {
                eye_size: [2064, 2208],
                refresh_hz: 120.0,
                bitrate_mbps: 250,
                codec: "hevc",
                flip_y: false,
            }),
            timing: VrTimingView {
                samples: 240,
                horizon_ms: Some(16.5),
                decode_ms_mean: Some(3.25),
                pose_to_decode_ms_mean: Some(8.75),
                pose_to_display_ms_mean: Some(14.0),
                pose_to_display_ms_min: Some(11.25),
                pose_to_display_ms_max: Some(18.5),
            },
            capture_source: "desktop",
            sync_headset_captures: true,
            sota: VrSessionSotaView {
                adaptive_bitrate_bps: Some(240_000_000),
                bitrate_ceiling_bps: Some(300_000_000),
                paced_drops: 2,
                ltr_refreshes: 9,
                idr_recoveries: 1,
                hand_fallback_frames: 4,
            },
        }),
        vr_runtime: VrRuntimeStatusView {
            game_runs: true,
            game_name: Some("Half-Life: Alyx"),
            game_fps: 120.0,
            eye_queue_overflows: 0,
            idr_requests_issued: 3,
            idr_requests_suppressed: 12,
            ipv4_udp_attempted: 1000,
            ipv4_udp_rejected: 2,
            usb_udp_attempted: 980_000,
            usb_udp_rejected: 0,
            ipv4_tcp_rejected: 0,
            usb_tcp_rejected: 1,
            focus: "focused",
            tracking_samples: 72_000,
            eye_frames_submitted: 14_000,
            mic_packets_received: 5_000,
            host_audio_skipped_frames: 3,
            game_audio_queue_overflows: 0,
        },
    }
}

fn sample_gpu_compositor_status() -> GpuCompositorStatusSnapshot<'static> {
    GpuCompositorStatusSnapshot {
        backend: "gpu_textured_quad",
        preferred_backend: "gpu_textured_quad",
        gpu_attached: true,
        width: 2560,
        height: 1440,
        swap_slots: 3,
        front_slot: 2,
        visible_seq: 98_765,
        gpu_completed_fence: 98_764,
        windows: 6,
        retired_backings: 1,
        skipped_presents: 4,
        aborted_frames: 0,
        alloc_failures: 0,
        fallback_frames: 2,
        gpu_frames: 98_763,
        gpu_last_us: 412,
        gpu_avg_us: 398,
        gpu_p99_us: 710,
        gpu_damaged_px: 12_345_678_901,
        cpu_frames: 2,
        cpu_last_us: 1_900,
        cpu_avg_us: 1_850,
        cpu_p99_us: 2_010,
        cpu_redrawn_px: 7_372_800,
        wgpu_gpu_composites: 55_000,
        wgpu_cpu_composites: 3,
        wgpu_layers_composited: 310_000,
        wgpu_damaged_px: 999_888_777,
        wgpu_zero_damage_skips: 4_321,
        backdrop_grants: 2,
        backdrop_scratch_bytes: 8_388_608,
        backdrop_scratch_cap_bytes: 33_554_432,
        backdrop_protected_substitutions: 5,
        backdrop_denied_requests: 1,
        backdrop_client_reclaims: 2,
        ui_frames: 98_765,
        ui_last_us: 280,
        ui_total_us: 29_100_000,
        ui_p99_us: 540,
        ui_compositions: 98_765,
        uploads: 1_234,
        zero_upload_frames: 97_531,
        upload_kib: 65_536,
        capture_reads: 18,
        capture_cache_hits: 140,
        capture_pins: [0, 1, 0],
        ui_pool_kib: 131_072,
        ui_pool_live_kib: 48_128,
        ui_pool_pending_retire_kib: 2_048,
        ui_pool_free_kib: 80_896,
        ui_pool_fragments: 7,
    }
}

fn sample_wgpu_custom_status() -> WgpuCustomStatusSnapshot {
    WgpuCustomStatusSnapshot {
        buffers: 412,
        vram_buffers: 380,
        textures: 96,
        vram_textures: 92,
        shaders: 44,
        naga_shaders: 38,
        passthrough_shaders: 6,
        passthrough_words: 12_288,
        pack_count: 3,
        pack_entries: 128,
        pack_hits: 950,
        pack_misses: 4,
        shader_handles: 39,
        expected_compiler_id: 0x0123_4567_89ab_cdef,
        dma_copies: 8_420,
        cpu_copies: 12,
        compute_dispatches: 14_200,
        render_passes: 55_000,
        draws: 440_000,
        submits: 55_000,
        llm_yields: 19,
    }
}

fn sample_vulkan_status() -> VulkanStatusSnapshot<'static> {
    VulkanStatusSnapshot {
        ready: true,
        gpu_service_active: false,
        vram_mode: "desktop_only",
        slab_mib: 512,
        gop_dims: Some((2560, 1440)),
        pdisp_vline: 1084,
        total_submits: 12_345,
        total_render_passes: 6_789,
        total_compute_dispatches: 2_345,
        total_dma_copies: 4_567,
        total_zero_copy_presents: 6_788,
        total_venus_cmds: 98_765,
        last_render_us: 312,
        last_compute_us: 144,
        last_dma_us: 89,
        last_present_us: 52,
        last_venus_us: 210,
    }
}

fn sample_vulkan_selftest() -> VulkanSelfTestSnapshot<'static> {
    VulkanSelfTestSnapshot {
        all_ok: true,
        device_name: "NVIDIA GeForce RTX 2070 (TU106M)",
        vram_mode: "desktop_only",
        init_us: 1_240,
        composite_ok: true,
        composite_passes: 4,
        stereo_ok: true,
        gfx_ok: true,
        render_3d_us: 380,
        corner_px: [16, 32, 64, 255],
        center_px: [255, 128, 0, 255],
        rt_fnv: 0x00ab_cdef_1234_5678,
        comp_ok: true,
        compute_us: 120,
        comp_fnv: 0xfedc_ba98_7654_3210,
        dma_ok: true,
        dma_1mib_us: 100,
        dma_mbs: 10_000,
        present_ok: true,
        present_us: 45,
        present_seq: 9,
        head_vline: 512,
        venus_ok: true,
        venus_cmds: 14,
        venus_replies: 6,
        venus_us: 260,
        sem_val: 3,
        fence_sig: true,
        peak_slab_used_kib: 4_096,
        vram_reclaimed: true,
    }
}

// Strict recursive RFC 8259 JSON structural validator to prove adversarial outputs remain valid.
fn validate_json_syntax(input: &str) -> Result<(), String> {
    struct Parser<'a> {
        b: &'a [u8],
        pos: usize,
    }
    impl<'a> Parser<'a> {
        fn skip_ws(&mut self) {
            while self.pos < self.b.len()
                && matches!(self.b[self.pos], b' ' | b'\n' | b'\r' | b'\t')
            {
                self.pos += 1;
            }
        }
        fn parse_value(&mut self) -> Result<(), String> {
            self.skip_ws();
            if self.pos >= self.b.len() {
                return Err(String::from("unexpected EOF"));
            }
            match self.b[self.pos] {
                b'{' => self.parse_obj(),
                b'[' => self.parse_arr(),
                b'"' => self.parse_str(),
                b't' => self.expect_lit(b"true"),
                b'f' => self.expect_lit(b"false"),
                b'n' => self.expect_lit(b"null"),
                b'-' | b'0'..=b'9' => self.parse_num(),
                c => Err(format!("unexpected byte {c:#x} at {}", self.pos)),
            }
        }
        fn expect_lit(&mut self, lit: &[u8]) -> Result<(), String> {
            if self.b[self.pos..].starts_with(lit) {
                self.pos += lit.len();
                Ok(())
            } else {
                Err(format!("expected literal at {}", self.pos))
            }
        }
        fn parse_str(&mut self) -> Result<(), String> {
            self.pos += 1;
            while self.pos < self.b.len() {
                let c = self.b[self.pos];
                if c == b'"' {
                    self.pos += 1;
                    return Ok(());
                }
                if c < 0x20 {
                    return Err(format!("unescaped control {c:#x} at {}", self.pos));
                }
                if c == b'\\' {
                    self.pos += 1;
                    if self.pos >= self.b.len() {
                        return Err(String::from("truncated escape"));
                    }
                    match self.b[self.pos] {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => self.pos += 1,
                        b'u' => {
                            if self.pos + 5 > self.b.len() {
                                return Err(String::from("truncated \\u escape"));
                            }
                            for &h in &self.b[self.pos + 1..self.pos + 5] {
                                if !h.is_ascii_hexdigit() {
                                    return Err(String::from("bad \\u hex"));
                                }
                            }
                            self.pos += 5;
                        }
                        e => return Err(format!("bad escape {e:#x}")),
                    }
                } else {
                    self.pos += 1;
                }
            }
            Err(String::from("unterminated string"))
        }
        fn parse_num(&mut self) -> Result<(), String> {
            if self.b[self.pos] == b'-' {
                self.pos += 1;
            }
            if self.pos >= self.b.len() || !self.b[self.pos].is_ascii_digit() {
                return Err(format!("bad number at {}", self.pos));
            }
            if self.b[self.pos] == b'0' {
                self.pos += 1;
            } else {
                while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
                    self.pos += 1;
                }
            }
            if self.pos < self.b.len() && self.b[self.pos] == b'.' {
                self.pos += 1;
                if self.pos >= self.b.len() || !self.b[self.pos].is_ascii_digit() {
                    return Err(String::from("bad fractional digits"));
                }
                while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
                    self.pos += 1;
                }
            }
            if self.pos < self.b.len() && matches!(self.b[self.pos], b'e' | b'E') {
                self.pos += 1;
                if self.pos < self.b.len() && matches!(self.b[self.pos], b'+' | b'-') {
                    self.pos += 1;
                }
                if self.pos >= self.b.len() || !self.b[self.pos].is_ascii_digit() {
                    return Err(String::from("bad exponent"));
                }
                while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
                    self.pos += 1;
                }
            }
            Ok(())
        }
        fn parse_arr(&mut self) -> Result<(), String> {
            self.pos += 1;
            self.skip_ws();
            if self.pos < self.b.len() && self.b[self.pos] == b']' {
                self.pos += 1;
                return Ok(());
            }
            loop {
                self.parse_value()?;
                self.skip_ws();
                if self.pos >= self.b.len() {
                    return Err(String::from("unterminated array"));
                }
                match self.b[self.pos] {
                    b',' => self.pos += 1,
                    b']' => {
                        self.pos += 1;
                        return Ok(());
                    }
                    c => return Err(format!("expected , or ] got {c:#x}")),
                }
            }
        }
        fn parse_obj(&mut self) -> Result<(), String> {
            self.pos += 1;
            self.skip_ws();
            if self.pos < self.b.len() && self.b[self.pos] == b'}' {
                self.pos += 1;
                return Ok(());
            }
            loop {
                self.skip_ws();
                if self.pos >= self.b.len() || self.b[self.pos] != b'"' {
                    return Err(format!("expected object key at {}", self.pos));
                }
                self.parse_str()?;
                self.skip_ws();
                if self.pos >= self.b.len() || self.b[self.pos] != b':' {
                    return Err(format!("expected : at {}", self.pos));
                }
                self.pos += 1;
                self.parse_value()?;
                self.skip_ws();
                if self.pos >= self.b.len() {
                    return Err(String::from("unterminated object"));
                }
                match self.b[self.pos] {
                    b',' => self.pos += 1,
                    b'}' => {
                        self.pos += 1;
                        return Ok(());
                    }
                    c => return Err(format!("expected , or }} got {c:#x}")),
                }
            }
        }
    }
    let mut p = Parser {
        b: input.as_bytes(),
        pos: 0,
    };
    p.parse_value()?;
    p.skip_ws();
    if p.pos != p.b.len() {
        return Err(format!("trailing bytes at {}", p.pos));
    }
    Ok(())
}

#[test]
fn parity_vr_host_streamers_and_hex_codes() {
    let all_bytes: Vec<u8> = (0u8..=255).collect();
    let mut hex_out = String::with_capacity(512);
    write_hex_lower_into(&mut hex_out, &all_bytes);
    let legacy_hex = legacy_to_hex(&all_bytes);
    assert_eq!(hex_out, legacy_hex);
    assert!(hex_matches_bytes(&all_bytes, &hex_out));
    assert!(!hex_matches_bytes(
        &all_bytes,
        &hex_out.to_ascii_uppercase()
    ));
    assert!(!hex_matches_bytes(
        &all_bytes,
        &hex_out[..hex_out.len() - 2]
    ));

    for code in [
        0u32,
        1,
        42,
        999,
        1_000,
        40_912,
        123_456,
        999_999,
        1_234_567,
        u32::MAX,
    ] {
        let mut out = String::with_capacity(16);
        write_vr_pairing_code_into(&mut out, code);
        assert_eq!(out, legacy_format_code(code), "code={code}");
    }

    let fp = [0x01u8, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef];
    let key = [0xfe; 32];
    let active_view = sample_vr_status(&fp, &key);
    let mut out = String::with_capacity(2048);
    write_vr_status_json_into(&mut out, &active_view);
    assert_eq!(out, legacy_vr_status_json(&active_view));
    validate_json_syntax(&out).unwrap();

    // Idle / None session & None optional fields parity.
    let mut idle_view = active_view;
    idle_view.usb_ipv6 = None;
    idle_view.gpu_lease_error = None;
    idle_view.benchmark_report_json_raw = None;
    idle_view.pending_approval = None;
    idle_view.session = None;
    idle_view.vr_runtime.game_runs = false;
    idle_view.vr_runtime.game_name = None;
    idle_view.vr_runtime.game_fps = 0.0;
    idle_view.stream_prefs.bitrate_mbps = None;
    idle_view.stream_prefs.preferred_codec = BusCodec::H264;
    write_vr_status_json_into(&mut out, &idle_view);
    assert_eq!(out, legacy_vr_status_json(&idle_view));
    validate_json_syntax(&out).unwrap();

    // GET /vr/stream parity (active + idle).
    let active_stream = active_view.session.unwrap().stream.unwrap();
    let active_timing = active_view.session.unwrap().timing;
    write_vr_stream_config_json_into(
        &mut out,
        active_view.stream_prefs,
        Some(&active_stream),
        Some(&active_timing),
    );
    let expected_stream = RefJson::obj(vec![
        (
            "stream_prefs",
            legacy_stream_prefs(active_view.stream_prefs),
        ),
        ("active_stream", legacy_stream_params(&active_stream)),
        ("timing", legacy_timing(&active_timing)),
    ])
    .encode();
    assert_eq!(out, expected_stream);
    validate_json_syntax(&out).unwrap();

    write_vr_stream_config_json_into(&mut out, idle_view.stream_prefs, None, None);
    let expected_stream_none = RefJson::obj(vec![
        ("stream_prefs", legacy_stream_prefs(idle_view.stream_prefs)),
        ("active_stream", RefJson::Null),
        ("timing", RefJson::Null),
    ])
    .encode();
    assert_eq!(out, expected_stream_none);

    // POST /vr/stream parity (with and without persistence_warning).
    write_vr_stream_update_json_into(
        &mut out,
        false,
        Some("ESP disk read-only"),
        "Applied 120 Hz HEVC",
        active_view.stream_prefs,
        Some(&active_stream),
    );
    let expected_update = format!(
        "{}\n",
        RefJson::obj(vec![
            ("ok", RefJson::Bool(true)),
            ("persisted", RefJson::Bool(false)),
            (
                "persistence_warning",
                RefJson::Str(String::from("ESP disk read-only")),
            ),
            ("message", RefJson::Str(String::from("Applied 120 Hz HEVC"))),
            (
                "stream_prefs",
                legacy_stream_prefs(active_view.stream_prefs)
            ),
            ("active_stream", legacy_stream_params(&active_stream)),
        ])
        .encode()
    );
    assert_eq!(out, expected_update);
    validate_json_syntax(&out).unwrap();

    // POST /vr/menu/request parity.
    write_vr_menu_request_reply_json_into(
        &mut out,
        Some("Switched codec to \"HEVC\""),
        "{\"ready\":true}",
    );
    let expected_menu = RefJson::obj(vec![
        ("ok", RefJson::Bool(true)),
        (
            "notice",
            RefJson::Str(String::from("Switched codec to \"HEVC\"")),
        ),
        ("recommend", RefJson::Raw(String::from("{\"ready\":true}"))),
    ])
    .encode();
    assert_eq!(out, expected_menu);
    validate_json_syntax(&out).unwrap();

    write_vr_lifted_window_label_into(&mut out, 17);
    assert_eq!(out, "Lifted Window #17");
    write_vr_nvidia_nvenc_name_into(&mut out, 0x10de, 0x1f07);
    assert_eq!(out, "NVIDIA GPU [10de:1f07] (NVENC)");
    write_vr_nvidia_nvenc_name_into(&mut out, 0x00ab, 0x000f);
    assert_eq!(out, "NVIDIA GPU [00ab:000f] (NVENC)");
}

#[test]
fn parity_live_window_gpu_bridge_vulkan_and_compositor() {
    let mut out = String::with_capacity(2048);

    // Live window V2 window & dock JSON.
    for (scope, parent) in [
        (V2ModalScopeView::None, None),
        (V2ModalScopeView::Window(1002), Some(1002)),
        (V2ModalScopeView::Run(77), Some(1001)),
    ] {
        let win = V2WindowJsonView {
            host_id: 1005,
            local_win_id: 12,
            parent_host_id: parent,
            modal_scope: scope,
            launch_id: 9,
            session_surface: 4,
            app_id: "org.chromium.Chromium",
            app_label: "Chrome",
            title: "Docs — \"CranOS\"\nTab\\1",
            kind: "dialog",
            has_frame: true,
            focused: true,
            hidden_by_recovery: false,
            minimized: false,
            x: -32,
            y: 48,
            w: 1280,
            h: 720,
        };
        write_v2_window_json_into(&mut out, &win);
        assert_eq!(out, legacy_v2_window_json(&win));
        validate_json_syntax(&out).unwrap();
    }

    let dock = V2DockTaskJsonView {
        host_id: 1005,
        effective_target_id: 1009,
        app_label: "Chrome",
        title: "Settings",
        dock_badge: "CH",
        dock_label: "Chrome — Settings",
        focused: true,
        blocked_by_modal: true,
    };
    write_v2_dock_task_json_into(&mut out, &dock);
    assert_eq!(out, legacy_v2_dock_task_json(&dock));
    validate_json_syntax(&out).unwrap();

    write_guest_subtitle_into(&mut out, true, 1920, 1080);
    assert_eq!(out, "Saved    1920 x 1080");
    write_guest_subtitle_into(&mut out, false, 1280, 720);
    assert_eq!(out, "Temporary    1280 x 720");
    write_guest_session_tag_into(&mut out, 42);
    assert_eq!(out, "guest:session:42");
    write_next_window_label_into(&mut out, 3);
    assert_eq!(out, "Next Window (3)");
    write_numbered_label_into(&mut out, "Window #", 8);
    assert_eq!(out, "Window #8");
    write_numbered_label_into(&mut out, "Container #", 2);
    assert_eq!(out, "Container #2");
    write_still_saving_notice_into(&mut out, "Firefox");
    assert_eq!(out, "Firefox still saves its files.");

    // GPU bridge cancels & connector error.
    out.clear();
    let cancel = DisplayCancelJsonView {
        instance: 2,
        surface_id: 7,
        generation: 11,
        seq: 99,
        copies: 4,
        renderer_pending: true,
    };
    write_display_cancel_json_into(&mut out, Some(&cancel));
    assert_eq!(
        out,
        "{\"instance\":2,\"surface_id\":7,\"generation\":11,\"seq\":99,\"copies\":4,\"renderer_pending\":true}"
    );
    validate_json_syntax(&out).unwrap();
    out.clear();
    write_display_cancel_json_into(&mut out, None);
    assert_eq!(out, "null");

    out.clear();
    write_unmap_cancel_json_into(&mut out, Some((2, 7, 15)));
    assert_eq!(out, "{\"instance\":2,\"surface_id\":7,\"revocation\":15}");
    validate_json_syntax(&out).unwrap();
    out.clear();
    write_unmap_cancel_json_into(&mut out, None);
    assert_eq!(out, "null");

    write_invalid_connector_err_into(&mut out, "DP-99");
    assert_eq!(out, "invalid display connector name 'DP-99'");

    // Vulkan status, selftest, and venus prefix.
    let vk_st = sample_vulkan_status();
    write_vulkan_status_json_into(&mut out, &vk_st);
    assert_eq!(out, legacy_vulkan_status_json(&vk_st));
    validate_json_syntax(&out).unwrap();

    let mut vk_st_none = vk_st;
    vk_st_none.gop_dims = None;
    write_vulkan_status_json_into(&mut out, &vk_st_none);
    assert_eq!(out, legacy_vulkan_status_json(&vk_st_none));
    validate_json_syntax(&out).unwrap();

    let vk_self = sample_vulkan_selftest();
    write_vulkan_selftest_json_into(&mut out, &vk_self);
    assert_eq!(out, legacy_vulkan_selftest_json(&vk_self));
    validate_json_syntax(&out).unwrap();

    write_venus_exec_json_prefix_into(&mut out, 14, 128, 350);
    assert_eq!(
        out,
        "{\"ok\":true,\"linux_gpu_vm_used\":false,\"cmds\":14,\"reply_bytes\":128,\"us\":350,\"reply_hex\":\""
    );

    // GPU compositor 52-field status JSON.
    let comp = sample_gpu_compositor_status();
    write_gpu_compositor_status_json_into(&mut out, &comp);
    assert_eq!(out, legacy_gpu_compositor_status_json(&comp));
    validate_json_syntax(&out).unwrap();

    // wgpu_custom 21-field status JSON & adapter/tag/PTE formatters.
    let wgpu = sample_wgpu_custom_status();
    write_wgpu_custom_status_json_into(&mut out, &wgpu);
    assert_eq!(out, legacy_wgpu_custom_status_json(&wgpu));
    validate_json_syntax(&out).unwrap();

    write_shader_stage_tag_into(&mut out, "ui_quad", "fs_main", 0x0012_3456_789a_bcde);
    assert_eq!(out, "ui_quad:fs_main:0x00123456789abcde");
    write_colon_pair_into(&mut out, "blur", "main");
    assert_eq!(out, "blur:main");
    write_pci_bus_id_into(&mut out, 0x01, 0x00, 0);
    assert_eq!(out, "0000:01:00.0");
    write_pci_bus_id_into(&mut out, 0xab, 0x0c, 7);
    assert_eq!(out, "0000:ab:0c.7");
    write_nvidia_adapter_name_into(&mut out, "Turing", 0x10de, 0x1f14);
    assert_eq!(out, "CranOS NVIDIA Turing (10de:1f14)");
    write_nvidia_driver_info_into(&mut out, "Turing");
    assert_eq!(out, "0xC46F/0xC5B5/0xC5C0 (Turing)");
    write_virtio_adapter_name_into(&mut out, 0x1050);
    assert_eq!(out, "CranOS virtio-gpu (1af4:1050)");

    out.clear();
    push_pte_tslot_into(&mut out, 4, true, 0x40000);
    push_pte_kv_into(&mut out, "rt", "PTE[valid]");
    push_pte_kv_into(&mut out, "vs", "PTE[ro]");
    assert_eq!(out, "tslot=4/bl=true/sz=0x40000 rt=PTE[valid] vs=PTE[ro]");
}

#[test]
fn adversarial_probes_600_plus_malformed_utf8_floats_and_hex() {
    let mut probes = 0usize;
    let mut out = String::with_capacity(4096);

    // 1. 128 ASCII control & printable char probes + UTF-8 emojis/CJK in JSON fields.
    let fp = [0u8; 32];
    let key = [0x5au8; 32];
    for b in 0u8..=127u8 {
        let ch = b as char;
        let hostile = format!("dev_{ch}_\"\\/\t\r\n");
        let mut view = sample_vr_status(&fp, &key);
        view.host_name = &hostile;
        view.gpu_lease_error = Some(&hostile);
        view.vr_runtime.game_name = Some(&hostile);
        write_vr_status_json_into(&mut out, &view);
        validate_json_syntax(&out).unwrap_or_else(|e| panic!("vr_status byte {b:#x}: {e}"));
        assert_eq!(out, legacy_vr_status_json(&view));

        let win = V2WindowJsonView {
            host_id: u64::from(b),
            local_win_id: u32::from(b),
            parent_host_id: if b % 2 == 0 { Some(u64::MAX) } else { None },
            modal_scope: match b % 3 {
                0 => V2ModalScopeView::None,
                1 => V2ModalScopeView::Window(u64::MAX),
                _ => V2ModalScopeView::Run(0),
            },
            launch_id: u32::MAX,
            session_surface: u64::MAX,
            app_id: &hostile,
            app_label: "🌍日本語🦀",
            title: &hostile,
            kind: "popup",
            has_frame: b % 2 == 1,
            focused: false,
            hidden_by_recovery: true,
            minimized: true,
            x: if b % 2 == 0 { i32::MIN } else { i32::MAX },
            y: -1,
            w: 0,
            h: i32::MAX,
        };
        write_v2_window_json_into(&mut out, &win);
        validate_json_syntax(&out).unwrap_or_else(|e| panic!("v2_window byte {b:#x}: {e}"));
        assert_eq!(out, legacy_v2_window_json(&win));
        probes += 2;
    }

    // 2. Non-finite & edge float matrix in VR timing / stream / FPS (64 probes).
    let edge_floats: [f32; 8] = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
        120.0,
        59.94,
        1e-6,
    ];
    for &f1 in &edge_floats {
        for &f2 in &edge_floats {
            let mut view = sample_vr_status(&fp, &key);
            view.vr_runtime.game_fps = f1;
            if let Some(ref mut sess) = view.session {
                sess.fps = f1;
                sess.mbps = f2;
                sess.timing.horizon_ms = Some(f1);
                sess.timing.decode_ms_mean = Some(f2);
                sess.timing.pose_to_display_ms_max = Some(f1);
                if let Some(ref mut st) = sess.stream {
                    st.refresh_hz = f2;
                }
            }
            write_vr_status_json_into(&mut out, &view);
            validate_json_syntax(&out).unwrap_or_else(|e| panic!("float {f1}/{f2}: {e}"));
            assert_eq!(out, legacy_vr_status_json(&view));
            probes += 1;
        }
    }

    // 3. 256+ adversarial hex comparison probes (every bit flip, uppercase, non-hex, wrong len).
    let mut reference_hex = String::with_capacity(64);
    write_hex_lower_into(&mut reference_hex, &key);
    assert!(hex_matches_bytes(&key, &reference_hex));
    for bit in 0usize..256 {
        let mut mutated = key;
        mutated[bit / 8] ^= 1u8 << (bit % 8);
        assert!(!hex_matches_bytes(&mutated, &reference_hex));
        probes += 1;
    }
    for bad in [
        "",
        "0",
        "zz",
        "5A5A",
        "5a5a5a5a",
        &format!("{reference_hex}00"),
        &reference_hex[..63],
        &reference_hex.to_ascii_uppercase(),
        "🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀",
    ] {
        assert!(!hex_matches_bytes(&key, bad));
        probes += 1;
    }

    // 4. Pairing code & numeric boundary probes (64 probes).
    for i in 0u32..64 {
        let code = i.wrapping_mul(67_108_863);
        out.clear();
        write_vr_pairing_code_into(&mut out, code);
        assert_eq!(out, legacy_format_code(code));
        probes += 1;
    }

    assert!(
        probes >= 600,
        "expected >=600 adversarial probes, ran {probes}"
    );
}

#[test]
fn zero_alloc_canary_10000_steady_state_ops() {
    // Prove the thread-local CountingAlloc canary actually traps real heap allocations.
    let canary = measure_allocs(|| {
        let mut v = Vec::<u8>::with_capacity(64);
        v.push(1);
        black_box(v);
    });
    assert!(
        canary >= 1,
        "CountingAlloc canary failed to observe allocation"
    );

    let fp = [0x11u8; 32];
    let key = [0x22u8; 32];
    let mut key_hex = String::with_capacity(64);
    write_hex_lower_into(&mut key_hex, &key);

    let vr_view = sample_vr_status(&fp, &key);
    let stream_view = vr_view.session.unwrap().stream.unwrap();
    let timing_view = vr_view.session.unwrap().timing;
    let win_view = V2WindowJsonView {
        host_id: 1010,
        local_win_id: 4,
        parent_host_id: Some(1001),
        modal_scope: V2ModalScopeView::Window(1001),
        launch_id: 3,
        session_surface: 2,
        app_id: "org.mozilla.firefox",
        app_label: "Firefox",
        title: "CranOS Kernel Benchmarks",
        kind: "normal",
        has_frame: true,
        focused: true,
        hidden_by_recovery: false,
        minimized: false,
        x: 120,
        y: 64,
        w: 1440,
        h: 900,
    };
    let dock_view = V2DockTaskJsonView {
        host_id: 1010,
        effective_target_id: 1010,
        app_label: "Firefox",
        title: "CranOS Kernel Benchmarks",
        dock_badge: "FF",
        dock_label: "Firefox",
        focused: true,
        blocked_by_modal: false,
    };
    let cancel_view = DisplayCancelJsonView {
        instance: 1,
        surface_id: 4,
        generation: 9,
        seq: 55,
        copies: 2,
        renderer_pending: true,
    };
    let vk_status = sample_vulkan_status();
    let vk_self = sample_vulkan_selftest();
    let comp_status = sample_gpu_compositor_status();
    let wgpu_status = sample_wgpu_custom_status();

    let mut out = String::with_capacity(4096);

    // Group 1: 3,500 VR host operations.
    let allocs_g1 = measure_allocs(|| {
        for i in 0u64..3_500 {
            match i % 7 {
                0 => write_vr_status_json_into(&mut out, &vr_view),
                1 => write_vr_stream_config_json_into(
                    &mut out,
                    vr_view.stream_prefs,
                    Some(&stream_view),
                    Some(&timing_view),
                ),
                2 => write_vr_stream_update_json_into(
                    &mut out,
                    true,
                    None,
                    "Applied",
                    vr_view.stream_prefs,
                    Some(&stream_view),
                ),
                3 => write_vr_menu_request_reply_json_into(&mut out, Some("ok"), "{}"),
                4 => {
                    black_box(hex_matches_bytes(&key, &key_hex));
                    out.clear();
                    write_hex_lower_into(&mut out, &fp);
                }
                5 => {
                    out.clear();
                    write_vr_pairing_code_into(&mut out, (i as u32) % 1_000_000);
                }
                _ => {
                    write_vr_lifted_window_label_into(&mut out, i);
                    write_vr_nvidia_nvenc_name_into(&mut out, 0x10de, 0x1f14);
                }
            }
            black_box(out.as_str());
        }
    });

    // Group 2: 3,500 live window operations.
    let allocs_g2 = measure_allocs(|| {
        for i in 0u64..3_500 {
            match i % 7 {
                0 => write_v2_window_json_into(&mut out, &win_view),
                1 => write_v2_dock_task_json_into(&mut out, &dock_view),
                2 => write_guest_subtitle_into(&mut out, i % 2 == 0, 1920, 1080),
                3 => write_guest_session_tag_into(&mut out, i),
                4 => write_next_window_label_into(&mut out, (i % 16) as u32),
                5 => write_numbered_label_into(&mut out, "Window #", i),
                _ => write_still_saving_notice_into(&mut out, "Firefox"),
            }
            black_box(out.as_str());
        }
    });

    // Group 3: 3,000 GPU bridge + Vulkan + compositor + wgpu_custom operations.
    let allocs_g3 = measure_allocs(|| {
        for i in 0u64..3_000 {
            match i % 10 {
                0 => {
                    out.clear();
                    write_display_cancel_json_into(&mut out, Some(&cancel_view));
                    write_unmap_cancel_json_into(&mut out, Some((1, 4, i)));
                }
                1 => write_invalid_connector_err_into(&mut out, "HDMI-A-9"),
                2 => write_vulkan_status_json_into(&mut out, &vk_status),
                3 => write_vulkan_selftest_json_into(&mut out, &vk_self),
                4 => write_venus_exec_json_prefix_into(&mut out, 8, 64, 150),
                5 => write_gpu_compositor_status_json_into(&mut out, &comp_status),
                6 => write_wgpu_custom_status_json_into(&mut out, &wgpu_status),
                7 => {
                    write_shader_stage_tag_into(&mut out, "ui", "fs", 0xdead_beef_cafe_babe);
                    write_colon_pair_into(&mut out, "ui", "vs_main");
                }
                8 => {
                    write_pci_bus_id_into(&mut out, 1, 0, 0);
                    write_nvidia_adapter_name_into(&mut out, "Turing", 0x10de, 0x1f14);
                    write_nvidia_driver_info_into(&mut out, "Turing");
                    write_virtio_adapter_name_into(&mut out, 0x1050);
                }
                _ => {
                    out.clear();
                    push_pte_tslot_into(&mut out, 3, true, 0x20000);
                    push_pte_kv_into(&mut out, "rt", "0x80001000");
                }
            }
            black_box(out.as_str());
        }
    });

    assert_eq!(
        (allocs_g1, allocs_g2, allocs_g3),
        (0, 0, 0),
        "expected (0, 0, 0) steady-state allocations over 10,000 ops"
    );
}

#[test]
fn paired_abab_benchmarks() {
    let scale = if cfg!(debug_assertions) {
        1usize
    } else {
        20usize
    };
    let fp = [0x33u8; 32];
    let key = [0x44u8; 32];
    let mut key_hex = String::with_capacity(64);
    write_hex_lower_into(&mut key_hex, &key);

    let vr_view = sample_vr_status(&fp, &key);
    let win_view = V2WindowJsonView {
        host_id: 1005,
        local_win_id: 12,
        parent_host_id: Some(1001),
        modal_scope: V2ModalScopeView::Window(1001),
        launch_id: 9,
        session_surface: 4,
        app_id: "org.chromium.Chromium",
        app_label: "Chrome",
        title: "CranOS Desktop — Performance Dashboard",
        kind: "normal",
        has_frame: true,
        focused: true,
        hidden_by_recovery: false,
        minimized: false,
        x: 80,
        y: 44,
        w: 1600,
        h: 960,
    };
    let dock_view = V2DockTaskJsonView {
        host_id: 1005,
        effective_target_id: 1005,
        app_label: "Chrome",
        title: "CranOS Desktop — Performance Dashboard",
        dock_badge: "CH",
        dock_label: "Chrome — CranOS Desktop",
        focused: true,
        blocked_by_modal: false,
    };
    let comp_status = sample_gpu_compositor_status();
    let wgpu_status = sample_wgpu_custom_status();
    let vk_status = sample_vulkan_status();
    let vk_self = sample_vulkan_selftest();
    let cancel_view = DisplayCancelJsonView {
        instance: 2,
        surface_id: 7,
        generation: 11,
        seq: 99,
        copies: 4,
        renderer_pending: true,
    };

    fn run_abab<A: FnMut(), B: FnMut()>(name: &str, iters: usize, mut legacy: A, mut fast: B) {
        let legacy_allocs = measure_allocs(&mut legacy);
        let fast_allocs = measure_allocs(&mut fast);

        let mut a_ns = 0u128;
        let mut b_ns = 0u128;
        for _ in 0..2 {
            let t0 = Instant::now();
            for _ in 0..iters {
                legacy();
            }
            a_ns += t0.elapsed().as_nanos();

            let t1 = Instant::now();
            for _ in 0..iters {
                fast();
            }
            b_ns += t1.elapsed().as_nanos();
        }
        let speedup = (a_ns as f64) / (b_ns.max(1) as f64);
        println!(
            "ABAB {name:<36} iters={:<6} legacy={:>8.2} us  fast={:>8.2} us  speedup={:>5.2}x  allocs/op: {} -> {}",
            iters * 2,
            a_ns as f64 / 1_000.0,
            b_ns as f64 / 1_000.0,
            speedup,
            legacy_allocs,
            fast_allocs,
        );
        assert_eq!(
            fast_allocs, 0,
            "{name}: fast path must do 0 steady-state allocs"
        );
    }

    let mut scratch = String::with_capacity(4096);

    // 1. VR host /vr/status JSON + paired key lookup.
    run_abab(
        "vr_host_status_and_pairing_lookup",
        200 * scale,
        || {
            let s = legacy_vr_status_json(black_box(&vr_view));
            let matched = legacy_to_hex(black_box(&key)) == black_box(key_hex.as_str());
            black_box((s, matched));
        },
        || {
            write_vr_status_json_into(&mut scratch, black_box(&vr_view));
            let matched = hex_matches_bytes(black_box(&key), black_box(key_hex.as_str()));
            black_box((scratch.as_str(), matched));
        },
    );

    // 2. Live window V2 desktop JSON + dock + chrome labels.
    run_abab(
        "live_window_v2_desktop_and_chrome",
        500 * scale,
        || {
            let w = legacy_v2_window_json(black_box(&win_view));
            let d = legacy_v2_dock_task_json(black_box(&dock_view));
            let sub = format!("{}    {} x {}", "Saved", 1920u32, 1080u32);
            let tag = format!("guest:session:{}", 4u64);
            black_box((w, d, sub, tag));
        },
        || {
            write_v2_window_json_into(&mut scratch, black_box(&win_view));
            black_box(scratch.as_str());
            write_v2_dock_task_json_into(&mut scratch, black_box(&dock_view));
            black_box(scratch.as_str());
            write_guest_subtitle_into(&mut scratch, true, 1920, 1080);
            black_box(scratch.as_str());
            write_guest_session_tag_into(&mut scratch, 4);
            black_box(scratch.as_str());
        },
    );

    // 3. GPU compositor 52-field + wgpu_custom 21-field status + adapter/PTE formatters.
    run_abab(
        "gpu_compositor_and_wgpu_status_json",
        400 * scale,
        || {
            let c = legacy_gpu_compositor_status_json(black_box(&comp_status));
            let w = legacy_wgpu_custom_status_json(black_box(&wgpu_status));
            let tag = format!(
                "{}:{}:{:#018x}",
                "ui_quad", "fs_main", 0x1234_5678_9abc_def0u64
            );
            let ptes = [
                format!("tslot={}/bl={}/sz={:#x}", 4usize, true, 0x40000u64),
                format!("rt={}", "PTE[valid]"),
                format!("vs={}", "PTE[ro]"),
            ]
            .join(" ");
            black_box((c, w, tag, ptes));
        },
        || {
            write_gpu_compositor_status_json_into(&mut scratch, black_box(&comp_status));
            black_box(scratch.as_str());
            write_wgpu_custom_status_json_into(&mut scratch, black_box(&wgpu_status));
            black_box(scratch.as_str());
            write_shader_stage_tag_into(&mut scratch, "ui_quad", "fs_main", 0x1234_5678_9abc_def0);
            black_box(scratch.as_str());
            scratch.clear();
            push_pte_tslot_into(&mut scratch, 4, true, 0x40000);
            push_pte_kv_into(&mut scratch, "rt", "PTE[valid]");
            push_pte_kv_into(&mut scratch, "vs", "PTE[ro]");
            black_box(scratch.as_str());
        },
    );

    // 4. Vulkan status + selftest + gpu_bridge cancel diagnostics.
    run_abab(
        "vulkan_status_selftest_and_bridge",
        400 * scale,
        || {
            let st = legacy_vulkan_status_json(black_box(&vk_status));
            let sf = legacy_vulkan_selftest_json(black_box(&vk_self));
            let mut dc = String::with_capacity(128);
            let _ = write!(
                dc,
                "{{\"instance\":{},\"surface_id\":{},\"generation\":{},\"seq\":{},\"copies\":{},\"renderer_pending\":{}}}",
                cancel_view.instance,
                cancel_view.surface_id,
                cancel_view.generation,
                cancel_view.seq,
                cancel_view.copies,
                cancel_view.renderer_pending,
            );
            let err = format!("invalid display connector name '{}'", "DP-99");
            black_box((st, sf, dc, err));
        },
        || {
            write_vulkan_status_json_into(&mut scratch, black_box(&vk_status));
            black_box(scratch.as_str());
            write_vulkan_selftest_json_into(&mut scratch, black_box(&vk_self));
            black_box(scratch.as_str());
            scratch.clear();
            write_display_cancel_json_into(&mut scratch, Some(black_box(&cancel_view)));
            black_box(scratch.as_str());
            write_invalid_connector_err_into(&mut scratch, "DP-99");
            black_box(scratch.as_str());
        },
    );
}
