use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU16, Ordering};
use std::sync::{Mutex, MutexGuard};

use cranos_runtime::kernel_60hz_pass3_compose_vr_livewin_hotpath::{
    ParsedVrMenuRequest, VrBenchProfileScoreView, append_vr_benchmark_report_json_into,
    parse_vr_menu_request_json,
};
use cranos_runtime::kernel_system_ui_vr_host_hotpath::{
    format_vr_approved_notice, with_joined_pair_str,
};
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::{
    apply_vr_stream_config_json, assign_str_reusing_capacity, write_vr_recommend_state_json_into,
    write_vr_virtual_display_label_into,
};
use cranos_runtime::usb_ipv6::UsbIpv6Stack;
use cranos_runtime::vr_livewin_gpucomp_hotpath::{
    VrHostStatusView, VrPendingApprovalView, VrRuntimeStatusView, VrSessionSotaView,
    VrSessionStatusView, write_hex_lower_into, write_vr_lifted_window_label_into,
    write_vr_menu_request_reply_json_into, write_vr_pairing_code_into, write_vr_status_json_into,
    write_vr_stream_config_json_into, write_vr_stream_update_json_into,
};
use cranvr_common::menu::{Page, Request};
use cranvr_host_core::bitrate;
use cranvr_host_core::recommend::RecommendState;
use cranvr_proto::identity::format_code;
use cranvr_proto::message::{DESKTOP_STREAM, Focus, HostMsg, RejectReason, window_stream};
use cranvr_proto::wire::Codec;

use crate::gpu_bridge::{self};
use crate::net::{self, CRANVR_MEDIA_PORT, CRANVR_PORT, UdpSubId, VrNetEvent};
use crate::vr_captures::{self};
use crate::vr_menu::{self};
use crate::{cpu, fb, kprintln, vr_runtime};

use super::helpers::*;
use super::state::*;

static VR_HOST: Mutex<Option<VrHostState>> = Mutex::new(None);

fn host_lock() -> MutexGuard<'static, Option<VrHostState>> {
    VR_HOST.lock().unwrap_or_else(|e| e.into_inner())
}

fn with_host<R>(f: impl FnOnce(&mut VrHostState) -> R) -> R {
    let mut guard = host_lock();
    let st = guard.get_or_insert_with(VrHostState::new);
    st.ensure_init();
    f(st)
}

static POLL_IO_SCRATCH: Mutex<PollIoScratch> = Mutex::new(PollIoScratch::new());

fn flush_ipv4_outbox(outbox: &mut Ipv4Outbox) {
    let Ipv4Outbox {
        items,
        pkt_pool,
        batch_pool,
    } = outbox;
    for item in items.drain(..) {
        match item {
            Ipv4Outbound::TcpSend { conn_id, data } => {
                if !net::vr_tcp_send(conn_id, &data) {
                    net::vr_tcp_close(conn_id);
                    with_host(|st| {
                        st.ipv4_tcp_rejected = st.ipv4_tcp_rejected.saturating_add(1);
                        if let Some(s) = st.session.as_mut()
                            && s.transport.matches_ipv4_conn(conn_id)
                        {
                            s.tcp_failed = true;
                        }
                    });
                }
                pkt_pool.recycle(data);
            }
            Ipv4Outbound::TcpClose { conn_id } => {
                net::vr_tcp_close(conn_id);
            }
            Ipv4Outbound::UdpSend {
                iface,
                dst_ip,
                dst_mac,
                src_port,
                dst_port,
                payload,
            } => {
                net::vr_udp_send_batch(
                    iface,
                    dst_ip,
                    dst_mac,
                    src_port,
                    dst_port,
                    core::slice::from_ref(&payload),
                );
                pkt_pool.recycle(payload);
            }
            Ipv4Outbound::UdpSendBatch {
                iface,
                dst_ip,
                dst_mac,
                src_port,
                dst_port,
                mut payloads,
            } => {
                net::vr_udp_send_batch(iface, dst_ip, dst_mac, src_port, dst_port, &payloads);
                for pkt in payloads.drain(..) {
                    pkt_pool.recycle(pkt);
                }
                if payloads.capacity() > 0 && payloads.capacity() <= 256 && batch_pool.len() < 8 {
                    batch_pool.push(payloads);
                }
            }
        }
    }
}

static VR_DISC_SUB_ID: AtomicU16 = AtomicU16::new(0);
static VR_MEDIA_SUB_ID: AtomicU16 = AtomicU16::new(0);

/// Polls bare-metal CranVR transports (Ethernet/Wi-Fi IPv4 + USB 3.0 IPv6), Protocol v26 session
/// logic, on-demand GPU-service NVENC channels, separate cursor updates, and universal VR bus queues.
pub fn poll() {
    if net::is_ready() {
        if VR_DISC_SUB_ID.load(Ordering::Acquire) == 0
            && let Ok(id) = net::subscribe_udp(CRANVR_PORT, true)
        {
            VR_DISC_SUB_ID.store(id.0, Ordering::Release);
        }
        if VR_MEDIA_SUB_ID.load(Ordering::Acquire) == 0
            && let Ok(id) = net::subscribe_udp(CRANVR_MEDIA_PORT, false)
        {
            VR_MEDIA_SUB_ID.store(id.0, Ordering::Release);
        }
    }
    let mut scratch = {
        let mut guard = POLL_IO_SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
        core::mem::take(&mut *guard)
    };
    scratch.clear_bounded();

    let disc_sub = VR_DISC_SUB_ID.load(Ordering::Acquire);
    if disc_sub != 0 {
        net::drain_udp(UdpSubId(disc_sub), &mut scratch.ipv4_disc_udp);
    }
    let media_sub = VR_MEDIA_SUB_ID.load(Ordering::Acquire);
    if media_sub != 0 {
        net::drain_udp(UdpSubId(media_sub), &mut scratch.ipv4_media_udp);
    }
    net::drain_vr_events(&mut scratch.ipv4_events);

    let now_ns = cpu::now_nanos();
    gpu_bridge::pump_vr_bus(now_ns);

    with_host(|st| {
        let outbox = &mut scratch.outbox;
        // The protocol has already sealed the refused TCP record. Later
        // records cannot repair that gap. Retire only the affected session.
        if st.session.as_ref().is_some_and(|s| s.tcp_failed) {
            st.teardown_session("TCP transmit rejected", now_ns, outbox);
        }
        for dgram in scratch.ipv4_disc_udp.drain(..) {
            st.handle_discovery_udp_ipv4(
                dgram.iface,
                dgram.src_ip,
                dgram.src_mac,
                dgram.src_port,
                &dgram.payload,
                outbox,
            );
        }
        for dgram in scratch.ipv4_media_udp.drain(..) {
            st.feed_session_udp_ipv4(dgram, now_ns, outbox);
        }
        for ev in scratch.ipv4_events.drain(..) {
            match ev {
                VrNetEvent::TcpAccepted {
                    iface,
                    link_kind,
                    conn_id,
                    peer_ip,
                    peer_mac,
                } => {
                    st.accept_transport_conn(
                        PeerTransport::Ipv4 {
                            iface,
                            link_kind,
                            conn_id,
                            peer_ip,
                            peer_mac,
                            udp_port: None,
                        },
                        now_ns,
                        outbox,
                    );
                }
                VrNetEvent::TcpData { conn_id, data } => {
                    st.feed_session_tcp(|tr| tr.matches_ipv4_conn(conn_id), &data, now_ns, outbox);
                }
                VrNetEvent::TcpClosed { conn_id } => {
                    if let Some(label) = st
                        .session
                        .as_ref()
                        .filter(|s| s.transport.matches_ipv4_conn(conn_id))
                        .map(|s| s.transport.label())
                    {
                        with_joined_pair_str::<64, _>(label, " TCP closed", |reason| {
                            st.teardown_session(reason, now_ns, outbox);
                        });
                    }
                }
            }
        }

        st.poll_usb_transport(now_ns, outbox);
        st.sync_game_exit_override();
        st.poll_gpu_lease(now_ns);
        st.poll_nvenc_events(now_ns, outbox);
        st.poll_recommend_bench(now_ns, outbox);
        st.pump_nvenc_channels(now_ns);
        st.send_capture_notes(now_ns, outbox);
        st.poll_cursor_and_session_updates(now_ns, outbox);

        // Flush any USB frames queued during session/NVENC work.
        st.flush_usb_tx();
    });

    if !scratch.outbox.items.is_empty() {
        flush_ipv4_outbox(&mut scratch.outbox);
    }
    scratch.clear_bounded();
    {
        let mut guard = POLL_IO_SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
        *guard = scratch;
    }
    gpu_bridge::pump_vr_bus(cpu::now_nanos());
}

/// Returns `true` when bare-metal CranVR has immediate streaming, in-flight NVENC, or
/// GPU-service acquisition work. Idle connected desktop sessions return `false` so Core 0
/// can enter deep sleep between 4 ms LAPIC ticks.
pub fn is_busy() -> bool {
    if vr_runtime::is_connected() && gpu_bridge::has_vr_bus_clients() {
        return true;
    }
    let guard = host_lock();
    let Some(st) = guard.as_ref() else {
        return false;
    };
    st.has_active_nvenc_work()
}

/// Approves a pending Quest 3 pairing request (if `expected_code` is provided, verifies exact
/// match), persists the headset public key to ESP FAT32, and starts streaming immediately.
pub fn approve_pending_pairing(expected_code: Option<u32>) -> Result<String, String> {
    let now_ns = cpu::now_nanos();
    let mut outbox = Ipv4Outbox::new();
    let res = with_host(|st| {
        let Some(sess) = st.session.as_mut() else {
            return Err(String::from("No headset awaiting approval."));
        };
        let Some(pending) = sess.pending_approval.take() else {
            return Err(String::from("No pending pairing code."));
        };
        if let Some(code) = expected_code
            && code != pending.code
        {
            sess.pending_approval = Some(pending);
            return Err(String::from("Pairing code does not match."));
        }
        if !st.paired_keys.contains(&pending.client_key) {
            st.paired_keys.push(pending.client_key);
            vr_captures::save_paired_keys(&st.paired_keys);
        }
        let code_str = format_code(pending.code);
        let msg = format_vr_approved_notice(&pending.caps.name, &code_str);
        st.accept_authenticated_session(pending.caps, now_ns, &mut outbox);
        st.flush_usb_tx();
        Ok(msg)
    });
    // NOTE: when invoked from HTTP inside `NET_STATE`, the outbox flush must happen outside
    // `NET_STATE`, so `approve_pending_pairing` is invoked from `PendingHttpAction` on BSP!
    flush_ipv4_outbox(&mut outbox);
    res
}

/// Denies a pending Quest 3 pairing request and closes the connection.
pub fn deny_pending_pairing() -> Result<String, String> {
    let now_ns = cpu::now_nanos();
    let mut outbox = Ipv4Outbox::new();
    let res = with_host(|st| {
        let mut out_tcp = core::mem::take(&mut st.tcp_scratch);
        out_tcp.clear();
        let transport = {
            let Some(sess) = st.session.as_mut() else {
                st.reclaim_tcp_scratch(out_tcp);
                return Err(String::from("No headset awaiting approval."));
            };
            if sess.pending_approval.is_none() {
                st.reclaim_tcp_scratch(out_tcp);
                return Err(String::from("No pending pairing code."));
            }
            sess.core.reject(RejectReason::Denied, &mut out_tcp);
            sess.transport
        };
        st.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, &mut outbox);
        st.reclaim_tcp_scratch(out_tcp);
        st.teardown_session("pairing denied by user", now_ns, &mut outbox);
        st.flush_usb_tx();
        Ok(String::from("Denied pending headset pairing."))
    });
    flush_ipv4_outbox(&mut outbox);
    res
}

/// Diagnostic JSON status for `GET /vr/status`. Safe to call while holding `NET_STATE` because
/// it acquires only `VR_HOST` (leaf lock).
pub fn status_json() -> String {
    with_host(|st| {
        let fp = st.fingerprint();
        let usb_ipv6 = st.usb_stack.as_ref().map(UsbIpv6Stack::host_ip);
        let rt = vr_runtime::summary();
        let active_channels = st.channels.iter().filter(|c| !c.is_idle()).count();
        let pending = st
            .session
            .as_ref()
            .and_then(|s| s.pending_approval.as_ref())
            .map(|p| VrPendingApprovalView {
                client: p.caps.name.as_str(),
                code: p.code,
                client_key: &p.client_key,
            });
        let udp = net::vr_udp_counts();
        let session = st.session.as_ref().map(|s| {
            let video = s.video(rt.game_runs);
            VrSessionStatusView {
                transport: s.transport.label(),
                running: s.core.is_running(),
                client: s.caps.as_ref().map(|c| c.name.as_str()),
                desktop_enabled: s.desktop_wish.enabled,
                lifted_windows: s.lifted.len(),
                recording: s.recording_state.running,
                frames_sent: s.frames_sent(),
                eye_frames_sent: s.eyes.frames,
                eye_packetization_errors: s.eyes.failures,
                display_frames_sent: s.displays.frames,
                display_packetization_errors: s.displays.failures,
                fps: video.fps,
                mbps: video.mbps,
                stream: s.stream.as_ref().map(stream_params_view),
                timing: timing_view(s),
                capture_source: s.capture_source.key(),
                sync_headset_captures: s.sync_headset_captures,
                sota: VrSessionSotaView {
                    adaptive_bitrate_bps: s.bitrate_ctrl.as_ref().map(bitrate::Control::target),
                    bitrate_ceiling_bps: s.bitrate_ctrl.as_ref().map(bitrate::Control::ceiling),
                    paced_drops: s.paced_drops,
                    ltr_refreshes: s.ltr_refreshes_total,
                    idr_recoveries: s.idr_recoveries_total,
                    hand_fallback_frames: s.hand_fallback_frames,
                },
            }
        });
        let mut recommend_json = String::with_capacity(512);
        let rec_view = recommend_state_view(&st.recommend);
        write_vr_recommend_state_json_into(&mut recommend_json, &rec_view);
        let benchmark_report_json = st.last_bench_report.as_ref().map(|r| {
            let mut buf = String::with_capacity(64 + r.gpu.len() + r.profiles.len() * 224);
            append_vr_benchmark_report_json_into(
                &mut buf,
                &r.gpu,
                r.profiles.iter().map(|p| VrBenchProfileScoreView {
                    id: &p.id,
                    codec: &p.codec,
                    foveation: &p.foveation,
                    eye_width: p.eye_width,
                    eye_height: p.eye_height,
                    encoded_width: p.encoded_width,
                    encoded_height: p.encoded_height,
                    ten_bit: p.ten_bit,
                    slices: p.slices,
                    render_ms: p.render_ms,
                    gpu_ms: p.gpu_ms,
                    encode_ms: p.encode_ms,
                    encode_p95_ms: p.encode_p95_ms,
                    max_fps: p.max_fps,
                    avg_kb: p.avg_kb,
                }),
            );
            buf
        });
        let mut out = String::with_capacity(
            1536 + recommend_json.len() + benchmark_report_json.as_deref().map_or(0, str::len),
        );
        write_vr_status_json_into(
            &mut out,
            &VrHostStatusView {
                protocol_version: cranvr_proto::PROTOCOL_VERSION,
                host_name: HOST_DISPLAY_NAME,
                fingerprint: &fp,
                paired_count: st.paired_keys.len(),
                usb_ipv6,
                discovery_replies: st.discovery_replies,
                sessions_accepted: st.sessions_accepted,
                gpu_lease_held: st.lease.is_some(),
                gpu_lease_acquiring: st.lease_acquiring.is_some(),
                gpu_lease_error: st.lease_error.as_deref(),
                nvenc_active_channels: active_channels,
                captures_stored: vr_captures::capture_count(),
                stream_prefs: st.stream_prefs,
                recommend_json_raw: &recommend_json,
                benchmark_report_json_raw: benchmark_report_json.as_deref(),
                pending_approval: pending,
                session,
                vr_runtime: VrRuntimeStatusView {
                    game_runs: rt.game_runs,
                    game_name: rt.game_name.as_deref(),
                    game_fps: st
                        .session
                        .as_ref()
                        .filter(|_| rt.game_runs)
                        .map_or(0.0, |s| s.eyes.input_fps),
                    eye_queue_overflows: rt.eye_queue_overflows,
                    idr_requests_issued: rt.idr_requests_issued,
                    idr_requests_suppressed: rt.idr_requests_suppressed,
                    ipv4_udp_attempted: udp.0,
                    ipv4_udp_rejected: udp.1,
                    usb_udp_attempted: st.usb_udp_attempted,
                    usb_udp_rejected: st.usb_udp_rejected,
                    ipv4_tcp_rejected: st.ipv4_tcp_rejected,
                    usb_tcp_rejected: st.usb_tcp_rejected,
                    focus: match rt.focus {
                        Focus::Focused => "focused",
                        Focus::Visible => "visible",
                        Focus::Hidden => "hidden",
                    },
                    tracking_samples: rt.tracking_samples,
                    eye_frames_submitted: rt.eye_frames_submitted,
                    mic_packets_received: rt.mic_packets_received,
                    host_audio_skipped_frames: rt.host_audio_skipped_frames,
                    game_audio_queue_overflows: rt.game_audio_queue_overflows,
                },
            },
        );
        out
    })
}

/// Returns current VR stream preferences and active negotiated stream parameters for
/// `GET /vr/stream`. Safe to call while holding `NET_STATE` (acquires only `VR_HOST`).
pub fn stream_config_json() -> String {
    with_host(|st| {
        let active_stream = st
            .session
            .as_ref()
            .and_then(|s| s.stream.as_ref())
            .map(stream_params_view);
        let timing = st.session.as_ref().map(timing_view);
        let mut out = String::with_capacity(512);
        write_vr_stream_config_json_into(
            &mut out,
            st.stream_prefs,
            active_stream.as_ref(),
            timing.as_ref(),
        );
        out
    })
}

/// Updates VR stream presentation preferences from `POST /vr/stream` JSON payload, applying them
/// immediately to any connected Quest 3 session and refreshing the headset hand menu.
///
/// Must be invoked from `PendingHttpAction` on BSP (outside `NET_STATE`).
/// Returns the answer and the one for a disk that does not take the change later.
pub fn update_stream_config(payload: &str) -> Result<[String; 2], String> {
    let mut outbox = Ipv4Outbox::new();
    let res = with_host(|st| {
        let mut next = st.stream_prefs;
        let mut scratch = String::with_capacity(64);
        apply_vr_stream_config_json(payload, &mut scratch, &mut next)?;
        let now_ns = cpu::now_nanos();
        let prev = st.stream_prefs;
        st.stream_prefs = next;
        vr_menu::sync_stream_prefs_to_settings(st.stream_prefs, &mut st.vr_settings);
        let _ = vr_menu::save_vr_settings(&st.vr_settings);
        let (outcome, not_saved) = match st.apply_stream_prefs() {
            Ok(msg) => {
                let save_res = crate::system_config::save_vr_stream(st.stream_prefs);
                let out = cranos_runtime::system_config::stream_save_outcome(
                    &msg,
                    save_res.as_ref().map(|&()| ()).map_err(String::as_str),
                );
                if let Some(ref warn) = out.warning {
                    kprintln!("[vr] Stream config applied for session only ({warn})");
                }
                (
                    out,
                    cranos_runtime::system_config::stream_save_outcome(
                        &msg,
                        Err("the boot disk did not take the change"),
                    ),
                )
            }
            Err(err) => {
                st.stream_prefs = prev;
                vr_menu::sync_stream_prefs_to_settings(st.stream_prefs, &mut st.vr_settings);
                return Err(err);
            }
        };
        let mut menu_emit = None;
        let mut out_tcp = core::mem::take(&mut st.tcp_scratch);
        out_tcp.clear();
        if let Some(sess) = st.session.as_mut()
            && sess.core.is_running()
        {
            assign_str_reusing_capacity(
                sess.menu_notice.get_or_insert_with(String::new),
                &outcome.message,
            );
            vr_menu::sync_audio_config_to_settings(&crate::audio::config(), &mut st.vr_settings);
            let menu = build_unified_menu_json(
                Some(sess),
                &st.vr_settings,
                &st.paired_keys,
                &st.recommend,
                &st.menu_log,
                st.log_watching,
                st.local_notice.as_deref(),
            );
            assign_str_reusing_capacity(&mut sess.last_menu_json, &menu);
            let status = build_menu_status_json(sess);
            let _ = sess.core.send_control(&HostMsg::Menu(menu), &mut out_tcp);
            let _ = sess
                .core
                .send_control(&HostMsg::MenuStatus(status), &mut out_tcp);
            menu_emit = Some(sess.transport);
        }
        if let Some(transport) = menu_emit {
            st.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, &mut outbox);
        }
        st.reclaim_tcp_scratch(out_tcp);
        st.flush_usb_tx();
        let active_stream = st
            .session
            .as_ref()
            .and_then(|s| s.stream.as_ref())
            .map(stream_params_view);
        Ok([outcome, not_saved].map(|outcome| {
            let mut out = String::with_capacity(384);
            write_vr_stream_update_json_into(
                &mut out,
                outcome.persisted,
                outcome.warning.as_deref(),
                &outcome.message,
                st.stream_prefs,
                active_stream.as_ref(),
            );
            out
        }))
    });
    flush_ipv4_outbox(&mut outbox);
    res
}

/// Snapshot of a CranVR virtual display or lifted window stream for System Settings -> Displays.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VirtualDisplaySummary {
    pub stream_id: u8,
    pub label: String,
    pub width: u32,
    pub height: u32,
    pub transport: String,
    pub fps: u32,
}

/// Owned snapshot of CranVR menu pages and status for the standalone `AppId::CranVr` window.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LocalVrMenuSnapshot {
    pub connected: bool,
    pub headset_name: Option<String>,
    pub transport: Option<String>,
    pub pending_code: Option<String>,
    pub pages: Vec<Page>,
    pub notice: Option<String>,
    pub ui_state: cranvr_menu_ui::UiState,
}

/// Returns active CranVR virtual display streams for System Settings -> Displays.
pub fn virtual_displays_summary() -> Vec<VirtualDisplaySummary> {
    let guard = host_lock();
    let Some(st) = guard.as_ref().filter(|st| st.initialized) else {
        return Vec::new();
    };
    let Some(sess) = st.session.as_ref().filter(|s| s.core.is_running()) else {
        return Vec::new();
    };
    let transport = sess.transport.label();
    let mut out = Vec::with_capacity(1 + sess.lifted.len());
    let (dw, dh) = fb::screen_dims();
    if sess.desktop_wish.enabled || !st.channels.iter().all(ChannelPhase::is_idle) {
        let (w, h) = target_desktop_dims(dw, dh, sess.desktop_wish.max_width);
        let mut label = String::with_capacity(48);
        write_vr_virtual_display_label_into(
            &mut label,
            sess.caps.as_ref().map(|c| c.name.as_str()),
        );
        out.push(VirtualDisplaySummary {
            stream_id: DESKTOP_STREAM,
            label,
            width: w,
            height: h,
            transport: String::from(transport),
            fps: sess
                .stream
                .as_ref()
                .map_or(u32::from(sess.desktop_wish.max_fps), |s| {
                    s.refresh_hz as u32
                }),
        });
    }
    for lifted in &sess.lifted {
        let label = if lifted.title.is_empty() {
            let mut s = String::with_capacity(24);
            write_vr_lifted_window_label_into(&mut s, u64::from(lifted.window_id));
            s
        } else {
            lifted.title.clone()
        };
        out.push(VirtualDisplaySummary {
            stream_id: window_stream(lifted.slot as u8),
            label,
            width: lifted.size_px[0],
            height: lifted.size_px[1],
            transport: String::from(transport),
            fps: lifted.wish.map_or(60, |w| u32::from(w.max_fps)),
        });
    }
    out
}

/// Builds an owned snapshot of CranVR menu pages for the standalone CranOS `CranVR` app.
/// Returns a complete UI snapshot for the standalone CranOS `CranVR` window, feeding the exact
/// same `cranvr_menu_ui::CranvrApp` (`UiState`) rendered on macOS `cranvr-app`.
pub fn local_menu_snapshot() -> LocalVrMenuSnapshot {
    let sys_cfg = crate::system_config::snapshot();
    let sys_audio = crate::audio::config();
    let mut guard = host_lock();
    let Some(st) = guard.as_mut().filter(|st| st.initialized) else {
        let mut settings = vr_menu::load_vr_settings(&sys_cfg.vr);
        vr_menu::sync_audio_config_to_settings(&sys_audio, &mut settings);
        let empty_log = VecDeque::new();
        let view = session_menu_view(None);
        let model = vr_menu::build_app_model(&view, &[], &RecommendState::Idle, &empty_log, false);
        let pages = vr_menu::build_pages(&settings, &model, None);
        let ui_state = cranvr_menu_ui::UiState {
            settings,
            model,
            ..Default::default()
        };
        return LocalVrMenuSnapshot {
            connected: false,
            headset_name: None,
            transport: None,
            pending_code: None,
            pages,
            notice: None,
            ui_state,
        };
    };
    vr_menu::sync_audio_config_to_settings(&sys_audio, &mut st.vr_settings);
    let sess = st.session.as_ref();
    let connected = sess.is_some_and(|s| s.core.is_running());
    let headset_name = sess.and_then(|s| s.caps.as_ref().map(|c| c.name.clone()));
    let transport = sess.map(|s| String::from(s.transport.label()));
    let pending_code = sess.and_then(|s| s.pending_approval.as_ref()).map(|p| {
        let mut s = String::with_capacity(12);
        write_vr_pairing_code_into(&mut s, p.code);
        s
    });
    let notice = sess
        .and_then(|s| s.menu_notice.clone())
        .or_else(|| st.local_notice.clone());
    let view = session_menu_view(sess);
    let model = vr_menu::build_app_model(
        &view,
        &st.paired_keys,
        &st.recommend,
        &st.menu_log,
        st.log_watching,
    );
    let pages = vr_menu::build_pages(&st.vr_settings, &model, view.pending_approval.as_ref());

    let pairing = sess
        .and_then(|s| s.pending_approval.as_ref())
        .map(|p| {
            let mut key = String::with_capacity(p.client_key.len() * 2);
            write_hex_lower_into(&mut key, &p.client_key);
            let mut code = String::with_capacity(12);
            write_vr_pairing_code_into(&mut code, p.code);
            vec![cranvr_menu_ui::UiPairingRequest {
                key,
                name: p.caps.name.clone(),
                ip: String::from(sess.map_or("", |ss| ss.transport.label())),
                code,
            }]
        })
        .unwrap_or_default();

    let headset = if let Some(s) = sess.filter(|s| s.core.is_running()) {
        let stream = s.stream.as_ref();
        let eye = stream.map_or((0, 0), |p| (p.eye_size[0], p.eye_size[1]));
        let fps = stream.map_or(0.0, |p| f64::from(p.refresh_hz));
        let codec = stream.map(|p| match p.codec {
            Codec::Hevc => cranvr_common::codec::StreamCodec::Hevc,
            Codec::Eac => cranvr_common::codec::StreamCodec::Eac,
            Codec::H264 | Codec::Av1 => cranvr_common::codec::StreamCodec::Auto,
        });
        let foveation =
            stream.and_then(|p| p.foveation.as_ref().map(|_| st.vr_settings.foveation_level));
        let path = Some(cranvr_host_core::recommend::StreamPath::of(
            s.transport.is_cable(),
        ));
        let video = s.video(vr_runtime::is_game_running());
        let mbps_set = stream.map_or(0, |p| p.bitrate_bps / 1_000_000);
        let stats = Some(cranvr_menu_ui::UiHeadsetStats {
            fps: video.fps as f64,
            render_ms: 0.0,
            encode_ms: 0.0,
            mbps: mbps_set,
            mbps_set,
            sent_mbps: video.mbps as f64,
            latency_ms: s.timing.mean_pose_to_display_ms().map(f64::from),
        });
        let headset_page = pages.iter().find(|p| p.id == "headset").cloned();
        let stats_page = pages.iter().find(|p| p.id == "stats").cloned();
        Some(cranvr_menu_ui::UiHeadset {
            eye,
            fps,
            codec,
            foveation,
            path,
            stats,
            page: headset_page,
            stats_page,
        })
    } else {
        None
    };

    let capture = if let Some(s) = sess {
        let rec_secs = s
            .active_recording
            .as_ref()
            .map_or(0, |r| r.elapsed_secs(cpu::now_nanos()));
        cranvr_menu_ui::UiCaptureState {
            recording_running: s.recording_state.running,
            recording_seconds: rec_secs,
            recording_saving: false,
            recording_blocked: s.recording_state.blocked.clone(),
            recording_note: s.recording_state.note.clone(),
            screenshot_capturing: s.screenshot_state.capturing,
            screenshot_blocked: s.screenshot_state.blocked.clone(),
            screenshot_note: s.screenshot_state.note.clone(),
            saved_path: None,
            saved_name: None,
        }
    } else {
        cranvr_menu_ui::UiCaptureState::default()
    };

    let usb_note = cranvr_menu_ui::UiUsbNote {
        blocked: None,
        unauthorized: false,
        cable_connected: net::usb::is_attached(),
    };

    let ui_state = cranvr_menu_ui::UiState {
        settings: st.vr_settings.clone(),
        model,
        message: notice.clone(),
        notice_window: None,
        start_host_label: String::from("Start"),
        stop_steam_label: String::from("Stop Steam and games"),
        game_startup_status: None,
        open_options: st.open_game_options.clone(),
        pairing,
        headset,
        capture,
        usb_note,
        update: None,
        in_app_bundle: true,
        wine_advanced_hint: None,
        last_program_key: None,
        last_program_name: None,
    };

    LocalVrMenuSnapshot {
        connected,
        headset_name,
        transport,
        pending_code,
        pages,
        notice,
        ui_state,
    }
}

pub fn toggle_local_game_options(program: String) {
    with_host(|st| {
        if st.open_game_options.as_deref() == Some(program.as_str()) {
            st.open_game_options = None;
        } else {
            st.open_game_options = Some(program);
        }
    });
}

pub fn respond_local_pairing(allow: bool) -> Option<String> {
    let res = if allow {
        approve_pending_pairing(None)
    } else {
        deny_pending_pairing()
    };
    match res {
        Ok(msg) => Some(msg),
        Err(err) => Some(err),
    }
}

pub fn trigger_local_recording() {
    let now_ns = cpu::now_nanos();
    let mut outbox = Ipv4Outbox::new();
    with_host(|st| {
        let mut out_tcp = core::mem::take(&mut st.tcp_scratch);
        out_tcp.clear();
        st.toggle_recording(now_ns, &mut out_tcp);
        if let Some(transport) = st.session.as_ref().map(|s| s.transport) {
            st.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, &mut outbox);
        }
        st.reclaim_tcp_scratch(out_tcp);
        st.flush_usb_tx();
    });
    flush_ipv4_outbox(&mut outbox);
}

pub fn trigger_local_screenshot() {
    let now_ns = cpu::now_nanos();
    let mut outbox = Ipv4Outbox::new();
    with_host(|st| {
        let mut out_tcp = core::mem::take(&mut st.tcp_scratch);
        out_tcp.clear();
        st.take_screenshot(&mut out_tcp);
        if let Some(transport) = st.session.as_ref().map(|s| s.transport) {
            st.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, &mut outbox);
        }
        st.reclaim_tcp_scratch(out_tcp);
        st.flush_usb_tx();
    });
    flush_ipv4_outbox(&mut outbox);
}

pub fn open_local_headset_menu() {
    let now_ns = cpu::now_nanos();
    let mut outbox = Ipv4Outbox::new();
    with_host(|st| {
        let mut out_tcp = core::mem::take(&mut st.tcp_scratch);
        out_tcp.clear();
        let transport = st.session.as_mut().and_then(|s| {
            if !s.core.is_running() {
                return None;
            }
            let _ = s.core.send_control(&HostMsg::OpenMenu, &mut out_tcp);
            Some(s.transport)
        });
        if let Some(tr) = transport {
            st.emit_tcp_slice_to_peer(tr, &out_tcp, now_ns, &mut outbox);
        }
        st.reclaim_tcp_scratch(out_tcp);
        st.flush_usb_tx();
    });
    flush_ipv4_outbox(&mut outbox);
}

pub fn apply_local_controls(change: cranvr_menu_ui::ControlsChange) {
    with_host(|st| {
        match change {
            cranvr_menu_ui::ControlsChange::Set {
                hand,
                control,
                action,
            } => {
                st.vr_settings.controls.set(hand, control, action);
            }
            cranvr_menu_ui::ControlsChange::MenuHand(choice) => {
                st.vr_settings.controls.menu_hand = choice;
            }
            cranvr_menu_ui::ControlsChange::ModelsInGame(choice) => {
                st.vr_settings.controls.models_in_game = choice;
            }
            cranvr_menu_ui::ControlsChange::Reset => {
                st.vr_settings.controls = cranvr_common::controls::Controls::default();
            }
            cranvr_menu_ui::ControlsChange::RestoreMenuButtons => {
                st.vr_settings.controls.restore_menu_buttons();
            }
        }
        let _ = vr_menu::save_vr_settings(&st.vr_settings);
    });
}

/// Returns the canonical `vr-menu.json` payload (shared with Quest 3 and macOS `cranvr-app`)
/// for `GET /vr/menu`. Safe to call while holding `NET_STATE` (acquires only `VR_HOST`).
pub fn menu_json() -> String {
    with_host(|st| {
        vr_menu::sync_audio_config_to_settings(&crate::audio::config(), &mut st.vr_settings);
        build_unified_menu_json(
            st.session.as_ref(),
            &st.vr_settings,
            &st.paired_keys,
            &st.recommend,
            &st.menu_log,
            st.log_watching,
            st.local_notice.as_deref(),
        )
    })
}

/// Applies a JSON-encoded `cranvr_common::menu::Request` from `POST /vr/menu/request`
/// through the exact same unified handler used by Quest 3 and the local CranVR window.
pub fn apply_menu_request_json(payload: &str) -> Result<String, String> {
    let parsed = parse_vr_menu_request_json(payload)
        .map_err(|_| String::from("Expected JSON menu request body."))?
        .ok_or_else(|| String::from("Invalid cranvr menu request JSON."))?;
    let req = match parsed {
        ParsedVrMenuRequest::Set { id, subject, value } => Request::Set {
            id: id.into_owned(),
            subject: subject.map(alloc::borrow::Cow::into_owned),
            value: value.into_owned(),
        },
        ParsedVrMenuRequest::Run { id, subject } => Request::Run {
            id: id.into_owned(),
            subject: subject.map(alloc::borrow::Cow::into_owned),
        },
    };
    let now_ns = cpu::now_nanos();
    let mut outbox = Ipv4Outbox::new();
    let (notice, recommend_raw) = with_host(|st| {
        let notice = st.apply_unified_request(req, now_ns, &mut outbox);
        st.flush_usb_tx();
        let mut recommend_raw = String::with_capacity(512);
        let rec_view = recommend_state_view(&st.recommend);
        write_vr_recommend_state_json_into(&mut recommend_raw, &rec_view);
        (notice, recommend_raw)
    });
    flush_ipv4_outbox(&mut outbox);
    let mut out = String::with_capacity(64 + recommend_raw.len());
    write_vr_menu_request_reply_json_into(&mut out, notice.as_deref(), &recommend_raw);
    Ok(out)
}

/// Applies a `cranvr_common::menu::Request` triggered from the standalone CranOS `CranVR` app.
pub fn apply_local_menu_request(req: Request) -> Option<String> {
    let now_ns = cpu::now_nanos();
    let mut outbox = Ipv4Outbox::new();
    let note = with_host(|st| {
        let res = st.apply_unified_request(req, now_ns, &mut outbox);
        st.flush_usb_tx();
        res
    });
    flush_ipv4_outbox(&mut outbox);
    note
}

/// Applies persisted VR stream and floor preferences from `system_config` to any live session.
pub fn sync_from_system_config(vr: &cranos_runtime::system_config::VrConfig) {
    let mut outbox = Ipv4Outbox::new();
    let now_ns = cpu::now_nanos();
    {
        let mut guard = host_lock();
        let Some(st) = guard.as_mut().filter(|st| st.initialized) else {
            return;
        };
        let stream_changed = st.stream_prefs != vr.stream;
        st.stream_prefs = vr.stream;
        vr_menu::sync_stream_prefs_to_settings(vr.stream, &mut st.vr_settings);
        if stream_changed {
            let _ = vr_menu::save_vr_settings(&st.vr_settings);
        }
        let notice = if stream_changed {
            st.apply_stream_prefs().ok()
        } else {
            None
        };
        let mut menu_emit = None;
        let mut out_tcp = core::mem::take(&mut st.tcp_scratch);
        out_tcp.clear();
        if let Some(sess) = st.session.as_mut() {
            if let Some(raw_y) = sess.last_raw_floor_y {
                vr_runtime::push_floor(vr.apply_floor_offset(raw_y));
            }
            if sess.core.is_running() {
                if let Some(msg) = notice {
                    sess.menu_notice = Some(msg);
                }
                vr_menu::sync_audio_config_to_settings(
                    &crate::audio::config(),
                    &mut st.vr_settings,
                );
                let menu = build_unified_menu_json(
                    Some(sess),
                    &st.vr_settings,
                    &st.paired_keys,
                    &st.recommend,
                    &st.menu_log,
                    st.log_watching,
                    st.local_notice.as_deref(),
                );
                assign_str_reusing_capacity(&mut sess.last_menu_json, &menu);
                let status = build_menu_status_json(sess);
                let _ = sess.core.send_control(&HostMsg::Menu(menu), &mut out_tcp);
                let _ = sess
                    .core
                    .send_control(&HostMsg::MenuStatus(status), &mut out_tcp);
                menu_emit = Some(sess.transport);
            }
        }
        if let Some(transport) = menu_emit {
            st.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, &mut outbox);
        }
        st.reclaim_tcp_scratch(out_tcp);
        st.flush_usb_tx();
    }
    flush_ipv4_outbox(&mut outbox);
}
