//! Bare-metal Protocol v26 CranVR host running directly inside `cranos-kernel`.
//!
//! Operates directly on CranOS's bare-metal Ethernet (`net.rs`) and USB 3.0 CDC-NCM IPv6
//! (`net::usb` + `cranos_runtime::usb_ipv6`) transports, CranOS's native desktop and isolated
//! windows (`desktop_bridge.rs`), and the on-demand stateless `gpu-service` RTX 2070 NVENC
//! co-processor (`gpu_bridge.rs` channels `0..4`).
//!
//! Zero Linux networking, zero guest VM hypercalls, and zero Quest keys ever cross into any VM.
//! When no desktop display, lifted window, or crop recording is active, no `gpu-service` VM runs.

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::{AtomicU16, Ordering};
use core::task::{Context, Poll, Waker};
use std::sync::{Mutex, MutexGuard};

use cranos_runtime::gpu_protocol::NvencInitReq;
use cranos_runtime::gpu_service::HOST_NVENC_CHANNELS;
use cranos_runtime::host_desktop::{
    BridgeStatus, DesktopPixelFormat, MOD_ALT, MOD_CTRL, MOD_META, MOD_SHIFT, TrackedWindow,
};
use cranos_runtime::host_nvenc::HostNvencEvent;
use cranos_runtime::kernel_60hz_pass3_compose_vr_livewin_hotpath::{
    ParsedVrMenuRequest, VrBenchProfileScoreView, append_vr_benchmark_report_json_into,
    append_vr_menu_request_json_into, assign_vec_u8_reusing_capacity, parse_vr_menu_request_json,
};
use cranos_runtime::kernel_compose_vr_livewin_wgpu_pass2_hotpath::{
    vr_assign_single_slice, vr_cursor_should_send, vr_cursor_uv, vr_pick_free_slot,
};
use cranos_runtime::kernel_system_ui_vr_host_hotpath::{
    StackOrSpillWriter, append_vr_floor_height_cm_notice_into, append_vr_lifted_slots_full_into,
    append_vr_unsupported_eye_size_into, format_debug_wrapped, format_vr_approved_notice,
    format_vr_recommend_ready, u8_dec_stack, with_display_prefixed, with_joined_pair_str,
    write_vr_pair_toast_into,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{join2, join3};
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::{
    VrRecommendPresetView, VrRecommendStateView, apply_vr_stream_config_json,
    assign_str_reusing_capacity, format_vr_floor_offset_notice, write_vr_ready_log_into,
    write_vr_recommend_state_json_into, write_vr_stream_notice_into,
    write_vr_virtual_display_label_into, write_vr_window_title_into,
};
use cranos_runtime::usb_ipv6::{UsbIpv6Event, UsbIpv6Stack};
use cranos_runtime::video_meter::VideoMeter;
use cranos_runtime::vr_bus::Codec as BusCodec;
use cranos_runtime::vr_host_hotpath::{
    ByteBufPool, MenuStatusFields, UdpPacketArena, downsample_32bpp_into, write_menu_status_json,
};
use cranos_runtime::vr_livewin_gpucomp_hotpath::{
    VrHostStatusView, VrPendingApprovalView, VrRuntimeStatusView, VrSessionSotaView,
    VrSessionStatusView, VrStreamParamsView, VrTimingView, hex_matches_bytes, write_hex_lower_into,
    write_vr_lifted_window_label_into, write_vr_menu_request_reply_json_into,
    write_vr_nvidia_nvenc_name_into, write_vr_pairing_code_into, write_vr_status_json_into,
    write_vr_stream_config_json_into, write_vr_stream_update_json_into,
};
use cranos_runtime::vr_presentation::{
    FrameTimingStats, GameHorizon, GamePredictor, MotionPose, StreamPreferences,
};
use cranvr_common::menu::{Page, Request};
use cranvr_host_core::app_model::{AppModel, AppSettings};
use cranvr_host_core::bitrate;
use cranvr_host_core::game_pace::GamePacer;
use cranvr_host_core::hand_controller;
use cranvr_host_core::ltr::LtrTracker;
use cranvr_host_core::pages::{self as core_pages, Effect};
use cranvr_host_core::pose::{DeviceMotion, Pose as CorePose, Quat, Vec3};
use cranvr_host_core::recommend::{BenchmarkReport, RecommendState};
use cranvr_host_core::{
    CaptureSource, DisplayRect, Rect as CoreRect, ResolvedCaptureSource, WindowInfo,
    crop_rect_for_capture, locate_window, pick_at,
};
use cranvr_proto::discovery::{Answer, DEFAULT_PORT};
use cranvr_proto::fec::ParityController;
use cranvr_proto::identity::{Identity, KEY_LEN, fingerprint, format_code};
use cranvr_proto::media::{DEFAULT_SHARD_LEN, FrameMeta};
use cranvr_proto::message::{
    AudioFormat, CaptureKind, ClientCaps, ClientCaptureCommand, ClientDatagram, ClientMsg, Cursor,
    CutoutImage, DESKTOP_STREAM, DesktopParams, DesktopWish, DisplayInfo, DisplayList, Focus,
    HostDatagram, HostMsg, HostWishes, KeyCode, KeyModifiers, LiftedWindow, Pong, Recording,
    RejectReason, Screenshot, StreamParams, WindowRequest, WindowTarget, negotiate, window_stream,
};
use cranvr_proto::session::{HostSessionCore, HostSessionEvent, SessionMediaMode};
use cranvr_proto::wire::{Codec, Motion, Pose, Rect};

use crate::desktop_bridge::{self, DesktopStateView};
use crate::gpu_bridge::{self, HostVrServiceLease};
use crate::net::{
    self, CRANVR_MEDIA_PORT, CRANVR_PORT, IfaceId, LinkKind, UdpDatagram, UdpSubId, VrNetEvent,
};
use crate::vr_bench::{BENCH_CHANNEL, BenchOutcome, RecommendBench};
use crate::vr_captures::{
    self, ActiveMp4Recording, BareMetalClientCaptureReceiver, ClientCaptureNotice, ParameterSets,
    RecordingTarget, Then, cut_desktop_polygon, encode_desktop_screenshot_png, inspect_annex_b,
    save_capture,
};
use crate::vr_menu::{self, SessionMenuView};
use crate::{cpu, fb, kprintln, vr_runtime};

const HOST_DISPLAY_NAME: &str = "CranOS";
const SAVES_SCREENSHOT: &str = "Saving the screenshot...";
const SAVES_RECORDING: &str = "Saving the recording...";
const MAX_LIFTED_SLOTS: usize = 3; // Channels 1, 2, 3 (ch 3 yields to crop recorder when active)
const CROP_RECORDER_CHANNEL: usize = 3;
const CROP_RECORDER_STREAM: u8 = 255;
const APPROVAL_TIMEOUT_NS: u64 = 180_000_000_000;
const LEASE_RETRY_BACKOFF_NS: u64 = 3_000_000_000;
const CURSOR_HEARTBEAT_NS: u64 = 100_000_000;
const WINDOW_SYNC_INTERVAL_NS: u64 = 200_000_000;
const MENU_STATUS_INTERVAL_NS: u64 = 1_000_000_000;
const HYBRID_TCP_SHARD_LEN: usize = 16_384;
const DESKTOP_BITRATE_BPS: u64 = 30_000_000;
const WINDOW_BITRATE_BPS: u64 = 16_000_000;
const CROP_BITRATE_BPS: u64 = 20_000_000;

enum Ipv4Outbound {
    TcpSend {
        conn_id: u32,
        data: Vec<u8>,
    },
    TcpClose {
        conn_id: u32,
    },
    UdpSend {
        iface: IfaceId,
        dst_ip: [u8; 4],
        dst_mac: Option<[u8; 6]>,
        src_port: u16,
        dst_port: u16,
        payload: Vec<u8>,
    },
    UdpSendBatch {
        iface: IfaceId,
        dst_ip: [u8; 4],
        dst_mac: Option<[u8; 6]>,
        src_port: u16,
        dst_port: u16,
        payloads: Vec<Vec<u8>>,
    },
}

struct Ipv4Outbox {
    items: Vec<Ipv4Outbound>,
    pkt_pool: ByteBufPool,
    batch_pool: Vec<Vec<Vec<u8>>>,
}

impl Ipv4Outbox {
    const fn new() -> Self {
        Self {
            items: Vec::new(),
            pkt_pool: ByteBufPool::new(128, 16_384),
            batch_pool: Vec::new(),
        }
    }

    fn push_tcp_slice(&mut self, conn_id: u32, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        let buf = self.pkt_pool.take_copy(data);
        self.items
            .push(Ipv4Outbound::TcpSend { conn_id, data: buf });
    }

    fn push_tcp_close(&mut self, conn_id: u32) {
        self.items.push(Ipv4Outbound::TcpClose { conn_id });
    }

    fn push_udp_owned(
        &mut self,
        iface: IfaceId,
        dst_ip: [u8; 4],
        dst_mac: Option<[u8; 6]>,
        src_port: u16,
        dst_port: u16,
        payload: Vec<u8>,
    ) {
        self.items.push(Ipv4Outbound::UdpSend {
            iface,
            dst_ip,
            dst_mac,
            src_port,
            dst_port,
            payload,
        });
    }

    fn push_udp_arena(
        &mut self,
        iface: IfaceId,
        dst_ip: [u8; 4],
        dst_mac: Option<[u8; 6]>,
        src_port: u16,
        dst_port: u16,
        arena: &UdpPacketArena,
    ) {
        if arena.is_empty() {
            return;
        }
        let mut payloads = self.batch_pool.pop().unwrap_or_default();
        payloads.clear();
        if payloads.capacity() < arena.len() {
            payloads.reserve(arena.len() - payloads.len());
        }
        for pkt in arena.iter() {
            payloads.push(self.pkt_pool.take_copy(pkt));
        }
        self.items.push(Ipv4Outbound::UdpSendBatch {
            iface,
            dst_ip,
            dst_mac,
            src_port,
            dst_port,
            payloads,
        });
    }
}

struct PollIoScratch {
    ipv4_disc_udp: Vec<UdpDatagram>,
    ipv4_media_udp: Vec<UdpDatagram>,
    ipv4_events: Vec<VrNetEvent>,
    outbox: Ipv4Outbox,
}

impl PollIoScratch {
    const fn new() -> Self {
        Self {
            ipv4_disc_udp: Vec::new(),
            ipv4_media_udp: Vec::new(),
            ipv4_events: Vec::new(),
            outbox: Ipv4Outbox::new(),
        }
    }

    fn clear_bounded(&mut self) {
        self.ipv4_disc_udp.clear();
        if self.ipv4_disc_udp.capacity() > 64 {
            self.ipv4_disc_udp.shrink_to(64);
        }
        self.ipv4_media_udp.clear();
        if self.ipv4_media_udp.capacity() > 256 {
            self.ipv4_media_udp.shrink_to(256);
        }
        self.ipv4_events.clear();
        if self.ipv4_events.capacity() > 64 {
            self.ipv4_events.shrink_to(64);
        }
        self.outbox.items.clear();
        if self.outbox.items.capacity() > 64 {
            self.outbox.items.shrink_to(64);
        }
    }
}

impl Default for PollIoScratch {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PeerTransport {
    Ipv4 {
        iface: IfaceId,
        link_kind: LinkKind,
        conn_id: u32,
        peer_ip: [u8; 4],
        peer_mac: [u8; 6],
        udp_port: Option<u16>,
    },
    UsbIpv6 {
        conn_id: u32,
        peer_ip: [u8; 16],
        peer_mac: [u8; 6],
        udp_port: Option<u16>,
    },
}

impl PeerTransport {
    fn is_cable(self) -> bool {
        matches!(self, Self::UsbIpv6 { .. })
    }

    fn label(self) -> &'static str {
        match self {
            Self::Ipv4 { link_kind, .. } => link_kind.as_str(),
            Self::UsbIpv6 { .. } => "usb-ipv6",
        }
    }

    fn matches_ipv4_conn(self, conn_id: u32) -> bool {
        matches!(self, Self::Ipv4 { conn_id: c, .. } if c == conn_id)
    }

    fn matches_usb_conn(self, conn_id: u32) -> bool {
        matches!(self, Self::UsbIpv6 { conn_id: c, .. } if c == conn_id)
    }
}

struct PendingApproval {
    client_key: [u8; KEY_LEN],
    code: u32,
    caps: ClientCaps,
    requested_ns: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ChannelConfig {
    stream: u8,
    window_id: Option<u32>,
    crop_px: Option<[u32; 4]>,
    width: u32,
    height: u32,
    points: [u32; 2],
    fps: u32,
    bitrate_bps: u32,
    codec: Codec,
    pixel_format: DesktopPixelFormat,
}

impl ChannelConfig {
    fn is_crop_recorder(self) -> bool {
        self.stream == CROP_RECORDER_STREAM
    }

    fn nvenc_codec_u32(self) -> u32 {
        match self.codec {
            Codec::Hevc => 0,
            _ => 1,
        }
    }

    fn nvenc_format_u32(self) -> u32 {
        match self.pixel_format {
            DesktopPixelFormat::Bgrx8 => 0,
            DesktopPixelFormat::Rgbx8 => 1,
        }
    }
}

enum ChannelPhase {
    Idle,
    InitPending {
        cfg: ChannelConfig,
    },
    AllocSlot {
        cfg: ChannelConfig,
        next_slot: u32,
        pitches: [u32; 2],
    },
    Ready {
        cfg: ChannelConfig,
        in_flight: [bool; 2],
        next_slot: u32,
        frame_index: u32,
        last_content_seq: u64,
        last_submit_ns: u64,
        force_idr: bool,
        params: ParameterSets,
        sent_params: bool,
    },
    Closing {
        has_slot: [bool; 2],
        in_flight: [bool; 2],
        freeing: [bool; 2],
        shutdown_sent: bool,
    },
}

impl ChannelPhase {
    fn is_idle(&self) -> bool {
        matches!(self, Self::Idle)
    }

    fn is_closing(&self) -> bool {
        matches!(self, Self::Closing { .. })
    }

    fn config(&self) -> Option<ChannelConfig> {
        match self {
            Self::InitPending { cfg } | Self::AllocSlot { cfg, .. } | Self::Ready { cfg, .. } => {
                Some(*cfg)
            }
            Self::Idle | Self::Closing { .. } => None,
        }
    }
}

#[derive(Clone, Debug)]
struct LiftedEntry {
    slot: usize, // 0..MAX_LIFTED_SLOTS -> channel = 1 + slot, stream = WINDOW_STREAM + slot
    window_id: u32,
    layout_gen: u64,
    is_host_window: bool,
    isolated_surface: bool,
    title: String,
    bounds_uv: [f32; 4],
    size_px: [u32; 2],
    points: [u32; 2],
    wish: Option<DesktopWish>,
}

struct ActiveSession {
    transport: PeerTransport,
    core: HostSessionCore,
    tcp_failed: bool,
    caps: Option<ClientCaps>,
    stream: Option<StreamParams>,
    pending_approval: Option<PendingApproval>,
    parity: ParityController,
    desktop_grant_id: Option<u64>,
    desktop_wish: DesktopWish,
    lifted: Vec<LiftedEntry>,
    frame_meta_scratch: FrameMeta,
    last_mouse_seq: [Option<u32>; 16],
    last_cursor_seq: u64,
    last_cursor_tx_ns: u64,
    cursor_out_seq: u32,
    last_window_sync_ns: u64,
    last_menu_status_ns: u64,
    last_menu_json: String,
    menu_notice: Option<String>,
    capture_source: CaptureSource,
    sync_headset_captures: bool,
    screen_share_recording: bool,
    screen_share_capturing: bool,
    recording_state: Recording,
    screenshot_state: Screenshot,
    active_recording: Option<ActiveMp4Recording>,
    eye_config_bytes: Vec<u8>,
    client_capture_rx: BareMetalClientCaptureReceiver,
    displays: VideoMeter,
    eyes: VideoMeter,
    timing: FrameTimingStats,
    game_horizon: GameHorizon,
    game_predictor: GamePredictor,
    // Shared macOS/CranOS SOTA streaming controllers from `cranvr-host-core`.
    bitrate_ctrl: Option<bitrate::Control>,
    game_pacer: GamePacer,
    ltr: LtrTracker,
    latest_hands: Option<(u64, cranvr_proto::tracking::Hands)>,
    sec_frames: u32,
    sec_missed: u32,
    sec_sent: u32,
    sec_dropped: u32,
    sec_network_ms_sum: f64,
    sec_network_ms_n: u32,
    paced_drops: u64,
    ltr_refreshes_total: u64,
    idr_recoveries_total: u64,
    hand_fallback_frames: u64,
    last_raw_floor_y: Option<f32>,
    discovery_replies_session: u64,
}

impl ActiveSession {
    fn new(transport: PeerTransport, identity: Identity) -> Self {
        Self {
            transport,
            core: HostSessionCore::new(identity, true),
            tcp_failed: false,
            caps: None,
            stream: None,
            pending_approval: None,
            parity: ParityController::new(0.05, 0.35),
            desktop_grant_id: None,
            desktop_wish: DesktopWish {
                enabled: false,
                max_width: 1920,
                max_fps: 60,
            },
            lifted: Vec::new(),
            frame_meta_scratch: FrameMeta {
                stream: DESKTOP_STREAM,
                frame: 0,
                slice: 0,
                key: false,
                tracking_sample: 0,
                target_display: 0,
                sent: 0,
                eye_poses: [Pose::IDENTITY; 2],
                slices: vec![Rect {
                    x: 0,
                    y: 0,
                    w: 0,
                    h: 0,
                }],
            },
            last_mouse_seq: [None; 16],
            last_cursor_seq: 0,
            last_cursor_tx_ns: 0,
            cursor_out_seq: 0,
            last_window_sync_ns: 0,
            last_menu_status_ns: 0,
            last_menu_json: String::new(),
            menu_notice: None,
            capture_source: CaptureSource::Auto,
            sync_headset_captures: false,
            screen_share_recording: false,
            screen_share_capturing: false,
            recording_state: Recording::default(),
            screenshot_state: Screenshot::default(),
            active_recording: None,
            eye_config_bytes: Vec::new(),
            client_capture_rx: BareMetalClientCaptureReceiver::default(),
            displays: VideoMeter::default(),
            eyes: VideoMeter::default(),
            timing: FrameTimingStats::new(),
            game_horizon: GameHorizon::new(),
            game_predictor: GamePredictor::new(),
            bitrate_ctrl: None,
            game_pacer: GamePacer::new_at_ns(11_111_111, cpu::now_nanos()),
            ltr: LtrTracker::default(),
            latest_hands: None,
            sec_frames: 0,
            sec_missed: 0,
            sec_sent: 0,
            sec_dropped: 0,
            sec_network_ms_sum: 0.0,
            sec_network_ms_n: 0,
            paced_drops: 0,
            ltr_refreshes_total: 0,
            idr_recoveries_total: 0,
            hand_fallback_frames: 0,
            last_raw_floor_y: None,
            discovery_replies_session: 0,
        }
    }

    fn video(&self, game_runs: bool) -> &VideoMeter {
        if game_runs {
            &self.eyes
        } else {
            &self.displays
        }
    }

    fn frames_sent(&self) -> u64 {
        self.displays.frames.saturating_add(self.eyes.frames)
    }

    fn set_recording_note(&mut self, running: bool, note: Option<String>) {
        self.recording_state.running = running;
        self.recording_state.blocked = None;
        if let Some(text) = note {
            self.recording_state.note = Some(text);
            self.recording_state.note_id = self.recording_state.note_id.wrapping_add(1).max(1);
        }
    }

    fn set_recording_note_str(&mut self, running: bool, note: &str) {
        self.recording_state.running = running;
        self.recording_state.blocked = None;
        assign_str_reusing_capacity(
            self.recording_state.note.get_or_insert_with(String::new),
            note,
        );
        self.recording_state.note_id = self.recording_state.note_id.wrapping_add(1).max(1);
    }

    fn set_screenshot_note(&mut self, capturing: bool, note: Option<String>) {
        self.screenshot_state.capturing = capturing;
        self.screenshot_state.blocked = None;
        if let Some(text) = note {
            self.screenshot_state.note = Some(text);
            self.screenshot_state.note_id = self.screenshot_state.note_id.wrapping_add(1).max(1);
        }
    }

    fn set_screenshot_note_str(&mut self, capturing: bool, note: &str) {
        self.screenshot_state.capturing = capturing;
        self.screenshot_state.blocked = None;
        assign_str_reusing_capacity(
            self.screenshot_state.note.get_or_insert_with(String::new),
            note,
        );
        self.screenshot_state.note_id = self.screenshot_state.note_id.wrapping_add(1).max(1);
    }

    fn preferred_video_codec(&self) -> Codec {
        if self
            .caps
            .as_ref()
            .is_some_and(|c| c.codecs.contains(&Codec::Hevc))
        {
            Codec::Hevc
        } else {
            Codec::H264
        }
    }
}

type LeaseFuture = Pin<Box<dyn Future<Output = Result<HostVrServiceLease, String>> + Send>>;

struct VrHostState {
    initialized: bool,
    identity: Option<Identity>,
    paired_keys: Vec<[u8; KEY_LEN]>,
    usb_stack: Option<UsbIpv6Stack>,
    usb_udp_attempted: u64,
    usb_udp_rejected: u64,
    usb_tcp_rejected: u64,
    ipv4_tcp_rejected: u64,
    session: Option<ActiveSession>,

    // On-demand stateless GPU-service NVENC co-processor lease + 4 independent channels.
    lease: Option<HostVrServiceLease>,
    lease_acquiring: Option<LeaseFuture>,
    lease_retry_after_ns: u64,
    lease_idle_since_ns: Option<u64>,
    lease_error: Option<String>,
    channels: [ChannelPhase; HOST_NVENC_CHANNELS],
    channel_retry_after_ns: [u64; HOST_NVENC_CHANNELS],
    // When the desktop NVENC channel has been idle for 5 s, shut down its CUDA/NVENC
    // session so the RTX GPU drops to P8 (~15 W) instead of staying locked in P2/P0;
    // reopen immediately whenever `fb::content_seq()` advances or a keyframe is requested.
    desktop_idle_slept_seq: u64,

    // Persistent reusable pixel, NAL, transport, and outbound scratch buffers (zero steady-state
    // frame/packet heap allocations).
    capture_scratch: Vec<u8>,
    scale_scratch: Vec<u8>,
    nal_scratch: Vec<u8>,
    cached_params_scratch: Vec<u8>,
    tcp_scratch: Vec<u8>,
    udp_arena: UdpPacketArena,
    usb_events_scratch: Vec<UsbIpv6Event>,
    outbound_scratch: vr_runtime::VrOutboundBatch,
    window_infos_scratch: Vec<WindowInfo>,

    // Diagnostic counters, unified `cranvr-host-core` settings, and RTX NVENC benchmark state.
    stream_prefs: StreamPreferences,
    active_game_prefs: Option<StreamPreferences>,
    last_game_running: bool,
    vr_settings: AppSettings,
    recommend: RecommendState,
    recommend_bench: Option<RecommendBench>,
    last_bench_report: Option<BenchmarkReport>,
    menu_log: VecDeque<String>,
    log_watching: bool,
    local_notice: Option<String>,
    open_game_options: Option<String>,
    discovery_replies: u64,
    sessions_accepted: u64,
}

impl VrHostState {
    fn new() -> Self {
        Self {
            initialized: false,
            identity: None,
            paired_keys: Vec::new(),
            usb_stack: None,
            usb_udp_attempted: 0,
            usb_udp_rejected: 0,
            usb_tcp_rejected: 0,
            ipv4_tcp_rejected: 0,
            session: None,
            lease: None,
            lease_acquiring: None,
            lease_retry_after_ns: 0,
            lease_idle_since_ns: None,
            lease_error: None,
            channels: [
                ChannelPhase::Idle,
                ChannelPhase::Idle,
                ChannelPhase::Idle,
                ChannelPhase::Idle,
            ],
            channel_retry_after_ns: [0; HOST_NVENC_CHANNELS],
            desktop_idle_slept_seq: 0,
            capture_scratch: Vec::new(),
            scale_scratch: Vec::new(),
            nal_scratch: Vec::new(),
            cached_params_scratch: Vec::new(),
            tcp_scratch: Vec::new(),
            udp_arena: UdpPacketArena::new(),
            usb_events_scratch: Vec::new(),
            outbound_scratch: vr_runtime::VrOutboundBatch::default(),
            window_infos_scratch: Vec::new(),
            stream_prefs: StreamPreferences::new(),
            active_game_prefs: None,
            last_game_running: false,
            vr_settings: AppSettings::default(),
            recommend: RecommendState::Idle,
            recommend_bench: None,
            last_bench_report: None,
            menu_log: VecDeque::new(),
            log_watching: false,
            local_notice: None,
            open_game_options: None,
            discovery_replies: 0,
            sessions_accepted: 0,
        }
    }

    fn ensure_init(&mut self) {
        if self.initialized {
            return;
        }
        self.initialized = true;
        let sys_cfg = crate::system_config::snapshot();
        self.stream_prefs = sys_cfg.vr.stream;
        self.vr_settings = vr_menu::load_vr_settings(&sys_cfg.vr);
        vr_menu::sync_settings_to_stream_prefs(&self.vr_settings, &mut self.stream_prefs);
        let id = vr_captures::load_or_create_identity();
        let fp = fingerprint(&id.public_key());
        self.paired_keys = vr_captures::load_paired_keys();
        let mut ready_line = String::with_capacity(80);
        write_vr_ready_log_into(
            &mut ready_line,
            u32::from(cranvr_proto::PROTOCOL_VERSION),
            &fp,
            self.paired_keys.len(),
        );
        kprintln!("[vr] {ready_line}");
        self.push_menu_log(ready_line);
        self.identity = Some(id);
    }

    fn reclaim_tcp_scratch(&mut self, mut out_tcp: Vec<u8>) {
        out_tcp.clear();
        if out_tcp.capacity() > 64 * 1024 {
            out_tcp.shrink_to(64 * 1024);
        }
        self.tcp_scratch = out_tcp;
    }

    fn push_menu_log(&mut self, line: String) {
        if self.menu_log.len() >= 32 {
            self.menu_log.pop_front();
        }
        self.menu_log.push_back(line);
    }

    fn identity_clone(&self) -> Identity {
        self.identity.clone().expect("vr_host initialized")
    }

    fn fingerprint(&self) -> [u8; 8] {
        fingerprint(
            &self
                .identity
                .as_ref()
                .expect("vr_host initialized")
                .public_key(),
        )
    }

    fn any_channel_active(&self) -> bool {
        self.channels.iter().any(|c| !c.is_idle())
    }

    fn effective_stream_prefs(&self) -> StreamPreferences {
        self.active_game_prefs.unwrap_or(self.stream_prefs)
    }

    fn sync_game_exit_override(&mut self) {
        let running = vr_runtime::is_game_running();
        if self.last_game_running && !running && self.active_game_prefs.is_some() {
            self.active_game_prefs = None;
            let _ = self.apply_stream_prefs();
        }
        self.last_game_running = running;
    }

    fn has_active_nvenc_work(&self) -> bool {
        if self.lease_acquiring.is_some() || self.recommend_bench.is_some() {
            return true;
        }
        let fb_seq = fb::content_seq();
        for (ch, phase) in self.channels.iter().enumerate() {
            match phase {
                ChannelPhase::Idle => {
                    if ch == 0
                        && self.desktop_idle_slept_seq != 0
                        && fb_seq != self.desktop_idle_slept_seq
                    {
                        return true;
                    }
                }
                ChannelPhase::InitPending { .. }
                | ChannelPhase::AllocSlot { .. }
                | ChannelPhase::Closing { .. } => return true,
                ChannelPhase::Ready {
                    in_flight,
                    last_content_seq,
                    force_idr,
                    ..
                } => {
                    if in_flight[0] || in_flight[1] || *force_idr {
                        return true;
                    }
                    if ch == 0 && fb_seq != *last_content_seq {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn any_nvenc_demand(&self) -> bool {
        if self.recommend_bench.is_some() {
            return true;
        }
        let Some(sess) = self.session.as_ref() else {
            return false;
        };
        if !sess.core.is_running() {
            return false;
        }
        if sess.desktop_wish.enabled {
            return true;
        }
        if sess
            .lifted
            .iter()
            .any(|l| l.wish.is_some_and(|w| w.enabled))
        {
            return true;
        }
        matches!(
            sess.active_recording.as_ref().map(|r| r.target),
            Some(RecordingTarget::CropChannel { .. })
        )
    }

    fn emit_tcp_slice_to_peer(
        &mut self,
        transport: PeerTransport,
        data: &[u8],
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        if data.is_empty() {
            return;
        }
        match transport {
            PeerTransport::Ipv4 { conn_id, .. } => {
                outbox.push_tcp_slice(conn_id, data);
            }
            PeerTransport::UsbIpv6 { conn_id, .. } => {
                if let Some(stack) = self.usb_stack.as_mut()
                    && !stack.tcp_send(conn_id, data, now_ns)
                {
                    stack.tcp_close(conn_id, now_ns);
                    self.usb_tcp_rejected = self.usb_tcp_rejected.saturating_add(1);
                    if let Some(s) = self.session.as_mut()
                        && s.transport.matches_usb_conn(conn_id)
                    {
                        s.tcp_failed = true;
                    }
                }
            }
        }
    }

    fn close_peer(&mut self, transport: PeerTransport, now_ns: u64, outbox: &mut Ipv4Outbox) {
        match transport {
            PeerTransport::Ipv4 { conn_id, .. } => {
                outbox.push_tcp_close(conn_id);
            }
            PeerTransport::UsbIpv6 { conn_id, .. } => {
                if let Some(stack) = self.usb_stack.as_mut() {
                    stack.tcp_close(conn_id, now_ns);
                }
            }
        }
    }

    fn send_usb_udp(
        &mut self,
        ip: [u8; 16],
        mac: [u8; 6],
        src_port: u16,
        dst_port: u16,
        payloads: &[impl AsRef<[u8]>],
    ) {
        let count = payloads.len();
        let rejected = self.usb_stack.as_mut().map_or(count, |stack| {
            stack.send_udp_batch(
                ip,
                Some(mac),
                src_port,
                dst_port,
                payloads,
                net::usb::flush_tx,
            )
        });
        self.usb_udp_attempted = self.usb_udp_attempted.saturating_add(count as u64);
        self.usb_udp_rejected = self.usb_udp_rejected.saturating_add(rejected as u64);
    }

    fn emit_udp_arena_to_peer(
        &mut self,
        transport: PeerTransport,
        arena: &UdpPacketArena,
        outbox: &mut Ipv4Outbox,
    ) {
        if arena.is_empty() {
            return;
        }
        match transport {
            PeerTransport::Ipv4 {
                iface,
                peer_ip,
                peer_mac,
                udp_port: Some(port),
                ..
            } => {
                outbox.push_udp_arena(
                    iface,
                    peer_ip,
                    Some(peer_mac),
                    CRANVR_MEDIA_PORT,
                    port,
                    arena,
                );
            }
            PeerTransport::UsbIpv6 {
                peer_ip,
                peer_mac,
                udp_port: Some(port),
                ..
            } => {
                arena.for_each_slice_chunk::<128>(|chunk| {
                    self.send_usb_udp(peer_ip, peer_mac, CRANVR_MEDIA_PORT, port, chunk);
                });
            }
            _ => {}
        }
    }

    fn teardown_session(&mut self, reason: &str, now_ns: u64, outbox: &mut Ipv4Outbox) {
        if let Some(mut sess) = self.session.take() {
            kprintln!(
                "[vr] session closed ({}, reason={}, frames={})",
                sess.transport.label(),
                reason,
                sess.frames_sent()
            );
            if let Some(rec) = sess.active_recording.take() {
                match rec.finish_and_store(Then::Nothing) {
                    Ok(summary) => {
                        kprintln!(
                            "[vr] finalized MP4 on disconnect ({} frames, {} ms)",
                            summary.video_frames,
                            summary.duration_ms
                        );
                    }
                    Err(err) => {
                        kprintln!("[vr] discarded incomplete recording on disconnect: {err}")
                    }
                }
            }
            sess.client_capture_rx.clear();
            if sess.desktop_grant_id.take().is_some() {
                desktop_bridge::revoke_host_desktop();
            }
            vr_runtime::on_session_disconnected();
            self.close_peer(sess.transport, now_ns, outbox);
        }
        for ch in 0..HOST_NVENC_CHANNELS {
            self.begin_channel_close(ch);
        }
        self.desktop_idle_slept_seq = 0;
        self.lease_acquiring = None;
    }

    fn begin_channel_close(&mut self, ch: usize) {
        let next = match &mut self.channels[ch] {
            ChannelPhase::Idle | ChannelPhase::Closing { .. } => return,
            ChannelPhase::InitPending { .. } => ChannelPhase::Closing {
                has_slot: [false, false],
                in_flight: [false, false],
                freeing: [false, false],
                shutdown_sent: false,
            },
            ChannelPhase::AllocSlot { next_slot, .. } => ChannelPhase::Closing {
                has_slot: [*next_slot >= 1, false],
                in_flight: [false, false],
                freeing: [false, false],
                shutdown_sent: false,
            },
            ChannelPhase::Ready { in_flight, .. } => ChannelPhase::Closing {
                has_slot: [true, true],
                in_flight: *in_flight,
                freeing: [false, false],
                shutdown_sent: false,
            },
        };
        self.channels[ch] = next;
        self.drive_channel_close(ch);
    }

    fn drive_channel_close(&mut self, ch: usize) {
        let ChannelPhase::Closing {
            has_slot,
            in_flight,
            freeing,
            shutdown_sent,
        } = &mut self.channels[ch]
        else {
            return;
        };
        if !gpu_bridge::is_host_nvenc_available() {
            self.channels[ch] = ChannelPhase::Idle;
            return;
        }
        if freeing[0] || freeing[1] || *shutdown_sent {
            return;
        }
        for slot in 0..2usize {
            if has_slot[slot] {
                if in_flight[slot] {
                    return;
                }
                if gpu_bridge::host_nvenc_free_slot(ch, slot as u32).is_ok() {
                    freeing[slot] = true;
                }
                return;
            }
        }
        if gpu_bridge::host_nvenc_shutdown(ch).is_ok() {
            *shutdown_sent = true;
        } else {
            self.channels[ch] = ChannelPhase::Idle;
        }
    }

    fn handle_discovery_udp_ipv4(
        &mut self,
        iface: IfaceId,
        src_ip: [u8; 4],
        src_mac: [u8; 6],
        src_port: u16,
        payload: &[u8],
        outbox: &mut Ipv4Outbox,
    ) {
        let Some(reply) =
            Answer::reply_to(payload, DEFAULT_PORT, self.fingerprint(), HOST_DISPLAY_NAME)
        else {
            return;
        };
        self.discovery_replies = self.discovery_replies.wrapping_add(1);
        if let Some(sess) = self.session.as_mut() {
            sess.discovery_replies_session = sess.discovery_replies_session.wrapping_add(1);
        }
        outbox.push_udp_owned(iface, src_ip, Some(src_mac), CRANVR_PORT, src_port, reply);
    }

    fn handle_discovery_udp_usb(
        &mut self,
        src_ip: [u8; 16],
        src_mac: [u8; 6],
        src_port: u16,
        payload: &[u8],
    ) {
        let Some(reply) =
            Answer::reply_to(payload, DEFAULT_PORT, self.fingerprint(), HOST_DISPLAY_NAME)
        else {
            return;
        };
        self.discovery_replies = self.discovery_replies.wrapping_add(1);
        self.send_usb_udp(src_ip, src_mac, CRANVR_PORT, src_port, &[reply]);
    }

    fn accept_transport_conn(
        &mut self,
        transport: PeerTransport,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        if self.session.is_some() {
            kprintln!(
                "[vr] rejecting extra {} connection while session active",
                transport.label()
            );
            let mut rejector = HostSessionCore::new(self.identity_clone(), true);
            let mut out = core::mem::take(&mut self.tcp_scratch);
            out.clear();
            rejector.reject(RejectReason::Busy, &mut out);
            self.emit_tcp_slice_to_peer(transport, &out, now_ns, outbox);
            self.reclaim_tcp_scratch(out);
            self.close_peer(transport, now_ns, outbox);
            return;
        }
        kprintln!("[vr] accepted {} TCP control connection", transport.label());
        self.session = Some(ActiveSession::new(transport, self.identity_clone()));
    }

    fn feed_session_tcp(
        &mut self,
        transport_match: impl Fn(PeerTransport) -> bool,
        bytes: &[u8],
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        let matches = self
            .session
            .as_ref()
            .is_some_and(|s| transport_match(s.transport));
        if !matches {
            return;
        }
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        out_tcp.clear();
        let (transport, events_res) = {
            let sess = self.session.as_mut().expect("checked");
            let tr = sess.transport;
            let res = sess.core.feed_tcp(bytes, &mut out_tcp);
            (tr, res)
        };
        self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
        self.reclaim_tcp_scratch(out_tcp);
        match events_res {
            Ok(events) => {
                for ev in events {
                    self.handle_session_event(ev, now_ns, outbox);
                    if self.session.is_none() {
                        break;
                    }
                }
            }
            Err(err) => {
                with_display_prefixed::<192, _, _>("protocol error: ", &err, |reason| {
                    self.teardown_session(reason, now_ns, outbox);
                });
            }
        }
    }

    fn feed_session_udp_ipv4(&mut self, dgram: UdpDatagram, now_ns: u64, outbox: &mut Ipv4Outbox) {
        let UdpDatagram {
            iface,
            src_ip,
            src_mac,
            src_port,
            mut payload,
            ..
        } = dgram;
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        out_tcp.clear();
        let ev = {
            let Some(sess) = self.session.as_mut() else {
                self.reclaim_tcp_scratch(out_tcp);
                return;
            };
            let PeerTransport::Ipv4 {
                iface: sess_iface,
                peer_ip,
                ..
            } = sess.transport
            else {
                self.reclaim_tcp_scratch(out_tcp);
                return;
            };
            if sess_iface != iface || peer_ip != src_ip {
                self.reclaim_tcp_scratch(out_tcp);
                return;
            }
            let ev = match sess.core.feed_udp(&mut payload, &mut out_tcp) {
                Ok(ev) => ev,
                Err(_) => {
                    self.reclaim_tcp_scratch(out_tcp);
                    return;
                }
            };
            if let PeerTransport::Ipv4 {
                peer_mac: pm,
                udp_port,
                ..
            } = &mut sess.transport
            {
                *pm = src_mac;
                *udp_port = Some(src_port);
            }
            (sess.transport, ev)
        };
        let (transport, ev) = ev;
        self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
        self.reclaim_tcp_scratch(out_tcp);
        if let Some(event) = ev {
            self.handle_session_event(event, now_ns, outbox);
        }
    }

    fn feed_session_udp_usb(
        &mut self,
        src_ip: [u8; 16],
        src_mac: [u8; 6],
        src_port: u16,
        mut payload: Vec<u8>,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        out_tcp.clear();
        let ev = {
            let Some(sess) = self.session.as_mut() else {
                self.reclaim_tcp_scratch(out_tcp);
                return;
            };
            let PeerTransport::UsbIpv6 { peer_ip, .. } = sess.transport else {
                self.reclaim_tcp_scratch(out_tcp);
                return;
            };
            if peer_ip != src_ip {
                self.reclaim_tcp_scratch(out_tcp);
                return;
            }
            let ev = match sess.core.feed_udp(&mut payload, &mut out_tcp) {
                Ok(ev) => ev,
                Err(_) => {
                    self.reclaim_tcp_scratch(out_tcp);
                    return;
                }
            };
            if let PeerTransport::UsbIpv6 {
                peer_mac: pm,
                udp_port,
                ..
            } = &mut sess.transport
            {
                *pm = src_mac;
                *udp_port = Some(src_port);
            }
            (sess.transport, ev)
        };
        let (transport, ev) = ev;
        self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
        self.reclaim_tcp_scratch(out_tcp);
        if let Some(event) = ev {
            self.handle_session_event(event, now_ns, outbox);
        }
    }

    fn accept_authenticated_session(
        &mut self,
        caps: ClientCaps,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        let active_prefs = self.effective_stream_prefs();
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        out_tcp.clear();
        let Some(sess) = self.session.as_mut() else {
            self.reclaim_tcp_scratch(out_tcp);
            return;
        };
        let transport = sess.transport;
        let is_cable = transport.is_cable() || caps.cable;
        let stream = match negotiate_stream(active_prefs, &caps, is_cable) {
            Ok(s) => s,
            Err(reason) => {
                sess.core.reject(reason, &mut out_tcp);
                self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
                self.reclaim_tcp_scratch(out_tcp);
                self.teardown_session("negotiation rejected", now_ns, outbox);
                return;
            }
        };
        let (mode, shard_len) = if caps.tcp_only {
            (SessionMediaMode::Tcp, HYBRID_TCP_SHARD_LEN)
        } else if transport.is_cable() {
            (
                SessionMediaMode::Hybrid {
                    udp_port: CRANVR_MEDIA_PORT,
                },
                HYBRID_TCP_SHARD_LEN,
            )
        } else {
            (
                SessionMediaMode::Udp {
                    udp_port: CRANVR_MEDIA_PORT,
                },
                DEFAULT_SHARD_LEN,
            )
        };
        let media_ready_now = match sess
            .core
            .accept(stream.clone(), mode, shard_len, &mut out_tcp)
        {
            Ok(ready) => ready,
            Err(err) => {
                self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
                self.reclaim_tcp_scratch(out_tcp);
                with_display_prefixed::<192, _, _>("accept failed: ", &err, |reason| {
                    self.teardown_session(reason, now_ns, outbox);
                });
                return;
            }
        };
        kprintln!(
            "[vr] accepted '{}' over {} (mode={:?}, shard={}B)",
            caps.name,
            transport.label(),
            mode,
            shard_len
        );
        sess.caps = Some(caps);
        sess.stream = Some(stream);
        sess.pending_approval = None;
        sess.displays.restart(now_ns);
        sess.eyes.restart(now_ns);
        self.sessions_accepted = self.sessions_accepted.wrapping_add(1);
        self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
        self.reclaim_tcp_scratch(out_tcp);
        if media_ready_now {
            self.on_media_ready(now_ns, outbox);
        }
    }

    fn on_media_ready(&mut self, now_ns: u64, outbox: &mut Ipv4Outbox) {
        let active_prefs = self.effective_stream_prefs();
        vr_menu::sync_audio_config_to_settings(&crate::audio::config(), &mut self.vr_settings);
        let Some(sess) = self.session.as_mut() else {
            return;
        };
        let transport = sess.transport;
        if sess.desktop_grant_id.is_none() {
            sess.desktop_grant_id = Some(desktop_bridge::grant_host_desktop());
        }
        let mut reconciled_stream_update: Option<StreamParams> = None;
        if let Some(caps) = sess.caps.as_ref() {
            let is_cable = transport.is_cable() || caps.cable;
            if let Ok(desired) = negotiate_stream(active_prefs, caps, is_cable)
                && sess.stream.as_ref() != Some(&desired)
            {
                sess.stream = Some(desired.clone());
                reconciled_stream_update = Some(desired);
            }
            if let Some(stream) = sess.stream.clone() {
                let period_ns = (1_000_000_000.0 / f64::from(stream.refresh_hz.max(30.0))) as u64;
                sess.game_pacer = GamePacer::new_at_ns(period_ns, now_ns);
                sess.bitrate_ctrl = Some(bitrate::Control::new(
                    stream.bitrate_bps,
                    bitrate::start_for(stream.bitrate_bps, is_cable, stream.refresh_hz),
                    stream.refresh_hz,
                ));
                sess.ltr.reset();
                vr_runtime::on_session_connected(caps.clone(), stream);
            }
        }
        let (disp_w, disp_h) = fb::screen_dims();
        let display_list = DisplayList {
            displays: vec![DisplayInfo {
                stream: DESKTOP_STREAM,
                name: String::from("CranOS Display"),
                points: [disp_w.max(1), disp_h.max(1)],
                removable: false,
            }],
            can_add: false,
            notice: None,
        };
        let (game_runs, game_screen, tracking_wish, mic_wanted) = vr_runtime::initial_sync();
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        out_tcp.clear();
        if let Some(updated) = reconciled_stream_update {
            let _ = sess
                .core
                .send_control(&HostMsg::StreamUpdate(updated), &mut out_tcp);
        }
        let _ = sess
            .core
            .send_control(&HostMsg::Displays(display_list), &mut out_tcp);
        let _ = sess
            .core
            .send_control(&HostMsg::GameRuns(game_runs), &mut out_tcp);
        if game_screen.is_some() {
            let _ = sess
                .core
                .send_control(&HostMsg::GameScreen(game_screen), &mut out_tcp);
        }
        let _ = sess
            .core
            .send_control(&HostMsg::TrackingWish(tracking_wish), &mut out_tcp);
        let _ = sess
            .core
            .send_control(&HostMsg::Microphone(mic_wanted), &mut out_tcp);
        let _ = sess.core.send_control(
            &HostMsg::Recording(sess.recording_state.clone()),
            &mut out_tcp,
        );
        let _ = sess.core.send_control(
            &HostMsg::Screenshot(sess.screenshot_state.clone()),
            &mut out_tcp,
        );
        let _ = sess
            .core
            .send_control(&HostMsg::Windows(Vec::new()), &mut out_tcp);

        let status_json = build_menu_status_json(sess);
        let _ = sess
            .core
            .send_control(&HostMsg::MenuStatus(status_json), &mut out_tcp);
        sess.capture_source = self.vr_settings.capture_source;
        sess.sync_headset_captures = self.vr_settings.sync_headset_captures;
        let menu_json = build_unified_menu_json(
            Some(sess),
            &self.vr_settings,
            &self.paired_keys,
            &self.recommend,
            &self.menu_log,
            self.log_watching,
            self.local_notice.as_deref(),
        );
        assign_str_reusing_capacity(&mut sess.last_menu_json, &menu_json);
        let _ = sess
            .core
            .send_control(&HostMsg::Menu(menu_json), &mut out_tcp);
        sess.last_menu_status_ns = now_ns;
        sess.last_window_sync_ns = now_ns;

        if sess.sync_headset_captures && sess.caps.as_ref().is_some_and(|c| c.media_sync) {
            let _ = sess.core.send_control(
                &HostMsg::ClientCapture(ClientCaptureCommand::SetAutoSync(true)),
                &mut out_tcp,
            );
        }
        self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
        self.reclaim_tcp_scratch(out_tcp);
        kprintln!(
            "[vr] MediaReady on {} (zero Linux active until desktop shown)",
            transport.label()
        );
    }

    fn handle_session_event(
        &mut self,
        event: HostSessionEvent,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        match event {
            HostSessionEvent::Authenticated { client_key, caps } => {
                if self.paired_keys.contains(&client_key) {
                    self.accept_authenticated_session(caps, now_ns, outbox);
                } else {
                    let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
                    out_tcp.clear();
                    let Some(sess) = self.session.as_mut() else {
                        self.reclaim_tcp_scratch(out_tcp);
                        return;
                    };
                    let transport = sess.transport;
                    sess.caps = Some(caps);
                    if let Err(err) = sess.core.start_approval(HOST_DISPLAY_NAME, &mut out_tcp) {
                        self.reclaim_tcp_scratch(out_tcp);
                        with_display_prefixed::<192, _, _>(
                            "approval start failed: ",
                            &err,
                            |reason| self.teardown_session(reason, now_ns, outbox),
                        );
                        return;
                    }
                    self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
                    self.reclaim_tcp_scratch(out_tcp);
                }
            }
            HostSessionEvent::ApprovalCode { client_key, code } => {
                let formatted = format_code(code);
                if let Some(sess) = self.session.as_mut() {
                    let caps = sess.caps.clone().expect("caps present before approval");
                    sess.pending_approval = Some(PendingApproval {
                        client_key,
                        code,
                        caps,
                        requested_ns: now_ns,
                    });
                }
                let client_name = self
                    .session
                    .as_ref()
                    .and_then(|s| s.caps.as_ref().map(|c| c.name.as_str()))
                    .unwrap_or("Headset");
                let mut toast = StackOrSpillWriter::<192>::new();
                write_vr_pair_toast_into(&mut toast, client_name, &formatted);
                let toast_str = toast.as_str();
                kprintln!("[vr] {toast_str}");
                desktop_bridge::show_host_toast(toast_str);
            }
            HostSessionEvent::MediaReady => {
                self.on_media_ready(now_ns, outbox);
            }
            HostSessionEvent::Control(msg) => {
                self.handle_control_msg(msg, now_ns, outbox);
            }
            HostSessionEvent::Datagram(dg) => {
                self.handle_datagram(dg, now_ns, outbox);
            }
        }
    }

    fn handle_control_msg(&mut self, msg: ClientMsg, now_ns: u64, outbox: &mut Ipv4Outbox) {
        match msg {
            ClientMsg::Bye => {
                self.teardown_session("client Bye", now_ns, outbox);
            }
            ClientMsg::RequestKeyFrame { stream, frame } => {
                if stream == 0 {
                    if vr_runtime::request_eye_recovery_at(now_ns, Some(frame))
                        && let Some(sess) = self.session.as_mut()
                    {
                        sess.idr_recoveries_total = sess.idr_recoveries_total.saturating_add(1);
                    }
                } else {
                    if stream == DESKTOP_STREAM {
                        self.desktop_idle_slept_seq = 0;
                    }
                    for ch in &mut self.channels {
                        if let ChannelPhase::Ready { cfg, force_idr, .. } = ch
                            && cfg.stream == stream
                        {
                            *force_idr = true;
                        }
                    }
                }
            }
            ClientMsg::Views(v) => vr_runtime::push_views(v),
            ClientMsg::Recenter(r) => vr_runtime::push_recenter(r),
            ClientMsg::Floor(y) => {
                if let Some(sess) = self.session.as_mut() {
                    sess.last_raw_floor_y = Some(y);
                }
                vr_runtime::push_floor(crate::system_config::apply_vr_floor(y));
            }
            ClientMsg::TrackingOffer(f) => vr_runtime::push_tracking_offer(f),
            ClientMsg::Focus(focus) => {
                vr_runtime::push_focus(focus);
                if focus == Focus::Focused {
                    vr_runtime::request_mandatory_eye_keyframe();
                    self.desktop_idle_slept_seq = 0;
                    for ch in &mut self.channels {
                        if let ChannelPhase::Ready { force_idr, .. } = ch {
                            *force_idr = true;
                        }
                    }
                } else if let Some(sess) = self.session.as_mut() {
                    sess.game_predictor.reset();
                }
                if focus == Focus::Hidden
                    && let Some(grant) = self.session.as_ref().and_then(|s| s.desktop_grant_id)
                {
                    let _ = desktop_bridge::release_inputs(grant);
                }
            }
            ClientMsg::Display(req) => {
                // Bare-metal CranOS exposes its physical GOP framebuffer as a single primary panel.
                let notice = match req {
                    cranvr_proto::message::DisplayRequest::Add => Some(String::from(
                        "CranOS exposes its primary bare-metal display.",
                    )),
                    cranvr_proto::message::DisplayRequest::Remove { .. } => Some(String::from(
                        "The primary CranOS display cannot be removed.",
                    )),
                };
                if self.session.is_some() {
                    let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
                    out_tcp.clear();
                    let transport = {
                        let sess = self.session.as_mut().expect("checked");
                        let (disp_w, disp_h) = fb::screen_dims();
                        let list = DisplayList {
                            displays: vec![DisplayInfo {
                                stream: DESKTOP_STREAM,
                                name: String::from("CranOS Display"),
                                points: [disp_w.max(1), disp_h.max(1)],
                                removable: false,
                            }],
                            can_add: false,
                            notice,
                        };
                        let _ = sess
                            .core
                            .send_control(&HostMsg::Displays(list), &mut out_tcp);
                        sess.transport
                    };
                    self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
                    self.reclaim_tcp_scratch(out_tcp);
                }
            }
            ClientMsg::DisplayWish { stream, wish } => {
                self.handle_display_wish(stream, wish, now_ns, outbox);
            }
            ClientMsg::KeyText(text) => {
                if let Some(grant) = self.session.as_ref().and_then(|s| s.desktop_grant_id) {
                    let _ = desktop_bridge::inject_key_text(grant, &text);
                }
            }
            ClientMsg::Key { code, modifiers } => {
                if let Some(grant) = self.session.as_ref().and_then(|s| s.desktop_grant_id) {
                    let _ = desktop_bridge::inject_key(
                        grant,
                        keycode_to_u16(code),
                        modifiers_to_u8(modifiers),
                    );
                }
            }
            ClientMsg::Window(req) => {
                self.handle_window_request(req, now_ns, outbox);
            }
            ClientMsg::ScreenCutout(req) => {
                self.handle_screen_cutout(req, now_ns, outbox);
            }
            ClientMsg::Console(raw) => {
                self.handle_console_request(&raw, now_ns, outbox);
            }
            ClientMsg::ClientCapture(ev) => {
                self.handle_client_capture_event(ev, now_ns, outbox);
            }
            ClientMsg::HeadsetPage(_) | ClientMsg::Hello(_) | ClientMsg::PairNonce(_) => {}
        }
    }

    fn handle_datagram(&mut self, dg: ClientDatagram, now_ns: u64, outbox: &mut Ipv4Outbox) {
        match dg {
            ClientDatagram::Ping(ping) => {
                let pong = HostDatagram::Pong(Pong {
                    id: ping.id,
                    ping_sent: ping.sent,
                    received: now_ns,
                    sent: cpu::now_nanos(),
                });
                self.send_host_datagram(&pong, now_ns, outbox);
            }
            ClientDatagram::Loss(report) => {
                if let Some(sess) = self.session.as_mut() {
                    sess.parity.on_report(&report);
                    sess.sec_missed = sess.sec_missed.saturating_add(report.units_lost);
                }
            }
            ClientDatagram::Tracking(mut t) => {
                let predict_poses = self.effective_stream_prefs().predict_poses;
                if let Some(sess) = self.session.as_mut() {
                    // Shared macOS/CranOS hand-tracking -> controller fallback when controllers
                    // are idle and fresh hand joints (< 250 ms) are tracked.
                    const HAND_STALE_NS: u64 = 250_000_000;
                    if let Some((hands_ns, ref hands)) = sess.latest_hands
                        && now_ns.saturating_sub(hands_ns) <= HAND_STALE_NS
                    {
                        let head_pose = wire_motion_to_core(&t.head).pose;
                        let mut synthesized = false;
                        if t.left_grip.is_none()
                            && let Some(ref lh) = hands.left
                            && let Ok(joints) = lh.joints()
                        {
                            let hc = hand_controller::controller(
                                true,
                                &wire_motion_to_core(&lh.root),
                                &joints,
                                Some(&head_pose),
                            );
                            t.left_grip = Some(core_motion_to_wire(&hc.grip));
                            t.left_aim = Some(core_motion_to_wire(&hc.aim));
                            synthesized = true;
                        }
                        if t.right_grip.is_none()
                            && let Some(ref rh) = hands.right
                            && let Ok(joints) = rh.joints()
                        {
                            let hc = hand_controller::controller(
                                false,
                                &wire_motion_to_core(&rh.root),
                                &joints,
                                Some(&head_pose),
                            );
                            t.right_grip = Some(core_motion_to_wire(&hc.grip));
                            t.right_aim = Some(core_motion_to_wire(&hc.aim));
                            synthesized = true;
                        }
                        if synthesized {
                            sess.hand_fallback_frames = sess.hand_fallback_frames.saturating_add(1);
                        }
                    }
                    sess.game_horizon
                        .note_tracking_sample(t.sample_time, t.display_time);
                    if predict_poses && vr_runtime::is_game_running() {
                        let horizon_s = sess.game_horizon.median_seconds().unwrap_or(0.0);
                        if horizon_s > 0.0 {
                            t.head = pose_to_motion(GamePredictor::predict_head(
                                &motion_to_pose(&t.head),
                                horizon_s,
                            ));
                        }
                        predict_hand(
                            &mut sess.game_predictor,
                            0,
                            t.display_time,
                            horizon_s,
                            &mut t.left_grip,
                            &mut t.left_aim,
                        );
                        predict_hand(
                            &mut sess.game_predictor,
                            1,
                            t.display_time,
                            horizon_s,
                            &mut t.right_grip,
                            &mut t.right_aim,
                        );
                    }
                }
                vr_runtime::push_tracking(t);
            }
            ClientDatagram::FrameTiming(ft) => {
                if ft.stream == 0
                    && vr_runtime::is_game_running()
                    && let Some(sess) = self.session.as_mut()
                {
                    sess.timing.record(
                        ft.received,
                        ft.decode_end,
                        ft.display_time,
                        ft.tracking_sample,
                    );
                    sess.game_horizon
                        .on_frame_shown(ft.tracking_sample, ft.display_time);
                    sess.ltr.on_frame_confirmed(ft.frame);
                    vr_runtime::confirm_eye_frame(ft.frame);
                    sess.sec_frames = sess.sec_frames.saturating_add(1);
                    if ft.picked > ft.display_time || ft.decode_end > ft.display_time {
                        sess.sec_missed = sess.sec_missed.saturating_add(1);
                    }
                    let rx_to_dec_ms =
                        ft.decode_end.saturating_sub(ft.received) as f64 / 1_000_000.0;
                    if rx_to_dec_ms.is_finite() && (0.0..=500.0).contains(&rx_to_dec_ms) {
                        sess.sec_network_ms_sum += rx_to_dec_ms;
                        sess.sec_network_ms_n = sess.sec_network_ms_n.saturating_add(1);
                    }
                }
            }
            ClientDatagram::InputHold(ih) => vr_runtime::push_input_hold(ih),
            ClientDatagram::Microphone(mic) => {
                crate::audio::push_mic_pcm(&mic.pcm);
                vr_runtime::push_microphone(mic);
            }
            ClientDatagram::DisplayMouse { stream, mouse } => {
                let Some(sess) = self.session.as_mut() else {
                    return;
                };
                if let Some(slot) = sess.last_mouse_seq.get_mut(usize::from(stream)) {
                    if let Some(prev) = *slot
                        && (mouse.seq.wrapping_sub(prev) as i32) <= 0
                    {
                        return;
                    }
                    *slot = Some(mouse.seq);
                }
                let Some(grant) = sess.desktop_grant_id else {
                    return;
                };
                if stream == DESKTOP_STREAM {
                    let (hit, u, v) = match mouse.hit {
                        Some([u, v]) => (true, u, v),
                        None => (false, 0.0, 0.0),
                    };
                    let _ = desktop_bridge::inject_mouse(
                        grant,
                        hit,
                        u,
                        v,
                        mouse.buttons,
                        mouse.scroll[1],
                    );
                } else if let Some(lifted) = sess
                    .lifted
                    .iter()
                    .find(|l| window_stream(l.slot as u8) == stream)
                {
                    if lifted.is_host_window {
                        if let Some([lu, lv]) = mouse.hit {
                            let _ = desktop_bridge::inject_window_pointer(
                                grant,
                                lifted.window_id,
                                lifted.layout_gen,
                                lu.clamp(0.0, 1.0),
                                lv.clamp(0.0, 1.0),
                                mouse.buttons,
                                mouse.scroll[1],
                            );
                        } else {
                            let _ = desktop_bridge::release_window_pointer(grant, lifted.window_id);
                        }
                    } else {
                        let (hit, u, v) = match mouse.hit {
                            Some([lu, lv]) => {
                                let [u0, v0, u1, v1] = lifted.bounds_uv;
                                (
                                    true,
                                    u0 + lu.clamp(0.0, 1.0) * (u1 - u0),
                                    v0 + lv.clamp(0.0, 1.0) * (v1 - v0),
                                )
                            }
                            None => (false, 0.0, 0.0),
                        };
                        if hit && mouse.buttons != 0 && !crate::live_window::has_grabbing_v2_popup()
                        {
                            let _ = desktop_bridge::focus_window(grant, lifted.window_id);
                        }
                        let _ = desktop_bridge::inject_mouse(
                            grant,
                            hit,
                            u,
                            v,
                            mouse.buttons,
                            mouse.scroll[1],
                        );
                    }
                }
            }
            ClientDatagram::Hands(hands) => {
                if let Some(sess) = self.session.as_mut() {
                    sess.latest_hands = Some((now_ns, hands));
                }
            }
            ClientDatagram::Hello { .. }
            | ClientDatagram::Pong(_)
            | ClientDatagram::Body(_)
            | ClientDatagram::Face(_)
            | ClientDatagram::Eyes(_) => {}
        }
    }

    fn send_host_datagram(&mut self, dg: &HostDatagram, now_ns: u64, outbox: &mut Ipv4Outbox) {
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        out_tcp.clear();
        let mut udp_arena = core::mem::take(&mut self.udp_arena);
        udp_arena.clear();
        let transport = {
            let Some(sess) = self.session.as_mut() else {
                self.tcp_scratch = out_tcp;
                self.udp_arena = udp_arena;
                return;
            };
            if sess
                .core
                .send_datagram(dg, &mut out_tcp, |raw| udp_arena.push(raw))
                .is_err()
            {
                self.tcp_scratch = out_tcp;
                self.udp_arena = udp_arena;
                return;
            }
            sess.transport
        };
        self.emit_udp_arena_to_peer(transport, &udp_arena, outbox);
        self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
        udp_arena.clear_bounded(256 * 1024, 512);
        self.udp_arena = udp_arena;
        self.reclaim_tcp_scratch(out_tcp);
    }

    fn handle_display_wish(
        &mut self,
        stream: u8,
        wish: DesktopWish,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        if stream == DESKTOP_STREAM {
            let mut emit_stop = None;
            if let Some(sess) = self.session.as_mut() {
                let was_enabled = sess.desktop_wish.enabled;
                sess.desktop_wish = wish;
                if was_enabled && !wish.enabled {
                    emit_stop = Some(sess.transport);
                }
            }
            if let Some(transport) = emit_stop {
                let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
                out_tcp.clear();
                if let Some(sess) = self.session.as_mut() {
                    let _ = sess.core.send_control(
                        &HostMsg::DisplayStream {
                            stream: DESKTOP_STREAM,
                            params: None,
                        },
                        &mut out_tcp,
                    );
                }
                self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
                self.reclaim_tcp_scratch(out_tcp);
            }
            self.desktop_idle_slept_seq = 0;
            if !wish.enabled {
                self.begin_channel_close(0);
            }
            return;
        }
        let Some(slot_idx) = cranvr_proto::message::window_index(stream).map(usize::from) else {
            return;
        };
        let ch = 1 + slot_idx;
        if ch >= HOST_NVENC_CHANNELS {
            return;
        }
        let mut notify_stopped = false;
        if let Some(sess) = self.session.as_mut()
            && let Some(entry) = sess.lifted.iter_mut().find(|l| l.slot == slot_idx)
        {
            let was = entry.wish.is_some_and(|w| w.enabled);
            entry.wish = wish.enabled.then_some(wish);
            if was && !wish.enabled {
                notify_stopped = true;
            }
        }
        if !wish.enabled {
            self.begin_channel_close(ch);
            if notify_stopped && self.session.is_some() {
                let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
                out_tcp.clear();
                let transport = {
                    let sess = self.session.as_mut().expect("checked");
                    let _ = sess.core.send_control(
                        &HostMsg::DisplayStream {
                            stream,
                            params: None,
                        },
                        &mut out_tcp,
                    );
                    sess.transport
                };
                self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
                self.reclaim_tcp_scratch(out_tcp);
            }
        }
    }

    fn handle_window_request(&mut self, req: WindowRequest, now_ns: u64, outbox: &mut Ipv4Outbox) {
        let Some(grant) = self.session.as_ref().and_then(|s| s.desktop_grant_id) else {
            return;
        };
        let Ok(state) = desktop_bridge::state_snapshot(grant) else {
            return;
        };
        let disp = primary_display_rect(&state);

        match req {
            WindowRequest::Probe { stream, at } => {
                let mut infos = core::mem::take(&mut self.window_infos_scratch);
                populate_window_infos_into(&state.windows, &mut infos);
                let target = if stream == DESKTOP_STREAM {
                    pick_at(&infos, &disp, at).map(|(w, clipped)| WindowTarget {
                        stream,
                        at,
                        window_id: w.id,
                        title: w.title.clone(),
                        size_px: clipped.size_px,
                    })
                } else {
                    None
                };
                self.window_infos_scratch = infos;
                if self.session.is_some() {
                    let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
                    out_tcp.clear();
                    let transport = {
                        let sess = self.session.as_mut().expect("checked");
                        let _ = sess
                            .core
                            .send_control(&HostMsg::WindowTarget(target), &mut out_tcp);
                        sess.transport
                    };
                    self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
                    self.reclaim_tcp_scratch(out_tcp);
                }
            }
            WindowRequest::Lift { stream, at } => {
                if stream != DESKTOP_STREAM {
                    return;
                }
                let mut infos = core::mem::take(&mut self.window_infos_scratch);
                populate_window_infos_into(&state.windows, &mut infos);
                if let Some((win, clipped)) = pick_at(&infos, &disp, at) {
                    let (is_host_window, isolated_surface) =
                        tracked_window_flags(&state.windows, win.id);
                    let _ = self.lift_window_clipped(
                        win,
                        clipped,
                        state.layout_gen,
                        is_host_window,
                        isolated_surface,
                        now_ns,
                        outbox,
                    );
                }
                self.window_infos_scratch = infos;
            }
            WindowRequest::Drop { window_id } => {
                self.drop_window_by_id(window_id, now_ns, outbox);
            }
            WindowRequest::Focus { window_id } => {
                let _ = desktop_bridge::focus_window(grant, window_id);
            }
        }
    }

    #[expect(clippy::too_many_arguments)]
    fn lift_window_clipped(
        &mut self,
        win: &WindowInfo,
        clipped: cranvr_host_core::ClippedBounds,
        layout_gen: u64,
        is_host_window: bool,
        isolated_surface: bool,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) -> Result<String, String> {
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        out_tcp.clear();
        let Some(sess) = self.session.as_mut() else {
            self.reclaim_tcp_scratch(out_tcp);
            return Err(String::from(
                "Connect a Quest headset to lift windows into VR.",
            ));
        };
        if let Some(existing) = sess.lifted.iter_mut().find(|l| l.window_id == win.id) {
            assign_str_reusing_capacity(&mut existing.title, &win.title);
            existing.layout_gen = layout_gen;
            existing.is_host_window = is_host_window;
            existing.isolated_surface = isolated_surface;
            existing.bounds_uv = clipped.bounds_uv;
            existing.size_px = clipped.size_px;
            existing.points = clipped.points;
        } else {
            let crop_busy = matches!(
                sess.active_recording.as_ref().map(|r| r.target),
                Some(RecordingTarget::CropChannel { .. })
            );
            let max_slots = if crop_busy {
                MAX_LIFTED_SLOTS - 1
            } else {
                MAX_LIFTED_SLOTS
            };
            let mut occupied_mask = 0u32;
            for l in &sess.lifted {
                if l.slot < 32 {
                    occupied_mask |= 1u32 << l.slot;
                }
            }
            let Some(slot) = vr_pick_free_slot(occupied_mask, max_slots) else {
                self.reclaim_tcp_scratch(out_tcp);
                let mut msg = String::with_capacity(64);
                append_vr_lifted_slots_full_into(&mut msg, max_slots);
                return Err(msg);
            };
            sess.lifted.push(LiftedEntry {
                slot,
                window_id: win.id,
                layout_gen,
                is_host_window,
                isolated_surface,
                title: win.title.clone(),
                bounds_uv: clipped.bounds_uv,
                size_px: clipped.size_px,
                points: clipped.points,
                wish: None,
            });
        }
        let msg = HostMsg::Windows(lifted_wire_list(&sess.lifted));
        let transport = sess.transport;
        let _ = sess.core.send_control(&msg, &mut out_tcp);
        self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
        self.reclaim_tcp_scratch(out_tcp);
        Ok(join3("Lifted ", &win.title, " into VR."))
    }

    fn lift_window_by_id(
        &mut self,
        window_id: u32,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) -> Result<String, String> {
        let Some(grant) = self.session.as_ref().and_then(|s| s.desktop_grant_id) else {
            return Err(String::from(
                "Connect a Quest headset to lift windows into VR.",
            ));
        };
        let Ok(state) = desktop_bridge::state_snapshot(grant) else {
            return Err(String::from("Desktop window state unavailable."));
        };
        let disp = primary_display_rect(&state);
        let mut infos = core::mem::take(&mut self.window_infos_scratch);
        populate_window_infos_into(&state.windows, &mut infos);
        let disps = [disp];
        let res = if let Some((win, _, clipped)) =
            locate_window(&infos, window_id, &disps, DESKTOP_STREAM)
        {
            let (is_host_window, isolated_surface) = tracked_window_flags(&state.windows, win.id);
            self.lift_window_clipped(
                win,
                clipped,
                state.layout_gen,
                is_host_window,
                isolated_surface,
                now_ns,
                outbox,
            )
        } else {
            Err(String::from("Window is not visible on the display."))
        };
        self.window_infos_scratch = infos;
        res
    }

    fn drop_window_by_id(&mut self, window_id: u32, now_ns: u64, outbox: &mut Ipv4Outbox) {
        let mut dropped_slot = None;
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        out_tcp.clear();
        let mut transport = None;
        if let Some(sess) = self.session.as_mut() {
            if let Some(pos) = sess.lifted.iter().position(|l| l.window_id == window_id) {
                let entry = sess.lifted.remove(pos);
                dropped_slot = Some(entry.slot);
                let _ = sess.core.send_control(
                    &HostMsg::DisplayStream {
                        stream: window_stream(entry.slot as u8),
                        params: None,
                    },
                    &mut out_tcp,
                );
            }
            let _ = sess.core.send_control(
                &HostMsg::Windows(lifted_wire_list(&sess.lifted)),
                &mut out_tcp,
            );
            transport = Some(sess.transport);
        }
        if let Some(slot) = dropped_slot {
            self.begin_channel_close(1 + slot);
        }
        if let Some(tr) = transport {
            self.emit_tcp_slice_to_peer(tr, &out_tcp, now_ns, outbox);
        }
        self.reclaim_tcp_scratch(out_tcp);
    }

    fn handle_screen_cutout(
        &mut self,
        req: cranvr_proto::message::CutoutRequest,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        let Some(grant) = self.session.as_ref().and_then(|s| s.desktop_grant_id) else {
            return;
        };
        let reply = if req.stream != DESKTOP_STREAM {
            CutoutImage {
                id: req.id,
                size_px: [0, 0],
                bounds_uv: [0.0; 4],
                png: Vec::new(),
                saved_path: None,
                error: Some(String::from("Unknown display stream.")),
            }
        } else {
            match self.snapshot_display_into_scratch(grant, 0) {
                Ok(meta) => {
                    let pixels = &self.capture_scratch[..meta.byte_len];
                    match cut_desktop_polygon(
                        meta.width,
                        meta.height,
                        meta.stride_bytes as usize,
                        meta.pixel_format,
                        pixels,
                        &req.polygon_uv,
                    ) {
                        Ok(out) => {
                            let saved_path = save_capture(
                                "cranvr-cutout",
                                "png",
                                "image/png",
                                "cutout",
                                out.png.clone(),
                                Then::Nothing,
                            )
                            .ok()
                            .map(|name| join2("/vr/captures/", &name));
                            CutoutImage {
                                id: req.id,
                                size_px: out.size_px,
                                bounds_uv: out.bounds_uv,
                                png: out.png,
                                saved_path,
                                error: None,
                            }
                        }
                        Err(err) => CutoutImage {
                            id: req.id,
                            size_px: [0, 0],
                            bounds_uv: [0.0; 4],
                            png: Vec::new(),
                            saved_path: None,
                            error: Some(err),
                        },
                    }
                }
                Err(status) => CutoutImage {
                    id: req.id,
                    size_px: [0, 0],
                    bounds_uv: [0.0; 4],
                    png: Vec::new(),
                    saved_path: None,
                    error: Some(format_debug_wrapped(
                        "Display snapshot unavailable (",
                        &status,
                        ").",
                    )),
                },
            }
        };
        if self.session.is_some() {
            let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
            out_tcp.clear();
            let transport = {
                let sess = self.session.as_mut().expect("checked");
                let _ = sess
                    .core
                    .send_control(&HostMsg::ScreenCutout(reply), &mut out_tcp);
                sess.transport
            };
            self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
            self.reclaim_tcp_scratch(out_tcp);
        }
    }

    fn handle_console_request(&mut self, raw: &str, now_ns: u64, outbox: &mut Ipv4Outbox) {
        let Ok(Some(parsed)) = parse_vr_menu_request_json(raw) else {
            return;
        };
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
        let _ = self.apply_unified_request(req, now_ns, outbox);
    }

    fn apply_unified_request(
        &mut self,
        req: Request,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) -> Option<String> {
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        out_tcp.clear();
        let mut notice: Option<String> = None;

        // 1. Handle CranOS-specific pairing / catalog actions before delegating to `cranvr-host-core::pages`.
        match &req {
            Request::Run { id, subject } => match id.as_str() {
                "vr.approve" | "vr.deny" => {
                    if id == "vr.approve" {
                        if let Some(pending) = self
                            .session
                            .as_mut()
                            .and_then(|s| s.pending_approval.take())
                        {
                            if !self.paired_keys.contains(&pending.client_key) {
                                self.paired_keys.push(pending.client_key);
                                vr_captures::save_paired_keys(&self.paired_keys);
                            }
                            let code_str = format_code(pending.code);
                            let approved_msg =
                                format_vr_approved_notice(&pending.caps.name, &code_str);
                            let log_msg = join2("Approved headset ", &pending.caps.name);
                            self.accept_authenticated_session(pending.caps, now_ns, outbox);
                            notice = Some(approved_msg);
                            self.push_menu_log(log_msg);
                        }
                    } else if let Some(sess) = self.session.as_mut()
                        && sess.pending_approval.take().is_some()
                    {
                        sess.core.reject(RejectReason::Denied, &mut out_tcp);
                        notice = Some(String::from("Denied headset pairing."));
                    }
                    return self.finish_menu_request(notice, out_tcp, now_ns, outbox);
                }
                "vr.play_game" => {
                    if let Some(app_id) = subject.as_deref() {
                        notice = Some(match crate::vr_games::launch_vr_game(app_id, false) {
                            Ok(m) | Err(m) => m,
                        });
                    }
                    return self.finish_menu_request(notice, out_tcp, now_ns, outbox);
                }
                "vr.play_game_ep" => {
                    if let Some(app_id) = subject.as_deref() {
                        notice = Some(match crate::vr_games::launch_vr_game(app_id, true) {
                            Ok(m) | Err(m) => m,
                        });
                    }
                    return self.finish_menu_request(notice, out_tcp, now_ns, outbox);
                }
                "vr.rescan_games" => {
                    crate::disk_look::start();
                    notice = Some(String::from(
                        "CranOS looks for VR games. The list shows them in a moment.",
                    ));
                    return self.finish_menu_request(notice, out_tcp, now_ns, outbox);
                }
                "cranos.open" | "cranos.open_temp" | "cranos.close" | "cranos.focus" => {
                    if id == "cranos.open" || id == "cranos.open_temp" {
                        crate::vr_games::clear_staged_launch();
                    }
                    let res = if let Some(grant) =
                        self.session.as_ref().and_then(|s| s.desktop_grant_id)
                    {
                        desktop_bridge::run_catalog_action(grant, id, subject.as_deref())
                    } else {
                        desktop_bridge::run_local_catalog_action(id, subject.as_deref())
                    };
                    notice = Some(match res {
                        Ok(msg) => msg,
                        Err(err) => format_debug_wrapped("Action failed (", &err, ")."),
                    });
                    return self.finish_menu_request(notice, out_tcp, now_ns, outbox);
                }
                _ => {}
            },
            Request::Set { id, value, .. } => {
                if id == "vr.runtime" {
                    if let Some(rt) = cranos_runtime::system_config::VrRuntimePref::parse(value) {
                        notice = Some(
                            match crate::system_config::apply_change(
                                crate::system_config::ConfigChange::VrRuntime(rt),
                            ) {
                                Ok(_) => join2("Preferred VR runtime: ", rt.label()),
                                Err(err) => err,
                            },
                        );
                    }
                    return self.finish_menu_request(notice, out_tcp, now_ns, outbox);
                }
                if id == "vr.floor_mm" {
                    if let Ok(mm) = value.parse::<i16>() {
                        let clamped = mm.clamp(-1000, 1000);
                        notice = Some(
                            match crate::system_config::apply_change(
                                crate::system_config::ConfigChange::VrFloorOffsetMm(clamped),
                            ) {
                                Ok(_) => format_vr_floor_offset_notice(clamped),
                                Err(err) => err,
                            },
                        );
                    }
                    return self.finish_menu_request(notice, out_tcp, now_ns, outbox);
                }
            }
        }

        // 2. Canonical shared CranVR menu request engine (`cranvr-host-core::pages::apply`).
        let sys_audio = crate::audio::config();
        vr_menu::sync_audio_config_to_settings(&sys_audio, &mut self.vr_settings);
        let model = build_unified_model(
            self.session.as_ref(),
            &self.paired_keys,
            &self.recommend,
            &self.menu_log,
            self.log_watching,
        );
        let prev_desktop = self.vr_settings.desktop;
        let prev_audio_output = self.vr_settings.audio_output;
        let outcome = core_pages::apply(&mut self.vr_settings, &model, &req);
        if let Some(refusal) = outcome.refused {
            notice = Some(refusal);
        }

        if outcome.changed {
            vr_menu::sync_settings_to_stream_prefs(&self.vr_settings, &mut self.stream_prefs);
            if let Err(warn) = vr_menu::save_vr_settings(&self.vr_settings) {
                kprintln!("[vr] {warn}");
            }
            let _ = crate::system_config::save_vr_stream(self.stream_prefs);
            if self.vr_settings.audio_output != prev_audio_output
                && !outcome
                    .effects
                    .iter()
                    .any(|e| matches!(e, Effect::TellAudioOutput(_)))
            {
                crate::audio::on_vr_audio_output_choice(self.vr_settings.audio_output);
            }
            if self.vr_settings.desktop != prev_desktop
                && let Some(mut wish) = self.session.as_ref().map(|s| s.desktop_wish)
            {
                wish.enabled = self.vr_settings.desktop;
                self.handle_display_wish(DESKTOP_STREAM, wish, now_ns, outbox);
            }
        }
        if outcome.restart {
            match self.apply_stream_prefs() {
                Ok(msg) => {
                    self.push_menu_log(msg.clone());
                    notice = Some(msg);
                }
                Err(err) => notice = Some(err),
            }
        }

        for effect in outcome.effects {
            match effect {
                Effect::Play(entry) => {
                    let program_key = entry.program.unwrap_or_else(|| entry.app_id.clone());
                    let opts = self
                        .vr_settings
                        .launch
                        .get(&program_key)
                        .cloned()
                        .unwrap_or_default();
                    let target = if entry.app_id.is_empty() {
                        program_key.as_str()
                    } else {
                        entry.app_id.as_str()
                    };
                    let prev_game_prefs = self.active_game_prefs.take();
                    if opts.refresh_rate.is_some() || opts.render_scale.is_some() {
                        let mut game_prefs = self.stream_prefs;
                        if let Some(game_fps) = opts.refresh_rate {
                            game_prefs.refresh_hz = game_fps;
                        }
                        if let Some(game_scale) = opts.render_scale {
                            game_prefs.scale_pct = StreamPreferences::snap_scale_pct(game_scale);
                        }
                        self.active_game_prefs = Some(game_prefs);
                    }
                    if self.active_game_prefs != prev_game_prefs {
                        let _ = self.apply_stream_prefs();
                    }
                    let msg = match crate::vr_games::launch_vr_game_with_options(
                        target,
                        &opts,
                        &self.vr_settings.wine,
                    ) {
                        Ok(m) => {
                            self.vr_settings.game = program_key;
                            let _ = vr_menu::save_vr_settings(&self.vr_settings);
                            m
                        }
                        Err(e) => {
                            if self.active_game_prefs != prev_game_prefs {
                                self.active_game_prefs = prev_game_prefs;
                                let _ = self.apply_stream_prefs();
                            }
                            e
                        }
                    };
                    self.push_menu_log(msg.clone());
                    notice = Some(msg);
                }
                Effect::OpenSteam => {
                    let msg = match crate::vr_games::open_steam_container() {
                        Ok(m) | Err(m) => m,
                    };
                    self.push_menu_log(msg.clone());
                    notice = Some(msg);
                }
                Effect::StopAll => {
                    if self.active_game_prefs.take().is_some() {
                        let _ = self.apply_stream_prefs();
                    }
                    let msg = match crate::vr_games::stop_vr_container() {
                        Ok(m) | Err(m) => m,
                    };
                    self.push_menu_log(msg.clone());
                    notice = Some(msg);
                }
                Effect::TestRecommendedSettings => {
                    if self.recommend_bench.is_some() {
                        notice = Some(String::from(
                            "Recommended settings test is already running.",
                        ));
                    } else if self
                        .session
                        .as_ref()
                        .is_some_and(|s| s.active_recording.is_some())
                    {
                        notice = Some(String::from(
                            "Stop active recording before running the encoder benchmark.",
                        ));
                    } else {
                        let link = self.build_link_snapshot();
                        let gpu_name = detected_gpu_name();
                        self.recommend = RecommendState::Running;
                        self.begin_channel_close(BENCH_CHANNEL);
                        self.recommend_bench = Some(RecommendBench::start(gpu_name, link));
                        let msg =
                            String::from("Testing RTX NVENC profiles for recommended settings...");
                        self.push_menu_log(msg.clone());
                        notice = Some(msg);
                    }
                }
                Effect::ToggleRecording => {
                    if self.session.as_ref().is_some_and(|s| s.core.is_running()) {
                        self.toggle_recording(now_ns, &mut out_tcp);
                        notice = self
                            .session
                            .as_ref()
                            .and_then(|s| s.recording_state.note.clone())
                            .or_else(|| {
                                Some(String::from(
                                    if self
                                        .session
                                        .as_ref()
                                        .is_some_and(|s| s.recording_state.running)
                                    {
                                        "Recording started."
                                    } else {
                                        "Recording stopped."
                                    },
                                ))
                            });
                    } else {
                        notice = Some(String::from("Connect a Quest headset to record VR video."));
                    }
                }
                Effect::StartCropRecording { stream, bounds_uv } => {
                    self.start_crop_recording(stream, bounds_uv, &mut out_tcp);
                }
                Effect::TakeScreenshot => {
                    if self.session.as_ref().is_some_and(|s| s.core.is_running()) {
                        self.take_screenshot(&mut out_tcp);
                        notice = self
                            .session
                            .as_ref()
                            .and_then(|s| s.screenshot_state.note.clone())
                            .or_else(|| Some(String::from("Screenshot requested.")));
                    } else {
                        let then = Then::Toast("Saved");
                        notice = Some(
                            match vr_captures::capture_desktop_screenshot("cranvr-screenshot", then)
                            {
                                Ok(_) => String::from(SAVES_SCREENSHOT),
                                Err(err) => err,
                            },
                        );
                    }
                }
                Effect::SetCaptureConfig(src, sync) => {
                    if let Some(sess) = self.session.as_mut() {
                        sess.capture_source = src;
                        sess.sync_headset_captures = sync;
                        if sess.caps.as_ref().is_some_and(|c| c.media_sync) {
                            let _ = sess.core.send_control(
                                &HostMsg::ClientCapture(ClientCaptureCommand::SetAutoSync(sync)),
                                &mut out_tcp,
                            );
                        }
                    }
                }
                Effect::LiftWindow(win_id) => {
                    match self.lift_window_by_id(win_id, now_ns, outbox) {
                        Ok(msg) | Err(msg) => notice = Some(msg),
                    }
                }
                Effect::DropWindow(win_id) => {
                    self.drop_window_by_id(win_id, now_ns, outbox);
                    notice = Some(String::from("Dropped window from VR."));
                }
                Effect::FocusWindow(win_id) => {
                    let res = if let Some(grant) =
                        self.session.as_ref().and_then(|s| s.desktop_grant_id)
                    {
                        desktop_bridge::focus_window(grant, win_id)
                    } else {
                        desktop_bridge::focus_local_window(win_id)
                    };
                    if let Err(err) = res {
                        notice = Some(format_debug_wrapped("Focus failed (", &err, ")."));
                    }
                }
                Effect::ToggleDesktopLayout => {
                    let res = if let Some(grant) =
                        self.session.as_ref().and_then(|s| s.desktop_grant_id)
                    {
                        desktop_bridge::run_catalog_action(grant, "cranos.layout", None)
                    } else {
                        desktop_bridge::run_local_catalog_action("cranos.layout", None)
                    };
                    if let Ok(msg) = res {
                        notice = Some(msg);
                    }
                }
                Effect::SwitchWorkspace(ws) => {
                    let mut ws_buf = [0u8; 4];
                    let subj = u8_dec_stack(ws, &mut ws_buf);
                    let res = if let Some(grant) =
                        self.session.as_ref().and_then(|s| s.desktop_grant_id)
                    {
                        desktop_bridge::run_catalog_action(grant, "cranos.workspace", Some(subj))
                    } else {
                        desktop_bridge::run_local_catalog_action("cranos.workspace", Some(subj))
                    };
                    if let Ok(msg) = res {
                        notice = Some(msg);
                    }
                }
                Effect::SetFloorHeightCm(cm) => {
                    let offset_mm =
                        cm.map_or(0i16, |c| (c - 175).saturating_mul(10).clamp(-1000, 1000));
                    match crate::system_config::apply_change(
                        crate::system_config::ConfigChange::VrFloorOffsetMm(offset_mm),
                    ) {
                        Ok(_) => {
                            if let Some(raw_y) =
                                self.session.as_ref().and_then(|s| s.last_raw_floor_y)
                            {
                                let vr_cfg = crate::system_config::snapshot().vr;
                                vr_runtime::push_floor(vr_cfg.apply_floor_offset(raw_y));
                            }
                            notice = Some(match cm {
                                Some(c) => {
                                    let mut s = String::with_capacity(28);
                                    append_vr_floor_height_cm_notice_into(&mut s, c);
                                    s
                                }
                                None => {
                                    String::from("Floor height set to headset stage floor (Auto).")
                                }
                            });
                        }
                        Err(err) => notice = Some(err),
                    }
                }
                Effect::SetPredictPoses(on) => {
                    self.stream_prefs.predict_poses = on;
                    if !on && let Some(sess) = self.session.as_mut() {
                        sess.game_predictor.reset();
                    }
                    let _ = crate::system_config::save_vr_stream(self.stream_prefs);
                    notice = Some(String::from(if on {
                        "Motion pose prediction enabled."
                    } else {
                        "Motion pose prediction disabled."
                    }));
                }
                Effect::ToHeadset(hreq) => {
                    if let Some(sess) = self.session.as_mut()
                        && sess.core.is_running()
                    {
                        let mut raw_json = String::with_capacity(96);
                        match &hreq {
                            Request::Set { id, subject, value } => {
                                append_vr_menu_request_json_into(
                                    &mut raw_json,
                                    "set",
                                    id,
                                    subject.as_deref(),
                                    Some(value.as_str()),
                                );
                            }
                            Request::Run { id, subject } => {
                                append_vr_menu_request_json_into(
                                    &mut raw_json,
                                    "run",
                                    id,
                                    subject.as_deref(),
                                    None,
                                );
                            }
                        }
                        let _ = sess
                            .core
                            .send_control(&HostMsg::HeadsetRequest(raw_json), &mut out_tcp);
                    }
                }
                Effect::WatchLog => {
                    self.log_watching = !self.log_watching;
                }
                Effect::ForgetPairing(key_hex) => {
                    let before = self.paired_keys.len();
                    self.paired_keys.retain(|k| !hex_matches_bytes(k, &key_hex));
                    if self.paired_keys.len() < before {
                        vr_captures::save_paired_keys(&self.paired_keys);
                        notice = Some(String::from("Removed paired headset."));
                        self.push_menu_log(String::from("Forgot paired headset key"));
                    }
                }
                Effect::RestartHost => {
                    self.desktop_idle_slept_seq = 0;
                    for ch in 0..HOST_NVENC_CHANNELS {
                        self.begin_channel_close(ch);
                    }
                    if let Ok(msg) = self.apply_stream_prefs() {
                        notice = Some(msg);
                    }
                }
                Effect::ResetBrokenSettings => {
                    self.vr_settings = AppSettings::default();
                    self.active_game_prefs = None;
                    vr_menu::sync_settings_to_stream_prefs(
                        &self.vr_settings,
                        &mut self.stream_prefs,
                    );
                    let _ = vr_menu::save_vr_settings(&self.vr_settings);
                    let _ = crate::system_config::save_vr_stream(self.stream_prefs);
                    crate::audio::on_vr_audio_output_choice(self.vr_settings.audio_output);
                    let _ = self.apply_stream_prefs();
                    notice = Some(String::from("Reset CranVR settings to defaults."));
                }
                Effect::TellGameScale(_) => {
                    vr_menu::sync_settings_to_stream_prefs(
                        &self.vr_settings,
                        &mut self.stream_prefs,
                    );
                    let _ = self.apply_stream_prefs();
                }
                Effect::TellAudioOutput(output) => {
                    crate::audio::on_vr_audio_output_choice(output);
                    notice = Some(join3("Audio output set to ", output.name(), "."));
                }
                Effect::TellConnection(_)
                | Effect::SetHeadsetCounters(_)
                | Effect::ForgetSizes
                | Effect::ForgetGameSize(_)
                | Effect::SyncGameSizes
                | Effect::Setup
                | Effect::InstallSteamVr
                | Effect::DownloadUsb
                | Effect::AskPermission(_)
                | Effect::PermissionSettings(_)
                | Effect::AddProgram(_)
                | Effect::RunProgram(_)
                | Effect::RemoveAddedGame(_) => {}
            }
        }

        self.finish_menu_request(notice, out_tcp, now_ns, outbox)
    }

    fn finish_menu_request(
        &mut self,
        notice: Option<String>,
        mut out_tcp: Vec<u8>,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) -> Option<String> {
        if let Some(ref text) = notice {
            assign_str_reusing_capacity(self.local_notice.get_or_insert_with(String::new), text);
        }
        if let Some(sess) = self.session.as_mut() {
            if let Some(ref text) = notice {
                assign_str_reusing_capacity(sess.menu_notice.get_or_insert_with(String::new), text);
            }
            if sess.core.is_running() {
                vr_menu::sync_audio_config_to_settings(
                    &crate::audio::config(),
                    &mut self.vr_settings,
                );
                let menu = build_unified_menu_json(
                    Some(sess),
                    &self.vr_settings,
                    &self.paired_keys,
                    &self.recommend,
                    &self.menu_log,
                    self.log_watching,
                    self.local_notice.as_deref(),
                );
                assign_str_reusing_capacity(&mut sess.last_menu_json, &menu);
                let _ = sess.core.send_control(&HostMsg::Menu(menu), &mut out_tcp);
                let status = build_menu_status_json(sess);
                let _ = sess
                    .core
                    .send_control(&HostMsg::MenuStatus(status), &mut out_tcp);
            }
            let transport = sess.transport;
            self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
        }
        self.reclaim_tcp_scratch(out_tcp);
        notice
    }

    fn build_link_snapshot(&self) -> cranvr_host_core::recommend::LinkSnapshot {
        let Some(sess) = self.session.as_ref().filter(|s| s.core.is_running()) else {
            return vr_menu::build_link_snapshot(
                false,
                false,
                None,
                &[],
                None,
                None,
                None,
                None,
                None,
                None,
            );
        };
        let is_cable = sess.transport.is_cable() || sess.caps.as_ref().is_some_and(|c| c.cable);
        let refresh_rates = sess
            .caps
            .as_ref()
            .map(|c| c.refresh_rates.as_slice())
            .unwrap_or(&[]);
        let eye_size = sess.caps.as_ref().map(|c| c.eye_size);
        let stream_fps = sess.stream.as_ref().map(|s| s.refresh_hz);
        let decode_ms = sess.timing.mean_decode_ms();
        let sent_mbps = Some(f64::from(sess.video(vr_runtime::is_game_running()).mbps));
        let mbps_active = sess.bitrate_ctrl.as_ref().map(|c| c.target() / 1_000_000);
        let mbps_set = sess.stream.as_ref().map(|s| s.bitrate_bps / 1_000_000);
        let link_kbps = is_cable.then_some(5_000_000u32);
        vr_menu::build_link_snapshot(
            true,
            is_cable,
            link_kbps,
            refresh_rates,
            eye_size,
            stream_fps,
            decode_ms,
            sent_mbps,
            mbps_active,
            mbps_set,
        )
    }

    fn poll_recommend_bench(&mut self, now_ns: u64, outbox: &mut Ipv4Outbox) {
        if !self.channels[BENCH_CHANNEL].is_idle() {
            return;
        }
        let outcome = match self.recommend_bench.as_mut() {
            Some(bench) => bench.poll(),
            None => return,
        };
        self.apply_bench_outcome(outcome, now_ns, outbox);
    }

    fn apply_bench_outcome(&mut self, outcome: BenchOutcome, now_ns: u64, outbox: &mut Ipv4Outbox) {
        match outcome {
            BenchOutcome::Running => {}
            BenchOutcome::Done(rec, report) => {
                let msg = format_vr_recommend_ready(&rec.reaction.summary, &rec.clarity.summary);
                self.push_menu_log(msg.clone());
                self.recommend = RecommendState::Ready(rec);
                self.last_bench_report = Some(report);
                self.recommend_bench = None;
                let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
                out_tcp.clear();
                let _ = self.finish_menu_request(Some(msg), out_tcp, now_ns, outbox);
            }
            BenchOutcome::Failed(err) => {
                self.push_menu_log(join2("Recommended settings test failed: ", &err));
                self.recommend = RecommendState::Failed(err.clone());
                self.recommend_bench = None;
                let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
                out_tcp.clear();
                let _ = self.finish_menu_request(Some(err), out_tcp, now_ns, outbox);
            }
        }
    }

    fn apply_stream_prefs(&mut self) -> Result<String, String> {
        let active_prefs = self.effective_stream_prefs();
        let Some(sess) = self.session.as_mut() else {
            return Ok(String::from(
                "Stream settings saved (apply on next headset connect).",
            ));
        };
        if !sess.core.is_running() {
            return Ok(String::from(
                "Stream settings saved (apply once headset session is running).",
            ));
        }
        let Some(caps) = sess.caps.as_ref() else {
            return Ok(String::from("Stream settings saved."));
        };
        let is_cable = sess.transport.is_cable() || caps.cable;
        let new_stream = negotiate_stream(active_prefs, caps, is_cable)
            .map_err(|r| format_debug_wrapped("Stream settings rejected: ", &r, ""))?;
        let prev_refresh = sess.stream.as_ref().map(|s| s.refresh_hz);
        let prev_eye = sess.stream.as_ref().map(|s| s.eye_size);
        if prev_refresh.is_some_and(|r| (r - new_stream.refresh_hz).abs() > 0.5) {
            sess.game_horizon.reset_samples();
            let period_ns = (1_000_000_000.0 / f64::from(new_stream.refresh_hz.max(30.0))) as u64;
            sess.game_pacer
                .set_period_at_ns(period_ns, cpu::now_nanos());
        }
        sess.bitrate_ctrl = Some(bitrate::Control::new(
            new_stream.bitrate_bps,
            bitrate::start_for(new_stream.bitrate_bps, is_cable, new_stream.refresh_hz),
            new_stream.refresh_hz,
        ));
        if !active_prefs.predict_poses {
            sess.game_predictor.reset();
        }
        let mbps = new_stream.bitrate_bps / 1_000_000;
        let codec = match new_stream.codec {
            Codec::Hevc => "HEVC",
            Codec::H264 => "H264",
            _ => "HEVC",
        };
        let eye_size = new_stream.eye_size;
        let refresh_hz = new_stream.refresh_hz as u32;
        let bitrate_bps = new_stream.bitrate_bps;
        let game_runs = vr_runtime::update_base_stream(new_stream.clone());
        if !game_runs {
            sess.stream = Some(new_stream);
        } else if let Some(active) = sess.stream.as_mut() {
            active.bitrate_bps = bitrate_bps;
        }
        let deferred = game_runs && prev_eye.is_some_and(|e| e != eye_size);
        let mut out = String::with_capacity(96);
        write_vr_stream_notice_into(
            &mut out,
            deferred,
            eye_size[0],
            eye_size[1],
            refresh_hz,
            mbps,
            codec,
        );
        Ok(out)
    }

    fn toggle_recording(&mut self, _now_ns: u64, out_tcp: &mut Vec<u8>) {
        let Some(sess) = self.session.as_mut() else {
            return;
        };
        if sess.screen_share_recording {
            let _ = sess.core.send_control(
                &HostMsg::ClientCapture(ClientCaptureCommand::StopVideo),
                out_tcp,
            );
            return;
        }
        if let Some(rec) = sess.active_recording.take() {
            let was_crop = matches!(rec.target, RecordingTarget::CropChannel { .. });
            match rec.finish_and_store(Then::Headset(CaptureKind::Video, "Saved")) {
                Ok(summary) => {
                    kprintln!(
                        "[vr] recording finished ({}x{}, {} frames, {} ms)",
                        summary.width,
                        summary.height,
                        summary.video_frames,
                        summary.duration_ms
                    );
                    sess.set_recording_note_str(false, SAVES_RECORDING);
                }
                Err(err) => {
                    sess.set_recording_note(false, Some(err));
                }
            }
            let _ = sess
                .core
                .send_control(&HostMsg::Recording(sess.recording_state.clone()), out_tcp);
            if was_crop {
                self.begin_channel_close(CROP_RECORDER_CHANNEL);
            }
            return;
        }

        // Start a new recording. Auto prefers headset eye view (HeadsetScreenShare)
        // when supported so recordings match what the user sees in the headset.
        let screen_cap = sess.caps.as_ref().is_some_and(|c| c.screen_capture);
        if sess.capture_source.resolve(false, true, screen_cap)
            == ResolvedCaptureSource::HeadsetScreenShare
        {
            sess.screen_share_recording = true;
            sess.set_recording_note(true, None);
            let _ = sess.core.send_control(
                &HostMsg::ClientCapture(ClientCaptureCommand::StartVideo {
                    width: 1920,
                    height: 1080,
                    fps: 60,
                    bitrate_bps: 20_000_000,
                }),
                out_tcp,
            );
            let _ = sess
                .core
                .send_control(&HostMsg::Recording(sess.recording_state.clone()), out_tcp);
            return;
        }

        let rt = vr_runtime::summary();
        let started = if rt.game_runs
            && let Some(stream) = sess.stream.as_ref()
        {
            let w = stream.eye_size[0].saturating_mul(2).max(2);
            let h = stream.eye_size[1].max(2);
            let fps = (stream.refresh_hz.round() as u32).clamp(30, 120);
            vr_runtime::request_mandatory_eye_keyframe();
            ActiveMp4Recording::start(
                RecordingTarget::Stream(0),
                "cranvr-game",
                w,
                h,
                fps,
                stream.codec,
            )
        } else if sess.desktop_wish.enabled {
            self.desktop_idle_slept_seq = 0;
            let (w, h, fps, codec) = match &mut self.channels[0] {
                ChannelPhase::Ready { cfg, force_idr, .. } => {
                    *force_idr = true;
                    (cfg.width, cfg.height, cfg.fps, cfg.codec)
                }
                _ => {
                    let (sw, sh) = fb::screen_dims();
                    let (tw, th) = target_desktop_dims(sw, sh, sess.desktop_wish.max_width);
                    (
                        tw,
                        th,
                        u32::from(sess.desktop_wish.max_fps).clamp(15, 120),
                        sess.preferred_video_codec(),
                    )
                }
            };
            ActiveMp4Recording::start(
                RecordingTarget::Stream(DESKTOP_STREAM),
                "cranvr-desktop",
                w,
                h,
                fps,
                codec,
            )
        } else {
            Err(String::from(
                "Show the CranOS desktop or start a VR app to record.",
            ))
        };

        match started {
            Ok(rec) => {
                sess.active_recording = Some(rec);
                sess.set_recording_note(true, None);
            }
            Err(err) => {
                sess.set_recording_note(false, Some(err));
            }
        }
        let _ = sess
            .core
            .send_control(&HostMsg::Recording(sess.recording_state.clone()), out_tcp);
    }

    fn start_crop_recording(&mut self, stream: u8, bounds_uv: [f32; 4], out_tcp: &mut Vec<u8>) {
        if stream != DESKTOP_STREAM {
            if let Some(sess) = self.session.as_mut() {
                sess.set_recording_note_str(false, "Crop recording requires the CranOS display.");
                let _ = sess
                    .core
                    .send_control(&HostMsg::Recording(sess.recording_state.clone()), out_tcp);
            }
            return;
        }
        let (disp_w, disp_h) = fb::screen_dims();
        let Some(crop_px) = crop_rect_for_capture(bounds_uv, [disp_w, disp_h]) else {
            if let Some(sess) = self.session.as_mut() {
                sess.set_recording_note_str(false, "Crop region is too small.");
                let _ = sess
                    .core
                    .send_control(&HostMsg::Recording(sess.recording_state.clone()), out_tcp);
            }
            return;
        };
        // Reclaim channel 3 if a 3rd lifted window was using it.
        self.begin_channel_close(CROP_RECORDER_CHANNEL);
        if let Some(sess) = self.session.as_mut() {
            if let Some(prev) = sess.active_recording.take() {
                let _ = prev.finish_and_store(Then::Nothing);
            }
            let codec = sess.preferred_video_codec();
            match ActiveMp4Recording::start(
                RecordingTarget::CropChannel { stream, crop_px },
                "cranvr-crop",
                crop_px[2],
                crop_px[3],
                60,
                codec,
            ) {
                Ok(rec) => {
                    sess.active_recording = Some(rec);
                    sess.set_recording_note(true, None);
                }
                Err(err) => {
                    sess.set_recording_note(false, Some(err));
                }
            }
            let _ = sess
                .core
                .send_control(&HostMsg::Recording(sess.recording_state.clone()), out_tcp);
        }
    }

    fn take_screenshot(&mut self, out_tcp: &mut Vec<u8>) {
        let Some(sess) = self.session.as_mut() else {
            return;
        };
        let screen_cap = sess.caps.as_ref().is_some_and(|c| c.screen_capture);
        // Only invoke Quest Android MediaProjection when explicitly chosen by the user;
        // `Auto` captures host-directly (matching macOS) with zero Quest system permission dialog.
        if sess.capture_source == CaptureSource::HeadsetScreenShare && screen_cap {
            sess.screen_share_capturing = true;
            sess.set_screenshot_note(true, None);
            let _ = sess.core.send_control(
                &HostMsg::ClientCapture(ClientCaptureCommand::TakeScreenshot {
                    width: 1920,
                    height: 1080,
                }),
                out_tcp,
            );
            let _ = sess
                .core
                .send_control(&HostMsg::Screenshot(sess.screenshot_state.clone()), out_tcp);
            return;
        }
        let Some(grant) = sess.desktop_grant_id else {
            sess.set_screenshot_note_str(false, "Desktop capture unavailable.");
            let _ = sess
                .core
                .send_control(&HostMsg::Screenshot(sess.screenshot_state.clone()), out_tcp);
            return;
        };
        let saves = match self.snapshot_display_into_scratch(grant, 0) {
            Ok(meta) => encode_desktop_screenshot_png(
                meta.width,
                meta.height,
                meta.stride_bytes as usize,
                meta.pixel_format,
                &self.capture_scratch[..meta.byte_len],
            )
            .and_then(|png| {
                let then = Then::Headset(CaptureKind::Screenshot, "Saved");
                save_capture(
                    "cranvr-screenshot",
                    "png",
                    "image/png",
                    "screenshot",
                    png,
                    then,
                )
            }),
            Err(status) => Err(format_debug_wrapped("Screenshot failed (", &status, ").")),
        };
        if let Some(sess) = self.session.as_mut() {
            let ok = saves.is_ok();
            let text = saves
                .err()
                .unwrap_or_else(|| String::from(SAVES_SCREENSHOT));
            sess.set_screenshot_note(ok, Some(text));
            let _ = sess
                .core
                .send_control(&HostMsg::Screenshot(sess.screenshot_state.clone()), out_tcp);
        }
    }

    fn handle_client_capture_event(
        &mut self,
        ev: cranvr_proto::message::ClientCaptureEvent,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        out_tcp.clear();
        let Some(sess) = self.session.as_mut() else {
            self.reclaim_tcp_scratch(out_tcp);
            return;
        };
        let Some(notice) = sess.client_capture_rx.on_event(ev) else {
            self.reclaim_tcp_scratch(out_tcp);
            return;
        };
        match notice {
            ClientCaptureNotice::State {
                recording,
                capturing,
                finalizing,
            } => {
                sess.screen_share_recording = recording || finalizing;
                sess.screen_share_capturing = capturing;
                sess.recording_state.running =
                    sess.screen_share_recording || sess.active_recording.is_some();
                sess.screenshot_state.capturing = capturing;
                let _ = sess.core.send_control(
                    &HostMsg::Recording(sess.recording_state.clone()),
                    &mut out_tcp,
                );
                let _ = sess.core.send_control(
                    &HostMsg::Screenshot(sess.screenshot_state.clone()),
                    &mut out_tcp,
                );
            }
            ClientCaptureNotice::SyncStatus {
                enabled,
                permitted,
                blocked,
            } => {
                sess.sync_headset_captures = enabled;
                if enabled && (!permitted || blocked) {
                    sess.menu_notice = Some(String::from(
                        "Allow media access on the headset to sync Quest captures.",
                    ));
                }
            }
            ClientCaptureNotice::Error { kind, message } => match kind {
                CaptureKind::Screenshot => {
                    sess.screen_share_capturing = false;
                    sess.set_screenshot_note(false, Some(message));
                    let _ = sess.core.send_control(
                        &HostMsg::Screenshot(sess.screenshot_state.clone()),
                        &mut out_tcp,
                    );
                }
                CaptureKind::Video => {
                    sess.screen_share_recording = false;
                    sess.set_recording_note(sess.active_recording.is_some(), Some(message));
                    let _ = sess.core.send_control(
                        &HostMsg::Recording(sess.recording_state.clone()),
                        &mut out_tcp,
                    );
                }
            },
            ClientCaptureNotice::Received(CaptureKind::Screenshot) => {
                sess.screen_share_capturing = false;
                sess.set_screenshot_note_str(true, SAVES_SCREENSHOT);
                let _ = sess.core.send_control(
                    &HostMsg::Screenshot(sess.screenshot_state.clone()),
                    &mut out_tcp,
                );
            }
            ClientCaptureNotice::Received(CaptureKind::Video) => {
                sess.screen_share_recording = false;
                sess.set_recording_note_str(sess.active_recording.is_some(), SAVES_RECORDING);
                let _ = sess.core.send_control(
                    &HostMsg::Recording(sess.recording_state.clone()),
                    &mut out_tcp,
                );
            }
        }
        let transport = sess.transport;
        self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
        self.reclaim_tcp_scratch(out_tcp);
    }

    fn send_capture_notes(&mut self, now_ns: u64, outbox: &mut Ipv4Outbox) {
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        while let Some((kind, note)) = vr_captures::take_headset_note() {
            assign_str_reusing_capacity(self.local_notice.get_or_insert_with(String::new), &note);
            let Some(sess) = self.session.as_mut() else {
                continue;
            };
            assign_str_reusing_capacity(sess.menu_notice.get_or_insert_with(String::new), &note);
            let state = match kind {
                CaptureKind::Screenshot => {
                    sess.set_screenshot_note(sess.screen_share_capturing, Some(note));
                    HostMsg::Screenshot(sess.screenshot_state.clone())
                }
                CaptureKind::Video => {
                    let running = sess.screen_share_recording || sess.active_recording.is_some();
                    sess.set_recording_note(running, Some(note));
                    HostMsg::Recording(sess.recording_state.clone())
                }
            };
            out_tcp.clear();
            let _ = sess.core.send_control(&state, &mut out_tcp);
            let transport = sess.transport;
            self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
        }
        self.reclaim_tcp_scratch(out_tcp);
    }

    fn snapshot_display_into_scratch(
        &mut self,
        grant_id: u64,
        after_content_seq: u64,
    ) -> Result<desktop_bridge::CapturedFrameMeta, BridgeStatus> {
        let (w, h) = fb::screen_dims();
        let need = (w as usize).saturating_mul(h as usize).saturating_mul(4);
        if need == 0 {
            return Err(BridgeStatus::Unchanged);
        }
        if self.capture_scratch.len() < need {
            self.capture_scratch.resize(need, 0);
        }
        let dst = &mut self.capture_scratch[..need];
        desktop_bridge::capture_display(grant_id, after_content_seq, need, |off, chunk| {
            let Some(end) = off.checked_add(chunk.len()) else {
                return false;
            };
            if end > dst.len() {
                return false;
            }
            dst[off..end].copy_from_slice(chunk);
            true
        })
    }

    fn snapshot_window_into_scratch(
        &mut self,
        grant_id: u64,
        window_id: u32,
        after_content_seq: u64,
    ) -> Result<desktop_bridge::CapturedFrameMeta, BridgeStatus> {
        let (w, h) = fb::screen_dims();
        let cap = (w as usize)
            .saturating_mul(h as usize)
            .saturating_mul(4)
            .max(4 * 1024 * 1024);
        if self.capture_scratch.len() < cap {
            self.capture_scratch.resize(cap, 0);
        }
        let dst = &mut self.capture_scratch[..cap];
        desktop_bridge::capture_window(grant_id, window_id, after_content_seq, cap, |off, chunk| {
            let Some(end) = off.checked_add(chunk.len()) else {
                return false;
            };
            if end > dst.len() {
                return false;
            }
            dst[off..end].copy_from_slice(chunk);
            true
        })
    }

    fn poll_gpu_lease(&mut self, now_ns: u64) {
        const LEASE_IDLE_GRACE_NS: u64 = 2_000_000_000;
        let want_nvenc = self.any_nvenc_demand();
        if want_nvenc {
            self.lease_idle_since_ns = None;
            if self.lease.is_none()
                && self.lease_acquiring.is_none()
                && now_ns >= self.lease_retry_after_ns
            {
                kprintln!("[vr] acquiring on-demand GPU-service NVENC lease");
                self.lease_acquiring = Some(Box::pin(gpu_bridge::acquire_host_vr_service()));
            }
            if let Some(fut) = self.lease_acquiring.as_mut() {
                let mut cx = Context::from_waker(Waker::noop());
                if let Poll::Ready(res) = fut.as_mut().poll(&mut cx) {
                    self.lease_acquiring = None;
                    match res {
                        Ok(lease) => {
                            kprintln!("[vr] GPU-service hardware NVENC co-processor ready");
                            self.lease = Some(lease);
                            self.lease_error = None;
                        }
                        Err(err) => {
                            kprintln!("[vr] GPU-service NVENC lease failed: {err}");
                            assign_str_reusing_capacity(
                                self.lease_error.get_or_insert_with(String::new),
                                &err,
                            );
                            self.lease_retry_after_ns =
                                now_ns.saturating_add(LEASE_RETRY_BACKOFF_NS);
                            if let Some(sess) = self.session.as_mut() {
                                sess.menu_notice = Some(err);
                            }
                        }
                    }
                }
            }
        } else {
            // Preserve the NVENC channels/lease across transient DisplayWish(false) blinks
            // while a Quest session is still connected (prevents black display flicker).
            let session_connected = self.session.as_ref().is_some_and(|s| s.core.is_running());
            if session_connected && (self.lease.is_some() || self.lease_acquiring.is_some()) {
                let idle_since = *self.lease_idle_since_ns.get_or_insert(now_ns);
                if now_ns.saturating_sub(idle_since) < LEASE_IDLE_GRACE_NS {
                    return;
                }
            }
            self.lease_idle_since_ns = None;
            self.lease_acquiring = None;
            for ch in 0..HOST_NVENC_CHANNELS {
                self.begin_channel_close(ch);
            }
            if self.lease.is_some() && !self.any_channel_active() {
                kprintln!("[vr] releasing idle GPU-service NVENC lease (zero Linux at rest)");
                self.lease = None;
            }
        }
    }

    fn poll_nvenc_events(&mut self, now_ns: u64, outbox: &mut Ipv4Outbox) {
        while let Some(ev) = gpu_bridge::pop_host_nvenc_event() {
            if self.recommend_bench.is_some() {
                let is_bench_ev = match &ev {
                    HostNvencEvent::ServiceLost => false,
                    HostNvencEvent::Initialized { channel, .. }
                    | HostNvencEvent::SlotAllocated { channel, .. }
                    | HostNvencEvent::Encoded { channel, .. }
                    | HostNvencEvent::SlotFreed { channel, .. }
                    | HostNvencEvent::Shutdown { channel, .. } => *channel == BENCH_CHANNEL,
                };
                if matches!(ev, HostNvencEvent::ServiceLost) {
                    if let Some(bench) = self.recommend_bench.as_mut() {
                        let out = bench.on_event(HostNvencEvent::ServiceLost);
                        self.apply_bench_outcome(out, now_ns, outbox);
                    }
                } else if is_bench_ev && self.channels[BENCH_CHANNEL].is_idle() {
                    let out = self
                        .recommend_bench
                        .as_mut()
                        .expect("recommend_bench active")
                        .on_event(ev);
                    self.apply_bench_outcome(out, now_ns, outbox);
                    continue;
                }
            }
            match ev {
                HostNvencEvent::ServiceLost => {
                    kprintln!("[vr] GPU-service NVENC lost; resetting host channels");
                    for phase in &mut self.channels {
                        *phase = ChannelPhase::Idle;
                    }
                    self.lease = None;
                    self.lease_acquiring = None;
                    self.lease_retry_after_ns = now_ns.saturating_add(LEASE_RETRY_BACKOFF_NS);
                }
                HostNvencEvent::Initialized { channel, result } => {
                    if channel >= HOST_NVENC_CHANNELS {
                        continue;
                    }
                    match result {
                        Ok(()) => {
                            if let ChannelPhase::InitPending { cfg } = self.channels[channel] {
                                let pitch = cfg.width * 4;
                                if gpu_bridge::host_nvenc_alloc_slot(channel, 0, pitch).is_ok() {
                                    self.channels[channel] = ChannelPhase::AllocSlot {
                                        cfg,
                                        next_slot: 0,
                                        pitches: [0, 0],
                                    };
                                } else {
                                    self.begin_channel_close(channel);
                                }
                            } else if self.channels[channel].is_closing() {
                                self.drive_channel_close(channel);
                            }
                        }
                        Err(err) => {
                            kprintln!("[vr] host NVENC ch{channel} init failed: {err}");
                            self.channels[channel] = ChannelPhase::Idle;
                            self.channel_retry_after_ns[channel] =
                                now_ns.saturating_add(LEASE_RETRY_BACKOFF_NS);
                        }
                    }
                }
                HostNvencEvent::SlotAllocated {
                    channel,
                    slot_id,
                    result,
                } => {
                    if channel >= HOST_NVENC_CHANNELS || slot_id >= 2 {
                        continue;
                    }
                    match result {
                        Ok(desc) => {
                            if let ChannelPhase::AllocSlot {
                                cfg,
                                next_slot,
                                mut pitches,
                            } = self.channels[channel]
                                && next_slot == slot_id
                            {
                                pitches[slot_id as usize] = desc.pitch_bytes;
                                if slot_id == 0 {
                                    if gpu_bridge::host_nvenc_alloc_slot(channel, 1, cfg.width * 4)
                                        .is_ok()
                                    {
                                        self.channels[channel] = ChannelPhase::AllocSlot {
                                            cfg,
                                            next_slot: 1,
                                            pitches,
                                        };
                                    } else {
                                        self.channels[channel] = ChannelPhase::Closing {
                                            has_slot: [true, false],
                                            in_flight: [false, false],
                                            freeing: [false, false],
                                            shutdown_sent: false,
                                        };
                                        self.drive_channel_close(channel);
                                    }
                                } else {
                                    self.channels[channel] = ChannelPhase::Ready {
                                        cfg,
                                        in_flight: [false, false],
                                        next_slot: 0,
                                        frame_index: 0,
                                        last_content_seq: 0,
                                        last_submit_ns: 0,
                                        force_idr: true,
                                        params: ParameterSets::default(),
                                        sent_params: false,
                                    };
                                    if !cfg.is_crop_recorder() {
                                        self.send_display_stream_params(cfg, now_ns, outbox);
                                    }
                                }
                            } else if let ChannelPhase::Closing { has_slot, .. } =
                                &mut self.channels[channel]
                            {
                                has_slot[slot_id as usize] = true;
                                self.drive_channel_close(channel);
                            }
                        }
                        Err(err) => {
                            kprintln!(
                                "[vr] host NVENC ch{channel} slot{slot_id} alloc failed: {err}"
                            );
                            let had0 = slot_id == 1;
                            self.channels[channel] = ChannelPhase::Closing {
                                has_slot: [had0, false],
                                in_flight: [false, false],
                                freeing: [false, false],
                                shutdown_sent: false,
                            };
                            self.channel_retry_after_ns[channel] =
                                now_ns.saturating_add(LEASE_RETRY_BACKOFF_NS);
                            self.drive_channel_close(channel);
                        }
                    }
                }
                HostNvencEvent::Encoded {
                    channel,
                    slot_id,
                    frame_index,
                    result,
                } => {
                    if channel >= HOST_NVENC_CHANNELS || slot_id >= 2 {
                        continue;
                    }
                    if let ChannelPhase::Closing { in_flight, .. } = &mut self.channels[channel] {
                        in_flight[slot_id as usize] = false;
                        self.drive_channel_close(channel);
                        continue;
                    }
                    let needs_cached_params = self
                        .session
                        .as_ref()
                        .is_some_and(|s| s.active_recording.is_some());
                    let mut cached_params = core::mem::take(&mut self.cached_params_scratch);
                    cached_params.clear();
                    let mut encoded_ready = None;
                    if let ChannelPhase::Ready {
                        cfg,
                        in_flight,
                        params,
                        sent_params,
                        force_idr,
                        ..
                    } = &mut self.channels[channel]
                    {
                        in_flight[slot_id as usize] = false;
                        match result {
                            Ok(frame) => {
                                let info = inspect_annex_b(
                                    cfg.codec,
                                    &frame.bitstream,
                                    params,
                                    &mut self.nal_scratch,
                                );
                                let send_cfg = if (info.params_changed || !*sent_params)
                                    && !params.is_empty()
                                {
                                    *sent_params = true;
                                    Some(params.as_bytes().to_vec())
                                } else {
                                    None
                                };
                                if needs_cached_params {
                                    cached_params.extend_from_slice(params.as_bytes());
                                }
                                encoded_ready = Some((
                                    *cfg,
                                    frame_index as u32,
                                    info.keyframe,
                                    send_cfg,
                                    frame.bitstream,
                                ));
                            }
                            Err(err) => {
                                kprintln!("[vr] host NVENC ch{channel} encode error: {err}");
                                *force_idr = true;
                            }
                        }
                    }
                    if let Some((cfg, frame_idx, keyframe, send_cfg, bitstream)) = encoded_ready {
                        self.deliver_encoded_channel_frame(
                            cfg,
                            frame_idx,
                            keyframe,
                            send_cfg,
                            &cached_params,
                            &bitstream,
                            now_ns,
                            outbox,
                        );
                    }
                    cached_params.clear();
                    self.cached_params_scratch = cached_params;
                }
                HostNvencEvent::SlotFreed {
                    channel, slot_id, ..
                } => {
                    if channel >= HOST_NVENC_CHANNELS || slot_id >= 2 {
                        continue;
                    }
                    if let ChannelPhase::Closing {
                        has_slot, freeing, ..
                    } = &mut self.channels[channel]
                    {
                        has_slot[slot_id as usize] = false;
                        freeing[slot_id as usize] = false;
                        self.drive_channel_close(channel);
                    }
                }
                HostNvencEvent::Shutdown { channel, .. } => {
                    if channel < HOST_NVENC_CHANNELS {
                        self.channels[channel] = ChannelPhase::Idle;
                    }
                }
            }
        }
    }

    fn send_display_stream_params(
        &mut self,
        cfg: ChannelConfig,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        out_tcp.clear();
        let Some(sess) = self.session.as_mut() else {
            self.reclaim_tcp_scratch(out_tcp);
            return;
        };
        let params = DesktopParams {
            stream: cfg.stream,
            codec: cfg.codec,
            size: [cfg.width, cfg.height],
            points: [cfg.points[0] as f32, cfg.points[1] as f32],
            max_fps: cfg.fps as f32,
            bitrate_bps: u64::from(cfg.bitrate_bps),
            full_range: true,
            flipped: false,
            cursor_in_video: false,
        };
        let _ = sess.core.send_control(
            &HostMsg::DisplayStream {
                stream: cfg.stream,
                params: Some(params),
            },
            &mut out_tcp,
        );
        let transport = sess.transport;
        self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
        self.reclaim_tcp_scratch(out_tcp);
    }

    #[expect(clippy::too_many_arguments)]
    fn deliver_encoded_channel_frame(
        &mut self,
        cfg: ChannelConfig,
        frame_idx: u32,
        keyframe: bool,
        send_cfg: Option<Vec<u8>>,
        cached_params: &[u8],
        bitstream: &[u8],
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        out_tcp.clear();
        let mut udp_arena = core::mem::take(&mut self.udp_arena);
        udp_arena.clear();
        let mut auto_finish_crop = false;
        let mut send_failed = false;
        let transport = {
            let Some(sess) = self.session.as_mut() else {
                self.tcp_scratch = out_tcp;
                self.udp_arena = udp_arena;
                return;
            };
            if cfg.is_crop_recorder() {
                if let Some(rec) = sess.active_recording.as_mut()
                    && matches!(rec.target, RecordingTarget::CropChannel { .. })
                {
                    rec.push_video(now_ns, keyframe, cached_params, bitstream);
                    if rec.is_full() {
                        auto_finish_crop = true;
                    }
                }
                sess.transport
            } else {
                if let Some(config) = send_cfg {
                    let _ = sess.core.send_control(
                        &HostMsg::DecoderConfig {
                            stream: cfg.stream,
                            codec: cfg.codec,
                            config,
                        },
                        &mut out_tcp,
                    );
                }
                sess.frame_meta_scratch.stream = cfg.stream;
                sess.frame_meta_scratch.frame = frame_idx;
                sess.frame_meta_scratch.slice = 0;
                sess.frame_meta_scratch.key = keyframe;
                sess.frame_meta_scratch.tracking_sample = 0;
                sess.frame_meta_scratch.target_display = 0;
                sess.frame_meta_scratch.sent = now_ns;
                vr_assign_single_slice(
                    &mut sess.frame_meta_scratch.slices,
                    Rect {
                        x: 0,
                        y: 0,
                        w: cfg.width,
                        h: cfg.height,
                    },
                );
                let result = sess.core.send_unit(
                    &sess.frame_meta_scratch,
                    bitstream,
                    &sess.parity,
                    &mut out_tcp,
                    |raw| udp_arena.push(raw),
                );
                if result.is_err() {
                    send_failed = true;
                }
                sess.displays.record(result.ok().map(|stats| stats.bytes));
                if let Some(rec) = sess.active_recording.as_mut()
                    && rec.target == RecordingTarget::Stream(cfg.stream)
                {
                    rec.push_video(now_ns, keyframe, cached_params, bitstream);
                    if rec.is_full() {
                        auto_finish_crop = true;
                    }
                }
                sess.transport
            }
        };
        if send_failed {
            for ch in &mut self.channels {
                if let ChannelPhase::Ready {
                    cfg: ch_cfg,
                    force_idr,
                    ..
                } = ch
                    && ch_cfg.stream == cfg.stream
                {
                    *force_idr = true;
                }
            }
        }
        if auto_finish_crop {
            self.toggle_recording(now_ns, &mut out_tcp);
        }
        self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
        self.emit_udp_arena_to_peer(transport, &udp_arena, outbox);
        udp_arena.clear_bounded(256 * 1024, 512);
        self.udp_arena = udp_arena;
        self.reclaim_tcp_scratch(out_tcp);
    }

    fn desired_channel_config(&self, ch: usize) -> Option<ChannelConfig> {
        let sess = self.session.as_ref()?;
        if !sess.core.is_running() || self.lease.is_none() || !gpu_bridge::is_host_nvenc_available()
        {
            return None;
        }
        let codec = sess.preferred_video_codec();
        let (disp_w, disp_h, disp_fmt) =
            fb::live_fb_info().map_or((0, 0, DesktopPixelFormat::Bgrx8), |i| {
                (
                    i.width,
                    i.height,
                    if i.is_bgrx {
                        DesktopPixelFormat::Bgrx8
                    } else {
                        DesktopPixelFormat::Rgbx8
                    },
                )
            });
        if disp_w < 64 || disp_h < 64 {
            return None;
        }
        if ch == 0 {
            if !sess.desktop_wish.enabled {
                return None;
            }
            if self.desktop_idle_slept_seq != 0
                && sess.active_recording.is_none()
                && fb::content_seq() == self.desktop_idle_slept_seq
            {
                return None;
            }
            let (w, h) = target_desktop_dims(disp_w, disp_h, sess.desktop_wish.max_width);
            return Some(ChannelConfig {
                stream: DESKTOP_STREAM,
                window_id: None,
                crop_px: None,
                width: w,
                height: h,
                points: [disp_w, disp_h],
                fps: u32::from(sess.desktop_wish.max_fps).clamp(15, 120),
                bitrate_bps: DESKTOP_BITRATE_BPS as u32,
                codec,
                pixel_format: disp_fmt,
            });
        }
        if ch == BENCH_CHANNEL && self.recommend_bench.is_some() {
            return None;
        }
        if ch == CROP_RECORDER_CHANNEL
            && let Some(rec) = sess.active_recording.as_ref()
            && let RecordingTarget::CropChannel { crop_px, .. } = rec.target
        {
            return Some(ChannelConfig {
                stream: CROP_RECORDER_STREAM,
                window_id: None,
                crop_px: Some(crop_px),
                width: crop_px[2] & !1,
                height: crop_px[3] & !1,
                points: [crop_px[2], crop_px[3]],
                fps: 60,
                bitrate_bps: CROP_BITRATE_BPS as u32,
                codec,
                pixel_format: disp_fmt,
            });
        }
        let slot = ch - 1;
        let entry = sess.lifted.iter().find(|l| l.slot == slot)?;
        let wish = entry.wish.filter(|w| w.enabled)?;
        let (w, h) = target_desktop_dims(entry.size_px[0], entry.size_px[1], wish.max_width);
        let win_fmt = if entry.isolated_surface {
            DesktopPixelFormat::Rgbx8
        } else {
            disp_fmt
        };
        Some(ChannelConfig {
            stream: window_stream(slot as u8),
            window_id: Some(entry.window_id),
            crop_px: None,
            width: w,
            height: h,
            points: entry.points,
            fps: u32::from(wish.max_fps).clamp(15, 120),
            bitrate_bps: WINDOW_BITRATE_BPS as u32,
            codec,
            pixel_format: win_fmt,
        })
    }

    fn pump_nvenc_channels(&mut self, now_ns: u64) {
        if !gpu_bridge::is_host_nvenc_available() {
            return;
        }
        let grant_id = match self.session.as_ref().and_then(|s| s.desktop_grant_id) {
            Some(g) => g,
            None => return,
        };

        const DESKTOP_NVENC_IDLE_SLEEP_NS: u64 = 5_000_000_000;
        let recording_active = self
            .session
            .as_ref()
            .is_some_and(|s| s.active_recording.is_some());
        let cur_fb_seq = fb::content_seq();
        if self.desktop_idle_slept_seq != 0
            && (recording_active || cur_fb_seq != self.desktop_idle_slept_seq)
        {
            self.desktop_idle_slept_seq = 0;
        }
        if !recording_active
            && let ChannelPhase::Ready {
                in_flight,
                last_content_seq,
                last_submit_ns,
                force_idr,
                ..
            } = self.channels[0]
            && !in_flight[0]
            && !in_flight[1]
            && !force_idr
            && last_submit_ns != 0
            && last_content_seq != 0
            && cur_fb_seq == last_content_seq
            && now_ns.saturating_sub(last_submit_ns) >= DESKTOP_NVENC_IDLE_SLEEP_NS
        {
            self.desktop_idle_slept_seq = last_content_seq;
            self.begin_channel_close(0);
        }

        for ch in 0..HOST_NVENC_CHANNELS {
            let desired = self.desired_channel_config(ch);
            match (&self.channels[ch], desired) {
                (ChannelPhase::Idle, Some(cfg)) => {
                    if now_ns < self.channel_retry_after_ns[ch] {
                        continue;
                    }
                    let req = NvencInitReq {
                        width: cfg.width,
                        height: cfg.height,
                        fps_num: cfg.fps,
                        fps_den: 1,
                        bitrate_bps: cfg.bitrate_bps,
                        max_bitrate_bps: cfg.bitrate_bps.saturating_add(cfg.bitrate_bps / 2),
                        codec: cfg.nvenc_codec_u32(),
                        format: cfg.nvenc_format_u32(),
                    };
                    if gpu_bridge::host_nvenc_init(ch, req).is_ok() {
                        self.channels[ch] = ChannelPhase::InitPending { cfg };
                    }
                }
                (ChannelPhase::Closing { .. }, _) => {
                    self.drive_channel_close(ch);
                }
                (phase, None) if !phase.is_idle() => {
                    self.begin_channel_close(ch);
                }
                (phase, Some(want)) if phase.config().is_some_and(|cur| cur != want) => {
                    self.begin_channel_close(ch);
                }
                _ => {}
            }

            // Submit a new frame when channel is Ready, paced, and has a free double-buffer slot.
            let submit_plan = match &self.channels[ch] {
                ChannelPhase::Ready {
                    cfg,
                    in_flight,
                    next_slot,
                    frame_index,
                    last_content_seq,
                    last_submit_ns,
                    force_idr,
                    ..
                } => {
                    let interval_ns = 1_000_000_000u64 / u64::from(cfg.fps.max(1));
                    let due = *last_submit_ns == 0
                        || now_ns.saturating_sub(*last_submit_ns) >= interval_ns;
                    let slot = *next_slot as usize;
                    if due && !in_flight[slot] {
                        Some((
                            *cfg,
                            *next_slot,
                            *frame_index,
                            *last_content_seq,
                            *force_idr,
                        ))
                    } else {
                        None
                    }
                }
                _ => None,
            };

            let Some((cfg, slot_id, frame_idx, last_seq, force_idr)) = submit_plan else {
                continue;
            };
            let after_seq = if force_idr || cfg.is_crop_recorder() {
                0
            } else {
                last_seq
            };
            let snap_res = if let Some(win_id) = cfg.window_id {
                self.snapshot_window_into_scratch(grant_id, win_id, after_seq)
            } else {
                self.snapshot_display_into_scratch(grant_id, after_seq)
            };
            let Ok(meta) = snap_res else {
                continue;
            };
            if meta.pixel_format != cfg.pixel_format {
                self.begin_channel_close(ch);
                continue;
            }
            let write_res = if let Some([cx, cy, cw, ch_px]) = cfg.crop_px {
                let row_bytes = (cw as usize) * 4;
                let src_stride = meta.stride_bytes as usize;
                let start = (cy as usize)
                    .saturating_mul(src_stride)
                    .saturating_add((cx as usize).saturating_mul(4));
                let need_end = start
                    .saturating_add(
                        (ch_px as usize)
                            .saturating_sub(1)
                            .saturating_mul(src_stride),
                    )
                    .saturating_add(row_bytes);
                if need_end <= meta.byte_len && cw == cfg.width && ch_px == cfg.height {
                    gpu_bridge::host_nvenc_write_slot_rows(
                        ch,
                        slot_id,
                        row_bytes,
                        src_stride,
                        &self.capture_scratch[start..meta.byte_len],
                    )
                } else {
                    Err(String::from("crop bounds exceeded display snapshot"))
                }
            } else if meta.width == cfg.width && meta.height == cfg.height {
                gpu_bridge::host_nvenc_write_slot_rows(
                    ch,
                    slot_id,
                    (cfg.width as usize) * 4,
                    meta.stride_bytes as usize,
                    &self.capture_scratch[..meta.byte_len],
                )
            } else {
                downsample_32bpp(
                    &self.capture_scratch[..meta.byte_len],
                    meta.width,
                    meta.height,
                    meta.stride_bytes as usize,
                    cfg.width,
                    cfg.height,
                    &mut self.scale_scratch,
                );
                gpu_bridge::host_nvenc_write_slot_rows(
                    ch,
                    slot_id,
                    (cfg.width as usize) * 4,
                    (cfg.width as usize) * 4,
                    &self.scale_scratch[..(cfg.width as usize * cfg.height as usize * 4)],
                )
            };
            if write_res.is_ok()
                && gpu_bridge::host_nvenc_encode_slot(ch, slot_id, u64::from(frame_idx), force_idr)
                    .is_ok()
                && let ChannelPhase::Ready {
                    in_flight,
                    next_slot,
                    frame_index,
                    last_content_seq,
                    last_submit_ns,
                    force_idr: fidr,
                    ..
                } = &mut self.channels[ch]
            {
                in_flight[slot_id as usize] = true;
                *next_slot = 1 - slot_id;
                *frame_index = frame_index.wrapping_add(1);
                *last_content_seq = meta.content_seq;
                *last_submit_ns = now_ns;
                *fidr = false;
            }
        }
    }

    fn poll_cursor_and_session_updates(&mut self, now_ns: u64, outbox: &mut Ipv4Outbox) {
        // 1. Pairing approval timeout
        let timed_out = self.session.as_ref().is_some_and(|s| {
            s.pending_approval
                .as_ref()
                .is_some_and(|p| now_ns.saturating_sub(p.requested_ns) >= APPROVAL_TIMEOUT_NS)
        });
        if timed_out {
            if self.session.is_some() {
                let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
                out_tcp.clear();
                let transport = {
                    let sess = self.session.as_mut().expect("checked");
                    sess.core.reject(RejectReason::NoAnswer, &mut out_tcp);
                    sess.transport
                };
                self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
                self.reclaim_tcp_scratch(out_tcp);
            }
            self.teardown_session("pairing approval timeout", now_ns, outbox);
            return;
        }

        if !self.session.as_ref().is_some_and(|s| s.core.is_running()) {
            return;
        }

        // 2. Separate cursor datagram (independent of content_seq)
        let cursor_dg = {
            let sess = self.session.as_mut().expect("checked");
            if sess.desktop_wish.enabled {
                let c = fb::cursor_snapshot();
                if vr_cursor_should_send(
                    true,
                    c.seq,
                    sess.last_cursor_seq,
                    now_ns,
                    sess.last_cursor_tx_ns,
                    CURSOR_HEARTBEAT_NS,
                ) {
                    let (dw, dh) = fb::screen_dims();
                    let [u, v] = vr_cursor_uv(c.x, c.y, dw, dh);
                    sess.last_cursor_seq = c.seq;
                    sess.last_cursor_tx_ns = now_ns;
                    sess.cursor_out_seq = sess.cursor_out_seq.wrapping_add(1);
                    Some(HostDatagram::DisplayCursor {
                        stream: DESKTOP_STREAM,
                        cursor: Cursor {
                            seq: sess.cursor_out_seq,
                            u,
                            v,
                            on: c.on,
                        },
                    })
                } else {
                    None
                }
            } else {
                None
            }
        };
        if let Some(dg) = cursor_dg {
            self.send_host_datagram(&dg, now_ns, outbox);
        }

        // 3. Universal VR bus outbound eye frames, audio, haptics, and game state
        let auto_bitrate = self.effective_stream_prefs().bitrate_mbps.is_none();
        let mut outbound = core::mem::take(&mut self.outbound_scratch);
        vr_runtime::take_outbound_into(now_ns, &mut outbound);
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        out_tcp.clear();
        let mut udp_arena = core::mem::take(&mut self.udp_arena);
        udp_arena.clear();
        let mut closed_slots = [0usize; MAX_LIFTED_SLOTS];
        let mut closed_len = 0usize;
        let transport = {
            let sess = self.session.as_mut().expect("checked");
            if let Some(updated) = outbound.eye_stream_update.take() {
                sess.stream = Some(updated.clone());
                let _ = sess
                    .core
                    .send_control(&HostMsg::StreamUpdate(updated), &mut out_tcp);
            }
            if let Some(runs) = outbound.game_runs.take() {
                sess.eyes.restart(now_ns);
                sess.timing.reset();
                sess.game_horizon.clear();
                sess.game_predictor.reset();
                sess.game_pacer.reset_at_ns(now_ns);
                sess.ltr.reset();
                if let Some(ctrl) = sess.bitrate_ctrl.as_mut() {
                    ctrl.hold();
                }
                let _ = sess
                    .core
                    .send_control(&HostMsg::GameRuns(runs), &mut out_tcp);
            }
            if let Some(screen) = outbound.game_screen.take() {
                let _ = sess
                    .core
                    .send_control(&HostMsg::GameScreen(screen), &mut out_tcp);
            }
            if let Some(wish) = outbound.tracking_wish.take() {
                let _ = sess
                    .core
                    .send_control(&HostMsg::TrackingWish(wish), &mut out_tcp);
            }
            if let Some(mic) = outbound.mic_wanted.take() {
                let _ = sess
                    .core
                    .send_control(&HostMsg::Microphone(mic), &mut out_tcp);
            }
            if let Some((codec, config)) = outbound.eye_config.take() {
                assign_vec_u8_reusing_capacity(&mut sess.eye_config_bytes, &config);
                let _ = sess.core.send_control(
                    &HostMsg::DecoderConfig {
                        stream: 0,
                        codec,
                        config,
                    },
                    &mut out_tcp,
                );
            }
            for eye in outbound.eye_frames.drain(..) {
                // Never discard an already-encoded NVENC eye P-frame on sub-ms delivery jitter:
                // dropping a P-frame breaks the GOP, triggers an IDR storm, and halves bitrate.
                // Capture/encoder pacing runs on the producer; track send timing cleanly here.
                sess.game_pacer.spend_at_ns(now_ns);
                sess.sec_sent = sess.sec_sent.saturating_add(1);
                sess.ltr
                    .note_sent_ns(eye.meta.frame, i64::from(eye.meta.frame), now_ns);
                if eye.meta.tracking_sample != 0 {
                    sess.game_horizon
                        .note_eye_frame_sent(eye.meta.tracking_sample);
                }
                if let Some(rec) = sess.active_recording.as_mut()
                    && rec.target == RecordingTarget::Stream(0)
                {
                    rec.push_video(now_ns, eye.meta.key, &sess.eye_config_bytes, &eye.bitstream);
                }
                let result = sess.core.send_unit(
                    &eye.meta,
                    &eye.bitstream,
                    &sess.parity,
                    &mut out_tcp,
                    |raw| udp_arena.push(raw),
                );
                if result.is_err() {
                    let _ = vr_runtime::request_eye_recovery_at(now_ns, Some(eye.meta.frame));
                }
                sess.eyes.record(result.ok().map(|stats| stats.bytes));
            }
            for hap in outbound.haptics.drain(..) {
                let _ = sess
                    .core
                    .send_datagram(&HostDatagram::Haptics(hap), &mut out_tcp, |raw| {
                        udp_arena.push(raw);
                    });
            }
            for aud in &mut outbound.audio {
                if let Some(rec) = sess.active_recording.as_mut() {
                    rec.push_audio(&aud.pcm);
                }
                let dg = HostDatagram::Audio(cranvr_proto::message::Audio {
                    sequence: aud.sequence,
                    host_time: aud.host_time,
                    pcm: core::mem::take(&mut aud.pcm),
                });
                let _ = sess.core.send_datagram(&dg, &mut out_tcp, |raw| {
                    udp_arena.push(raw);
                });
                if let HostDatagram::Audio(returned) = dg {
                    aud.pcm = returned.pcm;
                }
            }

            // 4. Lifted window live bounds/close tracking
            if !sess.lifted.is_empty()
                && now_ns.saturating_sub(sess.last_window_sync_ns) >= WINDOW_SYNC_INTERVAL_NS
                && let Some(grant) = sess.desktop_grant_id
                && let Ok(state) = desktop_bridge::state_snapshot(grant)
            {
                sess.last_window_sync_ns = now_ns;
                let disp = primary_display_rect(&state);
                let mut infos = core::mem::take(&mut self.window_infos_scratch);
                populate_window_infos_into(&state.windows, &mut infos);
                let mut changed = false;
                let mut idx = 0usize;
                while idx < sess.lifted.len() {
                    let win_id = sess.lifted[idx].window_id;
                    if let Some((win, _, clipped)) =
                        locate_window(&infos, win_id, &[disp], DESKTOP_STREAM)
                    {
                        let entry = &mut sess.lifted[idx];
                        if let Some(tw) = state.windows.iter().find(|w| w.window_id == win.id) {
                            entry.layout_gen = state.layout_gen;
                            entry.is_host_window = matches!(
                                tw.identity,
                                cranos_runtime::host_desktop::WindowIdentity::HostWindow(_)
                            );
                            entry.isolated_surface = tw.isolated_surface;
                        }
                        if entry.bounds_uv != clipped.bounds_uv
                            || entry.size_px != clipped.size_px
                            || entry.title != win.title
                        {
                            entry.bounds_uv = clipped.bounds_uv;
                            entry.size_px = clipped.size_px;
                            entry.points = clipped.points;
                            assign_str_reusing_capacity(&mut entry.title, &win.title);
                            changed = true;
                        }
                        idx += 1;
                    } else {
                        let entry = sess.lifted.remove(idx);
                        changed = true;
                        if closed_len < closed_slots.len() {
                            closed_slots[closed_len] = entry.slot;
                            closed_len += 1;
                        }
                        let _ = sess.core.send_control(
                            &HostMsg::DisplayStream {
                                stream: window_stream(entry.slot as u8),
                                params: None,
                            },
                            &mut out_tcp,
                        );
                    }
                }
                self.window_infos_scratch = infos;
                if changed {
                    let _ = sess.core.send_control(
                        &HostMsg::Windows(lifted_wire_list(&sess.lifted)),
                        &mut out_tcp,
                    );
                }
            }

            // 5. Periodic 1 Hz telemetry, adaptive congestion bitrate control, & catalog menu refresh
            if now_ns.saturating_sub(sess.last_menu_status_ns) >= MENU_STATUS_INTERVAL_NS {
                sess.eyes.sample(now_ns);
                sess.displays.sample(now_ns);
                sess.last_menu_status_ns = now_ns;
                let sec = bitrate::Second {
                    frames: core::mem::take(&mut sess.sec_frames),
                    missed: core::mem::take(&mut sess.sec_missed),
                    sent: core::mem::take(&mut sess.sec_sent),
                    dropped: core::mem::take(&mut sess.sec_dropped),
                    network_ms: if sess.sec_network_ms_n > 0 {
                        core::mem::take(&mut sess.sec_network_ms_sum)
                            / f64::from(core::mem::take(&mut sess.sec_network_ms_n))
                    } else {
                        sess.sec_network_ms_sum = 0.0;
                        0.0
                    },
                };
                if vr_runtime::is_game_running()
                    && auto_bitrate
                    && let Some(ctrl) = sess.bitrate_ctrl.as_mut()
                    && let Some(change) = ctrl.tick(Some(sec))
                {
                    let target = ctrl.target();
                    if let Some(stream) = sess.stream.as_mut() {
                        stream.bitrate_bps = target;
                    }
                    vr_runtime::update_adaptive_bitrate(target);
                    kprintln!(
                        "[vr] adaptive bitrate -> {} Mbps ({change:?})",
                        target / 1_000_000
                    );
                }
                let status = build_menu_status_json(sess);
                let _ = sess
                    .core
                    .send_control(&HostMsg::MenuStatus(status), &mut out_tcp);
                if sess.desktop_grant_id.is_some() {
                    vr_menu::sync_audio_config_to_settings(
                        &crate::audio::config(),
                        &mut self.vr_settings,
                    );
                    let menu = build_unified_menu_json(
                        Some(sess),
                        &self.vr_settings,
                        &self.paired_keys,
                        &self.recommend,
                        &self.menu_log,
                        self.log_watching,
                        self.local_notice.as_deref(),
                    );
                    if menu != sess.last_menu_json {
                        assign_str_reusing_capacity(&mut sess.last_menu_json, &menu);
                        let _ = sess.core.send_control(&HostMsg::Menu(menu), &mut out_tcp);
                    }
                }
            }
            sess.transport
        };

        for &slot in &closed_slots[..closed_len] {
            self.begin_channel_close(1 + slot);
        }
        self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
        self.emit_udp_arena_to_peer(transport, &udp_arena, outbox);
        vr_runtime::recycle_audio_bufs(&mut outbound.audio);
        self.outbound_scratch = outbound;
        udp_arena.clear_bounded(256 * 1024, 512);
        self.udp_arena = udp_arena;
        self.reclaim_tcp_scratch(out_tcp);
    }

    fn poll_usb_transport(&mut self, now_ns: u64, outbox: &mut Ipv4Outbox) {
        let attached = net::usb::is_attached();
        if attached && self.usb_stack.is_none() {
            net::usb::set_host_active(true);
            let dev_mac = net::usb::device_mac();
            let stack = UsbIpv6Stack::new(dev_mac, CRANVR_PORT);
            let ip = stack.host_ip();
            kprintln!(
                "[vr] bare-metal USB 3.0 IPv6 link up ({:02x}{:02x}::{:02x}{:02x}:{:02x}{:02x}:{:02x}{:02x}:{:02x}{:02x})",
                ip[0],
                ip[1],
                ip[8],
                ip[9],
                ip[10],
                ip[11],
                ip[12],
                ip[13],
                ip[14],
                ip[15]
            );
            self.usb_stack = Some(stack);
        } else if !attached && self.usb_stack.is_some() {
            kprintln!("[vr] USB 3.0 CDC-NCM detached");
            self.usb_stack = None;
            if self
                .session
                .as_ref()
                .is_some_and(|s| s.transport.is_cable())
            {
                self.teardown_session("USB cable detached", now_ns, outbox);
            }
            return;
        }

        let mut events = core::mem::take(&mut self.usb_events_scratch);
        events.clear();
        if let Some(stack) = self.usb_stack.as_mut() {
            for _ in 0..128 {
                let Some(frame) = net::usb::host_recv() else {
                    break;
                };
                stack.handle_frame(&frame, now_ns);
            }
            stack.poll_timers(now_ns);
            while let Some(ev) = stack.pop_event() {
                events.push(ev);
            }
        }

        for ev in events.drain(..) {
            match ev {
                UsbIpv6Event::Udp {
                    src_ip,
                    src_mac,
                    src_port,
                    dst_port,
                    payload,
                } => {
                    if dst_port == CRANVR_PORT {
                        self.handle_discovery_udp_usb(src_ip, src_mac, src_port, &payload);
                    } else if dst_port == CRANVR_MEDIA_PORT {
                        self.feed_session_udp_usb(
                            src_ip, src_mac, src_port, payload, now_ns, outbox,
                        );
                    }
                }
                UsbIpv6Event::TcpAccepted {
                    conn_id,
                    peer_ip,
                    peer_mac,
                    ..
                } => {
                    self.accept_transport_conn(
                        PeerTransport::UsbIpv6 {
                            conn_id,
                            peer_ip,
                            peer_mac,
                            udp_port: None,
                        },
                        now_ns,
                        outbox,
                    );
                }
                UsbIpv6Event::TcpData { conn_id, data } => {
                    self.feed_session_tcp(|tr| tr.matches_usb_conn(conn_id), &data, now_ns, outbox);
                }
                UsbIpv6Event::TcpClosed { conn_id } => {
                    if self
                        .session
                        .as_ref()
                        .is_some_and(|s| s.transport.matches_usb_conn(conn_id))
                    {
                        self.teardown_session("USB TCP closed", now_ns, outbox);
                    }
                }
            }
        }
        if events.capacity() > 128 {
            events.shrink_to(128);
        }
        self.usb_events_scratch = events;

        self.flush_usb_tx();
    }

    fn flush_usb_tx(&mut self) {
        if let Some(stack) = self.usb_stack.as_mut() {
            net::usb::flush_tx(stack);
        }
    }
}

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

// ============================================================================
// Pure Helpers: Scaling, Menu, Window Geometry & Key Mapping
// ============================================================================

fn tracked_window_flags(windows: &[TrackedWindow], window_id: u32) -> (bool, bool) {
    windows
        .iter()
        .find(|w| w.window_id == window_id)
        .map_or((false, false), |w| {
            (
                matches!(
                    w.identity,
                    cranos_runtime::host_desktop::WindowIdentity::HostWindow(_)
                ),
                w.isolated_surface,
            )
        })
}

fn target_desktop_dims(src_w: u32, src_h: u32, max_width: u32) -> (u32, u32) {
    let base_w = src_w.max(64) & !1;
    let base_h = src_h.max(64) & !1;
    if max_width == 0 || max_width >= base_w {
        return (base_w, base_h);
    }
    let w = max_width.clamp(64, base_w) & !1;
    let h = (((u64::from(w) * u64::from(base_h)) / u64::from(base_w.max(1))) as u32)
        .clamp(64, base_h)
        & !1;
    (w, h)
}

fn downsample_32bpp(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    src_stride: usize,
    dst_w: u32,
    dst_h: u32,
    dst: &mut Vec<u8>,
) {
    downsample_32bpp_into(src, src_w, src_h, src_stride, dst_w, dst_h, dst);
}

fn primary_display_rect(state: &DesktopStateView) -> DisplayRect {
    DisplayRect {
        stream: DESKTOP_STREAM,
        display_id: 0,
        bounds: CoreRect {
            x: 0.0,
            y: 0.0,
            w: f64::from(state.width.max(1)),
            h: f64::from(state.height.max(1)),
        },
        pixels: [state.width.max(2), state.height.max(2)],
    }
}

fn recommend_preset_view(p: &cranvr_host_core::recommend::Preset) -> VrRecommendPresetView<'_> {
    VrRecommendPresetView {
        title: p.title,
        summary: &p.summary,
        fps: p.settings.fps,
        stream_codec: p.settings.stream_codec.name(),
        foveation_level: p.settings.foveation_level.name(),
        mbps: p.settings.mbps,
        ten_bit: p.settings.ten_bit,
        game_scale: p.settings.game_scale,
        game_msaa_limit: p.settings.game_msaa_limit,
    }
}

fn recommend_state_view(state: &RecommendState) -> VrRecommendStateView<'_> {
    match state {
        RecommendState::Idle => VrRecommendStateView::Idle,
        RecommendState::Running => VrRecommendStateView::Running,
        RecommendState::Failed(msg) => VrRecommendStateView::Failed(msg.as_str()),
        RecommendState::Ready(rec) => VrRecommendStateView::Ready {
            measurements: rec.measurements.as_str(),
            reaction: recommend_preset_view(&rec.reaction),
            clarity: recommend_preset_view(&rec.clarity),
        },
    }
}

fn populate_window_infos_into(windows: &[TrackedWindow], out: &mut Vec<WindowInfo>) {
    if out.len() < windows.len() {
        out.resize_with(windows.len(), || WindowInfo {
            id: 0,
            pid: 1,
            layer: 0,
            alpha: 1.0,
            bounds: CoreRect {
                x: 0.0,
                y: 0.0,
                w: 0.0,
                h: 0.0,
            },
            title: String::with_capacity(64),
        });
    } else if out.len() > windows.len() {
        out.truncate(windows.len());
    }
    for (dst, w) in out.iter_mut().zip(windows.iter()) {
        dst.id = w.window_id;
        dst.pid = 1;
        dst.layer = 0;
        dst.alpha = 1.0;
        dst.bounds = CoreRect {
            x: f64::from(w.bounds.x),
            y: f64::from(w.bounds.y),
            w: f64::from(w.bounds.width),
            h: f64::from(w.bounds.height),
        };
        write_vr_window_title_into(&mut dst.title, Some(&w.title), Some(&w.owner), w.window_id);
    }
}

fn lifted_wire_list(entries: &[LiftedEntry]) -> Vec<LiftedWindow> {
    entries
        .iter()
        .map(|e| LiftedWindow {
            window_id: e.window_id,
            parent_stream: DESKTOP_STREAM,
            crop_stream: window_stream(e.slot as u8),
            title: e.title.clone(),
            bounds_uv: e.bounds_uv,
            size_px: e.size_px,
            points: e.points,
        })
        .collect()
}

fn build_menu_status_json(sess: &ActiveSession) -> String {
    let rt = vr_runtime::summary();
    let video = sess.video(rt.game_runs);
    let refresh = sess.stream.as_ref().map_or(90.0, |s| s.refresh_hz);
    let mbps_set = sess
        .stream
        .as_ref()
        .map(|s| (s.bitrate_bps as f32) / 1_000_000.0);
    let mut out = String::with_capacity(192);
    write_menu_status_json(
        &mut out,
        &MenuStatusFields {
            refresh,
            fps: video.fps,
            game_fps: if rt.game_runs {
                sess.eyes.input_fps
            } else {
                0.0
            },
            latency_ms: if rt.game_runs {
                sess.timing.mean_pose_to_display_ms()
            } else {
                None
            },
            mbps: video.mbps,
            mbps_set,
            game: rt.game_name.as_deref(),
        },
    );
    out
}

fn detected_gpu_name() -> String {
    for dev in crate::pci::devices() {
        if dev.class == 0x03
            && (dev.subclass == 0x00 || dev.subclass == 0x02)
            && dev.vendor == 0x10de
        {
            return match dev.device {
                0x1f14 | 0x1f10 | 0x1f11 | 0x1f15 => {
                    String::from("NVIDIA GeForce RTX 2070 (NVENC)")
                }
                0x1f02 | 0x1f07 => String::from("NVIDIA GeForce RTX 2070 Desktop (NVENC)"),
                0x1e82 | 0x1e87 | 0x1e90 => String::from("NVIDIA GeForce RTX 2080 (NVENC)"),
                id => {
                    let mut out = String::with_capacity(32);
                    write_vr_nvidia_nvenc_name_into(&mut out, dev.vendor, id);
                    out
                }
            };
        }
    }
    String::from("NVIDIA RTX NVENC (CranOS)")
}

fn session_menu_view(sess: Option<&ActiveSession>) -> SessionMenuView<'_> {
    match sess {
        Some(s) => {
            let connected = s.core.is_running();
            let is_cable = s.transport.is_cable() || s.caps.as_ref().is_some_and(|c| c.cable);
            let codec = s.stream.as_ref().map(|p| match p.codec {
                Codec::Hevc => cranvr_common::codec::StreamCodec::Hevc,
                Codec::Eac => cranvr_common::codec::StreamCodec::Eac,
                Codec::H264 | Codec::Av1 => cranvr_common::codec::StreamCodec::Auto,
            });
            let mut lifted_window_ids = [0u32; 4];
            let mut lifted_window_count = 0usize;
            for l in &s.lifted {
                if lifted_window_count < lifted_window_ids.len() {
                    lifted_window_ids[lifted_window_count] = l.window_id;
                    lifted_window_count += 1;
                }
            }
            SessionMenuView {
                connected,
                is_cable,
                codec,
                headset_name: s.caps.as_ref().map(|c| c.name.as_str()),
                link_kbps: (connected && is_cable).then_some(5_000_000),
                desktop_enabled: Some(s.desktop_wish.enabled),
                lifted_window_ids,
                lifted_window_count,
                recording_running: s.recording_state.running,
                pending_approval: s
                    .pending_approval
                    .as_ref()
                    .map(|p| (p.caps.name.clone(), format_code(p.code))),
            }
        }
        None => SessionMenuView {
            connected: false,
            is_cable: false,
            codec: None,
            headset_name: None,
            link_kbps: None,
            desktop_enabled: None,
            lifted_window_ids: [0u32; 4],
            lifted_window_count: 0,
            recording_running: false,
            pending_approval: None,
        },
    }
}

fn build_unified_model(
    sess: Option<&ActiveSession>,
    paired_keys: &[[u8; KEY_LEN]],
    recommend: &RecommendState,
    menu_log: &VecDeque<String>,
    log_watching: bool,
) -> AppModel {
    let view = session_menu_view(sess);
    vr_menu::build_app_model(&view, paired_keys, recommend, menu_log, log_watching)
}

fn build_unified_menu_json(
    sess: Option<&ActiveSession>,
    vr_settings: &AppSettings,
    paired_keys: &[[u8; KEY_LEN]],
    recommend: &RecommendState,
    menu_log: &VecDeque<String>,
    log_watching: bool,
    local_notice: Option<&str>,
) -> String {
    let view = session_menu_view(sess);
    let model = vr_menu::build_app_model(&view, paired_keys, recommend, menu_log, log_watching);
    let notice = sess.and_then(|s| s.menu_notice.as_deref()).or(local_notice);
    vr_menu::build_menu_json(vr_settings, &model, view.pending_approval.as_ref(), notice)
}

fn negotiate_stream(
    prefs: StreamPreferences,
    caps: &ClientCaps,
    is_cable: bool,
) -> Result<StreamParams, RejectReason> {
    let target_eye_width = prefs.target_eye_width(caps.eye_size);
    let [c0, c1] = prefs.codec_priority();
    let wishes = HostWishes {
        eye_width: target_eye_width,
        eye_width_unfoveated: target_eye_width,
        refresh_hz: prefs.refresh_hz as f32,
        bitrate_bps: prefs.effective_bitrate_bps(is_cable),
        codecs: vec![bus_codec_to_wire(c0), bus_codec_to_wire(c1)],
        foveation: None,
        full_range: true,
        slices: 1,
    };
    let mut stream = negotiate(&wishes, caps)?;
    if !cranos_runtime::vr_bus::is_valid_nvenc_eye_size(stream.eye_size) {
        let mut msg = String::with_capacity(80);
        append_vr_unsupported_eye_size_into(&mut msg, stream.eye_size[0], stream.eye_size[1]);
        return Err(RejectReason::Other(msg));
    }
    // `cranos-gpu-service` NVENC encodes upright BGRA eye surfaces; never claim flipped Y.
    stream.flip_y = false;
    stream.audio = Some(AudioFormat::HOST_CAPTURE);
    Ok(stream)
}

fn stream_params_view(p: &StreamParams) -> VrStreamParamsView<'static> {
    VrStreamParamsView {
        eye_size: p.eye_size,
        refresh_hz: p.refresh_hz,
        bitrate_mbps: p.bitrate_bps / 1_000_000,
        codec: wire_codec_name(p.codec),
        flip_y: p.flip_y,
    }
}

fn timing_view(s: &ActiveSession) -> VrTimingView {
    VrTimingView {
        samples: s.timing.samples(),
        horizon_ms: s.game_horizon.median_seconds().map(|h| h * 1000.0),
        decode_ms_mean: s.timing.mean_decode_ms(),
        pose_to_decode_ms_mean: s.timing.mean_pose_to_decode_ms(),
        pose_to_display_ms_mean: s.timing.mean_pose_to_display_ms(),
        pose_to_display_ms_min: s.timing.min_pose_to_display_ms(),
        pose_to_display_ms_max: s.timing.max_pose_to_display_ms(),
    }
}

fn predict_hand(
    predictor: &mut GamePredictor,
    hand: usize,
    display_time: u64,
    horizon_s: f32,
    grip_slot: &mut Option<Motion>,
    aim_slot: &mut Option<Motion>,
) {
    if let Some(grip) = *grip_slot {
        let grip_p = motion_to_pose(&grip);
        let aim_p = aim_slot.as_ref().map(motion_to_pose);
        let (gp, ap) =
            predictor.predict_controller(hand, display_time, &grip_p, aim_p.as_ref(), horizon_s);
        *grip_slot = Some(pose_to_motion(gp));
        *aim_slot = ap.map(pose_to_motion);
    } else {
        predictor.reset_hand(hand);
    }
}

fn bus_codec_to_wire(c: BusCodec) -> Codec {
    match c {
        BusCodec::Hevc => Codec::Hevc,
        BusCodec::H264 => Codec::H264,
    }
}

fn wire_codec_name(c: Codec) -> &'static str {
    match c {
        Codec::Hevc => "hevc",
        Codec::H264 => "h264",
        _ => "hevc",
    }
}

fn motion_to_pose(m: &Motion) -> MotionPose {
    MotionPose {
        orientation: m.pose.orientation,
        position: m.pose.position,
        linear_velocity: m.linear_velocity,
        angular_velocity: m.angular_velocity,
    }
}

fn pose_to_motion(m: MotionPose) -> Motion {
    Motion {
        pose: Pose {
            orientation: m.orientation,
            position: m.position,
        },
        linear_velocity: m.linear_velocity,
        angular_velocity: m.angular_velocity,
    }
}

fn wire_motion_to_core(m: &Motion) -> DeviceMotion {
    DeviceMotion {
        pose: CorePose {
            orientation: Quat::from_array(m.pose.orientation).normalize(),
            position: Vec3::from_array(m.pose.position),
        },
        linear_velocity: Vec3::from_array(m.linear_velocity),
        angular_velocity: Vec3::from_array(m.angular_velocity),
    }
}

fn core_motion_to_wire(m: &DeviceMotion) -> Motion {
    Motion {
        pose: Pose {
            orientation: m.pose.orientation.to_array(),
            position: m.pose.position.to_array(),
        },
        linear_velocity: m.linear_velocity.to_array(),
        angular_velocity: m.angular_velocity.to_array(),
    }
}

fn modifiers_to_u8(m: KeyModifiers) -> u8 {
    let mut bits = 0u8;
    if m.shift {
        bits |= MOD_SHIFT;
    }
    if m.control {
        bits |= MOD_CTRL;
    }
    if m.option {
        bits |= MOD_ALT;
    }
    if m.command {
        bits |= MOD_META;
    }
    bits
}

fn keycode_to_u16(code: KeyCode) -> u16 {
    match code {
        KeyCode::A => 0,
        KeyCode::B => 1,
        KeyCode::C => 2,
        KeyCode::D => 3,
        KeyCode::E => 4,
        KeyCode::F => 5,
        KeyCode::G => 6,
        KeyCode::H => 7,
        KeyCode::I => 8,
        KeyCode::J => 9,
        KeyCode::K => 10,
        KeyCode::L => 11,
        KeyCode::M => 12,
        KeyCode::N => 13,
        KeyCode::O => 14,
        KeyCode::P => 15,
        KeyCode::Q => 16,
        KeyCode::R => 17,
        KeyCode::S => 18,
        KeyCode::T => 19,
        KeyCode::U => 20,
        KeyCode::V => 21,
        KeyCode::W => 22,
        KeyCode::X => 23,
        KeyCode::Y => 24,
        KeyCode::Z => 25,
        KeyCode::Digit0 => 26,
        KeyCode::Digit1 => 27,
        KeyCode::Digit2 => 28,
        KeyCode::Digit3 => 29,
        KeyCode::Digit4 => 30,
        KeyCode::Digit5 => 31,
        KeyCode::Digit6 => 32,
        KeyCode::Digit7 => 33,
        KeyCode::Digit8 => 34,
        KeyCode::Digit9 => 35,
        KeyCode::Return => 36,
        KeyCode::Tab => 37,
        KeyCode::Space => 38,
        KeyCode::Backspace => 39,
        KeyCode::Delete => 40,
        KeyCode::Escape => 41,
        KeyCode::Left => 42,
        KeyCode::Right => 43,
        KeyCode::Up => 44,
        KeyCode::Down => 45,
        KeyCode::Home => 46,
        KeyCode::End => 47,
        KeyCode::PageUp => 48,
        KeyCode::PageDown => 49,
        KeyCode::Minus => 50,
        KeyCode::Equal => 51,
        KeyCode::LeftBracket => 52,
        KeyCode::RightBracket => 53,
        KeyCode::Backslash => 54,
        KeyCode::Semicolon => 55,
        KeyCode::Quote => 56,
        KeyCode::Grave => 57,
        KeyCode::Comma => 58,
        KeyCode::Period => 59,
        KeyCode::Slash => 60,
        KeyCode::F1 => 61,
        KeyCode::F2 => 62,
        KeyCode::F3 => 63,
        KeyCode::F4 => 64,
        KeyCode::F5 => 65,
        KeyCode::F6 => 66,
        KeyCode::F7 => 67,
        KeyCode::F8 => 68,
        KeyCode::F9 => 69,
        KeyCode::F10 => 70,
        KeyCode::F11 => 71,
        KeyCode::F12 => 72,
    }
}
