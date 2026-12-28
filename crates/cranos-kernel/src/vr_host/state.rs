use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;

use cranos_runtime::gpu_service::HOST_NVENC_CHANNELS;
use cranos_runtime::host_desktop::DesktopPixelFormat;
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::{
    assign_str_reusing_capacity, write_vr_ready_log_into,
};
use cranos_runtime::usb_ipv6::{UsbIpv6Event, UsbIpv6Stack};
use cranos_runtime::video_meter::VideoMeter;
use cranos_runtime::vr_host_hotpath::{ByteBufPool, UdpPacketArena};
use cranos_runtime::vr_presentation::{
    FrameTimingStats, GameHorizon, GamePredictor, StreamPreferences,
};
use cranvr_host_core::app_model::AppSettings;
use cranvr_host_core::bitrate;
use cranvr_host_core::game_pace::GamePacer;
use cranvr_host_core::ltr::LtrTracker;
use cranvr_host_core::recommend::{BenchmarkReport, RecommendState};
use cranvr_host_core::{CaptureSource, WindowInfo};
use cranvr_proto::fec::ParityController;
use cranvr_proto::identity::{Identity, KEY_LEN, fingerprint};
use cranvr_proto::media::FrameMeta;
use cranvr_proto::message::{
    ClientCaps, DESKTOP_STREAM, DesktopWish, Recording, Screenshot, StreamParams,
};
use cranvr_proto::session::HostSessionCore;
use cranvr_proto::wire::{Codec, Pose, Rect};

use crate::desktop_bridge::{self};
use crate::gpu_bridge::{self, HostVrServiceLease};
use crate::net::{self, CRANVR_MEDIA_PORT, IfaceId, LinkKind, UdpDatagram, VrNetEvent};
use crate::vr_bench::RecommendBench;
use crate::vr_captures::{
    self, ActiveMp4Recording, BareMetalClientCaptureReceiver, ParameterSets, RecordingTarget, Then,
};
use crate::vr_menu::{self};
use crate::{cpu, fb, kprintln, vr_runtime};

pub(super) const HOST_DISPLAY_NAME: &str = "CranOS";
pub(super) const SAVES_SCREENSHOT: &str = "Saving the screenshot...";
pub(super) const SAVES_RECORDING: &str = "Saving the recording...";
pub(super) const MAX_LIFTED_SLOTS: usize = 3; // Channels 1, 2, 3 (ch 3 yields to crop recorder when active)
pub(super) const CROP_RECORDER_CHANNEL: usize = 3;
pub(super) const CROP_RECORDER_STREAM: u8 = 255;
pub(super) const APPROVAL_TIMEOUT_NS: u64 = 180_000_000_000;
pub(super) const LEASE_RETRY_BACKOFF_NS: u64 = 3_000_000_000;
pub(super) const CURSOR_HEARTBEAT_NS: u64 = 100_000_000;
pub(super) const WINDOW_SYNC_INTERVAL_NS: u64 = 200_000_000;
pub(super) const MENU_STATUS_INTERVAL_NS: u64 = 1_000_000_000;
pub(super) const HYBRID_TCP_SHARD_LEN: usize = 16_384;
pub(super) const DESKTOP_BITRATE_BPS: u64 = 30_000_000;
pub(super) const WINDOW_BITRATE_BPS: u64 = 16_000_000;
pub(super) const CROP_BITRATE_BPS: u64 = 20_000_000;

pub(super) enum Ipv4Outbound {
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

pub(super) struct Ipv4Outbox {
    pub(super) items: Vec<Ipv4Outbound>,
    pub(super) pkt_pool: ByteBufPool,
    pub(super) batch_pool: Vec<Vec<Vec<u8>>>,
}

impl Ipv4Outbox {
    pub(super) const fn new() -> Self {
        Self {
            items: Vec::new(),
            pkt_pool: ByteBufPool::new(128, 16_384),
            batch_pool: Vec::new(),
        }
    }

    pub(super) fn push_tcp_slice(&mut self, conn_id: u32, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        let buf = self.pkt_pool.take_copy(data);
        self.items
            .push(Ipv4Outbound::TcpSend { conn_id, data: buf });
    }

    pub(super) fn push_tcp_close(&mut self, conn_id: u32) {
        self.items.push(Ipv4Outbound::TcpClose { conn_id });
    }

    pub(super) fn push_udp_owned(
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

    pub(super) fn push_udp_arena(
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

pub(super) struct PollIoScratch {
    pub(super) ipv4_disc_udp: Vec<UdpDatagram>,
    pub(super) ipv4_media_udp: Vec<UdpDatagram>,
    pub(super) ipv4_events: Vec<VrNetEvent>,
    pub(super) outbox: Ipv4Outbox,
}

impl PollIoScratch {
    pub(super) const fn new() -> Self {
        Self {
            ipv4_disc_udp: Vec::new(),
            ipv4_media_udp: Vec::new(),
            ipv4_events: Vec::new(),
            outbox: Ipv4Outbox::new(),
        }
    }

    pub(super) fn clear_bounded(&mut self) {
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
pub(super) enum PeerTransport {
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
    pub(super) fn is_cable(self) -> bool {
        matches!(self, Self::UsbIpv6 { .. })
    }

    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Ipv4 { link_kind, .. } => link_kind.as_str(),
            Self::UsbIpv6 { .. } => "usb-ipv6",
        }
    }

    pub(super) fn matches_ipv4_conn(self, conn_id: u32) -> bool {
        matches!(self, Self::Ipv4 { conn_id: c, .. } if c == conn_id)
    }

    pub(super) fn matches_usb_conn(self, conn_id: u32) -> bool {
        matches!(self, Self::UsbIpv6 { conn_id: c, .. } if c == conn_id)
    }
}

pub(super) struct PendingApproval {
    pub(super) client_key: [u8; KEY_LEN],
    pub(super) code: u32,
    pub(super) caps: ClientCaps,
    pub(super) requested_ns: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ChannelConfig {
    pub(super) stream: u8,
    pub(super) window_id: Option<u32>,
    pub(super) crop_px: Option<[u32; 4]>,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) points: [u32; 2],
    pub(super) fps: u32,
    pub(super) bitrate_bps: u32,
    pub(super) codec: Codec,
    pub(super) pixel_format: DesktopPixelFormat,
}

impl ChannelConfig {
    pub(super) fn is_crop_recorder(self) -> bool {
        self.stream == CROP_RECORDER_STREAM
    }

    pub(super) fn nvenc_codec_u32(self) -> u32 {
        match self.codec {
            Codec::Hevc => 0,
            _ => 1,
        }
    }

    pub(super) fn nvenc_format_u32(self) -> u32 {
        match self.pixel_format {
            DesktopPixelFormat::Bgrx8 => 0,
            DesktopPixelFormat::Rgbx8 => 1,
        }
    }
}

pub(super) enum ChannelPhase {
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
    pub(super) fn is_idle(&self) -> bool {
        matches!(self, Self::Idle)
    }

    pub(super) fn is_closing(&self) -> bool {
        matches!(self, Self::Closing { .. })
    }

    pub(super) fn config(&self) -> Option<ChannelConfig> {
        match self {
            Self::InitPending { cfg } | Self::AllocSlot { cfg, .. } | Self::Ready { cfg, .. } => {
                Some(*cfg)
            }
            Self::Idle | Self::Closing { .. } => None,
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct LiftedEntry {
    pub(super) slot: usize, // 0..MAX_LIFTED_SLOTS -> channel = 1 + slot, stream = WINDOW_STREAM + slot
    pub(super) window_id: u32,
    pub(super) layout_gen: u64,
    pub(super) is_host_window: bool,
    pub(super) isolated_surface: bool,
    pub(super) title: String,
    pub(super) bounds_uv: [f32; 4],
    pub(super) size_px: [u32; 2],
    pub(super) points: [u32; 2],
    pub(super) wish: Option<DesktopWish>,
}

pub(super) struct ActiveSession {
    pub(super) transport: PeerTransport,
    pub(super) core: HostSessionCore,
    pub(super) tcp_failed: bool,
    pub(super) caps: Option<ClientCaps>,
    pub(super) stream: Option<StreamParams>,
    pub(super) pending_approval: Option<PendingApproval>,
    pub(super) parity: ParityController,
    pub(super) desktop_grant_id: Option<u64>,
    pub(super) desktop_wish: DesktopWish,
    pub(super) lifted: Vec<LiftedEntry>,
    pub(super) frame_meta_scratch: FrameMeta,
    pub(super) last_mouse_seq: [Option<u32>; 16],
    pub(super) last_cursor_seq: u64,
    pub(super) last_cursor_tx_ns: u64,
    pub(super) cursor_out_seq: u32,
    pub(super) last_window_sync_ns: u64,
    pub(super) last_menu_status_ns: u64,
    pub(super) last_menu_json: String,
    pub(super) menu_notice: Option<String>,
    pub(super) capture_source: CaptureSource,
    pub(super) sync_headset_captures: bool,
    pub(super) screen_share_recording: bool,
    pub(super) screen_share_capturing: bool,
    pub(super) recording_state: Recording,
    pub(super) screenshot_state: Screenshot,
    pub(super) active_recording: Option<ActiveMp4Recording>,
    pub(super) eye_config_bytes: Vec<u8>,
    pub(super) client_capture_rx: BareMetalClientCaptureReceiver,
    pub(super) displays: VideoMeter,
    pub(super) eyes: VideoMeter,
    pub(super) timing: FrameTimingStats,
    pub(super) game_horizon: GameHorizon,
    pub(super) game_predictor: GamePredictor,
    // Shared macOS/CranOS SOTA streaming controllers from `cranvr-host-core`.
    pub(super) bitrate_ctrl: Option<bitrate::Control>,
    pub(super) game_pacer: GamePacer,
    pub(super) ltr: LtrTracker,
    pub(super) latest_hands: Option<(u64, cranvr_proto::tracking::Hands)>,
    pub(super) sec_frames: u32,
    pub(super) sec_missed: u32,
    pub(super) sec_sent: u32,
    pub(super) sec_dropped: u32,
    pub(super) sec_network_ms_sum: f64,
    pub(super) sec_network_ms_n: u32,
    pub(super) paced_drops: u64,
    pub(super) ltr_refreshes_total: u64,
    pub(super) idr_recoveries_total: u64,
    pub(super) hand_fallback_frames: u64,
    pub(super) last_raw_floor_y: Option<f32>,
    pub(super) discovery_replies_session: u64,
}

impl ActiveSession {
    pub(super) fn new(transport: PeerTransport, identity: Identity) -> Self {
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

    pub(super) fn video(&self, game_runs: bool) -> &VideoMeter {
        if game_runs {
            &self.eyes
        } else {
            &self.displays
        }
    }

    pub(super) fn frames_sent(&self) -> u64 {
        self.displays.frames.saturating_add(self.eyes.frames)
    }

    pub(super) fn set_recording_note(&mut self, running: bool, note: Option<String>) {
        self.recording_state.running = running;
        self.recording_state.blocked = None;
        if let Some(text) = note {
            self.recording_state.note = Some(text);
            self.recording_state.note_id = self.recording_state.note_id.wrapping_add(1).max(1);
        }
    }

    pub(super) fn set_recording_note_str(&mut self, running: bool, note: &str) {
        self.recording_state.running = running;
        self.recording_state.blocked = None;
        assign_str_reusing_capacity(
            self.recording_state.note.get_or_insert_with(String::new),
            note,
        );
        self.recording_state.note_id = self.recording_state.note_id.wrapping_add(1).max(1);
    }

    pub(super) fn set_screenshot_note(&mut self, capturing: bool, note: Option<String>) {
        self.screenshot_state.capturing = capturing;
        self.screenshot_state.blocked = None;
        if let Some(text) = note {
            self.screenshot_state.note = Some(text);
            self.screenshot_state.note_id = self.screenshot_state.note_id.wrapping_add(1).max(1);
        }
    }

    pub(super) fn set_screenshot_note_str(&mut self, capturing: bool, note: &str) {
        self.screenshot_state.capturing = capturing;
        self.screenshot_state.blocked = None;
        assign_str_reusing_capacity(
            self.screenshot_state.note.get_or_insert_with(String::new),
            note,
        );
        self.screenshot_state.note_id = self.screenshot_state.note_id.wrapping_add(1).max(1);
    }

    pub(super) fn preferred_video_codec(&self) -> Codec {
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

pub(super) type LeaseFuture =
    Pin<Box<dyn Future<Output = Result<HostVrServiceLease, String>> + Send>>;

pub(super) struct VrHostState {
    pub(super) initialized: bool,
    pub(super) identity: Option<Identity>,
    pub(super) paired_keys: Vec<[u8; KEY_LEN]>,
    pub(super) usb_stack: Option<UsbIpv6Stack>,
    pub(super) usb_udp_attempted: u64,
    pub(super) usb_udp_rejected: u64,
    pub(super) usb_tcp_rejected: u64,
    pub(super) ipv4_tcp_rejected: u64,
    pub(super) session: Option<ActiveSession>,

    // On-demand stateless GPU-service NVENC co-processor lease + 4 independent channels.
    pub(super) lease: Option<HostVrServiceLease>,
    pub(super) lease_acquiring: Option<LeaseFuture>,
    pub(super) lease_retry_after_ns: u64,
    pub(super) lease_idle_since_ns: Option<u64>,
    pub(super) lease_error: Option<String>,
    pub(super) channels: [ChannelPhase; HOST_NVENC_CHANNELS],
    pub(super) channel_retry_after_ns: [u64; HOST_NVENC_CHANNELS],
    // When the desktop NVENC channel has been idle for 5 s, shut down its CUDA/NVENC
    // session so the RTX GPU drops to P8 (~15 W) instead of staying locked in P2/P0;
    // reopen immediately whenever `fb::content_seq()` advances or a keyframe is requested.
    pub(super) desktop_idle_slept_seq: u64,

    // Persistent reusable pixel, NAL, transport, and outbound scratch buffers (zero steady-state
    // frame/packet heap allocations).
    pub(super) capture_scratch: Vec<u8>,
    pub(super) scale_scratch: Vec<u8>,
    pub(super) nal_scratch: Vec<u8>,
    pub(super) cached_params_scratch: Vec<u8>,
    pub(super) tcp_scratch: Vec<u8>,
    pub(super) udp_arena: UdpPacketArena,
    pub(super) usb_events_scratch: Vec<UsbIpv6Event>,
    pub(super) outbound_scratch: vr_runtime::VrOutboundBatch,
    pub(super) window_infos_scratch: Vec<WindowInfo>,

    // Diagnostic counters, unified `cranvr-host-core` settings, and RTX NVENC benchmark state.
    pub(super) stream_prefs: StreamPreferences,
    pub(super) active_game_prefs: Option<StreamPreferences>,
    pub(super) last_game_running: bool,
    pub(super) vr_settings: AppSettings,
    pub(super) recommend: RecommendState,
    pub(super) recommend_bench: Option<RecommendBench>,
    pub(super) last_bench_report: Option<BenchmarkReport>,
    pub(super) menu_log: VecDeque<String>,
    pub(super) log_watching: bool,
    pub(super) local_notice: Option<String>,
    pub(super) open_game_options: Option<String>,
    pub(super) discovery_replies: u64,
    pub(super) sessions_accepted: u64,
}

impl VrHostState {
    pub(super) fn new() -> Self {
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

    pub(super) fn ensure_init(&mut self) {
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

    pub(super) fn reclaim_tcp_scratch(&mut self, mut out_tcp: Vec<u8>) {
        out_tcp.clear();
        if out_tcp.capacity() > 64 * 1024 {
            out_tcp.shrink_to(64 * 1024);
        }
        self.tcp_scratch = out_tcp;
    }

    pub(super) fn push_menu_log(&mut self, line: String) {
        if self.menu_log.len() >= 32 {
            self.menu_log.pop_front();
        }
        self.menu_log.push_back(line);
    }

    pub(super) fn identity_clone(&self) -> Identity {
        self.identity.clone().expect("vr_host initialized")
    }

    pub(super) fn fingerprint(&self) -> [u8; 8] {
        fingerprint(
            &self
                .identity
                .as_ref()
                .expect("vr_host initialized")
                .public_key(),
        )
    }

    pub(super) fn any_channel_active(&self) -> bool {
        self.channels.iter().any(|c| !c.is_idle())
    }

    pub(super) fn effective_stream_prefs(&self) -> StreamPreferences {
        self.active_game_prefs.unwrap_or(self.stream_prefs)
    }

    pub(super) fn sync_game_exit_override(&mut self) {
        let running = vr_runtime::is_game_running();
        if self.last_game_running && !running && self.active_game_prefs.is_some() {
            self.active_game_prefs = None;
            let _ = self.apply_stream_prefs();
        }
        self.last_game_running = running;
    }

    pub(super) fn has_active_nvenc_work(&self) -> bool {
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

    pub(super) fn any_nvenc_demand(&self) -> bool {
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

    pub(super) fn emit_tcp_slice_to_peer(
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

    pub(super) fn close_peer(
        &mut self,
        transport: PeerTransport,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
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

    pub(super) fn send_usb_udp(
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

    pub(super) fn emit_udp_arena_to_peer(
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

    pub(super) fn teardown_session(&mut self, reason: &str, now_ns: u64, outbox: &mut Ipv4Outbox) {
        if let Some(mut sess) = self.session.take() {
            kprintln!(
                "[vr] session closed ({}, reason={}, frames={})",
                sess.transport.label(),
                reason,
                sess.frames_sent()
            );
            if let Some(rec) = sess.active_recording.take() {
                match rec.finish_and_store(Then::Toast("Saved recording")) {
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

    pub(super) fn begin_channel_close(&mut self, ch: usize) {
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

    pub(super) fn drive_channel_close(&mut self, ch: usize) {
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
}
