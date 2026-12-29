use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::kernel_vr_drv_build_desk_hotpath::assign_str_reusing_capacity;
use cranos_runtime::video_meter::VideoMeter;
use cranos_runtime::vr_presentation::{FrameTimingStats, GameHorizon, GamePredictor};
use cranvr_host_core::CaptureSource;
use cranvr_host_core::bitrate;
use cranvr_host_core::game_pace::GamePacer;
use cranvr_host_core::ltr::LtrTracker;
use cranvr_proto::fec::ParityController;
use cranvr_proto::identity::{Identity, KEY_LEN};
use cranvr_proto::media::FrameMeta;
use cranvr_proto::message::{
    ClientCaps, DESKTOP_STREAM, DesktopWish, Recording, Screenshot, StreamParams,
};
use cranvr_proto::session::HostSessionCore;
use cranvr_proto::wire::{Codec, Pose, Rect};

use crate::cpu;
use crate::vr_captures::{ActiveMp4Recording, BareMetalClientCaptureReceiver};

use super::channels::LiftedEntry;
use super::outbox::PeerTransport;

pub(in crate::vr_host) const HOST_DISPLAY_NAME: &str = "CranOS";
pub(in crate::vr_host) const SAVES_SCREENSHOT: &str = "Saving the screenshot...";
pub(in crate::vr_host) const SAVES_RECORDING: &str = "Saving the recording...";
pub(in crate::vr_host) const APPROVAL_TIMEOUT_NS: u64 = 180_000_000_000;
pub(in crate::vr_host) const CURSOR_HEARTBEAT_NS: u64 = 100_000_000;
pub(in crate::vr_host) const WINDOW_SYNC_INTERVAL_NS: u64 = 200_000_000;
pub(in crate::vr_host) const MENU_STATUS_INTERVAL_NS: u64 = 1_000_000_000;
pub(in crate::vr_host) const HYBRID_TCP_SHARD_LEN: usize = 16_384;

pub(in crate::vr_host) struct PendingApproval {
    pub(in crate::vr_host) client_key: [u8; KEY_LEN],
    pub(in crate::vr_host) code: u32,
    pub(in crate::vr_host) caps: ClientCaps,
    pub(in crate::vr_host) requested_ns: u64,
}

pub(in crate::vr_host) struct ActiveSession {
    pub(in crate::vr_host) transport: PeerTransport,
    pub(in crate::vr_host) core: HostSessionCore,
    pub(in crate::vr_host) tcp_failed: bool,
    pub(in crate::vr_host) caps: Option<ClientCaps>,
    pub(in crate::vr_host) stream: Option<StreamParams>,
    pub(in crate::vr_host) pending_approval: Option<PendingApproval>,
    pub(in crate::vr_host) parity: ParityController,
    pub(in crate::vr_host) desktop_grant_id: Option<u64>,
    pub(in crate::vr_host) desktop_wish: DesktopWish,
    pub(in crate::vr_host) lifted: Vec<LiftedEntry>,
    pub(in crate::vr_host) frame_meta_scratch: FrameMeta,
    pub(in crate::vr_host) last_mouse_seq: [Option<u32>; 16],
    pub(in crate::vr_host) last_cursor_seq: u64,
    pub(in crate::vr_host) last_cursor_tx_ns: u64,
    pub(in crate::vr_host) cursor_out_seq: u32,
    pub(in crate::vr_host) last_window_sync_ns: u64,
    pub(in crate::vr_host) last_menu_status_ns: u64,
    pub(in crate::vr_host) last_menu_json: String,
    pub(in crate::vr_host) menu_notice: Option<String>,
    pub(in crate::vr_host) capture_source: CaptureSource,
    pub(in crate::vr_host) sync_headset_captures: bool,
    pub(in crate::vr_host) screen_share_recording: bool,
    pub(in crate::vr_host) screen_share_capturing: bool,
    pub(in crate::vr_host) recording_state: Recording,
    pub(in crate::vr_host) screenshot_state: Screenshot,
    pub(in crate::vr_host) active_recording: Option<ActiveMp4Recording>,
    pub(in crate::vr_host) eye_config_bytes: Vec<u8>,
    pub(in crate::vr_host) client_capture_rx: BareMetalClientCaptureReceiver,
    pub(in crate::vr_host) displays: VideoMeter,
    pub(in crate::vr_host) eyes: VideoMeter,
    pub(in crate::vr_host) timing: FrameTimingStats,
    pub(in crate::vr_host) game_horizon: GameHorizon,
    pub(in crate::vr_host) game_predictor: GamePredictor,
    // Shared macOS/CranOS SOTA streaming controllers from `cranvr-host-core`.
    pub(in crate::vr_host) bitrate_ctrl: Option<bitrate::Control>,
    pub(in crate::vr_host) game_pacer: GamePacer,
    pub(in crate::vr_host) ltr: LtrTracker,
    pub(in crate::vr_host) latest_hands: Option<(u64, cranvr_proto::tracking::Hands)>,
    pub(in crate::vr_host) sec_frames: u32,
    pub(in crate::vr_host) sec_missed: u32,
    pub(in crate::vr_host) sec_sent: u32,
    pub(in crate::vr_host) sec_dropped: u32,
    pub(in crate::vr_host) sec_network_ms_sum: f64,
    pub(in crate::vr_host) sec_network_ms_n: u32,
    pub(in crate::vr_host) paced_drops: u64,
    pub(in crate::vr_host) ltr_refreshes_total: u64,
    pub(in crate::vr_host) idr_recoveries_total: u64,
    pub(in crate::vr_host) hand_fallback_frames: u64,
    pub(in crate::vr_host) last_raw_floor_y: Option<f32>,
    pub(in crate::vr_host) discovery_replies_session: u64,
}

impl ActiveSession {
    pub(in crate::vr_host) fn new(transport: PeerTransport, identity: Identity) -> Self {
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

    pub(in crate::vr_host) fn video(&self, game_runs: bool) -> &VideoMeter {
        if game_runs {
            &self.eyes
        } else {
            &self.displays
        }
    }

    pub(in crate::vr_host) fn frames_sent(&self) -> u64 {
        self.displays.frames.saturating_add(self.eyes.frames)
    }

    pub(in crate::vr_host) fn set_recording_note(&mut self, running: bool, note: Option<String>) {
        self.recording_state.running = running;
        self.recording_state.blocked = None;
        if let Some(text) = note {
            self.recording_state.note = Some(text);
            self.recording_state.note_id = self.recording_state.note_id.wrapping_add(1).max(1);
        }
    }

    pub(in crate::vr_host) fn set_recording_note_str(&mut self, running: bool, note: &str) {
        self.recording_state.running = running;
        self.recording_state.blocked = None;
        assign_str_reusing_capacity(
            self.recording_state.note.get_or_insert_with(String::new),
            note,
        );
        self.recording_state.note_id = self.recording_state.note_id.wrapping_add(1).max(1);
    }

    pub(in crate::vr_host) fn set_screenshot_note(
        &mut self,
        capturing: bool,
        note: Option<String>,
    ) {
        self.screenshot_state.capturing = capturing;
        self.screenshot_state.blocked = None;
        if let Some(text) = note {
            self.screenshot_state.note = Some(text);
            self.screenshot_state.note_id = self.screenshot_state.note_id.wrapping_add(1).max(1);
        }
    }

    pub(in crate::vr_host) fn set_screenshot_note_str(&mut self, capturing: bool, note: &str) {
        self.screenshot_state.capturing = capturing;
        self.screenshot_state.blocked = None;
        assign_str_reusing_capacity(
            self.screenshot_state.note.get_or_insert_with(String::new),
            note,
        );
        self.screenshot_state.note_id = self.screenshot_state.note_id.wrapping_add(1).max(1);
    }

    pub(in crate::vr_host) fn preferred_video_codec(&self) -> Codec {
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
