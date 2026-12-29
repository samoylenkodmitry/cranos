use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;

use cranos_runtime::gpu_service::HOST_NVENC_CHANNELS;
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::write_vr_ready_log_into;
use cranos_runtime::usb_ipv6::{UsbIpv6Event, UsbIpv6Stack};
use cranos_runtime::vr_host_hotpath::UdpPacketArena;
use cranos_runtime::vr_presentation::StreamPreferences;
use cranvr_host_core::WindowInfo;
use cranvr_host_core::app_model::AppSettings;
use cranvr_host_core::recommend::{BenchmarkReport, RecommendState};
use cranvr_proto::identity::{Identity, KEY_LEN, fingerprint};

use crate::gpu_bridge::HostVrServiceLease;
use crate::vr_bench::RecommendBench;
use crate::vr_captures::{self, RecordingTarget};
use crate::{fb, kprintln, vr_menu, vr_runtime};

use super::channels::ChannelPhase;
use super::session::ActiveSession;

pub(in crate::vr_host) type LeaseFuture =
    Pin<Box<dyn Future<Output = Result<HostVrServiceLease, String>> + Send>>;

pub(in crate::vr_host) struct VrHostState {
    pub(in crate::vr_host) initialized: bool,
    pub(in crate::vr_host) identity: Option<Identity>,
    pub(in crate::vr_host) paired_keys: Vec<[u8; KEY_LEN]>,
    pub(in crate::vr_host) usb_stack: Option<UsbIpv6Stack>,
    pub(in crate::vr_host) usb_udp_attempted: u64,
    pub(in crate::vr_host) usb_udp_rejected: u64,
    pub(in crate::vr_host) usb_tcp_rejected: u64,
    pub(in crate::vr_host) ipv4_tcp_rejected: u64,
    pub(in crate::vr_host) session: Option<ActiveSession>,

    // On-demand stateless GPU-service NVENC co-processor lease + 4 independent channels.
    pub(in crate::vr_host) lease: Option<HostVrServiceLease>,
    pub(in crate::vr_host) lease_acquiring: Option<LeaseFuture>,
    pub(in crate::vr_host) lease_retry_after_ns: u64,
    pub(in crate::vr_host) lease_idle_since_ns: Option<u64>,
    pub(in crate::vr_host) lease_error: Option<String>,
    pub(in crate::vr_host) channels: [ChannelPhase; HOST_NVENC_CHANNELS],
    pub(in crate::vr_host) channel_retry_after_ns: [u64; HOST_NVENC_CHANNELS],
    // When the desktop NVENC channel has been idle for 5 s, shut down its CUDA/NVENC
    // session so the RTX GPU drops to P8 (~15 W) instead of staying locked in P2/P0;
    // reopen immediately whenever `fb::content_seq()` advances or a keyframe is requested.
    pub(in crate::vr_host) desktop_idle_slept_seq: u64,

    // Persistent reusable pixel, NAL, transport, and outbound scratch buffers (zero steady-state
    // frame/packet heap allocations).
    pub(in crate::vr_host) capture_scratch: Vec<u8>,
    pub(in crate::vr_host) scale_scratch: Vec<u8>,
    pub(in crate::vr_host) nal_scratch: Vec<u8>,
    pub(in crate::vr_host) cached_params_scratch: Vec<u8>,
    pub(in crate::vr_host) tcp_scratch: Vec<u8>,
    pub(in crate::vr_host) udp_arena: UdpPacketArena,
    pub(in crate::vr_host) usb_events_scratch: Vec<UsbIpv6Event>,
    pub(in crate::vr_host) outbound_scratch: vr_runtime::VrOutboundBatch,
    pub(in crate::vr_host) window_infos_scratch: Vec<WindowInfo>,

    // Diagnostic counters, unified `cranvr-host-core` settings, and RTX NVENC benchmark state.
    pub(in crate::vr_host) stream_prefs: StreamPreferences,
    pub(in crate::vr_host) active_game_prefs: Option<StreamPreferences>,
    pub(in crate::vr_host) last_game_running: bool,
    pub(in crate::vr_host) vr_settings: AppSettings,
    pub(in crate::vr_host) recommend: RecommendState,
    pub(in crate::vr_host) recommend_bench: Option<RecommendBench>,
    pub(in crate::vr_host) last_bench_report: Option<BenchmarkReport>,
    pub(in crate::vr_host) menu_log: VecDeque<String>,
    pub(in crate::vr_host) log_watching: bool,
    pub(in crate::vr_host) local_notice: Option<String>,
    pub(in crate::vr_host) open_game_options: Option<String>,
    pub(in crate::vr_host) discovery_replies: u64,
    pub(in crate::vr_host) sessions_accepted: u64,
}

impl VrHostState {
    pub(in crate::vr_host) fn new() -> Self {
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

    pub(in crate::vr_host) fn ensure_init(&mut self) {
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

    pub(in crate::vr_host) fn reclaim_tcp_scratch(&mut self, mut out_tcp: Vec<u8>) {
        out_tcp.clear();
        if out_tcp.capacity() > 64 * 1024 {
            out_tcp.shrink_to(64 * 1024);
        }
        self.tcp_scratch = out_tcp;
    }

    pub(in crate::vr_host) fn push_menu_log(&mut self, line: String) {
        if self.menu_log.len() >= 32 {
            self.menu_log.pop_front();
        }
        self.menu_log.push_back(line);
    }

    pub(in crate::vr_host) fn identity_clone(&self) -> Identity {
        self.identity.clone().expect("vr_host initialized")
    }

    pub(in crate::vr_host) fn fingerprint(&self) -> [u8; 8] {
        fingerprint(
            &self
                .identity
                .as_ref()
                .expect("vr_host initialized")
                .public_key(),
        )
    }

    pub(in crate::vr_host) fn any_channel_active(&self) -> bool {
        self.channels.iter().any(|c| !c.is_idle())
    }

    pub(in crate::vr_host) fn effective_stream_prefs(&self) -> StreamPreferences {
        self.active_game_prefs.unwrap_or(self.stream_prefs)
    }

    pub(in crate::vr_host) fn sync_game_exit_override(&mut self) {
        let running = vr_runtime::is_game_running();
        if self.last_game_running && !running && self.active_game_prefs.is_some() {
            self.active_game_prefs = None;
            let _ = self.apply_stream_prefs();
        }
        self.last_game_running = running;
    }

    pub(in crate::vr_host) fn has_active_nvenc_work(&self) -> bool {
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

    pub(in crate::vr_host) fn any_nvenc_demand(&self) -> bool {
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
}
