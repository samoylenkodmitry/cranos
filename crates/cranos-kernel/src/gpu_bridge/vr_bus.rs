use crate::vr_runtime::{self, SubmittedEyeFrame};
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::kernel_gpubridge_shell_files_drv_bld_hotpath::{
    gpu_bridge_is_vr_keyframe, gpu_bridge_resolve_vr_eye_dims,
};
use cranos_runtime::live_surface_batch::ScatterGatherIndex;
use cranos_runtime::surface::Binding;
use cranos_runtime::vr_bus::{
    AudioFormat as BusAudioFormat, Codec as BusCodec, GameAttach as BusGameAttach,
    GuestEvent as BusGuestEvent, Message as BusMessage,
};

use crate::sync::SpinMutex;
use crate::vr_captures::{ParameterSets, inspect_annex_b};

use super::state::*;

pub(super) enum HostVrAction {
    GameAttach(BusGameAttach, Option<Binding>),
    GameDetach,
    EyeConfig(cranvr_proto::wire::Codec, Vec<u8>),
    EyeFrame(SubmittedEyeFrame),
    RequestEyeIdr,
    GameAudio(Vec<u8>),
    Haptic(cranvr_proto::message::Haptics),
    GameScreen(Option<cranvr_proto::message::GameScreen>),
    MicWanted(bool),
    TrackingWish(cranvr_proto::tracking::Features),
}

pub(super) fn bus_codec_to_proto(codec: BusCodec) -> cranvr_proto::wire::Codec {
    match codec {
        BusCodec::Hevc => cranvr_proto::wire::Codec::Hevc,
        BusCodec::H264 => cranvr_proto::wire::Codec::H264,
    }
}

pub(super) fn pose_from_bus(arr: [f32; 7]) -> cranvr_proto::wire::Pose {
    cranvr_proto::wire::Pose {
        orientation: [arr[0], arr[1], arr[2], arr[3]],
        position: [arr[4], arr[5], arr[6]],
    }
}

pub(super) static DRM_SCANOUT_SG_SCRATCH: SpinMutex<ScatterGatherIndex> =
    SpinMutex::new(ScatterGatherIndex::new());

pub(super) struct VrBusPumpScratch {
    pub(super) tracking: Vec<u8>,
    pub(super) input_hold: Vec<u8>,
    pub(super) views: Vec<u8>,
    pub(super) recenter: Vec<u8>,
    pub(super) actions: Vec<HostVrAction>,
}

impl VrBusPumpScratch {
    pub(super) const fn new() -> Self {
        Self {
            tracking: Vec::new(),
            input_hold: Vec::new(),
            views: Vec::new(),
            recenter: Vec::new(),
            actions: Vec::new(),
        }
    }

    pub(super) fn take(&mut self) -> Self {
        core::mem::replace(self, Self::new())
    }

    pub(super) fn put(&mut self, mut returned: Self) {
        const MAX_BUF_CAP: usize = 4096;
        const MAX_ACTIONS_CAP: usize = 32;
        returned.tracking.clear();
        returned.input_hold.clear();
        returned.views.clear();
        returned.recenter.clear();
        returned.actions.clear();
        if returned.tracking.capacity() > MAX_BUF_CAP {
            returned.tracking.shrink_to(MAX_BUF_CAP);
        }
        if returned.input_hold.capacity() > MAX_BUF_CAP {
            returned.input_hold.shrink_to(MAX_BUF_CAP);
        }
        if returned.views.capacity() > MAX_BUF_CAP {
            returned.views.shrink_to(MAX_BUF_CAP);
        }
        if returned.recenter.capacity() > MAX_BUF_CAP {
            returned.recenter.shrink_to(MAX_BUF_CAP);
        }
        if returned.actions.capacity() > MAX_ACTIONS_CAP {
            returned.actions.shrink_to(MAX_ACTIONS_CAP);
        }
        if self.actions.capacity() <= returned.actions.capacity() {
            *self = returned;
        }
    }
}

pub(super) static VR_BUS_PUMP_SCRATCH: SpinMutex<VrBusPumpScratch> =
    SpinMutex::new(VrBusPumpScratch::new());

/// Pumps the opt-in `0xD000_6000` `"CVRB"` VR session bus and drains zero-detour `CNVG` op 7
/// RTX 2070 stereo eye frames directly into `vr_runtime`.
///
/// Lock order: never holds `VR_RUNTIME` and `GPU_SERVICE` at the same time. Fast-exits in one
/// atomic load when no VR-bus guest is active.
pub fn pump_vr_bus(now_ns: u64) {
    if VR_BUS_CLIENT_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let snap = vr_runtime::snapshot_for_bus();
    let mut scratch = VR_BUS_PUMP_SCRATCH.lock().take();
    let mut tracking_state: Option<bool> = None;
    let mut input_hold_state: Option<bool> = None;
    let mut views_state: Option<bool> = None;
    let mut recenter_state: Option<bool> = None;

    macro_rules! cached_encode {
        ($state:expr, $buf:expr, $val:expr) => {{
            if $state.is_none() {
                $buf.clear();
                $state = Some(cranvr_proto::wire::encode($val, &mut $buf).is_ok());
            }
            if $state == Some(true) {
                Some($buf.as_slice())
            } else {
                None
            }
        }};
    }

    scratch.actions.clear();
    let mut woke_guest = false;

    {
        let mut guard = lock_state();
        if let ServiceState::Active(svc) = &mut *guard {
            let had_tx_before = svc.vr_bus.has_any_guest_tx();
            let mut pushed_any_tx = false;

            // If the headset disconnected, revoke the active grant and GameRuns immediately even
            // if the guest never sends GameDetach; keep the VrBus peer intact so a subsequent
            // GameDetach from the guest still completes cleanly.
            if !snap.connected
                && let Some(active) = svc.vr_bus_attached.take()
            {
                let _ = svc.nvenc.set_vr_bus_enabled(active, false);
                for peer in &mut svc.vr_bus_peers {
                    if peer.grant == active {
                        peer.attached_codec = None;
                        peer.attached_eye_size = None;
                    }
                    peer.last_session_epoch = 0;
                }
                scratch.actions.push(HostVrAction::GameDetach);
            }

            for peer_idx in 0..svc.vr_bus_peers.len() {
                let grant = svc.vr_bus_peers[peer_idx].grant;
                while let Some(ev) = svc.vr_bus.pop_event(grant) {
                    match ev {
                        BusGuestEvent::Hello => {
                            let busy_other =
                                svc.vr_bus_attached.is_some_and(|active| active != grant);
                            let peer = &mut svc.vr_bus_peers[peer_idx];
                            peer.hello_seen = true;
                            peer.last_session_epoch = snap.session_epoch;
                            peer.last_tracking_epoch = 0;
                            peer.last_input_hold_epoch = 0;
                            peer.last_views_epoch = 0;
                            peer.last_recenter_epoch = 0;
                            peer.last_floor_epoch = 0;
                            let hello_state = if busy_other {
                                cranos_runtime::vr_bus::SessionState {
                                    connected: false,
                                    ..snap.session_state
                                }
                            } else {
                                snap.session_state
                            };
                            if svc
                                .vr_bus
                                .send(grant, BusMessage::SessionState(hello_state))
                                .is_ok()
                            {
                                pushed_any_tx = true;
                            }
                            if snap.connected {
                                if let Some((ep, ref v)) = snap.views
                                    && let Some(b) = cached_encode!(views_state, scratch.views, v)
                                    && svc.vr_bus.send(grant, BusMessage::Views(b)).is_ok()
                                {
                                    peer.last_views_epoch = ep;
                                    pushed_any_tx = true;
                                }
                                if let Some((ep, y)) = snap.floor
                                    && svc.vr_bus.send(grant, BusMessage::Floor(y)).is_ok()
                                {
                                    peer.last_floor_epoch = ep;
                                    pushed_any_tx = true;
                                }
                                if let Some((ep, ref r)) = snap.recenter
                                    && let Some(b) =
                                        cached_encode!(recenter_state, scratch.recenter, r)
                                    && svc.vr_bus.send(grant, BusMessage::Recenter(b)).is_ok()
                                {
                                    peer.last_recenter_epoch = ep;
                                    pushed_any_tx = true;
                                }
                            }
                        }
                        BusGuestEvent::GameAttach(attach) => {
                            let busy_other =
                                svc.vr_bus_attached.is_some_and(|active| active != grant);
                            if snap.connected && !busy_other {
                                if svc.nvenc.set_vr_bus_enabled(grant, true).is_ok() {
                                    svc.vr_bus_attached = Some(grant);
                                    let peer = &mut svc.vr_bus_peers[peer_idx];
                                    peer.attached_codec = Some(attach.codec);
                                    peer.attached_eye_size = Some([attach.eye_w, attach.eye_h]);
                                    peer.annex_b_params = ParameterSets::default();
                                    peer.last_session_epoch = snap.session_epoch;
                                    peer.last_tracking_epoch = 0;
                                    peer.last_input_hold_epoch = 0;
                                    // Explicit SessionState echo after enabling op 7 eliminates
                                    // the cross-device race between hvc2 GameAttach and hvc1 op 7.
                                    let _ = svc
                                        .vr_bus
                                        .send(grant, BusMessage::SessionState(snap.session_state));
                                    let _ = svc.vr_bus.send(grant, BusMessage::RequestIdr);
                                    pushed_any_tx = true;
                                    let owner = svc
                                        .client_bindings
                                        .iter()
                                        .find(|(_, g)| *g == grant)
                                        .map(|(b, _)| *b);
                                    scratch
                                        .actions
                                        .push(HostVrAction::GameAttach(attach, owner));
                                } else {
                                    let _ = svc.vr_bus.send(
                                        grant,
                                        BusMessage::SessionState(
                                            cranos_runtime::vr_bus::SessionState {
                                                connected: false,
                                                ..snap.session_state
                                            },
                                        ),
                                    );
                                    pushed_any_tx = true;
                                }
                            } else {
                                let _ = svc.nvenc.set_vr_bus_enabled(grant, false);
                                let _ = svc.vr_bus.send(
                                    grant,
                                    BusMessage::SessionState(
                                        cranos_runtime::vr_bus::SessionState {
                                            connected: false,
                                            ..snap.session_state
                                        },
                                    ),
                                );
                                pushed_any_tx = true;
                            }
                        }
                        BusGuestEvent::GameDetach => {
                            let _ = svc.nvenc.set_vr_bus_enabled(grant, false);
                            svc.vr_bus_peers[peer_idx].attached_codec = None;
                            svc.vr_bus_peers[peer_idx].attached_eye_size = None;
                            if svc.vr_bus_attached == Some(grant) {
                                svc.vr_bus_attached = None;
                                // Wake any waiting peers with the live SessionState on release.
                                for other in &mut svc.vr_bus_peers {
                                    if other.grant != grant {
                                        other.last_session_epoch = 0;
                                    }
                                }
                                scratch.actions.push(HostVrAction::GameDetach);
                            }
                        }
                        BusGuestEvent::DecoderConfig(cfg) => {
                            if svc.vr_bus_attached == Some(grant) {
                                let codec = bus_codec_to_proto(
                                    svc.vr_bus_peers[peer_idx]
                                        .attached_codec
                                        .unwrap_or(BusCodec::Hevc),
                                );
                                scratch.actions.push(HostVrAction::EyeConfig(codec, cfg));
                            }
                        }
                        BusGuestEvent::GameAudio {
                            format,
                            sequence: _,
                            data,
                        } => {
                            if svc.vr_bus_attached == Some(grant) && format == BusAudioFormat::Pcm16
                            {
                                scratch.actions.push(HostVrAction::GameAudio(data));
                            }
                        }
                        BusGuestEvent::Haptic {
                            hand,
                            duration_s,
                            freq,
                            amplitude,
                        } => {
                            if svc.vr_bus_attached == Some(grant) {
                                scratch.actions.push(HostVrAction::Haptic(
                                    cranvr_proto::message::Haptics {
                                        hand,
                                        duration_ns: (duration_s.max(0.0) * 1_000_000_000.0) as u64,
                                        frequency: freq,
                                        amplitude,
                                    },
                                ));
                            }
                        }
                        BusGuestEvent::GameScreen(bytes) => {
                            if svc.vr_bus_attached == Some(grant) {
                                let screen = if bytes.is_empty() {
                                    None
                                } else {
                                    cranvr_proto::wire::decode::<cranvr_proto::message::GameScreen>(
                                        &bytes,
                                    )
                                    .ok()
                                };
                                scratch.actions.push(HostVrAction::GameScreen(screen));
                            }
                        }
                        BusGuestEvent::MicWanted(wanted) => {
                            if svc.vr_bus_attached == Some(grant) {
                                scratch.actions.push(HostVrAction::MicWanted(wanted));
                            }
                        }
                        BusGuestEvent::TrackingWish(bits) => {
                            if svc.vr_bus_attached == Some(grant) {
                                scratch.actions.push(HostVrAction::TrackingWish(
                                    cranvr_proto::tracking::Features(bits as u8).known(),
                                ));
                            }
                        }
                    }
                }
            }

            // Pass 2: sync host session changes, focus-gated tracking/inputs, and eye-frame drain
            // across all peers so a GameDetach in pass 1 wakes waiting peers on the same poll.
            for peer_idx in 0..svc.vr_bus_peers.len() {
                let grant = svc.vr_bus_peers[peer_idx].grant;
                let busy_other = svc.vr_bus_attached.is_some_and(|active| active != grant);
                let peer = &mut svc.vr_bus_peers[peer_idx];
                if peer.hello_seen {
                    if peer.last_session_epoch != snap.session_epoch {
                        peer.last_session_epoch = snap.session_epoch;
                        let peer_state = if busy_other {
                            cranos_runtime::vr_bus::SessionState {
                                connected: false,
                                ..snap.session_state
                            }
                        } else {
                            snap.session_state
                        };
                        if svc
                            .vr_bus
                            .send(grant, BusMessage::SessionState(peer_state))
                            .is_ok()
                        {
                            pushed_any_tx = true;
                        }
                        if snap.connected {
                            if let Some((ep, ref v)) = snap.views
                                && let Some(b) = cached_encode!(views_state, scratch.views, v)
                                && svc.vr_bus.send(grant, BusMessage::Views(b)).is_ok()
                            {
                                peer.last_views_epoch = ep;
                                pushed_any_tx = true;
                            }
                            if let Some((ep, y)) = snap.floor
                                && svc.vr_bus.send(grant, BusMessage::Floor(y)).is_ok()
                            {
                                peer.last_floor_epoch = ep;
                                pushed_any_tx = true;
                            }
                        }
                    }
                    if snap.connected {
                        if let Some((ep, ref v)) = snap.views
                            && ep != peer.last_views_epoch
                            && let Some(b) = cached_encode!(views_state, scratch.views, v)
                            && svc.vr_bus.send(grant, BusMessage::Views(b)).is_ok()
                        {
                            peer.last_views_epoch = ep;
                            pushed_any_tx = true;
                        }
                        if let Some((ep, ref r)) = snap.recenter
                            && ep != peer.last_recenter_epoch
                            && let Some(b) = cached_encode!(recenter_state, scratch.recenter, r)
                            && svc.vr_bus.send(grant, BusMessage::Recenter(b)).is_ok()
                        {
                            peer.last_recenter_epoch = ep;
                            pushed_any_tx = true;
                        }
                        if let Some((ep, y)) = snap.floor
                            && ep != peer.last_floor_epoch
                            && svc.vr_bus.send(grant, BusMessage::Floor(y)).is_ok()
                        {
                            peer.last_floor_epoch = ep;
                            pushed_any_tx = true;
                        }
                        if svc.vr_bus_attached == Some(grant) {
                            if snap.session_state.focus {
                                if let Some((ep, ref t)) = snap.tracking
                                    && ep != peer.last_tracking_epoch
                                    && let Some(b) =
                                        cached_encode!(tracking_state, scratch.tracking, t)
                                    && svc.vr_bus.send(grant, BusMessage::Tracking(b)).is_ok()
                                {
                                    peer.last_tracking_epoch = ep;
                                    pushed_any_tx = true;
                                }
                                if let Some((ep, ref ih)) = snap.input_hold
                                    && ep != peer.last_input_hold_epoch
                                    && let Some(b) =
                                        cached_encode!(input_hold_state, scratch.input_hold, ih)
                                    && svc.vr_bus.send(grant, BusMessage::InputHold(b)).is_ok()
                                {
                                    peer.last_input_hold_epoch = ep;
                                    pushed_any_tx = true;
                                }
                            }
                            if snap.request_idr
                                && svc.vr_bus.send(grant, BusMessage::RequestIdr).is_ok()
                            {
                                pushed_any_tx = true;
                            }
                            for mic in &snap.mic_chunks {
                                if svc.vr_bus.send(grant, BusMessage::MicAudio(mic)).is_ok() {
                                    pushed_any_tx = true;
                                }
                            }
                        }
                    }
                }

                // Drain completed zero-detour RTX 2070 stereo eye frames directly into host RAM.
                while let Some(frame) = svc.nvenc.pop_vr_eye_frame(grant) {
                    if svc.vr_bus_attached != Some(grant) || !snap.connected {
                        continue;
                    }
                    let peer = &mut svc.vr_bus_peers[peer_idx];
                    let codec = bus_codec_to_proto(peer.attached_codec.unwrap_or(BusCodec::Hevc));
                    let info = inspect_annex_b(
                        codec,
                        &frame.bitstream,
                        &mut peer.annex_b_params,
                        &mut peer.annex_b_scratch,
                    );
                    let is_key = gpu_bridge_is_vr_keyframe(info.keyframe, frame.picture_type);
                    if (info.params_changed || is_key) && !peer.annex_b_params.is_empty() {
                        scratch.actions.push(HostVrAction::EyeConfig(
                            codec,
                            peer.annex_b_params.as_bytes().to_vec(),
                        ));
                    }
                    let eye_poses = match frame.eye_poses {
                        Some([l, r]) => [pose_from_bus(l), pose_from_bus(r)],
                        None => [cranvr_proto::wire::Pose::IDENTITY; 2],
                    };
                    let Some((w, h)) = gpu_bridge_resolve_vr_eye_dims(
                        frame.width,
                        frame.height,
                        peer.attached_eye_size,
                    ) else {
                        scratch.actions.push(HostVrAction::RequestEyeIdr);
                        continue;
                    };
                    let meta = cranvr_proto::media::FrameMeta {
                        stream: 0,
                        frame: frame.frame_index as u32,
                        slice: 0,
                        key: is_key,
                        tracking_sample: frame.pose_seq,
                        // Game-paced frames are not scheduled by DisplayLock; setting target_display
                        // to an older headset display timestamp makes the compositor flag them late.
                        target_display: 0,
                        sent: now_ns,
                        eye_poses,
                        slices: alloc::vec![cranvr_proto::wire::Rect { x: 0, y: 0, w, h }],
                    };
                    scratch
                        .actions
                        .push(HostVrAction::EyeFrame(SubmittedEyeFrame {
                            meta,
                            bitstream: frame.bitstream,
                        }));
                }
            }
            if svc.vr_bus.has_any_guest_tx() && (!had_tx_before || pushed_any_tx) {
                woke_guest = true;
            }
        }
    }

    if woke_guest {
        notify_smp_clients_with_ready_work();
    }

    for action in scratch.actions.drain(..) {
        match action {
            HostVrAction::GameAttach(attach, owner) => {
                vr_runtime::on_game_attached(
                    attach.name,
                    attach.eye_w,
                    attach.eye_h,
                    attach.fps,
                    bus_codec_to_proto(attach.codec),
                    owner,
                );
            }
            HostVrAction::GameDetach => vr_runtime::on_game_detached(),
            HostVrAction::EyeConfig(codec, cfg) => {
                vr_runtime::submit_eye_config_if_changed(codec, cfg);
            }
            HostVrAction::EyeFrame(eye) => vr_runtime::submit_eye_frame(eye.meta, eye.bitstream),
            HostVrAction::RequestEyeIdr => vr_runtime::request_eye_keyframe(),
            HostVrAction::GameAudio(pcm) => vr_runtime::submit_game_audio_pcm(pcm, now_ns),
            HostVrAction::Haptic(h) => vr_runtime::submit_haptics(h),
            HostVrAction::GameScreen(s) => vr_runtime::set_game_screen(s),
            HostVrAction::MicWanted(w) => vr_runtime::set_mic_wanted(w),
            HostVrAction::TrackingWish(f) => vr_runtime::set_tracking_wish(f),
        }
    }
    VR_BUS_PUMP_SCRATCH.lock().put(scratch);
}
