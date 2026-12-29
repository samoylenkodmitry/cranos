use core::sync::atomic::Ordering;

use crate::vr_runtime;

use super::super::state::{
    ServiceState, VR_BUS_CLIENT_COUNT, lock_state, notify_smp_clients_with_ready_work,
};
use super::events::drain_guest_events;
use super::peer_sync::sync_peers_and_drain_eye_frames;
use super::scratch::{
    BusHostView, EncodeFlags, HostVrAction, VR_BUS_PUMP_SCRATCH, bus_codec_to_proto,
};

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
    let view = BusHostView {
        connected: snap.connected,
        session_epoch: snap.session_epoch,
        session_state: snap.session_state,
        tracking: snap.tracking.as_ref().map(|(ep, t)| (*ep, t)),
        input_hold: snap.input_hold.as_ref().map(|(ep, ih)| (*ep, ih)),
        views: snap.views.as_ref().map(|(ep, v)| (*ep, v)),
        recenter: snap.recenter.as_ref().map(|(ep, r)| (*ep, r)),
        floor: snap.floor,
        request_idr: snap.request_idr,
        mic_chunks: &snap.mic_chunks,
    };
    let mut scratch = VR_BUS_PUMP_SCRATCH.lock().take();
    let mut enc = EncodeFlags::new();

    scratch.actions.clear();
    let mut woke_guest = false;

    {
        let mut guard = lock_state();
        if let ServiceState::Active(svc) = &mut *guard {
            let had_tx_before = svc.vr_bus.has_any_guest_tx();
            let pushed_pass1 = drain_guest_events(svc, &view, &mut scratch, &mut enc);
            let pushed_pass2 =
                sync_peers_and_drain_eye_frames(svc, &view, &mut scratch, &mut enc, now_ns);
            if svc.vr_bus.has_any_guest_tx() && (!had_tx_before || pushed_pass1 || pushed_pass2) {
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
