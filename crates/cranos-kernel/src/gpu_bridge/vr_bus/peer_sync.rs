use cranos_runtime::kernel_gpubridge_shell_files_drv_bld_hotpath::{
    gpu_bridge_is_vr_keyframe, gpu_bridge_resolve_vr_eye_dims,
};
use cranos_runtime::vr_bus::{
    Codec as BusCodec, Message as BusMessage, SessionState as BusSessionState,
};

use crate::vr_captures::inspect_annex_b;
use crate::vr_runtime::SubmittedEyeFrame;

use super::super::state::ActiveService;
use super::scratch::{
    BusHostView, EncodeFlags, HostVrAction, VrBusPumpScratch, bus_codec_to_proto, cached_encode,
    pose_from_bus,
};

pub(super) fn sync_peers_and_drain_eye_frames(
    svc: &mut ActiveService,
    snap: &BusHostView<'_>,
    scratch: &mut VrBusPumpScratch,
    enc: &mut EncodeFlags,
    now_ns: u64,
) -> bool {
    let mut pushed_any_tx = false;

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
                    BusSessionState {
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
                    if let Some((ep, v)) = snap.views
                        && let Some(b) = cached_encode!(enc.views, scratch.views, v)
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
                if let Some((ep, v)) = snap.views
                    && ep != peer.last_views_epoch
                    && let Some(b) = cached_encode!(enc.views, scratch.views, v)
                    && svc.vr_bus.send(grant, BusMessage::Views(b)).is_ok()
                {
                    peer.last_views_epoch = ep;
                    pushed_any_tx = true;
                }
                if let Some((ep, r)) = snap.recenter
                    && ep != peer.last_recenter_epoch
                    && let Some(b) = cached_encode!(enc.recenter, scratch.recenter, r)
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
                        if let Some((ep, t)) = snap.tracking
                            && ep != peer.last_tracking_epoch
                            && let Some(b) = cached_encode!(enc.tracking, scratch.tracking, t)
                            && svc.vr_bus.send(grant, BusMessage::Tracking(b)).is_ok()
                        {
                            peer.last_tracking_epoch = ep;
                            pushed_any_tx = true;
                        }
                        if let Some((ep, ih)) = snap.input_hold
                            && ep != peer.last_input_hold_epoch
                            && let Some(b) = cached_encode!(enc.input_hold, scratch.input_hold, ih)
                            && svc.vr_bus.send(grant, BusMessage::InputHold(b)).is_ok()
                        {
                            peer.last_input_hold_epoch = ep;
                            pushed_any_tx = true;
                        }
                    }
                    if snap.request_idr && svc.vr_bus.send(grant, BusMessage::RequestIdr).is_ok() {
                        pushed_any_tx = true;
                    }
                    for mic in snap.mic_chunks {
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
            let Some((w, h)) =
                gpu_bridge_resolve_vr_eye_dims(frame.width, frame.height, peer.attached_eye_size)
            else {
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

    pushed_any_tx
}
