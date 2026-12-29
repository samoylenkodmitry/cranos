use cranos_runtime::vr_bus::{
    AudioFormat as BusAudioFormat, Codec as BusCodec, GuestEvent as BusGuestEvent,
    Message as BusMessage, SessionState as BusSessionState,
};

use crate::vr_captures::ParameterSets;

use super::super::state::ActiveService;
use super::scratch::{
    BusHostView, EncodeFlags, HostVrAction, VrBusPumpScratch, bus_codec_to_proto, cached_encode,
};

pub(super) fn drain_guest_events(
    svc: &mut ActiveService,
    snap: &BusHostView<'_>,
    scratch: &mut VrBusPumpScratch,
    enc: &mut EncodeFlags,
) -> bool {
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
                    let busy_other = svc.vr_bus_attached.is_some_and(|active| active != grant);
                    let peer = &mut svc.vr_bus_peers[peer_idx];
                    peer.hello_seen = true;
                    peer.last_session_epoch = snap.session_epoch;
                    peer.last_tracking_epoch = 0;
                    peer.last_input_hold_epoch = 0;
                    peer.last_views_epoch = 0;
                    peer.last_recenter_epoch = 0;
                    peer.last_floor_epoch = 0;
                    let hello_state = if busy_other {
                        BusSessionState {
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
                        if let Some((ep, r)) = snap.recenter
                            && let Some(b) = cached_encode!(enc.recenter, scratch.recenter, r)
                            && svc.vr_bus.send(grant, BusMessage::Recenter(b)).is_ok()
                        {
                            peer.last_recenter_epoch = ep;
                            pushed_any_tx = true;
                        }
                    }
                }
                BusGuestEvent::GameAttach(attach) => {
                    let busy_other = svc.vr_bus_attached.is_some_and(|active| active != grant);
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
                                BusMessage::SessionState(BusSessionState {
                                    connected: false,
                                    ..snap.session_state
                                }),
                            );
                            pushed_any_tx = true;
                        }
                    } else {
                        let _ = svc.nvenc.set_vr_bus_enabled(grant, false);
                        let _ = svc.vr_bus.send(
                            grant,
                            BusMessage::SessionState(BusSessionState {
                                connected: false,
                                ..snap.session_state
                            }),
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
                    if svc.vr_bus_attached == Some(grant) && format == BusAudioFormat::Pcm16 {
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
                            cranvr_proto::wire::decode::<cranvr_proto::message::GameScreen>(&bytes)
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

    pushed_any_tx
}
