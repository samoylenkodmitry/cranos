use alloc::vec::Vec;

use cranos_runtime::kernel_60hz_pass3_compose_vr_livewin_hotpath::assign_vec_u8_reusing_capacity;
use cranos_runtime::vr_host_hotpath::UdpPacketArena;
use cranvr_proto::message::{Audio, HostDatagram, HostMsg};

use crate::vr_captures::RecordingTarget;
use crate::vr_runtime::{self, VrOutboundBatch};

use super::super::super::state::ActiveSession;

pub(super) fn drain_vr_outbound(
    sess: &mut ActiveSession,
    outbound: &mut VrOutboundBatch,
    now_ns: u64,
    out_tcp: &mut Vec<u8>,
    udp_arena: &mut UdpPacketArena,
) {
    if let Some(updated) = outbound.eye_stream_update.take() {
        sess.stream = Some(updated.clone());
        let _ = sess
            .core
            .send_control(&HostMsg::StreamUpdate(updated), out_tcp);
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
        let _ = sess.core.send_control(&HostMsg::GameRuns(runs), out_tcp);
    }
    if let Some(screen) = outbound.game_screen.take() {
        let _ = sess
            .core
            .send_control(&HostMsg::GameScreen(screen), out_tcp);
    }
    if let Some(wish) = outbound.tracking_wish.take() {
        let _ = sess
            .core
            .send_control(&HostMsg::TrackingWish(wish), out_tcp);
    }
    if let Some(mic) = outbound.mic_wanted.take() {
        let _ = sess.core.send_control(&HostMsg::Microphone(mic), out_tcp);
    }
    if let Some((codec, config)) = outbound.eye_config.take() {
        assign_vec_u8_reusing_capacity(&mut sess.eye_config_bytes, &config);
        let _ = sess.core.send_control(
            &HostMsg::DecoderConfig {
                stream: 0,
                codec,
                config,
            },
            out_tcp,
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
        let result = sess
            .core
            .send_unit(&eye.meta, &eye.bitstream, &sess.parity, out_tcp, |raw| {
                udp_arena.push(raw)
            });
        if result.is_err() {
            let _ = vr_runtime::request_eye_recovery_at(now_ns, Some(eye.meta.frame));
        }
        sess.eyes.record(result.ok().map(|stats| stats.bytes));
    }
    for hap in outbound.haptics.drain(..) {
        let _ = sess
            .core
            .send_datagram(&HostDatagram::Haptics(hap), out_tcp, |raw| {
                udp_arena.push(raw);
            });
    }
    for aud in &mut outbound.audio {
        if let Some(rec) = sess.active_recording.as_mut() {
            rec.push_audio(&aud.pcm);
        }
        let dg = HostDatagram::Audio(Audio {
            sequence: aud.sequence,
            host_time: aud.host_time,
            pcm: core::mem::take(&mut aud.pcm),
        });
        let _ = sess.core.send_datagram(&dg, out_tcp, |raw| {
            udp_arena.push(raw);
        });
        if let HostDatagram::Audio(returned) = dg {
            aud.pcm = returned.pcm;
        }
    }
}
