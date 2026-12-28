use alloc::string::String;

use cranos_runtime::kernel_system_ui_vr_host_hotpath::{
    format_debug_wrapped, format_vr_recommend_ready,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::join2;
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::write_vr_stream_notice_into;
use cranvr_host_core::bitrate;
use cranvr_host_core::recommend::RecommendState;
use cranvr_proto::wire::Codec;

use crate::vr_bench::{BENCH_CHANNEL, BenchOutcome};
use crate::vr_menu;
use crate::{cpu, vr_runtime};

use super::super::helpers::negotiate_stream;
use super::super::state::{Ipv4Outbox, VrHostState};

impl VrHostState {
    pub(super) fn build_link_snapshot(&self) -> cranvr_host_core::recommend::LinkSnapshot {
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

    pub(in crate::vr_host) fn poll_recommend_bench(
        &mut self,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        if !self.channels[BENCH_CHANNEL].is_idle() {
            return;
        }
        let outcome = match self.recommend_bench.as_mut() {
            Some(bench) => bench.poll(),
            None => return,
        };
        self.apply_bench_outcome(outcome, now_ns, outbox);
    }

    pub(in crate::vr_host) fn apply_bench_outcome(
        &mut self,
        outcome: BenchOutcome,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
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

    pub(in crate::vr_host) fn apply_stream_prefs(&mut self) -> Result<String, String> {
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
}
