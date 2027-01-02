use alloc::vec::Vec;

use cranos_runtime::kernel_vr_drv_build_desk_hotpath::assign_str_reusing_capacity;
use cranvr_host_core::bitrate;
use cranvr_proto::message::HostMsg;

use crate::{kprintln, vr_menu, vr_runtime};

use super::super::super::helpers::{build_menu_status_json, build_unified_menu_json};
use super::super::super::state::{MENU_STATUS_INTERVAL_NS, VrHostState};

impl VrHostState {
    pub(super) fn poll_periodic_telemetry(
        &mut self,
        auto_bitrate: bool,
        now_ns: u64,
        out_tcp: &mut Vec<u8>,
    ) {
        let sess = self.session.as_mut().expect("checked");
        if now_ns.saturating_sub(sess.last_menu_status_ns) < MENU_STATUS_INTERVAL_NS {
            return;
        }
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
            .send_control(&HostMsg::MenuStatus(status), out_tcp);
        if sess.desktop_grant_id.is_some() {
            vr_menu::sync_audio_config_to_settings(&crate::audio::config(), &mut self.vr_settings);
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
                let _ = sess.core.send_control(&HostMsg::Menu(menu), out_tcp);
            }
        }
    }
}
