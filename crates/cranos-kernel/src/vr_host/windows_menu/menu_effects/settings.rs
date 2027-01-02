use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::gpu_service::HOST_NVENC_CHANNELS;
use cranos_runtime::kernel_60hz_pass3_compose_vr_livewin_hotpath::append_vr_menu_request_json_into;
use cranos_runtime::kernel_system_ui_vr_host_hotpath::append_vr_floor_height_cm_notice_into;
use cranos_runtime::kernel_sysui_fs_intents_hotpath::join3;
use cranos_runtime::vr_livewin_gpucomp_hotpath::hex_matches_bytes;
use cranvr_common::audio::AudioOutput;
use cranvr_common::menu::Request;
use cranvr_host_core::app_model::AppSettings;
use cranvr_proto::message::HostMsg;

use crate::vr_captures;
use crate::vr_host::state::VrHostState;
use crate::vr_menu;
use crate::vr_runtime;

impl VrHostState {
    pub(super) fn effect_set_floor_height(&mut self, cm: Option<i16>) -> Option<String> {
        let offset_mm = cm.map_or(0i16, |c| (c - 175).saturating_mul(10).clamp(-1000, 1000));
        match crate::system_config::apply_change(
            crate::system_config::ConfigChange::VrFloorOffsetMm(offset_mm),
        ) {
            Ok(_) => {
                if let Some(raw_y) = self.session.as_ref().and_then(|s| s.last_raw_floor_y) {
                    let vr_cfg = crate::system_config::snapshot().vr;
                    vr_runtime::push_floor(vr_cfg.apply_floor_offset(raw_y));
                }
                Some(match cm {
                    Some(c) => {
                        let mut s = String::with_capacity(28);
                        append_vr_floor_height_cm_notice_into(&mut s, c);
                        s
                    }
                    None => String::from("Floor height set to headset stage floor (Auto)."),
                })
            }
            Err(err) => Some(err),
        }
    }

    pub(super) fn effect_set_predict_poses(&mut self, on: bool) -> Option<String> {
        self.stream_prefs.predict_poses = on;
        if !on && let Some(sess) = self.session.as_mut() {
            sess.game_predictor.reset();
        }
        let _ = crate::system_config::save_vr_stream(self.stream_prefs);
        Some(String::from(if on {
            "Motion pose prediction enabled."
        } else {
            "Motion pose prediction disabled."
        }))
    }

    pub(super) fn effect_to_headset(&mut self, hreq: Request, out_tcp: &mut Vec<u8>) {
        if let Some(sess) = self.session.as_mut()
            && sess.core.is_running()
        {
            let mut raw_json = String::with_capacity(96);
            match &hreq {
                Request::Set { id, subject, value } => {
                    append_vr_menu_request_json_into(
                        &mut raw_json,
                        "set",
                        id,
                        subject.as_deref(),
                        Some(value.as_str()),
                    );
                }
                Request::Run { id, subject } => {
                    append_vr_menu_request_json_into(
                        &mut raw_json,
                        "run",
                        id,
                        subject.as_deref(),
                        None,
                    );
                }
            }
            let _ = sess
                .core
                .send_control(&HostMsg::HeadsetRequest(raw_json), out_tcp);
        }
    }

    pub(super) fn effect_forget_pairing(&mut self, key_hex: &str) -> Option<String> {
        let before = self.paired_keys.len();
        self.paired_keys.retain(|k| !hex_matches_bytes(k, key_hex));
        if self.paired_keys.len() < before {
            vr_captures::save_paired_keys(&self.paired_keys);
            self.push_menu_log(String::from("Forgot paired headset key"));
            Some(String::from("Removed paired headset."))
        } else {
            None
        }
    }

    pub(super) fn effect_restart_host(&mut self) -> Option<String> {
        self.desktop_idle_slept_seq = 0;
        for ch in 0..HOST_NVENC_CHANNELS {
            self.begin_channel_close(ch);
        }
        self.apply_stream_prefs().ok()
    }

    pub(super) fn effect_reset_broken_settings(&mut self) -> Option<String> {
        self.vr_settings = AppSettings::default();
        self.active_game_prefs = None;
        vr_menu::sync_settings_to_stream_prefs(&self.vr_settings, &mut self.stream_prefs);
        let _ = vr_menu::save_vr_settings(&self.vr_settings);
        let _ = crate::system_config::save_vr_stream(self.stream_prefs);
        crate::audio::on_vr_audio_output_choice(self.vr_settings.audio_output);
        let _ = self.apply_stream_prefs();
        Some(String::from("Reset CranVR settings to defaults."))
    }

    pub(super) fn effect_tell_game_scale(&mut self) {
        vr_menu::sync_settings_to_stream_prefs(&self.vr_settings, &mut self.stream_prefs);
        let _ = self.apply_stream_prefs();
    }

    pub(super) fn effect_tell_audio_output(&mut self, output: AudioOutput) -> Option<String> {
        crate::audio::on_vr_audio_output_choice(output);
        Some(join3("Audio output set to ", output.name(), "."))
    }
}
