use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_60hz_pass3_compose_vr_livewin_hotpath::{
    ParsedVrMenuRequest, parse_vr_menu_request_json,
};
use cranos_runtime::kernel_system_ui_vr_host_hotpath::{
    format_debug_wrapped, format_vr_approved_notice,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::join2;
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::{
    assign_str_reusing_capacity, format_vr_floor_offset_notice,
};
use cranvr_common::menu::Request;
use cranvr_host_core::pages::{self as core_pages, Effect};
use cranvr_proto::identity::format_code;
use cranvr_proto::message::{DESKTOP_STREAM, HostMsg, RejectReason};

use crate::desktop_bridge;
use crate::kprintln;
use crate::vr_captures;
use crate::vr_menu;

use super::super::helpers::{build_menu_status_json, build_unified_menu_json, build_unified_model};
use super::super::state::{Ipv4Outbox, VrHostState};

impl VrHostState {
    pub(in crate::vr_host) fn handle_console_request(
        &mut self,
        raw: &str,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        let Ok(Some(parsed)) = parse_vr_menu_request_json(raw) else {
            return;
        };
        let req = match parsed {
            ParsedVrMenuRequest::Set { id, subject, value } => Request::Set {
                id: id.into_owned(),
                subject: subject.map(alloc::borrow::Cow::into_owned),
                value: value.into_owned(),
            },
            ParsedVrMenuRequest::Run { id, subject } => Request::Run {
                id: id.into_owned(),
                subject: subject.map(alloc::borrow::Cow::into_owned),
            },
        };
        let _ = self.apply_unified_request(req, now_ns, outbox);
    }

    pub(in crate::vr_host) fn apply_unified_request(
        &mut self,
        req: Request,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) -> Option<String> {
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        out_tcp.clear();
        let mut notice: Option<String> = None;

        // 1. Handle CranOS-specific pairing / catalog actions before delegating to `cranvr-host-core::pages`.
        match &req {
            Request::Run { id, subject } => match id.as_str() {
                "vr.approve" | "vr.deny" => {
                    if id == "vr.approve" {
                        if let Some(pending) = self
                            .session
                            .as_mut()
                            .and_then(|s| s.pending_approval.take())
                        {
                            if !self.paired_keys.contains(&pending.client_key) {
                                self.paired_keys.push(pending.client_key);
                                vr_captures::save_paired_keys(&self.paired_keys);
                            }
                            let code_str = format_code(pending.code);
                            let approved_msg =
                                format_vr_approved_notice(&pending.caps.name, &code_str);
                            let log_msg = join2("Approved headset ", &pending.caps.name);
                            self.accept_authenticated_session(pending.caps, now_ns, outbox);
                            notice = Some(approved_msg);
                            self.push_menu_log(log_msg);
                        }
                    } else if let Some(sess) = self.session.as_mut()
                        && sess.pending_approval.take().is_some()
                    {
                        sess.core.reject(RejectReason::Denied, &mut out_tcp);
                        notice = Some(String::from("Denied headset pairing."));
                    }
                    return self.finish_menu_request(notice, out_tcp, now_ns, outbox);
                }
                "vr.play_game" => {
                    if let Some(app_id) = subject.as_deref() {
                        notice = Some(match crate::vr_games::launch_vr_game(app_id, false) {
                            Ok(m) | Err(m) => m,
                        });
                    }
                    return self.finish_menu_request(notice, out_tcp, now_ns, outbox);
                }
                "vr.play_game_ep" => {
                    if let Some(app_id) = subject.as_deref() {
                        notice = Some(match crate::vr_games::launch_vr_game(app_id, true) {
                            Ok(m) | Err(m) => m,
                        });
                    }
                    return self.finish_menu_request(notice, out_tcp, now_ns, outbox);
                }
                "vr.rescan_games" => {
                    crate::disk_look::start();
                    notice = Some(String::from(
                        "CranOS looks for VR games. The list shows them in a moment.",
                    ));
                    return self.finish_menu_request(notice, out_tcp, now_ns, outbox);
                }
                "cranos.open" | "cranos.open_temp" | "cranos.close" | "cranos.focus" => {
                    if id == "cranos.open" || id == "cranos.open_temp" {
                        crate::vr_games::clear_staged_launch();
                    }
                    let res = if let Some(grant) =
                        self.session.as_ref().and_then(|s| s.desktop_grant_id)
                    {
                        desktop_bridge::run_catalog_action(grant, id, subject.as_deref())
                    } else {
                        desktop_bridge::run_local_catalog_action(id, subject.as_deref())
                    };
                    notice = Some(match res {
                        Ok(msg) => msg,
                        Err(err) => format_debug_wrapped("Action failed (", &err, ")."),
                    });
                    return self.finish_menu_request(notice, out_tcp, now_ns, outbox);
                }
                _ => {}
            },
            Request::Set { id, value, .. } => {
                if id == "vr.runtime" {
                    if let Some(rt) = cranos_runtime::system_config::VrRuntimePref::parse(value) {
                        notice = Some(
                            match crate::system_config::apply_change(
                                crate::system_config::ConfigChange::VrRuntime(rt),
                            ) {
                                Ok(_) => join2("Preferred VR runtime: ", rt.label()),
                                Err(err) => err,
                            },
                        );
                    }
                    return self.finish_menu_request(notice, out_tcp, now_ns, outbox);
                }
                if id == "vr.floor_mm" {
                    if let Ok(mm) = value.parse::<i16>() {
                        let clamped = mm.clamp(-1000, 1000);
                        notice = Some(
                            match crate::system_config::apply_change(
                                crate::system_config::ConfigChange::VrFloorOffsetMm(clamped),
                            ) {
                                Ok(_) => format_vr_floor_offset_notice(clamped),
                                Err(err) => err,
                            },
                        );
                    }
                    return self.finish_menu_request(notice, out_tcp, now_ns, outbox);
                }
            }
        }

        // 2. Canonical shared CranVR menu request engine (`cranvr-host-core::pages::apply`).
        let sys_audio = crate::audio::config();
        vr_menu::sync_audio_config_to_settings(&sys_audio, &mut self.vr_settings);
        let model = build_unified_model(
            self.session.as_ref(),
            &self.paired_keys,
            &self.recommend,
            &self.menu_log,
            self.log_watching,
        );
        let prev_desktop = self.vr_settings.desktop;
        let prev_audio_output = self.vr_settings.audio_output;
        let outcome = core_pages::apply(&mut self.vr_settings, &model, &req);
        if let Some(refusal) = outcome.refused {
            notice = Some(refusal);
        }

        if outcome.changed {
            vr_menu::sync_settings_to_stream_prefs(&self.vr_settings, &mut self.stream_prefs);
            if let Err(warn) = vr_menu::save_vr_settings(&self.vr_settings) {
                kprintln!("[vr] {warn}");
            }
            let _ = crate::system_config::save_vr_stream(self.stream_prefs);
            if self.vr_settings.audio_output != prev_audio_output
                && !outcome
                    .effects
                    .iter()
                    .any(|e| matches!(e, Effect::TellAudioOutput(_)))
            {
                crate::audio::on_vr_audio_output_choice(self.vr_settings.audio_output);
            }
            if self.vr_settings.desktop != prev_desktop
                && let Some(mut wish) = self.session.as_ref().map(|s| s.desktop_wish)
            {
                wish.enabled = self.vr_settings.desktop;
                self.handle_display_wish(DESKTOP_STREAM, wish, now_ns, outbox);
            }
        }
        if outcome.restart {
            match self.apply_stream_prefs() {
                Ok(msg) => {
                    self.push_menu_log(msg.clone());
                    notice = Some(msg);
                }
                Err(err) => notice = Some(err),
            }
        }

        for effect in outcome.effects {
            if let Some(msg) = self.apply_menu_effect(effect, &mut out_tcp, now_ns, outbox) {
                notice = Some(msg);
            }
        }

        self.finish_menu_request(notice, out_tcp, now_ns, outbox)
    }

    pub(super) fn finish_menu_request(
        &mut self,
        notice: Option<String>,
        mut out_tcp: Vec<u8>,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) -> Option<String> {
        if let Some(ref text) = notice {
            assign_str_reusing_capacity(self.local_notice.get_or_insert_with(String::new), text);
        }
        if let Some(sess) = self.session.as_mut() {
            if let Some(ref text) = notice {
                assign_str_reusing_capacity(sess.menu_notice.get_or_insert_with(String::new), text);
            }
            if sess.core.is_running() {
                vr_menu::sync_audio_config_to_settings(
                    &crate::audio::config(),
                    &mut self.vr_settings,
                );
                let menu = build_unified_menu_json(
                    Some(sess),
                    &self.vr_settings,
                    &self.paired_keys,
                    &self.recommend,
                    &self.menu_log,
                    self.log_watching,
                    self.local_notice.as_deref(),
                );
                assign_str_reusing_capacity(&mut sess.last_menu_json, &menu);
                let _ = sess.core.send_control(&HostMsg::Menu(menu), &mut out_tcp);
                let status = build_menu_status_json(sess);
                let _ = sess
                    .core
                    .send_control(&HostMsg::MenuStatus(status), &mut out_tcp);
            }
            let transport = sess.transport;
            self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
        }
        self.reclaim_tcp_scratch(out_tcp);
        notice
    }
}
