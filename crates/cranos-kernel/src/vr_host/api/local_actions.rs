use alloc::string::String;

use cranos_runtime::kernel_60hz_pass3_compose_vr_livewin_hotpath::{
    ParsedVrMenuRequest, parse_vr_menu_request_json,
};
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::write_vr_recommend_state_json_into;
use cranos_runtime::vr_livewin_gpucomp_hotpath::write_vr_menu_request_reply_json_into;
use cranvr_common::menu::Request;
use cranvr_proto::message::HostMsg;

use crate::{cpu, vr_menu};

use super::super::helpers::{build_unified_menu_json, recommend_state_view};
use super::super::state::Ipv4Outbox;
use super::pairing::{approve_pending_pairing, deny_pending_pairing};
use super::poll::{flush_ipv4_outbox, with_host};

pub fn toggle_local_game_options(program: String) {
    with_host(|st| {
        if st.open_game_options.as_deref() == Some(program.as_str()) {
            st.open_game_options = None;
        } else {
            st.open_game_options = Some(program);
        }
    });
}

pub fn respond_local_pairing(allow: bool) -> Option<String> {
    let res = if allow {
        approve_pending_pairing(None)
    } else {
        deny_pending_pairing()
    };
    match res {
        Ok(msg) => Some(msg),
        Err(err) => Some(err),
    }
}

pub fn trigger_local_recording() {
    let now_ns = cpu::now_nanos();
    let mut outbox = Ipv4Outbox::new();
    with_host(|st| {
        let mut out_tcp = core::mem::take(&mut st.tcp_scratch);
        out_tcp.clear();
        st.toggle_recording(now_ns, &mut out_tcp);
        if let Some(transport) = st.session.as_ref().map(|s| s.transport) {
            st.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, &mut outbox);
        }
        st.reclaim_tcp_scratch(out_tcp);
        st.flush_usb_tx();
    });
    flush_ipv4_outbox(&mut outbox);
}

pub fn trigger_local_screenshot() {
    let now_ns = cpu::now_nanos();
    let mut outbox = Ipv4Outbox::new();
    with_host(|st| {
        let mut out_tcp = core::mem::take(&mut st.tcp_scratch);
        out_tcp.clear();
        st.take_screenshot(&mut out_tcp);
        if let Some(transport) = st.session.as_ref().map(|s| s.transport) {
            st.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, &mut outbox);
        }
        st.reclaim_tcp_scratch(out_tcp);
        st.flush_usb_tx();
    });
    flush_ipv4_outbox(&mut outbox);
}

pub fn open_local_headset_menu() {
    let now_ns = cpu::now_nanos();
    let mut outbox = Ipv4Outbox::new();
    with_host(|st| {
        let mut out_tcp = core::mem::take(&mut st.tcp_scratch);
        out_tcp.clear();
        let transport = st.session.as_mut().and_then(|s| {
            if !s.core.is_running() {
                return None;
            }
            let _ = s.core.send_control(&HostMsg::OpenMenu, &mut out_tcp);
            Some(s.transport)
        });
        if let Some(tr) = transport {
            st.emit_tcp_slice_to_peer(tr, &out_tcp, now_ns, &mut outbox);
        }
        st.reclaim_tcp_scratch(out_tcp);
        st.flush_usb_tx();
    });
    flush_ipv4_outbox(&mut outbox);
}

pub fn apply_local_controls(change: cranvr_menu_ui::ControlsChange) {
    with_host(|st| {
        match change {
            cranvr_menu_ui::ControlsChange::Set {
                hand,
                control,
                action,
            } => {
                st.vr_settings.controls.set(hand, control, action);
            }
            cranvr_menu_ui::ControlsChange::MenuHand(choice) => {
                st.vr_settings.controls.menu_hand = choice;
            }
            cranvr_menu_ui::ControlsChange::ModelsInGame(choice) => {
                st.vr_settings.controls.models_in_game = choice;
            }
            cranvr_menu_ui::ControlsChange::Reset => {
                st.vr_settings.controls = cranvr_common::controls::Controls::default();
            }
            cranvr_menu_ui::ControlsChange::RestoreMenuButtons => {
                st.vr_settings.controls.restore_menu_buttons();
            }
        }
        let _ = vr_menu::save_vr_settings(&st.vr_settings);
    });
}

/// Returns the canonical `vr-menu.json` payload (shared with Quest 3 and macOS `cranvr-app`)
/// for `GET /vr/menu`. Safe to call while holding `NET_STATE` (acquires only `VR_HOST`).
pub fn menu_json() -> String {
    with_host(|st| {
        vr_menu::sync_audio_config_to_settings(&crate::audio::config(), &mut st.vr_settings);
        build_unified_menu_json(
            st.session.as_ref(),
            &st.vr_settings,
            &st.paired_keys,
            &st.recommend,
            &st.menu_log,
            st.log_watching,
            st.local_notice.as_deref(),
        )
    })
}

/// Applies a JSON-encoded `cranvr_common::menu::Request` from `POST /vr/menu/request`
/// through the exact same unified handler used by Quest 3 and the local CranVR window.
pub fn apply_menu_request_json(payload: &str) -> Result<String, String> {
    let parsed = parse_vr_menu_request_json(payload)
        .map_err(|_| String::from("Expected JSON menu request body."))?
        .ok_or_else(|| String::from("Invalid cranvr menu request JSON."))?;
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
    let now_ns = cpu::now_nanos();
    let mut outbox = Ipv4Outbox::new();
    let (notice, recommend_raw) = with_host(|st| {
        let notice = st.apply_unified_request(req, now_ns, &mut outbox);
        st.flush_usb_tx();
        let mut recommend_raw = String::with_capacity(512);
        let rec_view = recommend_state_view(&st.recommend);
        write_vr_recommend_state_json_into(&mut recommend_raw, &rec_view);
        (notice, recommend_raw)
    });
    flush_ipv4_outbox(&mut outbox);
    let mut out = String::with_capacity(64 + recommend_raw.len());
    write_vr_menu_request_reply_json_into(&mut out, notice.as_deref(), &recommend_raw);
    Ok(out)
}

/// Applies a `cranvr_common::menu::Request` triggered from the standalone CranOS `CranVR` app.
pub fn apply_local_menu_request(req: Request) -> Option<String> {
    let now_ns = cpu::now_nanos();
    let mut outbox = Ipv4Outbox::new();
    let note = with_host(|st| {
        let res = st.apply_unified_request(req, now_ns, &mut outbox);
        st.flush_usb_tx();
        res
    });
    flush_ipv4_outbox(&mut outbox);
    note
}
