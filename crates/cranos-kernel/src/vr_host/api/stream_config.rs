use alloc::string::String;

use cranos_runtime::kernel_vr_drv_build_desk_hotpath::{
    apply_vr_stream_config_json, assign_str_reusing_capacity,
};
use cranos_runtime::vr_livewin_gpucomp_hotpath::{
    write_vr_stream_config_json_into, write_vr_stream_update_json_into,
};
use cranvr_proto::message::HostMsg;

use crate::{cpu, kprintln, vr_menu, vr_runtime};

use super::super::helpers::*;
use super::super::state::Ipv4Outbox;
use super::poll::{flush_ipv4_outbox, host_lock, with_host};

/// Returns current VR stream preferences and active negotiated stream parameters for
/// `GET /vr/stream`. Safe to call while holding `NET_STATE` (acquires only `VR_HOST`).
pub fn stream_config_json() -> String {
    with_host(|st| {
        let active_stream = st
            .session
            .as_ref()
            .and_then(|s| s.stream.as_ref())
            .map(stream_params_view);
        let timing = st.session.as_ref().map(timing_view);
        let mut out = String::with_capacity(512);
        write_vr_stream_config_json_into(
            &mut out,
            st.stream_prefs,
            active_stream.as_ref(),
            timing.as_ref(),
        );
        out
    })
}

/// Updates VR stream presentation preferences from `POST /vr/stream` JSON payload, applying them
/// immediately to any connected Quest 3 session and refreshing the headset hand menu.
///
/// Must be invoked from `PendingHttpAction` on BSP (outside `NET_STATE`).
/// Returns the answer and the one for a disk that does not take the change later.
pub fn update_stream_config(payload: &str) -> Result<[String; 2], String> {
    let mut outbox = Ipv4Outbox::new();
    let res = with_host(|st| {
        let mut next = st.stream_prefs;
        let mut scratch = String::with_capacity(64);
        apply_vr_stream_config_json(payload, &mut scratch, &mut next)?;
        let now_ns = cpu::now_nanos();
        let prev = st.stream_prefs;
        st.stream_prefs = next;
        vr_menu::sync_stream_prefs_to_settings(st.stream_prefs, &mut st.vr_settings);
        let _ = vr_menu::save_vr_settings(&st.vr_settings);
        let (outcome, not_saved) = match st.apply_stream_prefs() {
            Ok(msg) => {
                let save_res = crate::system_config::save_vr_stream(st.stream_prefs);
                let out = cranos_runtime::system_config::stream_save_outcome(
                    &msg,
                    save_res.as_ref().map(|&()| ()).map_err(String::as_str),
                );
                if let Some(ref warn) = out.warning {
                    kprintln!("[vr] Stream config applied for session only ({warn})");
                }
                (
                    out,
                    cranos_runtime::system_config::stream_save_outcome(
                        &msg,
                        Err("the boot disk did not take the change"),
                    ),
                )
            }
            Err(err) => {
                st.stream_prefs = prev;
                vr_menu::sync_stream_prefs_to_settings(st.stream_prefs, &mut st.vr_settings);
                return Err(err);
            }
        };
        let mut menu_emit = None;
        let mut out_tcp = core::mem::take(&mut st.tcp_scratch);
        out_tcp.clear();
        if let Some(sess) = st.session.as_mut()
            && sess.core.is_running()
        {
            assign_str_reusing_capacity(
                sess.menu_notice.get_or_insert_with(String::new),
                &outcome.message,
            );
            vr_menu::sync_audio_config_to_settings(&crate::audio::config(), &mut st.vr_settings);
            let menu = build_unified_menu_json(
                Some(sess),
                &st.vr_settings,
                &st.paired_keys,
                &st.recommend,
                &st.menu_log,
                st.log_watching,
                st.local_notice.as_deref(),
            );
            assign_str_reusing_capacity(&mut sess.last_menu_json, &menu);
            let status = build_menu_status_json(sess);
            let _ = sess.core.send_control(&HostMsg::Menu(menu), &mut out_tcp);
            let _ = sess
                .core
                .send_control(&HostMsg::MenuStatus(status), &mut out_tcp);
            menu_emit = Some(sess.transport);
        }
        if let Some(transport) = menu_emit {
            st.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, &mut outbox);
        }
        st.reclaim_tcp_scratch(out_tcp);
        st.flush_usb_tx();
        let active_stream = st
            .session
            .as_ref()
            .and_then(|s| s.stream.as_ref())
            .map(stream_params_view);
        Ok([outcome, not_saved].map(|outcome| {
            let mut out = String::with_capacity(384);
            write_vr_stream_update_json_into(
                &mut out,
                outcome.persisted,
                outcome.warning.as_deref(),
                &outcome.message,
                st.stream_prefs,
                active_stream.as_ref(),
            );
            out
        }))
    });
    flush_ipv4_outbox(&mut outbox);
    res
}

/// Applies persisted VR stream and floor preferences from `system_config` to any live session.
pub fn sync_from_system_config(vr: &cranos_runtime::system_config::VrConfig) {
    let mut outbox = Ipv4Outbox::new();
    let now_ns = cpu::now_nanos();
    {
        let mut guard = host_lock();
        let Some(st) = guard.as_mut().filter(|st| st.initialized) else {
            return;
        };
        let stream_changed = st.stream_prefs != vr.stream;
        st.stream_prefs = vr.stream;
        vr_menu::sync_stream_prefs_to_settings(vr.stream, &mut st.vr_settings);
        if stream_changed {
            let _ = vr_menu::save_vr_settings(&st.vr_settings);
        }
        let notice = if stream_changed {
            st.apply_stream_prefs().ok()
        } else {
            None
        };
        let mut menu_emit = None;
        let mut out_tcp = core::mem::take(&mut st.tcp_scratch);
        out_tcp.clear();
        if let Some(sess) = st.session.as_mut() {
            if let Some(raw_y) = sess.last_raw_floor_y {
                vr_runtime::push_floor(vr.apply_floor_offset(raw_y));
            }
            if sess.core.is_running() {
                if let Some(msg) = notice {
                    sess.menu_notice = Some(msg);
                }
                vr_menu::sync_audio_config_to_settings(
                    &crate::audio::config(),
                    &mut st.vr_settings,
                );
                let menu = build_unified_menu_json(
                    Some(sess),
                    &st.vr_settings,
                    &st.paired_keys,
                    &st.recommend,
                    &st.menu_log,
                    st.log_watching,
                    st.local_notice.as_deref(),
                );
                assign_str_reusing_capacity(&mut sess.last_menu_json, &menu);
                let status = build_menu_status_json(sess);
                let _ = sess.core.send_control(&HostMsg::Menu(menu), &mut out_tcp);
                let _ = sess
                    .core
                    .send_control(&HostMsg::MenuStatus(status), &mut out_tcp);
                menu_emit = Some(sess.transport);
            }
        }
        if let Some(transport) = menu_emit {
            st.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, &mut outbox);
        }
        st.reclaim_tcp_scratch(out_tcp);
        st.flush_usb_tx();
    }
    flush_ipv4_outbox(&mut outbox);
}
