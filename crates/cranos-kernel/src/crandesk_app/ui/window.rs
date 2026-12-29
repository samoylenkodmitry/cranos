use alloc::rc::Rc;
use alloc::string::String;
use alloc::sync::Arc;
use core::cell::RefCell;
use core::sync::atomic::Ordering;

use cranos_runtime::crandesk_wire::CRANDESK_PORT;
use cranos_runtime::kernel_apps_bridge_hotpath::{
    write_crandesk_detail_into, write_crandesk_host_port_into,
};
use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::UiFingerprintHasher;
use cranos_shell::controls::Action;
use cranpose::rememberWindowStateAt;
use cranpose_core::remember;
use cranpose_ui::{FocusRequester, Modifier, Size};

use crate::app_window::{AppWindow, Limits};
use crate::net;

use super::super::input::forward_key_event;
use super::super::state::{CranDeskState, REVISION, STATE, bump_rev, close_window};
use super::lobby::{Props as LobbyProps, render_lobby};
use super::theme::{MountCache, ViewerSnapshot};
use super::viewer::{Context as ViewerContext, render_viewer};

pub(in crate::crandesk_app) fn mount() {
    let _rev = REVISION.load(Ordering::Acquire);
    let (sharing, peers, status, answered, win_w, win_h, viewer) = {
        let mut st = STATE.lock();
        if !st.window_open {
            return;
        }
        let viewer = st.session.as_ref().map(|s| ViewerSnapshot {
            host_name: s.host_name.snapshot(),
            ip: s.peer_ip,
            port: s.peer_port,
            bitmap: s.bitmap.clone(),
            frame_w: s.tiles.width,
            frame_h: s.tiles.height,
            display_w: s.display_w,
            display_h: s.display_h,
            cursor_x: s.cursor_x,
            cursor_y: s.cursor_y,
            cursor_visible: s.cursor_visible,
            fps: s.fps,
            rtt_us: s.rtt_us,
        });
        let peers = if viewer.is_none() {
            st.peers_arc.as_ref().map(Arc::clone)
        } else {
            None
        };
        let status = if viewer.as_ref().is_none_or(|v| v.bitmap.is_none()) {
            let CranDeskState {
                status, status_arc, ..
            } = &mut *st;
            status_arc.sync_from(status)
        } else {
            None
        };
        (
            st.sharing,
            peers,
            status,
            st.last_queries_answered,
            st.window_w,
            st.window_h,
            viewer,
        )
    };

    let (ip, usb_adb_serial) = if viewer.is_none() {
        (
            net::ip_string(),
            crate::xhci::adb_info().map(|info| info.serial),
        )
    } else {
        (String::new(), None)
    };

    cranpose::key(0x4352_444b_0000_0001u64, move || {
        let win_state = rememberWindowStateAt(120.0, 72.0, 960.0, 640.0);
        let focus = remember(FocusRequester::new).with(Clone::clone);
        let cache = remember(|| Rc::new(RefCell::new(MountCache::default()))).with(Rc::clone);
        let has_viewer = viewer.is_some();
        let detail = {
            let mut c = cache.borrow_mut();
            let mut h = UiFingerprintHasher::new();
            match &viewer {
                Some(v) => {
                    let hname = v.host_name.as_deref().unwrap_or("");
                    h.write_u64(1);
                    h.write_str(hname);
                    h.write_bytes(&v.ip);
                    h.write_u64(u64::from(v.port));
                    String::from(c.detail.get_or_write(h.finish(), |buf| {
                        write_crandesk_detail_into(buf, hname, v.ip, v.port);
                    }))
                }
                None => {
                    h.write_u64(0);
                    h.write_str(&ip);
                    h.write_u64(u64::from(CRANDESK_PORT));
                    String::from(c.detail.get_or_write(h.finish(), |buf| {
                        write_crandesk_host_port_into(buf, &ip, CRANDESK_PORT);
                    }))
                }
            }
        };
        let win = AppWindow {
            id: String::from("crandesk"),
            title: String::from("CranDesk"),
            detail,
            state: win_state,
            active: true,
            limits: Some(Limits {
                min: Size::new(420.0, 300.0),
                max: Size::new(1920.0, 1200.0),
            }),
            on_close: Action::new(close_window),
            on_resized: Rc::new(|w, h| {
                let mut st = STATE.lock();
                st.window_w = w.max(420.0);
                st.window_h = h.max(300.0);
                bump_rev();
            }),
            inset: 48.0,
        };
        let key_mod = Modifier::empty().on_preview_key_event(move |ev| {
            if has_viewer {
                forward_key_event(ev)
            } else {
                false
            }
        });
        AppWindow(
            win,
            key_mod,
            || {},
            move || {
                if let Some(ref v) = viewer {
                    render_viewer(
                        v,
                        ViewerContext {
                            win_w,
                            win_h,
                            focus: &focus,
                            cache: &cache,
                            status: status.as_ref(),
                        },
                    );
                    return;
                }
                render_lobby(LobbyProps {
                    sharing,
                    peers: peers.as_ref(),
                    status: status.as_ref(),
                    answered,
                    ip: &ip,
                    usb_adb_serial: usb_adb_serial.as_deref(),
                    cache: &cache,
                });
            },
        );
    });
}
