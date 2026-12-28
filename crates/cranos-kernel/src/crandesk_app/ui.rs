use alloc::rc::Rc;
use alloc::string::String;
use alloc::sync::Arc;
use core::cell::RefCell;
use core::sync::atomic::Ordering;

use cranos_runtime::crandesk_wire::{CRANDESK_PORT, InputAction, MouseButton};
use cranos_runtime::kernel_apps_bridge_hotpath::{
    write_crandesk_detail_into, write_crandesk_host_port_into, write_crandesk_hud_line_into,
    write_crandesk_lan_subtitle_into, write_crandesk_peer_label_into,
};
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::{
    crandesk_canvas_size, crandesk_normalize_cursor, write_crandesk_usb_label_into,
};
use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::{
    CachedString, UiFingerprintHasher, crandesk_fit_rect, crandesk_pointer_norm,
};
use cranos_shell::controls::Action;
use cranpose::text::{FontWeight, TextUnit};
use cranpose::{prelude::*, rememberWindowStateAt};
use cranpose_core::remember;
use cranpose_ui::{
    Alignment, BoxSpec, Color, ColumnSpec, FocusRequester, HorizontalAlignment, ImageBitmap,
    ImageSampling, LinearArrangement, Modifier, Rect, RowSpec, Size, VerticalAlignment,
};

use crate::app_window::{AppWindow, HEADER_H, Limits};
use crate::net;

use super::input::{forward_key_event, map_mouse_button};
use super::state::{
    CranDeskState, PendingAction, REVISION, STATE, VIEWER_HEADER_H, bump_rev, close_window,
    connect_peer, disconnect, launch_usb_android, queue_action, queue_input, toggle_sharing,
    trigger_scan,
};

fn style(size: f32, color: Color, bold: bool) -> TextStyle {
    TextStyle {
        span_style: SpanStyle {
            color: Some(color),
            font_size: TextUnit::Sp(size),
            font_weight: bold.then_some(FontWeight::BOLD),
            ..Default::default()
        },
        ..Default::default()
    }
}

struct ViewerSnapshot {
    host_name: Option<Arc<str>>,
    ip: [u8; 4],
    port: u16,
    bitmap: Option<ImageBitmap>,
    frame_w: u32,
    frame_h: u32,
    display_w: u32,
    display_h: u32,
    cursor_x: i32,
    cursor_y: i32,
    cursor_visible: bool,
    fps: u32,
    rtt_us: Option<u32>,
}

#[derive(Default)]
struct CranDeskMountCache {
    detail: CachedString,
    hud_line: CachedString,
    lan_sub: CachedString,
    usb_label: CachedString,
}

pub(super) fn mount() {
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

    let (ip, usb_adb_attached) = if viewer.is_none() {
        (net::ip_string(), crate::xhci::adb_info())
    } else {
        (String::new(), None)
    };
    let card_bg = Color::rgba(0.11, 0.125, 0.16, 1.0);
    let green = Color::rgba(0.16, 0.72, 0.42, 1.0);
    let blue = Color::rgba(0.20, 0.48, 0.92, 1.0);
    let red = Color::rgba(0.76, 0.22, 0.24, 1.0);
    let muted = Color::rgba(0.62, 0.66, 0.74, 1.0);
    let btn_bg = Color::rgba(0.20, 0.23, 0.29, 1.0);

    cranpose::key(0x4352_444b_0000_0001u64, move || {
        let win_state = rememberWindowStateAt(120.0, 72.0, 960.0, 640.0);
        let focus = remember(FocusRequester::new).with(Clone::clone);
        let cache =
            remember(|| Rc::new(RefCell::new(CranDeskMountCache::default()))).with(Rc::clone);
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
                    let (canvas_w, canvas_h) =
                        crandesk_canvas_size(win_w, win_h, HEADER_H, VIEWER_HEADER_H);
                    let fw = if v.frame_w > 0 {
                        v.frame_w
                    } else {
                        v.display_w
                    };
                    let fh = if v.frame_h > 0 {
                        v.frame_h
                    } else {
                        v.display_h
                    };
                    let hud_cache = Rc::clone(&cache);
                    {
                        let mut c = hud_cache.borrow_mut();
                        let hname = v.host_name.as_deref().unwrap_or("");
                        let mut h = UiFingerprintHasher::new();
                        h.write_str(hname);
                        h.write_u64(u64::from(fw));
                        h.write_u64(u64::from(fh));
                        h.write_u64(u64::from(v.fps));
                        h.write_opt_u64(v.rtt_us.map(u64::from));
                        c.hud_line.get_or_write(h.finish(), |buf| {
                            write_crandesk_hud_line_into(buf, hname, fw, fh, v.fps, v.rtt_us);
                        });
                    }
                    let bmp_outer = v.bitmap.clone();
                    let waiting = bmp_outer.is_none();
                    let cur_vis = v.cursor_visible;
                    let cur_nx = crandesk_normalize_cursor(v.cursor_x, v.display_w);
                    let cur_ny = crandesk_normalize_cursor(v.cursor_y, v.display_h);
                    let focus_outer = focus.clone();
                    let status_outer = if waiting {
                        status.as_ref().map(Arc::clone)
                    } else {
                        None
                    };

                    Column(
                        Modifier::empty()
                            .fill_max_size()
                            .background(Color::rgba(0.04, 0.05, 0.07, 1.0)),
                        ColumnSpec::new()
                            .vertical_arrangement(LinearArrangement::spaced_by(0.0))
                            .horizontal_alignment(HorizontalAlignment::Start),
                        move || {
                            let hud_cache = Rc::clone(&hud_cache);
                            Row(
                                Modifier::empty()
                                    .fill_max_width()
                                    .height(VIEWER_HEADER_H)
                                    .background(Color::rgba(0.09, 0.10, 0.13, 1.0))
                                    .padding_symmetric(10.0, 4.0),
                                RowSpec::new()
                                    .horizontal_arrangement(LinearArrangement::SpaceBetween)
                                    .vertical_alignment(VerticalAlignment::CenterVertically),
                                move || {
                                    Text(
                                        String::from(hud_cache.borrow().hud_line.as_str()),
                                        Modifier::empty(),
                                        style(12.0, Color::WHITE, false),
                                    );
                                    Row(
                                        Modifier::empty(),
                                        RowSpec::new()
                                            .horizontal_arrangement(LinearArrangement::spaced_by(
                                                6.0,
                                            ))
                                            .vertical_alignment(
                                                VerticalAlignment::CenterVertically,
                                            ),
                                        move || {
                                            Box(
                                                Modifier::empty()
                                                    .background(btn_bg)
                                                    .rounded_corners(5.0)
                                                    .padding_symmetric(8.0, 4.0)
                                                    .clickable(|_| {
                                                        queue_action(PendingAction::RequestKeyframe)
                                                    }),
                                                BoxSpec::new().content_alignment(Alignment::CENTER),
                                                || {
                                                    Text(
                                                        "Refresh",
                                                        Modifier::empty(),
                                                        style(11.0, Color::WHITE, false),
                                                    );
                                                },
                                            );
                                            Box(
                                                Modifier::empty()
                                                    .background(red)
                                                    .rounded_corners(5.0)
                                                    .padding_symmetric(8.0, 4.0)
                                                    .clickable(|_| disconnect()),
                                                BoxSpec::new().content_alignment(Alignment::CENTER),
                                                || {
                                                    Text(
                                                        "Disconnect",
                                                        Modifier::empty(),
                                                        style(11.0, Color::WHITE, true),
                                                    );
                                                },
                                            );
                                        },
                                    );
                                },
                            );

                            let bmp = bmp_outer.clone();
                            let click_focus = focus_outer.clone();
                            let status_wait = status_outer.as_ref().map(Arc::clone);
                            Box(
                                Modifier::empty()
                                    .focus_requester(&focus_outer)
                                    .focus_target()
                                    .size_points(canvas_w, canvas_h)
                                    .clip_to_bounds()
                                    .background(Color::BLACK)
                                    .draw_behind(move |scope| {
                                        if let Some(ref img) = bmp {
                                            let (ox, oy, dw, dh) = crandesk_fit_rect(
                                                scope.size().width,
                                                scope.size().height,
                                                img.width(),
                                                img.height(),
                                            );
                                            let rect = Rect {
                                                x: ox,
                                                y: oy,
                                                width: dw,
                                                height: dh,
                                            };
                                            scope.draw_image_at_sampled(
                                                rect,
                                                img.clone(),
                                                1.0,
                                                None,
                                                ImageSampling::Linear,
                                            );
                                            if cur_vis {
                                                let cx = ox + cur_nx * dw;
                                                let cy = oy + cur_ny * dh;
                                                scope.draw_rect_at(
                                                    Rect {
                                                        x: cx - 4.0,
                                                        y: cy - 4.0,
                                                        width: 8.0,
                                                        height: 8.0,
                                                    },
                                                    cranpose_ui::Brush::solid(Color::rgba(
                                                        0.0, 0.0, 0.0, 0.8,
                                                    )),
                                                );
                                                scope.draw_rect_at(
                                                    Rect {
                                                        x: cx - 3.0,
                                                        y: cy - 3.0,
                                                        width: 6.0,
                                                        height: 6.0,
                                                    },
                                                    cranpose_ui::Brush::solid(Color::rgba(
                                                        1.0, 1.0, 1.0, 0.95,
                                                    )),
                                                );
                                            }
                                        }
                                    })
                                    .pointer_input(0x4352_444b_u64, move |scope| {
                                        let focus = click_focus.clone();
                                        async move {
                                            scope
                                                .await_pointer_event_scope(|events| async move {
                                                    loop {
                                                        let ev = events.await_pointer_event().await;
                                                        let (nx, ny) = crandesk_pointer_norm(
                                                            ev.position.x,
                                                            ev.position.y,
                                                            canvas_w,
                                                            canvas_h,
                                                            fw,
                                                            fh,
                                                        );
                                                        match ev.kind {
                                                            PointerEventKind::Move => {
                                                                queue_input(
                                                                    InputAction::PointerMoveAbs {
                                                                        x: nx,
                                                                        y: ny,
                                                                    },
                                                                    false,
                                                                );
                                                            }
                                                            PointerEventKind::Down => {
                                                                let _ = focus.request_focus();
                                                                queue_input(
                                                                    InputAction::PointerButton {
                                                                        button: MouseButton::Left,
                                                                        pressed: true,
                                                                        x: nx,
                                                                        y: ny,
                                                                    },
                                                                    true,
                                                                );
                                                            }
                                                            PointerEventKind::Up
                                                            | PointerEventKind::Cancel => {
                                                                queue_input(
                                                                    InputAction::PointerButton {
                                                                        button: MouseButton::Left,
                                                                        pressed: false,
                                                                        x: nx,
                                                                        y: ny,
                                                                    },
                                                                    true,
                                                                );
                                                            }
                                                            PointerEventKind::ButtonDown(btn) => {
                                                                let _ = focus.request_focus();
                                                                queue_input(
                                                                    InputAction::PointerButton {
                                                                        button: map_mouse_button(
                                                                            btn,
                                                                        ),
                                                                        pressed: true,
                                                                        x: nx,
                                                                        y: ny,
                                                                    },
                                                                    true,
                                                                );
                                                            }
                                                            PointerEventKind::ButtonUp(btn) => {
                                                                queue_input(
                                                                    InputAction::PointerButton {
                                                                        button: map_mouse_button(
                                                                            btn,
                                                                        ),
                                                                        pressed: false,
                                                                        x: nx,
                                                                        y: ny,
                                                                    },
                                                                    true,
                                                                );
                                                            }
                                                            PointerEventKind::Scroll => {
                                                                queue_input(
                                                                    InputAction::Scroll {
                                                                        dx: ev.scroll_delta.x,
                                                                        dy: ev.scroll_delta.y,
                                                                    },
                                                                    false,
                                                                );
                                                            }
                                                            _ => {}
                                                        }
                                                    }
                                                })
                                                .await;
                                        }
                                    }),
                                BoxSpec::new().content_alignment(Alignment::CENTER),
                                move || {
                                    if waiting {
                                        Text(
                                            String::from(status_wait.as_deref().unwrap_or("")),
                                            Modifier::empty(),
                                            style(14.0, muted, false),
                                        );
                                    }
                                },
                            );
                        },
                    );
                    return;
                }

                // Lobby view (discovery + USB Android ADB launcher).
                let has_usb_serial = {
                    let mut c = cache.borrow_mut();
                    let mut h_lan = UiFingerprintHasher::new();
                    h_lan.write_str(&ip);
                    h_lan.write_u64(u64::from(CRANDESK_PORT));
                    h_lan.write_u64(answered);
                    c.lan_sub.get_or_write(h_lan.finish(), |buf| {
                        write_crandesk_lan_subtitle_into(buf, &ip, CRANDESK_PORT, answered);
                    });
                    match &usb_adb_attached {
                        Some(info) if !info.serial.is_empty() => {
                            let mut h_usb = UiFingerprintHasher::new();
                            h_usb.write_str(&info.serial);
                            c.usb_label.get_or_write(h_usb.finish(), |buf| {
                                write_crandesk_usb_label_into(buf, Some(&info.serial));
                            });
                            true
                        }
                        _ => false,
                    }
                };
                let usb_static: &'static str = match &usb_adb_attached {
                    Some(_) => "USB Android (Ready)",
                    None => "USB Android",
                };
                let usb_bg = if usb_adb_attached.is_some() {
                    blue
                } else {
                    btn_bg
                };

                Column(
                    Modifier::empty()
                        .fill_max_size()
                        .background(Color::rgba(0.06, 0.07, 0.09, 1.0))
                        .padding(16.0),
                    ColumnSpec::new()
                        .vertical_arrangement(LinearArrangement::spaced_by(12.0))
                        .horizontal_alignment(HorizontalAlignment::Start),
                    {
                        let cache_col = Rc::clone(&cache);
                        let status = status.as_ref().map(Arc::clone);
                        let peers = peers.as_ref().map(Arc::clone);
                        move || {
                            Row(
                                Modifier::empty().fill_max_width(),
                                RowSpec::new()
                                    .horizontal_arrangement(LinearArrangement::SpaceBetween)
                                    .vertical_alignment(VerticalAlignment::CenterVertically),
                                {
                                    let cache_row = Rc::clone(&cache_col);
                                    move || {
                                        Column(
                                            Modifier::empty(),
                                            ColumnSpec::new()
                                                .vertical_arrangement(LinearArrangement::spaced_by(
                                                    2.0,
                                                ))
                                                .horizontal_alignment(HorizontalAlignment::Start),
                                            {
                                                let cache_lan = Rc::clone(&cache_row);
                                                move || {
                                                    Text(
                                                        "CranDesk (Native)",
                                                        Modifier::empty(),
                                                        style(18.0, Color::WHITE, true),
                                                    );
                                                    Text(
                                                        String::from(
                                                            cache_lan.borrow().lan_sub.as_str(),
                                                        ),
                                                        Modifier::empty(),
                                                        style(12.0, muted, false),
                                                    );
                                                }
                                            },
                                        );
                                        Row(
                                            Modifier::empty(),
                                            RowSpec::new()
                                                .horizontal_arrangement(
                                                    LinearArrangement::spaced_by(8.0),
                                                )
                                                .vertical_alignment(
                                                    VerticalAlignment::CenterVertically,
                                                ),
                                            {
                                                let cache_usb = Rc::clone(&cache_row);
                                                move || {
                                                    Box(
                                                        Modifier::empty()
                                                            .background(usb_bg)
                                                            .rounded_corners(6.0)
                                                            .padding_symmetric(10.0, 6.0)
                                                            .clickable(|_| launch_usb_android()),
                                                        BoxSpec::new()
                                                            .content_alignment(Alignment::CENTER),
                                                        {
                                                            let cache_usb = Rc::clone(&cache_usb);
                                                            move || {
                                                                if has_usb_serial {
                                                                    Text(
                                                                        String::from(
                                                                            cache_usb
                                                                                .borrow()
                                                                                .usb_label
                                                                                .as_str(),
                                                                        ),
                                                                        Modifier::empty(),
                                                                        style(
                                                                            12.0,
                                                                            Color::WHITE,
                                                                            true,
                                                                        ),
                                                                    );
                                                                } else {
                                                                    Text(
                                                                        usb_static,
                                                                        Modifier::empty(),
                                                                        style(
                                                                            12.0,
                                                                            Color::WHITE,
                                                                            true,
                                                                        ),
                                                                    );
                                                                }
                                                            }
                                                        },
                                                    );
                                                    let label = if sharing {
                                                        "Sharing: ON"
                                                    } else {
                                                        "Paused"
                                                    };
                                                    let bg = if sharing { green } else { btn_bg };
                                                    Box(
                                                        Modifier::empty()
                                                            .background(bg)
                                                            .rounded_corners(6.0)
                                                            .padding_symmetric(10.0, 6.0)
                                                            .clickable(|_| toggle_sharing()),
                                                        BoxSpec::new()
                                                            .content_alignment(Alignment::CENTER),
                                                        move || {
                                                            Text(
                                                                label,
                                                                Modifier::empty(),
                                                                style(12.0, Color::WHITE, true),
                                                            );
                                                        },
                                                    );
                                                    Box(
                                                        Modifier::empty()
                                                            .background(btn_bg)
                                                            .rounded_corners(6.0)
                                                            .padding_symmetric(10.0, 6.0)
                                                            .clickable(|_| trigger_scan()),
                                                        BoxSpec::new()
                                                            .content_alignment(Alignment::CENTER),
                                                        || {
                                                            Text(
                                                                "Scan",
                                                                Modifier::empty(),
                                                                style(12.0, Color::WHITE, false),
                                                            );
                                                        },
                                                    );
                                                }
                                            },
                                        );
                                    }
                                },
                            );

                            Text(
                                String::from(status.as_deref().unwrap_or("")),
                                Modifier::empty(),
                                style(12.0, muted, false),
                            );

                            if let Some(ref peer_list) = peers {
                                for idx in 0..peer_list.len() {
                                    let peers_click = Arc::clone(peer_list);
                                    let peers_row = Arc::clone(peer_list);
                                    Box(
                                        Modifier::empty()
                                            .fill_max_width()
                                            .background(card_bg)
                                            .rounded_corners(8.0)
                                            .padding(10.0)
                                            .clickable(move |_| {
                                                if let Some(p) = peers_click.get(idx) {
                                                    connect_peer(p.ip, p.port, p.name.clone());
                                                }
                                            }),
                                        BoxSpec::new().content_alignment(Alignment::CENTER_START),
                                        move || {
                                            let peers_row = Arc::clone(&peers_row);
                                            Row(
                                                Modifier::empty().fill_max_width(),
                                                RowSpec::new()
                                                    .horizontal_arrangement(
                                                        LinearArrangement::SpaceBetween,
                                                    )
                                                    .vertical_alignment(
                                                        VerticalAlignment::CenterVertically,
                                                    ),
                                                move || {
                                                    if let Some(p) = peers_row.get(idx) {
                                                        let badge = p.path_kind.label();
                                                        let mut label = String::with_capacity(
                                                            badge.len() + p.name.len() + 32,
                                                        );
                                                        write_crandesk_peer_label_into(
                                                            &mut label, badge, &p.name, p.ip,
                                                            p.port,
                                                        );
                                                        Text(
                                                            label,
                                                            Modifier::empty(),
                                                            style(13.0, Color::WHITE, false),
                                                        );
                                                    }
                                                    Text(
                                                        "Connect →",
                                                        Modifier::empty(),
                                                        style(12.0, green, true),
                                                    );
                                                },
                                            );
                                        },
                                    );
                                }
                            }
                        }
                    },
                );
            },
        );
    });
}
