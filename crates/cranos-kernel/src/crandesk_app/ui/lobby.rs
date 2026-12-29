use alloc::rc::Rc;
use alloc::string::String;
use alloc::sync::Arc;
use core::cell::RefCell;

use cranos_runtime::crandesk_wire::CRANDESK_PORT;
use cranos_runtime::kernel_apps_bridge_hotpath::{
    write_crandesk_lan_subtitle_into, write_crandesk_peer_label_into,
};
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::write_crandesk_usb_label_into;
use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::UiFingerprintHasher;
use cranpose::prelude::*;
use cranpose_ui::{
    Alignment, BoxSpec, Color, ColumnSpec, HorizontalAlignment, LinearArrangement, Modifier,
    RowSpec, VerticalAlignment,
};

use super::super::state::{
    DiscoveredPeer, connect_peer, launch_usb_android, toggle_sharing, trigger_scan,
};
use super::theme::{BLUE, BTN_BG, CARD_BG, GREEN, MUTED, MountCache, style};

pub(super) struct Props<'a> {
    pub(super) sharing: bool,
    pub(super) peers: Option<&'a Arc<[DiscoveredPeer]>>,
    pub(super) status: Option<&'a Arc<str>>,
    pub(super) answered: u64,
    pub(super) ip: &'a str,
    pub(super) usb_adb_serial: Option<&'a str>,
    pub(super) cache: &'a Rc<RefCell<MountCache>>,
}

pub(super) fn render_lobby(view: Props<'_>) {
    let has_usb_serial = {
        let mut c = view.cache.borrow_mut();
        let mut h_lan = UiFingerprintHasher::new();
        h_lan.write_str(view.ip);
        h_lan.write_u64(u64::from(CRANDESK_PORT));
        h_lan.write_u64(view.answered);
        c.lan_sub.get_or_write(h_lan.finish(), |buf| {
            write_crandesk_lan_subtitle_into(buf, view.ip, CRANDESK_PORT, view.answered);
        });
        match view.usb_adb_serial {
            Some(serial) if !serial.is_empty() => {
                let mut h_usb = UiFingerprintHasher::new();
                h_usb.write_str(serial);
                c.usb_label.get_or_write(h_usb.finish(), |buf| {
                    write_crandesk_usb_label_into(buf, Some(serial));
                });
                true
            }
            _ => false,
        }
    };
    let usb_static: &'static str = match view.usb_adb_serial {
        Some(_) => "USB Android (Ready)",
        None => "USB Android",
    };
    let usb_bg = if view.usb_adb_serial.is_some() {
        BLUE
    } else {
        BTN_BG
    };
    let sharing = view.sharing;
    let cache_col = Rc::clone(view.cache);
    let status = view.status.map(Arc::clone);
    let peers = view.peers.map(Arc::clone);

    Column(
        Modifier::empty()
            .fill_max_size()
            .background(Color::rgba(0.06, 0.07, 0.09, 1.0))
            .padding(16.0),
        ColumnSpec::new()
            .vertical_arrangement(LinearArrangement::spaced_by(12.0))
            .horizontal_alignment(HorizontalAlignment::Start),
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
                                .vertical_arrangement(LinearArrangement::spaced_by(2.0))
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
                                        String::from(cache_lan.borrow().lan_sub.as_str()),
                                        Modifier::empty(),
                                        style(12.0, MUTED, false),
                                    );
                                }
                            },
                        );
                        Row(
                            Modifier::empty(),
                            RowSpec::new()
                                .horizontal_arrangement(LinearArrangement::spaced_by(8.0))
                                .vertical_alignment(VerticalAlignment::CenterVertically),
                            {
                                let cache_usb = Rc::clone(&cache_row);
                                move || {
                                    Box(
                                        Modifier::empty()
                                            .background(usb_bg)
                                            .rounded_corners(6.0)
                                            .padding_symmetric(10.0, 6.0)
                                            .clickable(|_| launch_usb_android()),
                                        BoxSpec::new().content_alignment(Alignment::CENTER),
                                        {
                                            let cache_usb = Rc::clone(&cache_usb);
                                            move || {
                                                if has_usb_serial {
                                                    Text(
                                                        String::from(
                                                            cache_usb.borrow().usb_label.as_str(),
                                                        ),
                                                        Modifier::empty(),
                                                        style(12.0, Color::WHITE, true),
                                                    );
                                                } else {
                                                    Text(
                                                        usb_static,
                                                        Modifier::empty(),
                                                        style(12.0, Color::WHITE, true),
                                                    );
                                                }
                                            }
                                        },
                                    );
                                    let label = if sharing { "Sharing: ON" } else { "Paused" };
                                    let bg = if sharing { GREEN } else { BTN_BG };
                                    Box(
                                        Modifier::empty()
                                            .background(bg)
                                            .rounded_corners(6.0)
                                            .padding_symmetric(10.0, 6.0)
                                            .clickable(|_| toggle_sharing()),
                                        BoxSpec::new().content_alignment(Alignment::CENTER),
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
                                            .background(BTN_BG)
                                            .rounded_corners(6.0)
                                            .padding_symmetric(10.0, 6.0)
                                            .clickable(|_| trigger_scan()),
                                        BoxSpec::new().content_alignment(Alignment::CENTER),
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
                style(12.0, MUTED, false),
            );

            if let Some(ref peer_list) = peers {
                for idx in 0..peer_list.len() {
                    let peers_click = Arc::clone(peer_list);
                    let peers_row = Arc::clone(peer_list);
                    Box(
                        Modifier::empty()
                            .fill_max_width()
                            .background(CARD_BG)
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
                                    .horizontal_arrangement(LinearArrangement::SpaceBetween)
                                    .vertical_alignment(VerticalAlignment::CenterVertically),
                                move || {
                                    if let Some(p) = peers_row.get(idx) {
                                        let badge = p.path_kind.label();
                                        let mut label =
                                            String::with_capacity(badge.len() + p.name.len() + 32);
                                        write_crandesk_peer_label_into(
                                            &mut label, badge, &p.name, p.ip, p.port,
                                        );
                                        Text(
                                            label,
                                            Modifier::empty(),
                                            style(13.0, Color::WHITE, false),
                                        );
                                    }
                                    Text("Connect →", Modifier::empty(), style(12.0, GREEN, true));
                                },
                            );
                        },
                    );
                }
            }
        },
    );
}
