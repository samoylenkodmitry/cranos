//! Standalone CranVR native application window (`AppId::CranVr`).
//!
//! Renders `cranvr_common::menu::Page` entries directly through the shared `cranvr-menu-ui`
//! crate so bare-metal CranOS and macOS `cranvr-app` execute the exact same Cranpose UI code.

use alloc::format;
use alloc::rc::Rc;
use alloc::string::String;
use core::cell::RefCell;

use cranpose::prelude::*;
use cranvr_menu_ui::{MenuCallbacks, MenuPageCard};

use crate::desktop_apps::{DeBtn, DeChip, de_txt};
use crate::ui::{UiAction, UiShared};
use crate::vr_host::LocalVrMenuSnapshot;

#[composable(no_skip)]
pub fn CranVrWindowView(
    snap: Rc<LocalVrMenuSnapshot>,
    active_page_id: String,
    scroll: ScrollState,
    shared: Rc<RefCell<UiShared>>,
) {
    let accent_cyan = Color::from_rgb_u8(56, 189, 248);
    let accent_green = Color::from_rgb_u8(74, 222, 128);
    let accent_amber = Color::from_rgb_u8(251, 191, 36);
    let text_muted = Color::from_rgb_u8(142, 158, 184);

    let status_line = if snap.connected {
        let name = snap.headset_name.as_deref().unwrap_or("Quest Headset");
        let tr = snap.transport.as_deref().unwrap_or("link");
        format!("Connected: {name} ({tr})")
    } else if let Some(ref code) = snap.pending_code {
        format!("Pairing requested — code {code}")
    } else {
        String::from("Waiting for Quest 3 over USB 3.0 or Wi-Fi/LAN")
    };
    let status_color = if snap.connected {
        accent_green
    } else if snap.pending_code.is_some() {
        accent_amber
    } else {
        text_muted
    };

    let selected_page = snap
        .pages
        .iter()
        .find(|p| p.id == active_page_id)
        .or_else(|| snap.pages.first())
        .cloned();
    let selected_id = selected_page
        .as_ref()
        .map(|p| p.id.clone())
        .unwrap_or_default();
    let page_tabs: alloc::vec::Vec<(String, String)> = snap
        .pages
        .iter()
        .filter(|p| p.listed)
        .map(|p| {
            let lbl = if p.short.is_empty() {
                p.title.clone()
            } else {
                p.short.clone()
            };
            (p.id.clone(), lbl)
        })
        .collect();
    let notice = snap.notice.clone();

    Column(
        Modifier::empty().fill_max_size().padding(12.0),
        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(8.0)),
        move || {
            let s_bar = Rc::clone(&shared);
            let tabs = page_tabs.clone();
            let sel = selected_id.clone();
            let st_line = status_line.clone();
            Row(
                Modifier::empty().fill_max_width(),
                RowSpec::default()
                    .horizontal_arrangement(LinearArrangement::SpaceBetween)
                    .vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    let s_tabs = Rc::clone(&s_bar);
                    let tabs_inner = tabs.clone();
                    let sel_inner = sel.clone();
                    Row(
                        Modifier::empty(),
                        RowSpec::default()
                            .horizontal_arrangement(LinearArrangement::spaced_by(6.0)),
                        move || {
                            for (pid, lbl) in &tabs_inner {
                                let sh = Rc::clone(&s_tabs);
                                let next_id = pid.clone();
                                DeChip(lbl.clone(), *pid == sel_inner, accent_cyan, move || {
                                    let mut guard = sh.borrow_mut();
                                    guard.vr_page_id = next_id.clone();
                                    guard.notify();
                                });
                            }
                        },
                    );
                    let s_ref = Rc::clone(&s_bar);
                    let st_txt = st_line.clone();
                    Row(
                        Modifier::empty(),
                        RowSpec::default()
                            .horizontal_arrangement(LinearArrangement::spaced_by(8.0))
                            .vertical_alignment(VerticalAlignment::CenterVertically),
                        move || {
                            Text(st_txt.clone(), Modifier::empty(), de_txt(status_color, 11.5));
                            let sr = Rc::clone(&s_ref);
                            DeBtn(
                                String::from("Refresh"),
                                Color::from_rgb_u8(24, 34, 52),
                                accent_cyan,
                                move || {
                                    sr.borrow_mut().actions.push(UiAction::RefreshVrMenu);
                                },
                            );
                        },
                    );
                },
            );

            if let Some(ref msg) = notice {
                Text(msg.clone(), Modifier::empty(), de_txt(accent_amber, 11.5));
            }

            let sh_req = Rc::clone(&shared);
            let sh_nav = Rc::clone(&shared);
            let callbacks = MenuCallbacks::new(
                move |req| {
                    let mut guard = sh_req.borrow_mut();
                    guard.actions.push(UiAction::VrMenuRequest(req));
                },
                move |page_id| {
                    let mut guard = sh_nav.borrow_mut();
                    guard.vr_page_id = page_id;
                    guard.notify();
                },
            );

            let page_opt = selected_page.clone();
            Column(
                Modifier::empty()
                    .fill_max_width()
                    .weight(1.0)
                    .vertical_scroll(scroll, false),
                ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(10.0)),
                move || {
                    if let Some(page) = page_opt.clone() {
                        MenuPageCard(page, callbacks.clone());
                    }
                },
            );
        },
    );
}
