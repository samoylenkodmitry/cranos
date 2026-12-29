use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::join_comma_strs_into;
use cranos_runtime::linux_app;
use cranos_runtime::system_config::{BootApp, container_key};
use cranos_runtime::vr_livewin_gpucomp_hotpath::{
    write_guest_session_tag_into, write_next_window_label_into,
};
use cranos_shell::controls::{ButtonKind, PushButton, ToggleButton};
use cranos_shell::theme::palette;
use cranos_shell::theme::space;
use cranpose::prelude::*;
use cranpose_ui::ImageBitmap;

use crate::app_views::{Container, ContainersState, ContainersView, Session};
use crate::ui_kit::Shared;

use super::super::{ACTIVE_STRIP_H, catalog, pointer, select, send_container_ctl, windows};

#[allow(non_snake_case)]
#[composable(no_skip)]
pub fn GuestView(revision: u64, scroll: ScrollState, shared: Shared) {
    let _ = revision;
    let (mut view, from, stale_raw) = {
        let slot = windows();
        let from = slot.common().map_or(0, |w| w.channel.id.surface);
        let shown = slot.shown_guest();
        let view = shown.map(|w| (w.channel.id, w.seq, w.front.clone()));
        let stale_raw = shown
            .filter(|w| w.seq > w.front_seq && w.size.0 > 0 && w.size.1 > 0)
            .and_then(|w| {
                w.raw_rgba
                    .as_ref()
                    .map(|r| (w.channel.id, w.seq, w.size, r.clone()))
            });
        (view, from, stale_raw)
    };
    if let Some((id, seq, (fw, fh), raw)) = stale_raw
        && let Ok(image) = ImageBitmap::from_rgba8(fw, fh, raw)
    {
        let mut slot = windows();
        if let Some(w) = slot.find(id).filter(|w| w.seq == seq) {
            w.front = Some(image.clone());
            w.front_seq = seq;
        }
        view = Some((id, seq, Some(image)));
    }
    if let Some((id, seq, Some(image))) = view {
        let (active_wins, show_active_strip, active_sessions) = {
            let mut slot = windows();
            let active_wins = slot.find(id).map_or(1, |w| w.active_windows);
            let common_count = slot.commons().count();
            let show = active_wins >= 2 || common_count >= 2;
            let guests = if show {
                let catalog = catalog();
                let mut g = Vec::with_capacity(common_count);
                for w in slot.commons() {
                    g.push((w.channel.id.surface, w.label(&catalog)));
                }
                Some(Rc::new(g))
            } else {
                None
            };
            (active_wins, show, guests)
        };
        Column(
            Modifier::empty().fill_max_size(),
            ColumnSpec::default(),
            move || {
                // Show an active-only window/session strip ONLY when 2+ windows or sessions are
                // actually running — never list unlaunched installed apps inside container chrome.
                if show_active_strip && let Some(ref sessions_rc) = active_sessions {
                    let sessions = Rc::clone(sessions_rc);
                    Row(
                        Modifier::empty()
                            .fill_max_width()
                            .height(ACTIVE_STRIP_H)
                            .background(palette().window)
                            .padding_symmetric(space::S, 0.0),
                        RowSpec::default()
                            .horizontal_arrangement(LinearArrangement::spaced_by(space::S))
                            .vertical_alignment(VerticalAlignment::CenterVertically),
                        move || {
                            for (surface, name) in sessions.iter() {
                                let surface = *surface;
                                let active = surface == from;
                                let mut tag = String::with_capacity(24);
                                write_guest_session_tag_into(&mut tag, surface);
                                ToggleButton(tag, name.clone(), active, move || {
                                    select(from, surface);
                                });
                            }
                            Spacer(Modifier::empty().weight(1.0));
                            if active_wins >= 2 {
                                let mut next = String::with_capacity(24);
                                write_next_window_label_into(&mut next, active_wins);
                                PushButton(
                                    "guest:next".into(),
                                    next,
                                    ButtonKind::Normal,
                                    true,
                                    move || {
                                        send_container_ctl(id, 0, true);
                                    },
                                );
                            }
                        },
                    );
                }
                let img = image.clone();
                Box(
                    Modifier::empty()
                        .test_tag("guest:view")
                        .fill_max_width()
                        .weight(1.0)
                        .draw_behind(move |scope| {
                            scope.draw_image(img.clone());
                            if let Some(w) = windows().find(id) {
                                w.drawn = seq;
                            }
                        })
                        .pointer_input(id.surface, move |scope| async move {
                            scope
                                .await_pointer_event_scope(|events| async move {
                                    loop {
                                        let ev = events.await_pointer_event().await;
                                        pointer(id, ev.kind, ev.position, ev.scroll_delta);
                                    }
                                })
                                .await;
                        }),
                    BoxSpec::default(),
                    || {},
                );
            },
        );
        return;
    }
    let busy = view.is_some();
    let running: Vec<_> = windows()
        .items
        .iter()
        .filter_map(|w| Some((w.app?, w.channel.id, w.saved)))
        .collect();
    let entries = catalog();
    let sessions = running
        .iter()
        .map(|&(index, id, saved)| {
            let surface = id.surface;
            let programs = crate::zygote_bridge::programs_of(&entries, id);
            let name = if programs.is_empty() {
                entries
                    .get(index)
                    .map_or_else(|| "Linux".into(), |entry| entry.label.clone())
            } else {
                let mut joined = String::new();
                join_comma_strs_into(
                    &mut joined,
                    programs.iter().map(|(_, pname, _)| pname.as_str()),
                );
                joined
            };
            Session {
                index,
                name,
                surface,
                saved,
                from,
            }
        })
        .collect();
    let free = running.len() < crate::tools::APP_SLOTS;
    let containers = entries
        .iter()
        .enumerate()
        .filter(|(_, entry)| free && !cranos_runtime::app_model::is_own_tool(entry.program()))
        .map(|(index, entry)| {
            let saved = entry.has_persistent_home();
            let key = container_key(entry);
            Container {
                index,
                name: entry.label.clone(),
                at_start: crate::system_config::boot_on_start(&BootApp::Container(key.clone())),
                key,
                saved,
                prefer_temporary: saved && crate::system_config::default_temporary(entry),
                // A running session owns the saved home, also for the other GPU modes of the same
                // installation. The list offers a fresh session until its writer closes.
                home_taken: saved
                    && running.iter().any(|&(app, _, owns)| {
                        owns && linux_app::saved_home_conflict(&entries, app, index)
                    }),
            }
        })
        .collect();
    let names = entries.iter().map(|entry| entry.label.clone()).collect();
    let loaded_percent = crate::vm_snapshot_store::load_percent();
    let closed = crate::vm_snapshot_host::closed_in_ram();
    ContainersView(
        ContainersState {
            busy,
            loaded_percent,
            free,
            names,
            sessions,
            closed,
            containers,
        },
        scroll,
        shared,
    );
}
