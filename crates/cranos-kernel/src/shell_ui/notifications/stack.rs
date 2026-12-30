use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::compose_shell_files_hotpath::write_end_lines_joined_into;
use cranos_runtime::session_end::Area;
use cranos_runtime::ui_frame_hotpath::write_prefixed_u64_into;
use cranos_shell::controls::{ButtonKind, PushButton};
use cranos_shell::icons::Symbol;
use cranos_shell::theme::space;
use cranos_ui_host::shell_model::{BANNER_W, GAP, place_ends_corner};
use cranpose::prelude::*;

use super::super::chrome::{Banner, Shared, act};
use super::banners::{Message, WaitingApps};
use super::end_panels::{EndPanel, EndedPanel, banner_rows, end_tag};
use crate::desktop::{AppId, DesktopState, TOP_BAR_H};
use crate::ui::{UiAction, UiShared};

#[composable(no_skip)]
pub(in crate::shell_ui) fn Notifications(shared: &Shared, s: &UiShared) {
    let x = s.desktop.screen_w - BANNER_W - 2.0 * GAP;
    let mut y = TOP_BAR_H + 2.0 * GAP;
    let mut place = |height: f32| {
        let rect = Rect {
            x,
            y,
            width: BANNER_W,
            height,
        };
        y += height + 2.0 * GAP;
        rect
    };
    // A program can still show its own question, so these panels stay beside its window.
    let end_panels = crate::session_end::panels();
    if !end_panels.is_empty() {
        let ends: Vec<_> = end_panels
            .into_iter()
            .map(|(panel, view)| {
                let mut body = String::with_capacity(view.lines.len().min(6) * 48);
                write_end_lines_joined_into(&view.lines, 6, &mut body);
                let rows: usize = if body.is_empty() {
                    0
                } else {
                    body.split('\n').map(banner_rows).sum()
                };
                (
                    panel,
                    Rc::new((view, body)),
                    64.0 + 17.0 * rows as f32 + 34.0,
                )
            })
            .collect();
        let height: f32 = ends.iter().map(|end| end.2 + 2.0 * GAP).sum();
        let (ends_x, mut ends_y) = ends_corner(&s.desktop, height - 2.0 * GAP);
        let usual = (ends_x, ends_y) == (x, TOP_BAR_H + 2.0 * GAP);
        for (panel, data, height) in ends {
            let shared = Rc::clone(shared);
            let rect = if usual {
                place(height)
            } else {
                Rect {
                    x: ends_x,
                    y: ends_y,
                    width: BANNER_W,
                    height,
                }
            };
            ends_y += height + 2.0 * GAP;
            cranpose::key(panel, move || {
                let shared = Rc::clone(&shared);
                let data = Rc::clone(&data);
                Banner(end_tag(panel, "__session_end"), rect, move || {
                    EndPanel(&shared, panel, &data);
                });
            });
        }
    }
    for panel in crate::ended_programs::panels() {
        let rect = place(64.0 + 17.0 * banner_rows(&panel.text) as f32 + 34.0);
        let shared = Rc::clone(shared);
        let panel_id = panel.id;
        let panel = Rc::new(panel);
        cranpose::key(("ended", panel_id), move || {
            let (shared, panel) = (Rc::clone(&shared), Rc::clone(&panel));
            let mut banner_name = String::with_capacity(28);
            write_prefixed_u64_into(&mut banner_name, "__ended:", panel_id);
            Banner(banner_name, rect, move || EndedPanel(&shared, &panel));
        });
    }
    if s.desktop.has_popover() && s.desktop.launcher.is_none() {
        return;
    }
    if !s.desktop.toast_text.is_empty() {
        let toast = s.desktop.toast_text.clone();
        let height = 42.0 + 17.0 * banner_rows(&toast).min(5) as f32;
        Banner("__toast".into(), place(height), move || {
            Message(Symbol::Info, "CranOS".into(), toast.clone());
        });
    }
    let waiting = crate::win_agent_host::pending_launches();
    if !waiting.is_empty() {
        let height = 40.0 + 32.0 * waiting.len().min(4) as f32;
        let shared = Rc::clone(shared);
        let waiting = Rc::new(waiting);
        Banner("__windows_launches".into(), place(height), move || {
            WaitingApps(&shared, Rc::clone(&waiting));
        });
    }
    if let Some(warning) = crate::svm_uefi::active_temp_disk_warning() {
        let shared = Rc::clone(shared);
        let id = warning.overlay_id;
        let title = String::from(warning.title());
        let mut about = warning.summary_line();
        let scope = warning.scope_line();
        about.reserve(1 + scope.len());
        about.push(' ');
        about.push_str(&scope);
        let copy = Rc::new((title, about));
        Banner("__windows_temp_disk".into(), place(136.0), move || {
            let shared = Rc::clone(&shared);
            let copy = Rc::clone(&copy);
            Column(
                Modifier::empty().fill_max_size(),
                ColumnSpec::default(),
                move || {
                    let copy = Rc::clone(&copy);
                    Box(
                        Modifier::empty().fill_max_width().weight(1.0),
                        BoxSpec::default(),
                        move || {
                            Message(Symbol::Drive, copy.0.clone(), copy.1.clone());
                        },
                    );
                    let dismiss =
                        Rc::new(act(&shared, UiAction::DismissWindowsTempDiskWarning(id)));
                    Row(
                        Modifier::empty()
                            .fill_max_width()
                            .padding_each(0.0, 0.0, space::M, 10.0),
                        RowSpec::default().horizontal_arrangement(LinearArrangement::End),
                        move || {
                            let dismiss = Rc::clone(&dismiss);
                            PushButton(
                                "notice:dismiss".into(),
                                "Dismiss".into(),
                                ButtonKind::Normal,
                                true,
                                move || dismiss(),
                            );
                        },
                    );
                },
            );
        });
    }
    crate::notices::Banners(shared, &s.desktop, y);
}

fn ends_corner(d: &DesktopState, height: f32) -> (f32, f32) {
    let common = d
        .visible_rects()
        .into_iter()
        .find(|window| window.0 == AppId::Guest);
    let common = common.map(|(_, r)| Area {
        x: r.x,
        y: TOP_BAR_H + r.y,
        w: r.w,
        h: r.h,
    });
    place_ends_corner(
        d.screen_w,
        d.screen_h,
        height,
        crate::session_end::question_place(common),
    )
}
