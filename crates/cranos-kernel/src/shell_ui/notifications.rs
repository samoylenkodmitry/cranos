//! Stacked notification banners, session-end progress panels, and snap-zone preview overlays.

use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::compose_shell_files_hotpath::{
    write_end_lines_joined_into, write_end_tag_into, write_prefixed_str_into,
};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::shell_banner_rows;
use cranos_runtime::session_end::{Area, View};
use cranos_runtime::ui_frame_hotpath::write_prefixed_u64_into;
use cranos_shell::controls::{ButtonKind, Label, PushButton};
use cranos_shell::icons::Symbol;
use cranos_shell::shell as parts;
use cranos_shell::theme::{palette, radius, size, space, strong, text};
use cranos_ui_host::shell_model::{BANNER_W, GAP, SHOW_W, place_ends_corner};
use cranpose::{WindowConfig, WindowFocus, WindowLevel, WindowModifierExt, prelude::*};

use super::chrome::{Banner, Shared, act};
use super::panels::end_symbol;
use crate::desktop::{AppId, DesktopState, SnapZone, TOP_BAR_H};
use crate::svm_uefi::windows_base::State;
use crate::ui::{UiAction, UiShared};

#[composable(no_skip)]
pub(super) fn Notifications(shared: &Shared, s: &UiShared) {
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

fn banner_rows(line: &str) -> usize {
    shell_banner_rows(parts::text_width(line, size::BODY), BANNER_W)
}

fn end_tag(panel: u64, name: &str) -> String {
    let mut out = String::with_capacity(name.len() + 24);
    write_end_tag_into(panel, crate::session_end::SESSION, name, &mut out);
    out
}

#[composable(no_skip)]
fn EndPanel(shared: &Shared, panel: u64, data: &Rc<(View, String)>) {
    let shared = Rc::clone(shared);
    let data = Rc::clone(data);
    Column(
        Modifier::empty().fill_max_size(),
        ColumnSpec::default(),
        move || {
            let msg_data = Rc::clone(&data);
            let symbol = end_symbol(data.0.goal);
            Box(
                Modifier::empty().fill_max_width().weight(1.0),
                BoxSpec::default(),
                move || {
                    Message(symbol, msg_data.0.title.clone(), msg_data.1.clone());
                },
            );
            let shared = Rc::clone(&shared);
            let btn_data = Rc::clone(&data);
            Row(
                Modifier::empty()
                    .fill_max_width()
                    .padding_each(0.0, 0.0, space::M, 10.0),
                RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(space::S)),
                move || {
                    Box(Modifier::empty().weight(1.0), BoxSpec::default(), || {});
                    if let Some(name) = &btn_data.0.show {
                        let show = act(&shared, UiAction::ShowWaiting(panel));
                        let mut label = String::with_capacity(5 + name.len());
                        write_prefixed_str_into("Show ", name, &mut label);
                        let fits = parts::text_width(&label, size::BODY) <= SHOW_W;
                        if !fits {
                            label.clear();
                            label.push_str("Show");
                        }
                        PushButton(
                            end_tag(panel, "session-end:show"),
                            label,
                            ButtonKind::Normal,
                            true,
                            show,
                        );
                    }
                    if let Some(label) = btn_data.0.cancel {
                        let cancel = act(&shared, UiAction::CancelEnd(panel));
                        let tag = end_tag(panel, "session-end:cancel");
                        PushButton(tag, label.into(), ButtonKind::Normal, true, cancel);
                    }
                    if let Some(label) = btn_data.0.anyway {
                        let anyway = act(&shared, UiAction::EndAnyway(panel));
                        let tag = end_tag(panel, "session-end:anyway");
                        PushButton(tag, label.into(), ButtonKind::Destructive, true, anyway);
                    }
                },
            );
        },
    );
}

#[composable(no_skip)]
fn EndedPanel(shared: &Shared, shown: &Rc<crate::ended_programs::Shown>) {
    let shared = Rc::clone(shared);
    let shown = Rc::clone(shown);
    Column(
        Modifier::empty().fill_max_size(),
        ColumnSpec::default(),
        move || {
            let (panel, button) = (shown.id, shown.button);
            let msg_shown = Rc::clone(&shown);
            Box(
                Modifier::empty().fill_max_width().weight(1.0),
                BoxSpec::default(),
                move || {
                    Message(
                        Symbol::Info,
                        msg_shown.title.clone(),
                        msg_shown.text.clone(),
                    );
                },
            );
            let shared = Rc::clone(&shared);
            Row(
                Modifier::empty()
                    .fill_max_width()
                    .padding_each(0.0, 0.0, space::M, 10.0),
                RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(space::S)),
                move || {
                    Box(Modifier::empty().weight(1.0), BoxSpec::default(), || {});
                    let close = act(&shared, UiAction::CloseEnded(panel));
                    let mut close_tag = String::with_capacity(32);
                    write_prefixed_u64_into(&mut close_tag, "ended:close:", panel);
                    PushButton(close_tag, "Close".into(), ButtonKind::Normal, true, close);
                    if let Some(button) = button {
                        let open = act(&shared, UiAction::OpenAgain(panel));
                        let mut open_tag = String::with_capacity(32);
                        write_prefixed_u64_into(&mut open_tag, "ended:open:", panel);
                        PushButton(open_tag, button.into(), ButtonKind::Primary, true, open);
                    }
                },
            );
        },
    );
}

#[composable]
fn Message(symbol: Symbol, title: String, body: String) {
    let copy = Rc::new((title, body));
    Row(
        Modifier::empty()
            .fill_max_size()
            .padding_symmetric(space::M, 11.0),
        RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(space::M)),
        move || {
            let p = palette();
            parts::RoundSymbol(symbol, true, 32.0);
            let copy = Rc::clone(&copy);
            Column(
                Modifier::empty().weight(1.0),
                ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(2.0)),
                move || {
                    Label(
                        copy.0.clone(),
                        strong(p.label, size::BODY),
                        Modifier::empty(),
                    );
                    Text(copy.1.clone(), Modifier::empty(), text(p.label, size::BODY));
                },
            );
        },
    );
}

#[composable(no_skip)]
fn WaitingApps(shared: &Shared, waiting: Rc<Vec<(cranos_runtime::win_lifecycle::RunId, String)>>) {
    let scroll = remember(|| ScrollState::new(0.0)).with(|s| *s);
    let shared = Rc::clone(shared);
    Column(
        Modifier::empty()
            .fill_max_size()
            .vertical_scroll(scroll, false)
            .padding_symmetric(space::M, 10.0),
        ColumnSpec::default(),
        move || {
            let p = palette();
            let title = match crate::svm_uefi::windows_base::state() {
                State::Ready => "Opening",
                _ => "CranOS prepares Windows",
            };
            Label(
                title.into(),
                strong(p.label, size::BODY),
                Modifier::empty().height(22.0),
            );
            for (idx, (run, _)) in waiting.iter().enumerate() {
                let cancel = Rc::new(act(&shared, UiAction::CancelWindowsLaunch(*run)));
                let waiting_row = Rc::clone(&waiting);
                Row(
                    Modifier::empty().fill_max_width().height(32.0),
                    RowSpec::default().vertical_alignment(VerticalAlignment::CenterVertically),
                    move || {
                        Label(
                            waiting_row[idx].1.clone(),
                            text(p.label_secondary, size::BODY),
                            Modifier::empty().weight(1.0),
                        );
                        let cancel = Rc::clone(&cancel);
                        PushButton(
                            String::new(),
                            "Cancel".into(),
                            ButtonKind::Normal,
                            true,
                            move || cancel(),
                        );
                    },
                );
            }
        },
    );
}

#[composable(no_skip)]
pub(super) fn SnapPreview(zone: SnapZone, d: &DesktopState) {
    let p = palette();
    let r = zone.rect_for(d.workspace_w(), d.workspace_h());
    let config = WindowConfig::borderless("__snap_preview", r.w, r.h)
        .with_position(r.x, TOP_BAR_H + r.y)
        .with_transparent(true)
        .with_shadow(false)
        .with_level(WindowLevel::AlwaysOnTop)
        .with_focus(WindowFocus::Never);
    Box(
        Modifier::empty()
            .window(config)
            .size_points(r.w, r.h)
            .background(p.accent.with_alpha(0.18))
            .rounded_corners(radius::WINDOW)
            .border(
                2.0,
                p.accent.with_alpha(0.8),
                RoundedCornerShape::uniform(radius::WINDOW),
            ),
        BoxSpec::default(),
        || {},
    );
}
