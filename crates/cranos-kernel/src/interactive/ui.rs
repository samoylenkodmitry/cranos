use std::rc::Rc;
use std::sync::Arc;

use cranos_runtime::application::Content;
use cranos_runtime::kernel_app_reg_launch_zim_dev_hotpath::assign_opt_string_reusing_capacity;
use cranos_runtime::kernel_desktop_reg_wififw_hotpath::{
    write_app_open_tag_into, write_rust_app_build_detail_into, write_rust_app_window_id_into,
};
use cranos_runtime::kernel_ui_registry_launcher_hotpath::StackOrSpillList;
use cranos_runtime::saved_apps::SLOTS;
use cranos_shell::controls::{Action, ButtonKind, PushButton, ToggleButton};
use cranos_shell::theme::{palette, radius, size, space, text};
use cranpose::{BasicTextField, TextFieldState, prelude::*, rememberWindowStateAt};

use crate::app_window::{AppWindow, first_place};

use super::storage::{apps, dirty, has_any, has_visible, now, sync_visible};

enum Control {
    Button(usize, Option<TextFieldState>),
    Hide,
    Save,
    Undo,
}

fn draft_changed(surface: u64, text: &str) {
    let mut list = apps();
    let Some(app) = list
        .iter_mut()
        .find(|app| app.life.status().surface == Some(surface))
    else {
        return;
    };
    if app.session.input() == Some(text) {
        app.draft = None;
    } else {
        assign_opt_string_reusing_capacity(&mut app.draft, text);
    }
    app.fault = false;
    dirty();
}

fn click(surface: u64, control: Control) {
    let mut list = apps();
    let Some(app) = list
        .iter_mut()
        .find(|a| a.life.status().surface == Some(surface))
    else {
        return;
    };
    let mut replace = None;
    let result = match control {
        Control::Button(i, editor) => {
            let input = editor.as_ref().map(|e| e.text());
            let result = app.press(i, input.as_deref());
            if result.is_ok()
                && let Some(editor) = editor
                && let Some(value) = app.session.input()
                && Some(value) != input.as_deref()
            {
                replace = Some((editor, String::from(value)));
            }
            result
        }
        Control::Hide => app.hide(),
        Control::Save => app.save(),
        Control::Undo => app.undo(),
    };
    app.fault = result.is_err();
    if let Err(e) = result {
        crate::kprintln!("[rust_app] {}: {}", app.name, e);
    }
    sync_visible(&list);
    // Updating the editor triggers its listener synchronously.
    drop(list);
    if let Some((editor, value)) = replace {
        editor.set_text(value);
    }
    dirty();
}

fn launcher_items() -> StackOrSpillList<(u64, String, bool), SLOTS> {
    let mut out = StackOrSpillList::new();
    if !has_any() {
        return out;
    }
    let list = apps();
    for app in list.iter() {
        let status = app.life.status();
        out.push((status.handle, app.name.clone(), status.surface.is_some()));
    }
    out
}

pub fn window_state(handle: u64) -> Option<WindowState> {
    apps()
        .iter()
        .find(|a| a.life.status().handle == handle && a.life.status().surface.is_some())
        .and_then(|a| a.window)
}

/// Surface ID of the app window with this state.
pub fn surface_of(state: WindowState) -> Option<u64> {
    apps()
        .iter()
        .filter(|a| a.window == Some(state))
        .find_map(|a| a.life.status().surface)
}

fn bind_window(surface: u64, window: WindowState) {
    if let Some(app) = apps()
        .iter_mut()
        .find(|a| a.life.status().surface == Some(surface))
        && app.window != Some(window)
    {
        app.window = Some(window);
    }
}

#[composable(no_skip)]
pub fn Launcher(revision: u64) {
    let _ = revision;
    let mut items = launcher_items();
    if items.is_empty() {
        return;
    }
    items.drain_each(|(handle, name, active)| {
        let mut tag = String::with_capacity(28);
        write_app_open_tag_into(&mut tag, handle);
        ToggleButton(tag, name, active, move || {
            let _ = crate::applications::open(handle);
        });
    });
}

#[composable]
pub fn Windows(revision: u64, front: Option<WindowState>) {
    let _ = revision;
    if !has_visible() {
        return;
    }
    let mut views = StackOrSpillList::<_, SLOTS>::new();
    let now_ms = now();
    {
        let guard = apps();
        for (index, app) in guard.iter().enumerate() {
            let Some(surface) = app.life.status().surface else {
                continue;
            };
            let r = &app.current;
            let view = app.session.view(now_ms, r.program.metadata());
            let pending = app.draft.is_some();
            let draft = if matches!(view.content, Content::Input(_)) {
                app.draft.clone()
            } else {
                None
            };
            views.push((
                surface,
                index,
                app.name.clone(),
                r.build,
                Arc::clone(&r.labels),
                view,
                pending,
                draft,
                app.fault,
                app.saved.is_some(),
                app.previous.is_some(),
            ));
        }
    }
    views.drain_each(
        |(surface, index, name, build, labels, view, pending, draft, fault, saved, undo)| {
            cranpose::key(0x5255_5354_0000_0000u64 ^ surface, move || {
                let is_input = matches!(view.content, Content::Input(_));
                let height = if is_input { 308.0 } else { 228.0 };
                let place = first_place(88.0 + index as f32 * 36.0, 516.0, height);
                let window = rememberWindowStateAt(place.x, place.y, 516.0, height);
                bind_window(surface, window);
                let count = Rc::new(view.detail);
                let status = if fault {
                    "Action failed"
                } else if pending {
                    "Unsaved draft"
                } else {
                    view.status
                };
                let save_label = if is_input {
                    if saved { "Pinned" } else { "Pin" }
                } else if saved {
                    "Saved"
                } else {
                    "Save"
                };
                let active = view.active;
                let (editor, display) = match view.content {
                    Content::Input(text) => {
                        let initial = draft.unwrap_or(text);
                        let field = remember(move || {
                            let state = TextFieldState::new(initial);
                            state.add_listener(move |value| draft_changed(surface, &value.text));
                            state
                        })
                        .with(|v| *v);
                        (Some(field), None)
                    }
                    Content::Display(text) => (None, Some(Rc::new(text))),
                };
                let mut id = String::with_capacity(7 + name.len());
                write_rust_app_window_id_into(&mut id, &name);
                let mut detail = String::with_capacity(26);
                write_rust_app_build_detail_into(&mut detail, build);
                let frame = AppWindow {
                    id,
                    title: name,
                    detail,
                    state: window,
                    active: front == Some(window),
                    limits: None,
                    on_close: Action::new(move || click(surface, Control::Hide)),
                    on_resized: Rc::new(|_, _| {}),
                    inset: 128.0,
                };
                AppWindow(
                    frame,
                    Modifier::empty(),
                    move || {
                        if undo {
                            PushButton(
                                String::new(),
                                "Undo".into(),
                                ButtonKind::Normal,
                                true,
                                move || {
                                    click(surface, Control::Undo);
                                },
                            );
                        }
                        PushButton(
                            String::new(),
                            save_label.into(),
                            ButtonKind::Normal,
                            true,
                            move || {
                                click(surface, Control::Save);
                            },
                        );
                    },
                    move || {
                        let display = display.clone();
                        let (count, labels) = (Rc::clone(&count), Arc::clone(&labels));
                        Column(
                            Modifier::empty().fill_max_size().padding(space::L),
                            ColumnSpec::default()
                                .vertical_arrangement(LinearArrangement::spaced_by(space::M)),
                            move || {
                                let p = palette();
                                if let Some(editor) = editor {
                                    BasicTextField(
                                        editor,
                                        Modifier::empty()
                                            .test_tag("app:input")
                                            .fill_max_width()
                                            .height(124.0)
                                            .background(p.field)
                                            .rounded_corners(radius::CONTROL)
                                            .border(
                                                1.0,
                                                p.outline,
                                                RoundedCornerShape::uniform(radius::CONTROL),
                                            )
                                            .padding(10.0),
                                        text(p.label, 18.0),
                                    );
                                } else if let Some(display) = &display {
                                    Text(
                                        (**display).clone(),
                                        Modifier::empty(),
                                        text(p.label, 44.0),
                                    );
                                }
                                let count = Rc::clone(&count);
                                Row(
                                    Modifier::empty().fill_max_width(),
                                    RowSpec::default()
                                        .horizontal_arrangement(LinearArrangement::SpaceBetween),
                                    move || {
                                        Text(
                                            status,
                                            Modifier::empty(),
                                            text(
                                                if active { p.green } else { p.label_secondary },
                                                size::BODY,
                                            ),
                                        );
                                        Text(
                                            (*count).clone(),
                                            Modifier::empty(),
                                            text(p.label, size::BODY),
                                        );
                                    },
                                );
                                let labels = Arc::clone(&labels);
                                Row(
                                    Modifier::empty().fill_max_width(),
                                    RowSpec::default()
                                        .horizontal_arrangement(LinearArrangement::spaced_by(10.0)),
                                    move || {
                                        for (i, label) in labels.iter().enumerate() {
                                            let kind = if i == 0 {
                                                ButtonKind::Primary
                                            } else {
                                                ButtonKind::Normal
                                            };
                                            PushButton(
                                                String::new(),
                                                label.clone(),
                                                kind,
                                                true,
                                                move || {
                                                    click(surface, Control::Button(i, editor));
                                                },
                                            );
                                        }
                                    },
                                );
                            },
                        );
                    },
                );
            });
        },
    );
}
