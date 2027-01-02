use std::rc::Rc;
use std::sync::Arc;

use cranos_runtime::application::Content;
use cranos_runtime::kernel_desktop_reg_wififw_hotpath::{
    write_rust_app_build_detail_into, write_rust_app_window_id_into,
};
use cranos_runtime::kernel_ui_registry_launcher_hotpath::StackOrSpillList;
use cranos_runtime::saved_apps::SLOTS;
use cranos_shell::controls::{Action, ButtonKind, PushButton};
use cranos_shell::theme::{palette, radius, size, space, text};
use cranpose::{BasicTextField, TextFieldState, prelude::*, rememberWindowStateAt};

use crate::app_window::{AppWindow, first_place};
use crate::interactive::storage::{apps, has_visible, now};

use super::actions::{Control, bind_window, click, draft_changed};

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
