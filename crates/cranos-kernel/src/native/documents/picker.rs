use super::actions::{Action, act};
use super::dialog::dialog;
use crate::app_window::AppWindow;
use cranos_shell::controls::{Action as Click, ButtonKind, PushButton};
use cranos_shell::theme::{palette, size, space, strong, text};
use cranpose::{prelude::*, rememberWindowStateAt};
use std::rc::Rc;

#[composable(no_skip)]
pub(crate) fn Picker(revision: u64, front: Option<WindowState>) {
    let _ = revision;
    let Some(d) = dialog() else { return };
    let id = d.revision;
    let body = d.body;
    let state = rememberWindowStateAt(178., 120., 498., 340.);
    let window = AppWindow {
        id: "File access".into(),
        title: "File access".into(),
        detail: d.title,
        state,
        active: front == Some(state),
        limits: None,
        on_close: Click::new(move || act(id, Action::Close)),
        on_resized: Rc::new(|_, _| {}),
        inset: 80.,
    };
    AppWindow(
        window,
        Modifier::empty(),
        || {},
        move || {
            let body = Rc::clone(&body);
            Column(
                Modifier::empty().fill_max_size().padding(space::L),
                ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(space::S)),
                move || {
                    let p = palette();
                    if !body.choice.is_empty() {
                        Text(
                            body.choice.clone(),
                            Modifier::empty(),
                            strong(p.label, size::BODY),
                        );
                    }
                    let buttons = body.buttons;
                    let button_count = body.button_count;
                    Row(
                        Modifier::empty().fill_max_width(),
                        RowSpec::default()
                            .horizontal_arrangement(LinearArrangement::spaced_by(space::S)),
                        move || {
                            for &(label, action) in &buttons[..button_count] {
                                let kind = match action {
                                    Action::Copy => ButtonKind::Primary,
                                    _ => ButtonKind::Normal,
                                };
                                PushButton(
                                    String::new(),
                                    String::from(label),
                                    kind,
                                    true,
                                    move || act(id, action),
                                );
                            }
                        },
                    );
                    if !body.message.is_empty() {
                        Text(
                            body.message.clone(),
                            Modifier::empty(),
                            text(p.label_secondary, size::CAPTION),
                        );
                    }
                    for (label, action) in body.targets.iter() {
                        let action = *action;
                        let kind = match action {
                            Action::Revoke(_) => ButtonKind::Destructive,
                            _ => ButtonKind::Normal,
                        };
                        PushButton(String::new(), label.clone(), kind, true, move || {
                            act(id, action)
                        });
                    }
                },
            );
        },
    );
}
