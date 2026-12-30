use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec;

use cranos_runtime::clipboard::ClipboardPolicy;
use cranos_runtime::compose_shell_files_hotpath::write_clipboard_about_into;
use cranos_runtime::ui_frame_hotpath::write_prefixed_u64_into;
use cranos_shell::controls::{ButtonKind, IconButton, Label, PushButton, Segments};
use cranos_shell::icons::Symbol;
use cranos_shell::theme::{palette, radius, size, space, strong, text};
use cranos_ui_host::shell_model::{CLIPBOARD_ROW_H, CLIPBOARD_ROWS, GAP, place_clipboard_panel};
use cranpose::prelude::*;

use super::super::chrome::{Popover, Shared};
use crate::desktop::TOP_BAR_H;
use crate::ui::UiAction;

#[composable(no_skip)]
pub(in crate::shell_ui) fn ClipboardPanel(
    shared: &Shared,
    screen: Size,
    target: Option<cranos_runtime::surface::Binding>,
) {
    let clip = Rc::new(crate::clipboard::ui_snapshot(target));
    let rows = clip.entries.len().min(CLIPBOARD_ROWS);
    let list = if rows == 0 {
        56.0
    } else {
        rows as f32 * (CLIPBOARD_ROW_H + 2.0)
    };
    let container = if clip.focused_binding.is_some() {
        48.0
    } else {
        0.0
    };
    let height = 2.0 * space::M + 32.0 + container + list;
    let cp = place_clipboard_panel(
        screen.width,
        height.min(screen.height - TOP_BAR_H - 2.0 * GAP),
    );
    let place = Rect {
        x: cp.x,
        y: cp.y,
        width: cp.width,
        height: cp.height,
    };
    let shared = Rc::clone(shared);
    Popover("__clipboard_manager", place, move || {
        let (clip, shared) = (Rc::clone(&clip), Rc::clone(&shared));
        Column(
            Modifier::empty().fill_max_size().padding(space::M),
            ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(2.0)),
            move || {
                ClipboardHeader(&shared, clip.entry_count);
                if let Some(binding) = clip.focused_binding {
                    ClipboardContainer(&shared, &clip, binding);
                }
                if clip.entries.is_empty() {
                    Text(
                        "Copy text or a picture in any app. It shows up here. An app in a container gets it after your approval.",
                        Modifier::empty().padding_symmetric(0.0, space::XS),
                        text(palette().label_secondary, size::CAPTION),
                    );
                }
                for index in 0..clip.entries.len().min(CLIPBOARD_ROWS) {
                    ClipboardRow(&shared, &clip, index, index == 0, clip.focused_binding);
                }
            },
        );
    });
}

#[composable(no_skip)]
fn ClipboardHeader(shared: &Shared, count: usize) {
    let shared = Rc::clone(shared);
    Row(
        Modifier::empty().fill_max_width().height(32.0),
        RowSpec::default().vertical_alignment(VerticalAlignment::Top),
        move || {
            let p = palette();
            Label(
                "Clipboard".into(),
                strong(p.label, size::HEADING),
                Modifier::empty().weight(1.0),
            );
            if count > 0 {
                let shared = Rc::clone(&shared);
                PushButton(
                    "clipboard:clear".into(),
                    "Clear".into(),
                    ButtonKind::Normal,
                    true,
                    move || {
                        shared.borrow_mut().actions.push(UiAction::ClearClipboard);
                    },
                );
            }
        },
    );
}

#[composable(no_skip)]
fn ClipboardContainer(
    shared: &Shared,
    clip: &Rc<crate::clipboard::ClipboardUiSnapshot>,
    binding: cranos_runtime::surface::Binding,
) {
    let shared = Rc::clone(shared);
    let clip_label = Rc::clone(clip);
    let auto = clip.focused_policy == ClipboardPolicy::Auto;
    let (needs, shown) = (clip.focused_needs_approval, clip.current_gen);
    Row(
        Modifier::empty().fill_max_width().height(48.0),
        RowSpec::default()
            .horizontal_arrangement(LinearArrangement::spaced_by(space::S))
            .vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            let p = palette();
            Column(Modifier::empty().weight(1.0), ColumnSpec::default(), {
                let clip_label = Rc::clone(&clip_label);
                move || {
                    Label(
                        "Send to".into(),
                        text(p.label_secondary, size::SMALL),
                        Modifier::empty(),
                    );
                    Label(
                        clip_label.focused_label.clone(),
                        strong(p.label, size::BODY),
                        Modifier::empty(),
                    );
                }
            });
            let policy = Rc::clone(&shared);
            let labels = vec!["Ask".into(), "Always".into()];
            Segments(
                "clipboard:policy".into(),
                labels,
                usize::from(auto),
                move |index| {
                    if (index == 1) != auto {
                        let action = UiAction::ToggleContainerClipboardPolicy(binding);
                        policy.borrow_mut().actions.push(action);
                    }
                },
            );
            let send = Rc::clone(&shared);
            let kind = if needs {
                ButtonKind::Primary
            } else {
                ButtonKind::Normal
            };
            let label = if needs {
                "Approve and Send"
            } else {
                "Send Now"
            };
            PushButton(
                "clipboard:send".into(),
                label.into(),
                kind,
                true,
                move || {
                    send.borrow_mut()
                        .actions
                        .push(UiAction::ApproveClipboard(binding, shown));
                },
            );
        },
    );
}

#[composable(no_skip)]
fn ClipboardRow(
    shared: &Shared,
    clip: &Rc<crate::clipboard::ClipboardUiSnapshot>,
    index: usize,
    current: bool,
    container: Option<cranos_runtime::surface::Binding>,
) {
    let shared = Rc::clone(shared);
    let entry = &clip.entries[index];
    let generation = entry.generation;
    let mut about = String::with_capacity(entry.source.len() + entry.mime_summary.len() + 24);
    write_clipboard_about_into(
        &entry.source,
        &entry.mime_summary,
        entry.total_bytes,
        &mut about,
    );
    let about = Rc::new(about);
    let clip_row = Rc::clone(clip);
    let fill = if current {
        palette().group
    } else {
        Color::TRANSPARENT
    };
    Row(
        Modifier::empty()
            .fill_max_width()
            .height(CLIPBOARD_ROW_H)
            .background(fill)
            .rounded_corners(radius::ROW)
            .padding_symmetric(space::S, 0.0),
        RowSpec::default()
            .horizontal_arrangement(LinearArrangement::spaced_by(space::XS))
            .vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            let p = palette();
            let clip_text = Rc::clone(&clip_row);
            let about_text = Rc::clone(&about);
            Column(
                Modifier::empty().weight(1.0),
                ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(2.0)),
                move || {
                    Label(
                        clip_text.entries[index].preview.clone(),
                        text(p.label, size::BODY),
                        Modifier::empty(),
                    );
                    Label(
                        (*about_text).clone(),
                        text(p.label_secondary, size::SMALL),
                        Modifier::empty(),
                    );
                },
            );
            let run = Rc::clone(&shared);
            if !current {
                let mut use_tag = String::with_capacity(32);
                write_prefixed_u64_into(&mut use_tag, "clipboard:use:", generation);
                PushButton(use_tag, "Use".into(), ButtonKind::Normal, true, move || {
                    run.borrow_mut()
                        .actions
                        .push(UiAction::SelectClipboardEntry(generation));
                });
            } else if let Some(binding) = container {
                PushButton(
                    "clipboard:send:current".into(),
                    "Send".into(),
                    ButtonKind::Normal,
                    true,
                    move || {
                        run.borrow_mut()
                            .actions
                            .push(UiAction::ApproveClipboard(binding, generation));
                    },
                );
            }
            let delete = Rc::clone(&shared);
            let mut tag = String::with_capacity(36);
            write_prefixed_u64_into(&mut tag, "clipboard:delete:", generation);
            IconButton(
                tag,
                "Delete".into(),
                Symbol::Close,
                false,
                true,
                move || {
                    delete
                        .borrow_mut()
                        .actions
                        .push(UiAction::DeleteClipboardEntry(generation));
                },
            );
        },
    );
}
