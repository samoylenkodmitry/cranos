//! Session-end confirmation dialog and clipboard history approval panel.

use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec;

use cranos_runtime::clipboard::ClipboardPolicy;
use cranos_runtime::compose_shell_files_hotpath::{
    write_clipboard_about_into, write_suffixed_str_into,
};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    write_shell_ram_programs_warning_into, write_shell_unsaved_files_warning_into,
};
use cranos_runtime::session_end::Goal;
use cranos_runtime::ui_frame_hotpath::write_prefixed_u64_into;
use cranos_shell::controls::{ButtonKind, IconButton, Label, PushButton, Segments};
use cranos_shell::icons::{Symbol, SymbolView};
use cranos_shell::shell as parts;
use cranos_shell::theme::{palette, radius, size, space, strong, text};
use cranos_ui_host::shell_model::{CLIPBOARD_ROW_H, CLIPBOARD_ROWS, GAP, place_clipboard_panel};
use cranpose::prelude::*;

use super::chrome::{Popover, Shared, act, change};
use crate::desktop::{AppId, TOP_BAR_H};
use crate::ui::UiAction;

pub(super) const RESTART: Goal = Goal::Restart { entry: None };

pub(super) fn end_symbol(goal: Goal) -> Symbol {
    match goal {
        Goal::Restart { .. } => Symbol::Restart,
        Goal::PowerOff => Symbol::Power,
        Goal::Quit => Symbol::Info,
    }
}

#[composable(no_skip)]
pub(super) fn EndDialog(shared: &Shared, screen: Size, goal: Goal) {
    let mut about = String::with_capacity(160);
    about.push_str("Open programs can save their work first.");
    let (width, mut height) = (300.0, 172.0);
    let mut push_lost = |line: &str| {
        height += 16.0
            * (1.0
                + libm::floorf(parts::text_width(line, size::CAPTION) / (width - 3.0 * space::L)));
        about.push('\n');
        about.push_str(line);
    };
    let programs = crate::vm_snapshot_host::only_in_ram();
    if !programs.is_empty() {
        let mut line = String::with_capacity(64 + programs.len() * 16);
        write_shell_ram_programs_warning_into(&mut line, &programs);
        push_lost(&line);
    }
    let files = shared.borrow().editor.files_in_memory();
    if let Some((first, _)) = files.split_first() {
        let mut line = String::with_capacity(96 + first.len());
        if write_shell_unsaved_files_warning_into(&mut line, AppId::Editor.name(), &files) {
            push_lost(&line);
        }
    }
    let place = Rect {
        x: libm::roundf((screen.width - width) * 0.5),
        y: libm::roundf((screen.height - height) * 0.38),
        width,
        height,
    };
    let shared = Rc::clone(shared);
    let about = Rc::new(about);
    Popover("__restart", place, move || {
        let (shared, about) = (Rc::clone(&shared), Rc::clone(&about));
        Column(
            Modifier::empty().fill_max_size().padding(space::L),
            ColumnSpec::default()
                .vertical_arrangement(LinearArrangement::spaced_by(space::S))
                .horizontal_alignment(HorizontalAlignment::CenterHorizontally),
            move || {
                let p = palette();
                SymbolView(end_symbol(goal), 36.0, p.label);
                let mut question = String::with_capacity(goal.verb().len() + 16);
                write_suffixed_str_into(goal.verb(), " the computer?", &mut question);
                Label(question, strong(p.label, size::BODY), Modifier::empty());
                Text(
                    (*about).clone(),
                    Modifier::empty(),
                    text(p.label_secondary, size::CAPTION),
                );
                let shared = Rc::clone(&shared);
                Row(
                    Modifier::empty().padding_each(0.0, space::S, 0.0, 0.0),
                    RowSpec::default()
                        .horizontal_arrangement(LinearArrangement::spaced_by(space::M)),
                    move || {
                        let cancel = change(&shared, |_| {});
                        PushButton(
                            "restart:cancel".into(),
                            "Cancel".into(),
                            ButtonKind::Normal,
                            true,
                            cancel,
                        );
                        PushButton(
                            "restart:confirm".into(),
                            goal.verb().into(),
                            ButtonKind::Destructive,
                            true,
                            act(&shared, UiAction::EndSession(goal)),
                        );
                    },
                );
            },
        );
    });
}

#[composable(no_skip)]
pub(super) fn ClipboardPanel(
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
