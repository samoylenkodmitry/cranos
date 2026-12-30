use alloc::rc::Rc;
use alloc::string::String;

use cranos_runtime::compose_shell_files_hotpath::write_suffixed_str_into;
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    write_shell_ram_programs_warning_into, write_shell_unsaved_files_warning_into,
};
use cranos_runtime::session_end::Goal;
use cranos_shell::controls::{ButtonKind, Label, PushButton};
use cranos_shell::icons::{Symbol, SymbolView};
use cranos_shell::shell as parts;
use cranos_shell::theme::{palette, size, space, strong, text};
use cranpose::prelude::*;

use super::super::chrome::{Popover, Shared, act, change};
use crate::desktop::AppId;
use crate::ui::UiAction;

pub(in crate::shell_ui) const RESTART: Goal = Goal::Restart { entry: None };

pub(in crate::shell_ui) fn end_symbol(goal: Goal) -> Symbol {
    match goal {
        Goal::Restart { .. } => Symbol::Restart,
        Goal::PowerOff => Symbol::Power,
        Goal::Quit => Symbol::Info,
    }
}

#[composable(no_skip)]
pub(in crate::shell_ui) fn EndDialog(shared: &Shared, screen: Size, goal: Goal) {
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
