use alloc::rc::Rc;
use alloc::string::String;

use cranos_runtime::compose_shell_files_hotpath::{write_end_tag_into, write_prefixed_str_into};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::shell_banner_rows;
use cranos_runtime::session_end::View;
use cranos_runtime::ui_frame_hotpath::write_prefixed_u64_into;
use cranos_shell::controls::{ButtonKind, PushButton};
use cranos_shell::icons::Symbol;
use cranos_shell::shell as parts;
use cranos_shell::theme::{size, space};
use cranos_ui_host::shell_model::{BANNER_W, SHOW_W};
use cranpose::prelude::*;

use super::super::chrome::{Shared, act};
use super::super::panels::end_symbol;
use super::banners::Message;
use crate::ui::UiAction;

pub(super) fn banner_rows(line: &str) -> usize {
    shell_banner_rows(parts::text_width(line, size::BODY), BANNER_W)
}

pub(super) fn end_tag(panel: u64, name: &str) -> String {
    let mut out = String::with_capacity(name.len() + 24);
    write_end_tag_into(panel, crate::session_end::SESSION, name, &mut out);
    out
}

#[composable(no_skip)]
pub(super) fn EndPanel(shared: &Shared, panel: u64, data: &Rc<(View, String)>) {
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
pub(super) fn EndedPanel(shared: &Shared, shown: &Rc<crate::ended_programs::Shown>) {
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
