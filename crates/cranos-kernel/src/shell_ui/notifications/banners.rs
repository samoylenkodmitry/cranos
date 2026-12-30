use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::win_lifecycle::RunId;
use cranos_shell::controls::{ButtonKind, Label, PushButton};
use cranos_shell::icons::Symbol;
use cranos_shell::shell as parts;
use cranos_shell::theme::{palette, size, space, strong, text};
use cranpose::prelude::*;

use super::super::chrome::{Shared, act};
use crate::svm_uefi::windows_base::State;
use crate::ui::UiAction;

#[composable]
pub(super) fn Message(symbol: Symbol, title: String, body: String) {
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
pub(super) fn WaitingApps(shared: &Shared, waiting: Rc<Vec<(RunId, String)>>) {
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
