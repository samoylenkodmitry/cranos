use alloc::rc::Rc;
use alloc::string::String;

use cranos_runtime::kernel_sysui_fs_intents_hotpath::{format_paren_count, join2};
use cranos_shell::controls::{Badge, ButtonKind, Group, PushButton, SectionTitle};
use cranos_shell::icons::{AppIcon, AppIconView};
use cranos_shell::theme::{palette, size, space, strong, text};
use cranpose::prelude::*;

use crate::app_installer::{InstallerSnapshot, PackageSource};
use crate::ui::UiAction;
use crate::ui_kit::{Shared, edit};

use super::super::shell::Rows;

pub(super) fn results_section(state: &Rc<InstallerSnapshot>, shared: &Shared) {
    if state.results.is_empty() {
        return;
    }
    let first = state.query.is_empty();
    SectionTitle(if first {
        "Suggestions".into()
    } else {
        format_paren_count("Results", state.results.len(), "")
    });
    let (state, sh) = (Rc::clone(state), Rc::clone(shared));
    Group(move || {
        let rows = Rows::default();
        for (idx, hit) in state.results.iter().take(24).enumerate() {
            let selected = state.selected_pkg.as_deref() == Some(hit.name.as_str());
            rows.next();
            PackageRow(Rc::clone(&state), idx, selected, Rc::clone(&sh));
        }
    });
}

#[composable(no_skip)]
fn PackageRow(state: Rc<InstallerSnapshot>, idx: usize, selected: bool, shared: Shared) {
    Row(
        Modifier::empty()
            .fill_max_width()
            .padding_symmetric(0.0, space::S),
        RowSpec::default()
            .horizontal_arrangement(LinearArrangement::spaced_by(space::M))
            .vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            let Some(hit) = state.results.get(idx) else {
                return;
            };
            let p = palette();
            let aur = hit.source == PackageSource::Aur;
            AppIconView(AppIcon::Letter(hit.name.clone()), 36.0, String::new());
            let st_col = Rc::clone(&state);
            Column(
                Modifier::empty().weight(1.0),
                ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(2.0)),
                move || {
                    let st_row = Rc::clone(&st_col);
                    Row(
                        Modifier::empty(),
                        RowSpec::default()
                            .horizontal_arrangement(LinearArrangement::spaced_by(space::S))
                            .vertical_alignment(VerticalAlignment::CenterVertically),
                        move || {
                            if let Some(hit) = st_row.results.get(idx) {
                                Text(
                                    hit.name.clone(),
                                    Modifier::empty(),
                                    strong(p.label, size::BODY),
                                );
                                Text(
                                    hit.version.clone(),
                                    Modifier::empty(),
                                    text(p.label_secondary, size::CAPTION),
                                );
                                Badge(
                                    if aur { "AUR" } else { "Arch" }.into(),
                                    if aur { p.orange } else { p.blue },
                                );
                            }
                        },
                    );
                    if let Some(hit) = st_col.results.get(idx)
                        && !hit.description.is_empty()
                    {
                        Text(
                            hit.description.clone(),
                            Modifier::empty(),
                            text(p.label_secondary, size::CAPTION),
                        );
                    }
                },
            );
            let st_sel = Rc::clone(&state);
            let select = edit(&shared, move |s| {
                if let Some(hit) = st_sel.results.get(idx) {
                    s.actions
                        .push(UiAction::InstallerSelect(hit.name.clone(), hit.source));
                }
            });
            let label = if selected { "Selected" } else { "Get" };
            PushButton(
                join2("installer:get:", &hit.name),
                label.into(),
                ButtonKind::Normal,
                !selected,
                select,
            );
        },
    );
}
