use alloc::rc::Rc;
use alloc::string::String;

use cranos_runtime::kernel_sysui_fs_intents_hotpath::join2;
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::assign_str_reusing_capacity;
use cranos_shell::controls::{ButtonKind, PushButton, TextField};
use cranos_shell::icons::Symbol;
use cranos_shell::theme::space;
use cranpose::prelude::*;

use crate::desktop::InputTarget;
use crate::ui::UiAction;
use crate::ui_kit::{Shared, act, edit, type_into};

use super::super::shell::{SystemViewProps, hint, is_narrow};

pub(super) fn search_header(props: &Rc<SystemViewProps>, shared: &Shared) {
    let (p_q, sh) = (Rc::clone(props), Rc::clone(shared));
    let focused = props.cursor_in(InputTarget::InstallerQuery);
    let searching = props.installer.searching;
    Row(
        Modifier::empty().fill_max_width(),
        RowSpec::default()
            .horizontal_arrangement(LinearArrangement::spaced_by(space::S))
            .vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            let focus = type_into(&sh, InputTarget::InstallerQuery);
            let field = Modifier::empty().weight(1.0);
            TextField(
                "installer:query".into(),
                Some(Symbol::Search),
                String::from(&*p_q.installer_query),
                "Search Arch packages and the AUR".into(),
                focused,
                field,
                focus,
            );
            let label = if searching { "Searching" } else { "Search" };
            PushButton(
                "installer:search".into(),
                label.into(),
                ButtonKind::Primary,
                !searching,
                act(&sh, UiAction::InstallerSearch),
            );
        },
    );
    let sh = Rc::clone(shared);
    Row(
        Modifier::empty()
            .fill_max_width()
            .padding_symmetric(0.0, space::XS),
        RowSpec::default()
            .horizontal_arrangement(LinearArrangement::spaced_by(space::S))
            .vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            hint("Examples");
            let names = ["keepassxc", "firefox", "vlc", "gimp", "obsidian"];
            for name in names.into_iter().take(if is_narrow() { 3 } else { 5 }) {
                let search = edit(&sh, move |s| {
                    assign_str_reusing_capacity(&mut s.installer_query, name);
                    s.actions.push(UiAction::InstallerSearch);
                });
                PushButton(
                    join2("installer:example:", name),
                    name.into(),
                    ButtonKind::Normal,
                    true,
                    search,
                );
            }
        },
    );
}
