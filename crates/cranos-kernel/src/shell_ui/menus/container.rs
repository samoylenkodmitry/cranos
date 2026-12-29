use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::compose_shell_files_hotpath::{
    write_container_detail_into, write_quoted_field_error_into,
};
use cranos_runtime::ui_frame_hotpath::write_prefixed_u64_into;
use cranos_shell::menu::{Command, MenuItem};
use cranos_ui_host::shell_model::close_hint;

use super::super::chrome::{Front, Shared, act, change};
use crate::ui::UiAction;

pub(super) fn container_menu(shared: &Shared, front: &Front<'_>) -> Vec<MenuItem> {
    let Some(info) = crate::live_window::container_info(front.guest_window()) else {
        return Vec::new();
    };
    let surface = info.binding.surface;
    let mut detail = String::with_capacity(32 + info.label.len());
    write_container_detail_into(
        &info.label,
        info.saved,
        info.active_windows as usize,
        &mut detail,
    );
    let mut items = Vec::with_capacity(12);
    items.push(MenuItem::Title(detail));
    if !info.image.is_empty() {
        let mut image_title = String::with_capacity(12 + info.image.len());
        write_quoted_field_error_into("Image ", &info.image, ".img", &mut image_title);
        items.push(MenuItem::Title(image_title));
    }
    let sessions = crate::live_window::active_sessions_info();
    if sessions.len() >= 2 {
        items.push(MenuItem::Separator);
        for (other, label) in sessions {
            let chosen = other == surface;
            let run: Rc<dyn Fn()> = if chosen {
                Rc::new(change(shared, |_| {}))
            } else {
                Rc::new(act(shared, UiAction::SelectGuest(surface, other)))
            };
            let mut tag = String::with_capacity(32);
            write_prefixed_u64_into(&mut tag, "menu:container:", other);
            items.push(
                Command::new(label, move || run())
                    .tag(tag)
                    .checked(chosen)
                    .into(),
            );
        }
    }
    items.push(MenuItem::Separator);
    if let Some(app) = info.app_index {
        let edit = act(shared, UiAction::OpenContainerEditor(Some(app)));
        items.push(
            Command::new("Folders and Settings…", edit)
                .tag("menu:container-settings")
                .into(),
        );
        let relaunch = if info.saved {
            UiAction::RelaunchGuest(surface, app)
        } else {
            UiAction::StartGuest(Some(app), true)
        };
        let relaunch = act(shared, relaunch);
        items.push(
            Command::new("Relaunch App", relaunch)
                .tag("menu:relaunch")
                .into(),
        );
    }
    // The settings of the container open this view.
    if crate::win_agent_host::recovery_desktop_active() {
        let back = act(shared, UiAction::SetWinRecoveryDesktop(false));
        items.push(
            Command::new("Return to App Windows", back)
                .tag("menu:recovery")
                .into(),
        );
    }
    let all = act(shared, UiAction::ShowContainers { dock: false });
    items.push(
        Command::new("All Containers…", all)
            .tag("menu:containers")
            .into(),
    );
    items.push(MenuItem::Separator);
    let close = act(shared, UiAction::CloseGuest(surface));
    let hint = close_hint(crate::home_mark::can_keep(surface));
    items.push(
        Command::new("Close Container", close)
            .tag("menu:close-container")
            .hint(hint)
            .into(),
    );
    items
}
