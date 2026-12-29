use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::ui_frame_hotpath::write_prefixed_u64_into;
use cranos_shell::menu::{Command, MenuItem};

use super::super::chrome::{Front, Shared, act, change};
use super::super::wallpaper::{guest_name, running_programs};
use super::system::tile_command;
use crate::desktop::{AppId, DesktopState, SnapZone};
use crate::ui::UiAction;

pub(super) fn window_menu(shared: &Shared, d: &DesktopState, front: &Front<'_>) -> Vec<MenuItem> {
    let mut items = Vec::with_capacity(16);
    if let Front::Builtin(id) = *front {
        let snap = |label: &'static str, tag: &'static str, zone: SnapZone| {
            Command::new(label, change(shared, move |d| d.snap_window(id, zone))).tag(tag)
        };
        let other = 1 - d.active_ws;
        let mut move_label = String::with_capacity(20);
        write_prefixed_u64_into(&mut move_label, "Move to Desktop ", u64::from(other) + 1);
        items.extend([
            Command::new("Minimize", act(shared, UiAction::WinMinimize(id)))
                .tag("menu:minimize")
                .into(),
            Command::new("Zoom", act(shared, UiAction::WinMaximize(id)))
                .tag("menu:zoom")
                .into(),
            MenuItem::Separator,
            snap("Left Half", "menu:left-half", SnapZone::Left).into(),
            snap("Right Half", "menu:right-half", SnapZone::Right).into(),
            Command::new(
                move_label,
                change(shared, move |d| d.move_to_workspace(id, other)),
            )
            .tag("menu:move")
            .into(),
            MenuItem::Separator,
        ]);
    }
    if let Front::Guest(host, _) = *front {
        items.extend([
            Command::new("Minimize", act(shared, UiAction::MinimizeV2Window(host)))
                .tag("menu:minimize")
                .into(),
            Command::new("Zoom", act(shared, UiAction::ZoomV2Window(host)))
                .tag("menu:zoom")
                .enabled(crate::live_window::can_zoom(host))
                .into(),
            MenuItem::Separator,
        ]);
    }
    items.push(tile_command(shared, d));
    let mut has_window_sep = false;
    let mut push_window = |item: MenuItem| {
        if !has_window_sep {
            items.push(MenuItem::Separator);
            has_window_sep = true;
        }
        items.push(item);
    };
    let is_front = |id| matches!(front, Front::Builtin(f) if *f == id);
    for id in crate::dock_ui::open_apps(d) {
        let command = Command::new(id.name(), act(shared, UiAction::open(id)));
        push_window(command.checked(is_front(id)).into());
    }
    for guest in crate::live_window::common_guests() {
        let show = UiAction::ShowGuest {
            binding: guest.binding,
            launch: guest.launch,
            dock: false,
        };
        let command = Command::new(guest.label, act(shared, show));
        push_window(
            command
                .checked(guest.shown && is_front(AppId::Guest))
                .into(),
        );
    }
    for task in crate::live_window::v2_dock_tasks(48) {
        let command = Command::new(
            guest_name(&task),
            act(shared, UiAction::FocusV2Window(task.host_id)),
        )
        .checked(task.focused);
        push_window(command.into());
    }
    for (entry, name) in running_programs() {
        let run = act(shared, UiAction::OpenApplication(entry.status.handle));
        let checked = matches!(front, Front::Native(f) if *f == entry.name);
        push_window(Command::new(name, run).checked(checked).into());
    }
    items
}
