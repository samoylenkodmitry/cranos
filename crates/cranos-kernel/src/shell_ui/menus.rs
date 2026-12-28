//! Popover dispatcher and system, application, window, container, desktop, and host-app menus.

use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt::Write as _;

use cranos_runtime::compose_shell_files_hotpath::{
    write_container_detail_into, write_prefixed_str_into, write_quoted_field_error_into,
    write_window_count_hint_into,
};
use cranos_runtime::hotkeys::HotkeyAction;
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::write_shortcut_modifiers_into;
use cranos_runtime::kernel_gpubridge_shell_files_drv_bld_hotpath::ShellMenuPathBuf;
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::{
    ShellBarSlotKind, shell_menu_popover_top,
};
use cranos_runtime::session_end::Goal;
use cranos_runtime::ui_frame_hotpath::write_prefixed_u64_into;
use cranos_shell::calendar;
use cranos_shell::menu::{Command, MenuItem, menu_height};
use cranos_ui_host::shell_model::{close_hint, place_calendar_popover, quit_hint};
use cranpose::prelude::*;

use super::bar::{bar_slots, slot_is_open};
use super::chrome::{Front, MenuPopover, Popover, Shared, act, change, open_settings};
use super::control_center::ControlCenter;
use super::notifications::{Notifications, SnapPreview};
use super::panels::{ClipboardPanel, EndDialog, RESTART};
use super::wallpaper::{guest_name, running_programs};
use crate::desktop::{AppId, DOCK_AREA_H, DesktopState, LayoutMode, SnapZone, TOP_BAR_H};
use crate::system_ui::SystemTab;
use crate::ui::{UiAction, UiHandle};

/// Every open menu, popover and notification.
#[composable]
pub fn Popovers(rev: u64, handle: UiHandle) {
    let _ = rev;
    let shared = handle.0;
    let s = shared.borrow();
    let d = &s.desktop;
    let screen = Size::new(d.screen_w, d.screen_h);

    if d.bar_menu.is_some() || d.open_menubar_menu.is_some() {
        let front = Front::of(&s);
        let slots = bar_slots(&s, &front);
        for (kind, _, x) in slots.iter() {
            if !slot_is_open(d, kind) {
                continue;
            }
            let (name, items) = match kind {
                ShellBarSlotKind::System => ("__system_menu", system_menu(&shared, d)),
                ShellBarSlotKind::App => ("__app_menu", app_menu(&shared, &front)),
                ShellBarSlotKind::Window => ("__window_menu", window_menu(&shared, d, &front)),
                ShellBarSlotKind::Container => {
                    ("__container_menu", container_menu(&shared, &front))
                }
                ShellBarSlotKind::Host { owner, index } => (
                    "__app_menubar",
                    host_menu(&shared, d, owner, index as usize),
                ),
            };
            if !items.is_empty() {
                MenuPopover(name, x, TOP_BAR_H + 2.0, screen, items);
            }
        }
    }

    if let Some(owner) = d.open_tray_id
        && let Some(tray) = cranpose::menu_host::trays()
            .into_iter()
            .find(|t| t.owner == owner)
    {
        let mut items = Vec::with_capacity(tray.spec.menu.len() + 1);
        if !tray.spec.tooltip.is_empty() {
            items.push(MenuItem::Title(tray.spec.tooltip.clone()));
        }
        let mut path = ShellMenuPathBuf::new();
        host_entries(
            &shared,
            &tray.spec.menu,
            &mut path,
            HostMenu::Tray(owner),
            &mut items,
        );
        MenuPopover("__tray_menu", screen.width, TOP_BAR_H + 2.0, screen, items);
    }
    if let Some((x, y)) = d.context_menu {
        MenuPopover(
            "__context_menu",
            x,
            TOP_BAR_H + y,
            screen,
            desktop_menu(&shared, d),
        );
    } else if let Some(menu) = &d.choices {
        MenuPopover(
            "__choices",
            menu.x - 16.0,
            menu.y + 8.0,
            screen,
            menu.items.clone(),
        );
    }
    if let Some((name, x, items)) = crate::dock_ui::open_menu(&shared, &s) {
        let top = shell_menu_popover_top(screen.height, DOCK_AREA_H, menu_height(&items));
        MenuPopover(name, x, top, screen, items);
    }
    if d.power_menu_open {
        ControlCenter(&shared, &s);
    }
    if let (Some(page), Some(now)) = (d.calendar, crate::local_time::now()) {
        let shared = Rc::clone(&shared);
        let cal = place_calendar_popover(screen.width, calendar::WIDTH, calendar::HEIGHT);
        let place = Rect {
            x: cal.x,
            y: cal.y,
            width: cal.width,
            height: cal.height,
        };
        Popover("__calendar", place, move || {
            let turn = Rc::clone(&shared);
            let turn = move |to| change(&turn, move |d| d.calendar = Some(to))();
            calendar::Calendar(
                now,
                crate::local_time::zone_text(),
                page,
                turn,
                open_settings(&shared, SystemTab::General),
            );
        });
    }
    if d.notices.open {
        crate::notices::Panel(&shared, d);
    }
    if d.clipboard_open {
        ClipboardPanel(&shared, screen, d.clipboard_target);
    }
    if let Some(goal) = d.end_dialog {
        EndDialog(&shared, screen, goal);
    }
    if let Some(question) = &d.link_question {
        crate::links::QuestionPanel(&shared, question, screen);
    }
    if let Some(shown) = &d.memory_question {
        crate::old_memory::QuestionPanel(&shared, shown, screen);
    }
    Notifications(&shared, &s);
    if let Some(zone) = d.snap_preview {
        SnapPreview(zone, d);
    }
}

fn system_menu(shared: &Shared, d: &DesktopState) -> Vec<MenuItem> {
    let launcher = change(shared, DesktopState::open_launcher);
    vec![
        Command::new(
            "About This Computer",
            open_settings(shared, SystemTab::General),
        )
        .tag("menu:about")
        .into(),
        MenuItem::Separator,
        Command::new(
            "System Settings…",
            open_settings(shared, SystemTab::default()),
        )
        .tag("menu:settings")
        .into(),
        Command::new("App Installer…", act(shared, UiAction::OpenAppInstaller))
            .tag("menu:installer")
            .into(),
        MenuItem::Separator,
        Command::new("Applications…", launcher)
            .tag("menu:launcher")
            .hint(shortcut(&HotkeyAction::OpenLauncher))
            .into(),
        Command::new("Show Desktop", act(shared, UiAction::WinMinimizeAll))
            .tag("menu:show-desktop")
            .into(),
        workspace_command(shared, d, 0).into(),
        workspace_command(shared, d, 1).into(),
        MenuItem::Separator,
        Command::new("Sleep", act(shared, UiAction::Sleep))
            .tag("menu:sleep")
            .into(),
        Command::new("Restart…", act(shared, UiAction::AskEnd(RESTART)))
            .tag("menu:restart")
            .into(),
        Command::new("Shut Down…", act(shared, UiAction::AskEnd(Goal::PowerOff)))
            .tag("menu:shutdown")
            .into(),
        MenuItem::Separator,
        Command::new("Lock Screen", act(shared, UiAction::LockScreen))
            .tag("menu:lock")
            .hint(shortcut(&HotkeyAction::LockScreen))
            .into(),
    ]
}

fn workspace_command(shared: &Shared, d: &DesktopState, ws: u8) -> Command {
    let mut hint = String::with_capacity(16);
    write_window_count_hint_into(d.ws_open_count(ws), &mut hint);
    let mut label = String::with_capacity(12);
    write_prefixed_u64_into(&mut label, "Desktop ", u64::from(ws) + 1);
    let mut tag = String::with_capacity(16);
    write_prefixed_u64_into(&mut tag, "menu:desktop:", u64::from(ws) + 1);
    Command::new(label, act(shared, UiAction::SwitchWorkspace(ws)))
        .tag(tag)
        .hint(hint)
        .checked(d.active_ws == ws)
}

/// Keys of an action, as the user set them.
pub fn shortcut(action: &HotkeyAction) -> String {
    crate::system_config::effective_hotkeys()
        .into_iter()
        .find(|h| h.action == *action)
        .map(|h| h.chord.display_label())
        .unwrap_or_default()
}

/// Name of the program in the window of a built-in app.
pub fn window_name(id: AppId) -> String {
    let guest = (id == AppId::Guest)
        .then(crate::live_window::common_window_name)
        .flatten();
    guest.unwrap_or_else(|| String::from(id.name()))
}

/// Action that ends the program in the window of a built-in app. The page with all containers ends
/// no guest.
pub fn quit(id: AppId) -> UiAction {
    if id == AppId::Guest && crate::live_window::common_window_name().is_some() {
        return quit_guest(crate::live_window::common_surface());
    }
    UiAction::WinClose(id)
}

/// Action of each "Quit" for a guest that uses the common window.
pub fn quit_guest(surface: u64) -> UiAction {
    UiAction::QuitGuest(surface)
}

fn app_menu(shared: &Shared, front: &Front<'_>) -> Vec<MenuItem> {
    match front {
        Front::Builtin(id) => {
            let name = front.name_cow();
            let keeps = *id == AppId::Guest
                && crate::home_mark::can_keep(crate::live_window::common_surface());
            let mut hide_lbl = String::with_capacity(5 + name.len());
            write_prefixed_str_into("Hide ", &name, &mut hide_lbl);
            let mut quit_lbl = String::with_capacity(5 + name.len());
            write_prefixed_str_into("Quit ", &name, &mut quit_lbl);
            vec![
                MenuItem::Title(String::from(id.summary())),
                MenuItem::Separator,
                Command::new(hide_lbl, act(shared, UiAction::WinMinimize(*id)))
                    .tag("menu:hide")
                    .into(),
                Command::new(quit_lbl, act(shared, quit(*id)))
                    .tag("menu:quit")
                    .hint(quit_hint(keeps))
                    .into(),
            ]
        }
        Front::Guest(window, name) => {
            let mut quit_lbl = String::with_capacity(5 + name.len());
            write_prefixed_str_into("Quit ", name, &mut quit_lbl);
            vec![
                Command::new(
                    "Close Window",
                    act(shared, UiAction::CloseV2Window(*window)),
                )
                .tag("menu:close")
                .hint(close_hint(
                    crate::live_window::closes_program(*window).is_some(),
                ))
                .into(),
                Command::new(quit_lbl, act(shared, UiAction::QuitProgram(*window)))
                    .tag("menu:quit")
                    .hint(quit_hint(crate::live_window::can_keep_program(*window)))
                    .into(),
            ]
        }
        _ => vec![
            Command::new("Open Files", act(shared, UiAction::WinOpen(AppId::Files))).into(),
            Command::new(
                "Open Terminal",
                act(shared, UiAction::WinOpen(AppId::Terminal)),
            )
            .into(),
            MenuItem::Separator,
            Command::new("Show Desktop", act(shared, UiAction::WinMinimizeAll)).into(),
        ],
    }
}

fn window_menu(shared: &Shared, d: &DesktopState, front: &Front<'_>) -> Vec<MenuItem> {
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

fn tile_command(shared: &Shared, d: &DesktopState) -> MenuItem {
    Command::new("Tile Windows", act(shared, UiAction::ToggleLayout))
        .tag("menu:tile")
        .checked(d.layout == LayoutMode::Tiled)
        .into()
}

fn container_menu(shared: &Shared, front: &Front<'_>) -> Vec<MenuItem> {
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

fn desktop_menu(shared: &Shared, d: &DesktopState) -> Vec<MenuItem> {
    let other = 1 - d.active_ws;
    let mut switch_label = String::with_capacity(24);
    write_prefixed_u64_into(
        &mut switch_label,
        "Switch to Desktop ",
        u64::from(other) + 1,
    );
    vec![
        Command::new("Applications…", change(shared, DesktopState::open_launcher)).into(),
        Command::new(
            AppId::Models.name(),
            act(shared, UiAction::WinOpen(AppId::Models)),
        )
        .into(),
        Command::new(
            "System Settings…",
            act(shared, UiAction::WinOpen(AppId::Triage)),
        )
        .into(),
        MenuItem::Separator,
        tile_command(shared, d),
        Command::new("Show Desktop", act(shared, UiAction::WinMinimizeAll)).into(),
        Command::new(switch_label, act(shared, UiAction::SwitchWorkspace(other))).into(),
        MenuItem::Separator,
        Command::new("Sleep", act(shared, UiAction::Sleep)).into(),
        Command::new("Restart…", act(shared, UiAction::AskEnd(RESTART))).into(),
        Command::new("Shut Down…", act(shared, UiAction::AskEnd(Goal::PowerOff))).into(),
    ]
}

#[derive(Clone, Copy)]
enum HostMenu {
    Tray(u64),
    Bar {
        owner: u64,
        index: usize,
        focus: u64,
        revision: u64,
    },
}

impl HostMenu {
    fn invoke(self, shared: &Shared, path: &[usize]) {
        match self {
            Self::Tray(owner) => {
                let _ = cranpose::menu_host::invoke_tray_entry(owner, path);
            }
            Self::Bar {
                owner,
                index,
                focus,
                revision,
            } => {
                let current = shared.borrow().desktop.focus_gen == focus
                    && cranpose::menu_host::revision() == revision;
                if current {
                    let _ = cranpose::menu_host::invoke_menu_bar_entry(owner, index, path);
                }
            }
        }
    }
}

fn host_menu(shared: &Shared, d: &DesktopState, owner: u64, index: usize) -> Vec<MenuItem> {
    let revision = cranpose::menu_host::revision();
    let current = d
        .open_menubar_menu
        .is_some_and(|(.., menu_revision)| menu_revision == revision);
    let menu = cranpose::menu_host::menu_bars()
        .into_iter()
        .find(|b| b.owner == owner)
        .and_then(|b| b.menus.into_iter().nth(index));
    let (true, Some(menu)) = (current, menu) else {
        return Vec::new();
    };
    let target = HostMenu::Bar {
        owner,
        index,
        focus: d.focus_gen,
        revision,
    };
    let mut items = Vec::with_capacity(menu.entries.len());
    let mut path = ShellMenuPathBuf::new();
    host_entries(shared, &menu.entries, &mut path, target, &mut items);
    items
}

fn host_entries(
    shared: &Shared,
    entries: &[cranpose::menu_host::MenuEntry],
    path: &mut ShellMenuPathBuf,
    target: HostMenu,
    items: &mut Vec<MenuItem>,
) {
    use cranpose::menu_host::MenuEntry;
    let make_run = |shared: &Shared, path: &ShellMenuPathBuf| {
        let (shared, owned_path) = (Rc::clone(shared), path.to_vec_snapshot());
        move || {
            target.invoke(&shared, &owned_path);
            let mut s = shared.borrow_mut();
            s.desktop.close_popovers();
            s.notify();
        }
    };
    for (index, entry) in entries.iter().enumerate() {
        path.push(index);
        match entry {
            MenuEntry::Separator => items.push(MenuItem::Separator),
            MenuEntry::Item(item) => {
                let run = make_run(shared, path);
                let hint = item.shortcut.map(shortcut_hint).unwrap_or_default();
                let command = Command::new(item.label.clone(), run)
                    .hint(hint)
                    .enabled(item.enabled);
                items.push(command.into());
            }
            MenuEntry::Check(item) => {
                let run = make_run(shared, path);
                let command = Command::new(item.label.clone(), run)
                    .checked(item.checked)
                    .enabled(item.enabled);
                items.push(command.into());
            }
            MenuEntry::Submenu(sub) => {
                items.push(MenuItem::Title(sub.title.clone()));
                host_entries(shared, &sub.entries, path, target, items);
            }
        }
        path.pop();
    }
}

fn shortcut_hint(shortcut: cranpose::menu_host::KeyShortcut) -> String {
    let m = shortcut.modifiers;
    let mut out = String::with_capacity(24);
    write_shortcut_modifiers_into(&mut out, m.ctrl, m.alt, m.shift, m.meta);
    let _ = write!(out, "{:?}", shortcut.key);
    out
}
