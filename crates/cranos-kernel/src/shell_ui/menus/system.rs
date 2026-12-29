use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::compose_shell_files_hotpath::{
    write_prefixed_str_into, write_window_count_hint_into,
};
use cranos_runtime::hotkeys::HotkeyAction;
use cranos_runtime::session_end::Goal;
use cranos_runtime::ui_frame_hotpath::write_prefixed_u64_into;
use cranos_shell::menu::{Command, MenuItem};
use cranos_ui_host::shell_model::{close_hint, quit_hint};

use super::super::chrome::{Front, Shared, act, change, open_settings};
use super::super::panels::RESTART;
use crate::desktop::{AppId, DesktopState, LayoutMode};
use crate::system_ui::SystemTab;
use crate::ui::UiAction;

pub(super) fn system_menu(shared: &Shared, d: &DesktopState) -> Vec<MenuItem> {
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

pub(super) fn app_menu(shared: &Shared, front: &Front<'_>) -> Vec<MenuItem> {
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

pub(super) fn tile_command(shared: &Shared, d: &DesktopState) -> MenuItem {
    Command::new("Tile Windows", act(shared, UiAction::ToggleLayout))
        .tag("menu:tile")
        .checked(d.layout == LayoutMode::Tiled)
        .into()
}

pub(super) fn desktop_menu(shared: &Shared, d: &DesktopState) -> Vec<MenuItem> {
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
