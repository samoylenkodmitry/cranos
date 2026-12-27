//! Items, keys and menu of the launcher. `cranos_shell::launcher` draws the panel and ranks
//! the matches.

use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::desktop_services_hotpath::write_container_launcher_detail_into;
use cranos_runtime::kernel_app_reg_launch_zim_dev_hotpath::{
    LauncherStep, fnv1a_64_bytes, step_launcher_grid,
};
use cranos_runtime::kernel_client_tasks_tray_hotpath::{
    LauncherCommandKind, write_launcher_command_label_into,
};
use cranos_runtime::kernel_ui_registry_launcher_hotpath::move_indexed_items_into;
use cranos_runtime::system_config::{BootApp, BuiltinBootApp, container_key};
use cranos_runtime::text_edit::{EditKey, History, TextEdit};
use cranos_runtime::ui_frame_hotpath::write_prefixed_u64_into;
use cranos_shell::controls::Action;
use cranos_shell::icons::AppIcon;
use cranos_shell::launcher::{
    Board, COLUMNS, LaunchItem, Launcher, LauncherPanel, MenuSink, Step, WIDTH, search_indices_into,
};
use cranos_shell::menu::{Command, MenuItem};
use cranos_shell::text_mouse::OnEdit;
use cranpose::prelude::*;

use crate::desktop::{ALL_APPS, AppId, DOCK_AREA_H, SYSTEM_APPS, TOOL_APPS, TOP_BAR_H};
use crate::input::KeyCode;
use crate::shell_ui::{
    GAP, MenuPopover, Popover, Shared, act, app_icon, named_programs, open_settings, program_icon,
};
use crate::system_ui::SystemTab;
use crate::ui::{UiAction, UiShared};

const APPLICATIONS: &str = "Applications";
const SYSTEM: &str = "CranOS";

/// Query and selection of the open launcher.
#[derive(Clone, Debug, Default)]
pub struct LauncherState {
    pub query: String,
    pub edit: TextEdit,
    pub history: History,
    /// Place in the visible items.
    pub selected: Option<usize>,
    /// Tag of the item with an open menu and the place of the pointer on the screen.
    pub menu: Option<(String, f32, f32)>,
}

impl LauncherState {
    fn clear_query(&mut self) {
        self.query.clear();
        self.selected = None;
        self.menu = None;
    }

    fn on_query_changed(&mut self) {
        self.selected = (!self.query.trim().is_empty()).then_some(0);
        self.menu = None;
    }
}

const INSTALLER: &str = "launcher:installer";

const fn builtin_launcher_tag(id: AppId) -> &'static str {
    match id {
        AppId::Guest => "launcher:containers",
        AppId::Files => "launcher:app:files",
        AppId::Chat => "launcher:app:chat",
        AppId::Models => "launcher:app:models",
        AppId::Triage => "launcher:app:system",
        AppId::Terminal => "launcher:app:term",
        AppId::Editor => "launcher:app:code",
        AppId::Kiwix => "launcher:app:kiwix",
        AppId::Web => "launcher:app:web",
        AppId::ComposeApp => "launcher:app:apps",
        AppId::CranVr => "launcher:app:cranvr",
    }
}

fn matches_builtin_tag(id: AppId, tag: &str) -> bool {
    tag.strip_prefix("launcher:app:") == Some(id.dock_label_lower())
}

const fn settings_launcher_tag(tab: SystemTab) -> &'static str {
    match tab {
        SystemTab::General => "launcher:settings:general",
        SystemTab::Appearance => "launcher:settings:appearance",
        SystemTab::Apps => "launcher:settings:applications",
        SystemTab::Storage => "launcher:settings:containers & storage",
        SystemTab::Keyboard => "launcher:settings:keyboard",
        SystemTab::Shortcuts => "launcher:settings:keyboard shortcuts",
        SystemTab::Installer => "launcher:settings:app installer",
        SystemTab::Audio => "launcher:settings:sound",
        SystemTab::Network => "launcher:settings:network",
        SystemTab::Displays => "launcher:settings:displays",
        SystemTab::LockScreen => "launcher:settings:lock screen",
        SystemTab::Triage => "launcher:settings:diagnostics",
    }
}

fn builtin(shared: &Shared, open_mask: u16, id: AppId) -> LaunchItem {
    let words = match id {
        AppId::Guest => "linux container virtual machine",
        AppId::Files => "folder disk documents search",
        AppId::Chat => "assistant llm ask",
        AppId::Models => "models gpu gguf llm ai artificial intelligence",
        AppId::Triage => "preferences system triage configuration",
        AppId::Terminal => "shell console command",
        AppId::Editor => "text code editor script assembly programming",
        AppId::Kiwix => "kiwix wikipedia zim library offline",
        AppId::Web => "web reader browser internet",
        AppId::ComposeApp => "cranscript compose studio cranpose apps",
        AppId::CranVr => "quest headset virtual reality",
    };
    LaunchItem {
        tag: String::from(builtin_launcher_tag(id)),
        name: String::from(id.name()),
        detail: String::from("CranOS app"),
        icon: app_icon(id),
        running: (open_mask & (1u16 << (id as u8))) != 0,
        section: Some(SYSTEM),
        words,
        open: Action::new(act(shared, UiAction::open(id))),
    }
}

// Applications, built-in apps and, when searching, the pages of System Settings.
// Returns `(items, sectioned_len)` so grid height can be computed without rescanning.
fn all_items(shared: &Shared, s: &UiShared, include_settings: bool) -> (Vec<LaunchItem>, usize) {
    let pinned = named_programs(|entry| entry.pinned);
    let catalog = crate::live_window::catalog();
    let settings_cap = if include_settings { 12 } else { 0 };
    let mut items = Vec::with_capacity(pinned.len() + catalog.len() + 13 + settings_cap);
    for (entry, name) in pinned {
        let mut tag = String::with_capacity(28);
        write_prefixed_u64_into(&mut tag, "launcher:run:", entry.status.handle);
        items.push(LaunchItem {
            tag,
            icon: program_icon(&entry),
            detail: String::from(entry.kind),
            running: entry.status.run.is_some(),
            section: Some(APPLICATIONS),
            words: "",
            open: Action::new(act(shared, UiAction::OpenApplication(entry.status.handle))),
            name,
        });
    }
    for (index, entry) in catalog.iter().enumerate() {
        if cranos_runtime::app_model::is_demo_or_combo_entry(entry) {
            continue;
        }
        let running = crate::live_window::is_program_running(index);
        let saved = entry.has_persistent_home() && !crate::system_config::default_temporary(entry);
        let gpu = match entry.render {
            Some(cranos_runtime::render::Backend::Venus) => "Venus GPU",
            Some(cranos_runtime::render::Backend::DirectGpu) => "Direct GPU",
            Some(cranos_runtime::render::Backend::Hardware) => "GPU",
            _ => "CPU",
        };
        let state = match (running, saved) {
            (true, _) => "Running",
            (false, true) => "Saved",
            (false, false) => "Temporary",
        };
        let mut tag = String::with_capacity(28);
        write_prefixed_u64_into(&mut tag, "launcher:container:", index as u64);
        let mut detail = String::with_capacity(13 + gpu.len() + state.len());
        write_container_launcher_detail_into(&mut detail, gpu, state);
        items.push(LaunchItem {
            tag,
            name: entry.label.clone(),
            detail,
            icon: crate::program_icons::icon(Some(index), &entry.label),
            running,
            section: Some(APPLICATIONS),
            words: "linux",
            open: Action::new(act(shared, UiAction::OpenOrResumeContainer(index))),
        });
    }
    items.push(LaunchItem {
        tag: INSTALLER.into(),
        name: BuiltinBootApp::Installer.name().into(),
        detail: "Arch and AUR packages".into(),
        icon: AppIcon::Installer,
        running: false,
        section: Some(APPLICATIONS),
        words: "install arch aur package linux software",
        open: Action::new(act(shared, UiAction::OpenAppInstaller)),
    });
    let mut open_mask = 0u16;
    for open in crate::dock_ui::open_apps(&s.desktop) {
        open_mask |= 1u16 << (open as u8);
    }
    for id in SYSTEM_APPS
        .into_iter()
        .chain(TOOL_APPS)
        .chain([AppId::Guest])
    {
        items.push(builtin(shared, open_mask, id));
    }
    let sectioned_len = items.len();
    if include_settings {
        for (tab, words) in [
            (
                SystemTab::General,
                "about computer startup boot performance memory",
            ),
            (
                SystemTab::Appearance,
                "dark light mode theme accent color wallpaper",
            ),
            (SystemTab::Apps, "linux windows programs steam"),
            (SystemTab::Storage, "containers disk share folder"),
            (
                SystemTab::Keyboard,
                "layout language input german french spanish polish russian ukrainian",
            ),
            (SystemTab::Shortcuts, "keyboard hotkey keys"),
            (SystemTab::Audio, "audio volume speaker microphone"),
            (SystemTab::Network, "wifi wlan ethernet internet address"),
            (SystemTab::Displays, "screen monitor resolution"),
            (SystemTab::LockScreen, "password lock security"),
            (SystemTab::Triage, "hardware report diagnostics about"),
        ] {
            items.push(LaunchItem {
                tag: String::from(settings_launcher_tag(tab)),
                name: String::from(tab.name()),
                detail: String::from("System Settings"),
                icon: AppIcon::Settings,
                running: false,
                section: None,
                words,
                open: Action::new(open_settings(shared, tab)),
            });
        }
    }
    (items, sectioned_len)
}

fn empty_query_section_counts() -> [usize; 2] {
    let pinned_count = crate::applications::entries()
        .into_iter()
        .filter(|entry| entry.pinned)
        .count();
    let catalog = crate::live_window::catalog();
    let container_count = catalog
        .iter()
        .filter(|entry| !cranos_runtime::app_model::is_demo_or_combo_entry(entry))
        .count();
    let apps_count = pinned_count + container_count + 1;
    let sys_count = SYSTEM_APPS.len() + TOOL_APPS.len() + 1;
    [apps_count, sys_count]
}

// Appends commands that pass the query to an app directly into `out`.
fn push_commands_into(out: &mut Vec<LaunchItem>, shared: &Shared, s: &UiShared, query: &str) {
    let extra = if s.sys.has_model { 3 } else { 2 };
    out.reserve(extra);
    let shared_query: Rc<str> = Rc::from(query);
    let command = |tag: &str, kind: LauncherCommandKind, detail: &str, icon, open| {
        let mut name = String::with_capacity(28 + query.len());
        write_launcher_command_label_into(&mut name, kind, query);
        LaunchItem {
            tag: String::from(tag),
            name,
            detail: String::from(detail),
            icon,
            running: false,
            section: None,
            words: "",
            open,
        }
    };
    let with = |id: AppId, set: fn(&mut UiShared, String), action: UiAction| {
        let (shared, query) = (Rc::clone(shared), Rc::clone(&shared_query));
        Action::new(move || {
            let mut s = shared.borrow_mut();
            set(&mut s, String::from(&*query));
            s.actions.push(UiAction::WinOpen(id));
            s.actions.push(action.clone());
            s.desktop.close_popovers();
            s.notify();
        })
    };
    out.push(command(
        "launcher:web",
        LauncherCommandKind::Web,
        "Web Search",
        AppIcon::Web,
        with(AppId::Web, |s, q| s.web.query = q, UiAction::WebGo),
    ));
    out.push(command(
        "launcher:files",
        LauncherCommandKind::Files,
        "Files",
        AppIcon::Files,
        with(
            AppId::Files,
            |s, q| s.files.search_query = q,
            UiAction::FilesQuery,
        ),
    ));
    if s.sys.has_model {
        let (shared, query) = (Rc::clone(shared), shared_query);
        out.push(command(
            "launcher:chat",
            LauncherCommandKind::Chat,
            "AI Chat",
            AppIcon::Chat,
            Action::new(move || {
                let mut s = shared.borrow_mut();
                s.actions.push(UiAction::SendPrompt(String::from(&*query)));
                s.desktop.close_popovers();
                s.notify();
            }),
        ));
    }
}

fn dummy_launch_item(noop: Action) -> LaunchItem {
    LaunchItem {
        tag: String::new(),
        name: String::new(),
        detail: String::new(),
        icon: AppIcon::Settings,
        running: false,
        section: None,
        words: "",
        open: noop,
    }
}

fn collect_matched_items(mut all: Vec<LaunchItem>, query: &str) -> Vec<LaunchItem> {
    let mut scored = Vec::with_capacity(16);
    let mut indices = Vec::with_capacity(16);
    search_indices_into(&all, query, &mut scored, &mut indices);
    let mut out = Vec::with_capacity(indices.len() + 3);
    let noop = Action::new(|| {});
    move_indexed_items_into(&mut all, &indices, &mut out, || {
        dummy_launch_item(noop.clone())
    });
    out
}

// Computes visible items, layout board, and empty-query grid height in one pass over `all_items`.
fn visible_with_grid_height(
    shared: &Shared,
    s: &UiShared,
    query: &str,
) -> (Vec<LaunchItem>, Board, f32) {
    let query = query.trim();
    if query.is_empty() {
        let (all, _) = all_items(shared, s, false);
        let board = Board::grid(&all);
        let grid_height = board.height();
        return (all, board, grid_height);
    }
    let (all, sectioned_len) = all_items(shared, s, true);
    let grid_height = Board::grid(&all[..sectioned_len]).height();
    let mut items = collect_matched_items(all, query);
    push_commands_into(&mut items, shared, s, query);
    let board = Board::list(items.len());
    (items, board, grid_height)
}

// Items that the panel shows and their places.
fn visible(shared: &Shared, s: &UiShared, query: &str) -> (Vec<LaunchItem>, Board) {
    let query = query.trim();
    if query.is_empty() {
        let (all, _) = all_items(shared, s, false);
        let board = Board::grid(&all);
        return (all, board);
    }
    let (all, _) = all_items(shared, s, true);
    let mut items = collect_matched_items(all, query);
    push_commands_into(&mut items, shared, s, query);
    let board = Board::list(items.len());
    (items, board)
}

/// Gives a key to the open launcher. Returns false when the key belongs to somebody else.
pub fn key(shared: &Shared, key: KeyCode, shift: bool, ctrl: bool, alt: bool) -> bool {
    if alt {
        return false;
    }
    // The arrow keys go to the applications. With Shift they select a part of the text.
    let edit_key = crate::fields::edit_key(key).filter(|key| match key {
        EditKey::Left | EditKey::Right => shift,
        EditKey::Backspace => !ctrl,
        EditKey::Enter | EditKey::Up | EditKey::Down => false,
        _ => true,
    });
    if edit_key.is_none()
        && !matches!(
            key,
            KeyCode::Escape
                | KeyCode::Enter
                | KeyCode::Backspace
                | KeyCode::Left
                | KeyCode::Right
                | KeyCode::Up
                | KeyCode::Down
                | KeyCode::Tab
                | KeyCode::PageUp
                | KeyCode::PageDown
        )
    {
        return false;
    }
    let open = {
        let mut s = shared.borrow_mut();
        if s.desktop.launcher.is_none() {
            return false;
        }
        let mut open = None;
        let mut close = false;
        match key {
            _ if let Some(edit_k) = edit_key => {
                if let Some(state) = s.desktop.launcher.as_mut() {
                    let prev_len = state.query.len();
                    let prev_hash = fnv1a_64_bytes(state.query.as_bytes());
                    crate::fields::press(
                        (&mut state.query, &mut state.edit, &mut state.history),
                        edit_k,
                        shift,
                        ctrl,
                        crate::fields::LINE,
                    );
                    if state.query.len() != prev_len
                        || fnv1a_64_bytes(state.query.as_bytes()) != prev_hash
                    {
                        state.on_query_changed();
                    }
                }
            }
            KeyCode::Escape => {
                if let Some(state) = s.desktop.launcher.as_mut() {
                    if state.menu.is_some() {
                        state.menu = None;
                    } else if !state.query.is_empty() {
                        state.clear_query();
                    } else {
                        close = true;
                    }
                }
            }
            KeyCode::Enter => {
                if let Some(state) = s.desktop.launcher.as_ref() {
                    let selected = state.selected;
                    let (mut items, _) = visible(shared, &s, &state.query);
                    open = selected
                        .filter(|&at| at < items.len())
                        .map(|at| items.swap_remove(at).open);
                }
            }
            KeyCode::Backspace => {
                if let Some(state) = s.desktop.launcher.as_mut() {
                    state.clear_query();
                }
            }
            KeyCode::Left | KeyCode::Right | KeyCode::Up | KeyCode::Down | KeyCode::Tab => {
                let (step, lstep) = match key {
                    KeyCode::Left => (Step::Left, LauncherStep::Left),
                    KeyCode::Up => (Step::Up, LauncherStep::Up),
                    KeyCode::Down => (Step::Down, LauncherStep::Down),
                    _ => (Step::Right, LauncherStep::Right),
                };
                let query_empty = s
                    .desktop
                    .launcher
                    .as_ref()
                    .is_some_and(|st| st.query.trim().is_empty());
                let next_selected = if query_empty {
                    let selected = s.desktop.launcher.as_ref().and_then(|st| st.selected);
                    let counts = empty_query_section_counts();
                    step_launcher_grid(&counts, COLUMNS, selected, lstep)
                } else {
                    s.desktop.launcher.as_ref().and_then(|st| {
                        let (_, board) = visible(shared, &s, &st.query);
                        board.step(st.selected, step)
                    })
                };
                if let Some(state) = s.desktop.launcher.as_mut() {
                    state.selected = next_selected;
                    state.menu = None;
                }
            }
            KeyCode::PageUp | KeyCode::PageDown => {}
            _ => return false,
        }
        if open.is_none() {
            if close {
                s.desktop.close_popovers();
            }
            s.notify();
        }
        open
    };
    if let Some(open) = open {
        open.run();
    }
    true
}

/// Panel with the search field and the applications.
#[composable]
pub fn LauncherWindow(rev: u64, shared: crate::ui::UiHandle) {
    let _ = rev;
    let shared = shared.0;
    let s = shared.borrow();
    let Some(state) = s.desktop.launcher.as_ref() else {
        return;
    };
    let edit = state.edit;
    let selected = state.selected;
    let screen = Size::new(s.desktop.screen_w, s.desktop.screen_h);
    let (items, board, grid_height) = visible_with_grid_height(&shared, &s, &state.query);
    let query = state.query.clone();
    let limit = screen.height - TOP_BAR_H - DOCK_AREA_H - 4.0 * GAP;
    // The search field keeps its place while the list below it changes.
    let grid = grid_height.min(limit);
    let height = board.height().min(limit);
    let place = Rect {
        x: libm::roundf((screen.width - WIDTH) * 0.5).max(0.0),
        y: libm::roundf(TOP_BAR_H + 2.0 * GAP + (limit - grid) * 0.36),
        width: WIDTH,
        height,
    };
    let menu = state
        .menu
        .as_ref()
        .map(|(tag, x, y)| (item_menu(&shared, tag, &items), *x, *y));
    let sink = {
        let shared = Rc::clone(&shared);
        MenuSink::new(move |index, at| {
            let tag = {
                let s = shared.borrow();
                s.desktop.launcher.as_ref().and_then(|st| {
                    let (mut items, _) = visible(&shared, &s, &st.query);
                    (index < items.len()).then(|| items.swap_remove(index).tag)
                })
            };
            if let Some(tag) = tag {
                let mut s = shared.borrow_mut();
                if let Some(state) = s.desktop.launcher.as_mut() {
                    state.selected = Some(index);
                    state.menu = Some((tag, place.x + at.x, place.y + at.y));
                    s.notify();
                }
            }
        })
    };
    let owner = Rc::clone(&shared);
    let on_edit = OnEdit::new(move |edit| {
        let mut s = owner.borrow_mut();
        if let (Some(state), Some(edit)) = (&mut s.desktop.launcher, edit) {
            state.edit = edit;
            s.notify();
        }
    });
    let panel = Launcher {
        query,
        edit,
        items,
        board,
        selected,
        keys: crate::shell_ui::shortcut(&cranos_runtime::hotkeys::HotkeyAction::OpenLauncher),
        height,
        on_menu: sink,
        on_edit,
    };
    drop(s);
    Popover("__launcher", place, move || LauncherPanel(panel.clone()));
    if let Some((commands, x, y)) = menu
        && !commands.is_empty()
    {
        MenuPopover("__launcher_menu", x, y, screen, commands);
    }
}

// Menu of one item: open it, open it in another way, keep it in the dock, open it at startup.
fn item_menu(shared: &Shared, tag: &str, items: &[LaunchItem]) -> Vec<MenuItem> {
    let Some(item) = items.iter().find(|item| item.tag == tag) else {
        return Vec::new();
    };
    let open = item.open.clone();
    let mut menu: Vec<MenuItem> = Vec::with_capacity(6);
    menu.push(
        Command::new("Open", move || open.run())
            .tag("item:open")
            .into(),
    );
    let container = tag
        .strip_prefix("launcher:container:")
        .and_then(|index| index.parse::<usize>().ok());
    let boot = if let Some(index) = container {
        let catalog = crate::live_window::catalog();
        let Some(entry) = catalog.get(index) else {
            return menu;
        };
        if entry.has_persistent_home() {
            for (label, tag, temporary) in [
                ("Open Saved Session", "item:saved", false),
                ("Open Temporary Session", "item:temporary", true),
            ] {
                let run = act(shared, UiAction::StartGuest(Some(index), temporary));
                menu.push(Command::new(label, run).tag(tag).into());
            }
        }
        let edit = act(shared, UiAction::OpenContainerEditor(Some(index)));
        menu.push(
            Command::new("Folders and Settings…", edit)
                .tag("item:settings")
                .into(),
        );
        Some(BootApp::Container(container_key(entry)))
    } else if tag == INSTALLER {
        Some(BootApp::Builtin(BuiltinBootApp::Installer))
    } else {
        ALL_APPS
            .into_iter()
            .find(|&id| matches_builtin_tag(id, tag))
            .and_then(AppId::to_builtin_boot_app)
            .map(BootApp::Builtin)
    };
    if let Some(app) = boot {
        menu.extend(crate::dock_ui::program_options(shared, app));
    }
    menu
}
