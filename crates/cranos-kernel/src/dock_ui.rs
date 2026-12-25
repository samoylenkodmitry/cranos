//! Dock at the bottom of the screen: the programs that a person keeps there, the other running
//! programs and the minimized windows. The design crate `cranos-shell` draws it.

use alloc::format;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::dock::catalog_index;
use cranos_runtime::focus_contract::{
    DockLayoutPlan, HostWindowId, V2DockTask, compute_dock_layout,
};
use cranos_runtime::system_config::{BootApp, BuiltinBootApp, container_key};
use cranos_shell::controls::Action;
use cranos_shell::icons::AppIcon;
use cranos_shell::menu::{Command, MenuItem, menu_width};
use cranos_shell::shell::{self as parts, Dock, DockEvent, DockItem, DockSink, HoverLabel};
use cranpose::{WindowConfig, WindowFocus, WindowLevel, WindowModifierExt, prelude::*};

use crate::applications::Entry;
use crate::desktop::{ALL_APPS, AppId, DOCK_AREA_H, DesktopState};
use crate::live_window::{self, CommonGuest};
use crate::program_icons;
use crate::shell_ui::{
    Shared, act, app_icon, close_hint, guest_name, program_icon, quit, quit_guest, quit_hint, running_programs,
};
use crate::system_config::ConfigChange;
use crate::ui::{UiAction, UiHandle, UiShared};

/// Program with one icon in the dock.
#[derive(Clone, PartialEq)]
enum Program {
    Builtin(AppId),
    /// Page of System Settings with an icon of its own. It never counts as running.
    Installer,
    /// Entry of the Linux catalog.
    Linux { index: usize, key: String, label: String },
    /// Running program that uses the common window of the guests.
    Guest(CommonGuest),
}

impl Program {
    /// A program that is not installed has no icon.
    fn find(app: &BootApp, catalog: &[cranos_runtime::linux_app::Entry]) -> Option<Self> {
        match app {
            BootApp::Builtin(app) => Some(AppId::from_builtin_boot_app(*app).map_or(Self::Installer, Self::Builtin)),
            BootApp::Container(key) => Self::of_entry(catalog, catalog_index(catalog, key)?),
            BootApp::App(_) => None,
        }
    }

    fn of_entry(catalog: &[cranos_runtime::linux_app::Entry], index: usize) -> Option<Self> {
        let entry = catalog.get(index)?;
        Some(Self::Linux { index, key: container_key(entry), label: entry.label.clone() })
    }

    /// Name in the settings file.
    fn app(&self) -> Option<BootApp> {
        match self {
            Self::Builtin(id) => id.to_builtin_boot_app().map(BootApp::Builtin),
            Self::Installer => Some(BootApp::Builtin(BuiltinBootApp::Installer)),
            Self::Linux { key, .. } => Some(BootApp::Container(key.clone())),
            Self::Guest(guest) => {
                let catalog = live_window::catalog();
                Some(BootApp::Container(container_key(catalog.get(guest.entry?)?)))
            }
        }
    }

    /// Name in the tag of the icon and in `/desktop`.
    fn name(&self) -> String {
        match self {
            Self::Builtin(id) => id.dock_label().to_ascii_lowercase(),
            Self::Installer => String::from(BuiltinBootApp::Installer.id()),
            Self::Linux { key, .. } => format!("container:{key}"),
            Self::Guest(guest) => guest_tag(guest),
        }
    }

    fn is_entry(&self, entry: usize) -> bool {
        matches!(self, Self::Linux { index, .. } if *index == entry)
    }

    fn open(&self) -> UiAction {
        match self {
            Self::Builtin(id) => UiAction::open(*id),
            Self::Installer => UiAction::OpenAppInstaller,
            Self::Linux { index, .. } => UiAction::OpenOrResumeContainer(*index),
            Self::Guest(guest) => UiAction::ShowGuest { binding: guest.binding, launch: guest.launch, dock: false },
        }
    }
}

fn guest_tag(guest: &CommonGuest) -> String {
    let program = guest.launch.map_or_else(String::new, |launch| format!(":{launch}"));
    format!("guest:{}{program}", guest.binding.surface)
}

/// Programs that a person keeps in the dock, in the order of the settings.
fn kept_programs() -> Vec<Program> {
    let catalog = live_window::catalog();
    crate::system_config::dock().programs().iter().filter_map(|app| Program::find(app, &catalog)).collect()
}

/// Built-in apps with a window on a desktop or in the dock. The common window of the guests counts
/// while it shows the page with all containers. Each guest counts for itself.
pub fn open_apps(d: &DesktopState) -> impl Iterator<Item = AppId> + '_ {
    let guest = live_window::common_window_name().is_some();
    ALL_APPS
        .into_iter()
        .filter(move |&id| d.windows[id.index()].open && !(id == AppId::Guest && guest))
}

/// Open programs that a person does not keep in the dock: the built-in apps and the guests of the
/// common window.
fn other_apps(d: &DesktopState, kept: &[Program], guests: &[CommonGuest]) -> Vec<Program> {
    let apps = open_apps(d).map(Program::Builtin).filter(|app| !kept.contains(app));
    let is_kept = |entry| kept.iter().any(|program| program.is_entry(entry));
    let mut guests: Vec<&CommonGuest> =
        guests.iter().filter(|guest| !guest.entry.is_some_and(is_kept)).collect();
    // A guest keeps its place when another one comes to the front.
    guests.sort_by_key(|guest| (guest.binding.surface, guest.launch));
    apps.chain(guests.into_iter().cloned().map(Program::Guest)).collect()
}

/// Names of the kept programs and of the other open programs without windows of their own. The tag
/// of an icon is `dock:` with this name.
pub fn program_names(d: &DesktopState) -> Vec<String> {
    let kept = kept_programs();
    let others = other_apps(d, &kept, &live_window::common_guests());
    kept.iter().chain(&others).map(Program::name).collect()
}

/// What the dock shows and what goes to its overflow list.
struct DockPlan {
    kept: Vec<Program>,
    apps: Vec<Program>,
    programs: Vec<(Entry, String)>,
    /// Programs that use the common window of the guests, the one in front last.
    common: Vec<CommonGuest>,
    /// Windows of Linux programs that a person does not keep in the dock.
    guests: Vec<V2DockTask>,
    /// Windows of all Linux programs.
    windows: Vec<V2DockTask>,
    /// Catalog entries of the windows.
    entries: Vec<(HostWindowId, usize)>,
    layout: DockLayoutPlan,
    /// Free icon places after the running programs.
    free: usize,
}

const DOCK_MARGIN: f32 = 12.0;

impl DockPlan {
    fn of(s: &UiShared) -> Self {
        let d = &s.desktop;
        let mut kept = kept_programs();
        let common = live_window::common_guests();
        let mut apps = other_apps(d, &kept, &common);
        let programs = running_programs();
        let windows = live_window::v2_dock_tasks(48);
        let entries = live_window::v2_program_windows();
        // The windows of a kept program belong to its icon.
        let has_icon = |host: HostWindowId| {
            entries.iter().any(|w| w.0 == host && kept.iter().any(|program| program.is_entry(w.1)))
        };
        let guests: Vec<V2DockTask> =
            windows.iter().filter(|task| !has_icon(task.host_id)).cloned().collect();
        let capacity = parts::dock_capacity(d.screen_w - 2.0 * DOCK_MARGIN);
        let layout =
            compute_dock_layout(capacity, kept.len(), apps.len(), programs.len(), guests.len());
        // The app in front stays visible when the dock is full.
        let in_front = |app: &Program| match app {
            Program::Guest(guest) => guest.shown && d.is_focused(AppId::Guest),
            app => d.focused().is_some_and(|id| *app == Program::Builtin(id)),
        };
        if let Some(at) = apps.iter().position(in_front)
            && at >= layout.vis_dynamic_apps
            && layout.vis_dynamic_apps > 0
        {
            apps.swap(at, layout.vis_dynamic_apps - 1);
        }
        if let Some((app, onto)) = &d.dock_pull {
            let place = |app: &BootApp| kept.iter().position(|p| p.app().as_ref() == Some(app));
            if let (Some(from), Some(to)) = (place(app), place(onto)) {
                let program = kept.remove(from);
                kept.insert(to, program);
            }
        }
        let shown = 1
            + layout.vis_kept
            + layout.vis_dynamic_apps
            + layout.vis_running_native
            + layout.vis_v2_tasks;
        let free = capacity.saturating_sub(shown + 1);
        Self { kept, apps, programs, common, guests, windows, entries, layout, free }
    }

    fn hidden(&self) -> usize {
        self.kept.len() - self.layout.vis_kept + self.apps.len() - self.layout.vis_dynamic_apps
            + self.programs.len()
            - self.layout.vis_running_native
            + self.guests.len()
            - self.layout.vis_v2_tasks
    }

    fn windows_of(&self, program: &Program) -> Vec<&V2DockTask> {
        let own = |host| self.entries.iter().any(|w| w.0 == host && program.is_entry(w.1));
        self.windows.iter().filter(|task| own(task.host_id)).collect()
    }

    /// Catalog entry of the program with this window.
    fn entry_of(&self, task: &V2DockTask) -> Option<usize> {
        self.entries.iter().find(|w| w.0 == task.host_id).map(|w| w.1)
    }

    /// Guests of a program in the common window, the one in front last.
    fn guests_of(&self, program: &Program) -> Vec<&CommonGuest> {
        let is_own = |guest: &&CommonGuest| match program {
            Program::Guest(own) => *guest == own,
            program => guest.entry.is_some_and(|entry| program.is_entry(entry)),
        };
        self.common.iter().filter(is_own).collect()
    }
}

fn builtin_item(shared: &Shared, d: &DesktopState, id: AppId) -> DockItem {
    let shared = Rc::clone(shared);
    DockItem {
        tag: format!("dock:{}", id.dock_label().to_ascii_lowercase()),
        name: String::from(id.name()),
        icon: app_icon(id),
        badge: String::new(),
        running: d.windows[id.index()].open,
        open: false,
        movable: false,
        on_click: Action::new(move || {
            shared.borrow_mut().actions.push(UiAction::dock_click(id));
        }),
    }
}

fn program_item(shared: &Shared, d: &DesktopState, plan: &DockPlan, program: &Program) -> DockItem {
    let (entry, label, running) = match program {
        Program::Builtin(id) => return builtin_item(shared, d, *id),
        Program::Installer => {
            return DockItem {
                tag: format!("dock:{}", program.name()),
                name: String::from(BuiltinBootApp::Installer.name()),
                icon: AppIcon::Installer,
                badge: String::new(),
                running: false,
                open: false,
                movable: false,
                on_click: Action::new(act(shared, program.open())),
            };
        }
        Program::Linux { index, label, .. } => (Some(*index), label, live_window::is_program_running(*index)),
        Program::Guest(guest) => (guest.entry, &guest.label, true),
    };
    let click = plan.guests_of(program).last().map_or_else(
        || program.open(),
        |guest| UiAction::ShowGuest { binding: guest.binding, launch: guest.launch, dock: true },
    );
    DockItem {
        tag: format!("dock:{}", program.name()),
        name: label.clone(),
        icon: program_icons::icon(entry, label),
        badge: String::new(),
        running,
        open: false,
        movable: false,
        on_click: Action::new(act(shared, click)),
    }
}

fn guest_item(shared: &Shared, plan: &DockPlan, task: &V2DockTask) -> DockItem {
    let label = if task.app_label.is_empty() { &task.title } else { &task.app_label };
    DockItem {
        tag: format!("dock:window:{}", task.host_id.0),
        name: guest_name(task),
        icon: program_icons::icon(plan.entry_of(task), label),
        badge: String::new(),
        running: true,
        open: false,
        movable: false,
        on_click: Action::new(act(shared, UiAction::FocusV2Window(task.host_id))),
    }
}

/// Dock at the bottom of the screen with the label of the icon under the pointer. A window that
/// reaches the bottom of the screen stays behind it.
#[composable]
pub fn DockArea(rev: u64, handle: UiHandle) {
    let _ = rev;
    let shared = handle.0;
    let hovered = cranpose::rememberMutableStateOf(|| None::<String>);
    let (groups, screen, no_label) = {
        let s = shared.borrow();
        let d = &s.desktop;
        let no_label = d.dock_overflow_open || d.dock_menu.is_some() || d.dock_pull.is_some();
        (dock_groups(&shared, &s), Size::new(d.screen_w, d.screen_h), no_label)
    };
    let (left, width) = place(&groups, screen);
    let top = screen.height - DOCK_AREA_H + (DOCK_AREA_H - parts::DOCK_H) * 0.5;
    let shown = groups.clone();
    let config = WindowConfig::borderless("__dock", width, parts::DOCK_H)
        .with_position(left, top)
        .with_transparent(true)
        .with_shadow(false)
        .with_level(WindowLevel::AlwaysOnTop)
        .with_focus(WindowFocus::Never);
    Box(
        Modifier::empty().window(config).size_points(width, parts::DOCK_H),
        BoxSpec::default(),
        move || {
            let shared = Rc::clone(&shared);
            let sink = DockSink::new(move |tag, event| match event {
                DockEvent::Hover(true) => hovered.set(Some(String::from(tag))),
                DockEvent::Hover(false) => {
                    if hovered.get_non_reactive().is_some_and(|shown| shown == tag) {
                        hovered.set(None);
                    }
                }
                DockEvent::Menu => toggle_menu(&shared, tag),
                DockEvent::Pull(places) => pull(&shared, tag, places),
                DockEvent::Drop { done } => end_pull(&shared, done),
            });
            Dock(shown.clone(), sink);
        },
    );
    if !no_label {
        DockLabel(hovered, groups, left, screen.height - DOCK_AREA_H);
    }
}

/// Left edge and width of the dock.
fn place(groups: &[Vec<DockItem>], screen: Size) -> (f32, f32) {
    let icons = groups.iter().map(Vec::len).sum();
    let lines = groups.iter().filter(|g| !g.is_empty()).count() - 1;
    let width = parts::dock_width(icons, lines);
    (libm::roundf((screen.width - width) * 0.5), width)
}

/// Label over the icon under the pointer. Only this composable reads the hover state. An icon can
/// leave the dock or change its name under the pointer, so the label follows the current icons.
#[composable]
fn DockLabel(hovered: MutableState<Option<String>>, groups: Vec<Vec<DockItem>>, left: f32, top: f32) {
    let Some((name, center)) = hovered.get().and_then(|tag| parts::dock_label(&groups, &tag)) else {
        return;
    };
    let (width, height) = parts::hover_label_size(&name);
    let config = WindowConfig::borderless("__dock_label", width, height)
        .with_position(libm::roundf(left + center - width * 0.5), top - height - 2.0)
        .with_shadow(true)
        .with_level(WindowLevel::Overlay)
        .with_focus(WindowFocus::Never);
    Box(
        Modifier::empty().window(config).size_points(width, height).test_tag("dock:label"),
        BoxSpec::default(),
        move || HoverLabel(name.clone()),
    );
}

/// Shows the kept program at another place while the pointer pulls it. The settings change at the
/// end of the pull.
fn pull(shared: &Shared, tag: &str, places: i32) {
    let mut s = shared.borrow_mut();
    let last = DockPlan::of(&s).layout.vis_kept as i32 - 1;
    let kept = kept_programs();
    let Some(from) = kept.iter().position(|program| tag == format!("dock:{}", program.name())) else {
        return;
    };
    let onto = (from as i32 + places).clamp(0, last.max(0)) as usize;
    let next = kept[from].app().zip(kept[onto].app());
    if s.desktop.dock_pull != next {
        s.desktop.dock_pull = next;
        s.notify();
    }
}

fn end_pull(shared: &Shared, done: bool) {
    let mut s = shared.borrow_mut();
    let Some((app, onto)) = s.desktop.dock_pull.clone() else {
        return;
    };
    if done && app != onto {
        // The program stays at its new place until the settings have it.
        s.actions.push(UiAction::UpdateConfig(ConfigChange::MoveInDock { app, onto }));
    } else {
        s.desktop.dock_pull = None;
    }
    s.notify();
}

fn dock_groups(shared: &Shared, s: &UiShared) -> Vec<Vec<DockItem>> {
    let d = &s.desktop;
    let plan = DockPlan::of(s);
    let launcher = DockItem {
        tag: "dock:launcher".into(),
        name: "Applications".into(),
        icon: AppIcon::Launcher,
        badge: String::new(),
        running: false,
        open: d.launcher.is_some(),
        movable: false,
        on_click: Action::new({
            let shared = Rc::clone(shared);
            move || {
                let mut s = shared.borrow_mut();
                s.desktop.toggle_launcher();
                s.notify();
            }
        }),
    };
    let mut kept = vec![launcher];
    let item = |program: &Program| program_item(shared, d, &plan, program);
    let shown = plan.kept[..plan.layout.vis_kept].iter();
    kept.extend(shown.map(|program| DockItem { movable: true, ..item(program) }));

    let mut running: Vec<DockItem> =
        plan.apps[..plan.layout.vis_dynamic_apps].iter().map(item).collect();
    for (entry, name) in &plan.programs[..plan.layout.vis_running_native] {
        let handle = entry.status.handle;
        let badge = name.rsplit_once(" #").map_or("", |(_, run)| run);
        running.push(DockItem {
            tag: format!("dock:run:{handle}"),
            name: name.clone(),
            icon: program_icon(entry),
            badge: String::from(badge),
            running: true,
            open: false,
            movable: false,
            on_click: Action::new(act(shared, UiAction::OpenApplication(handle))),
        });
    }
    for task in &plan.guests[..plan.layout.vis_v2_tasks] {
        running.push(guest_item(shared, &plan, task));
    }

    let minimized = |id: AppId| {
        let w = d.windows[id.index()];
        w.open && w.minimized && w.workspace == d.active_ws
    };
    let common = plan.common.iter().filter(|guest| guest.shown && minimized(AppId::Guest));
    let common = common.map(|guest| DockItem {
        tag: format!("dock:minimized:{}", guest_tag(guest)),
        name: format!("{} (minimized)", guest.label),
        running: false,
        ..item(&Program::Guest(guest.clone()))
    });
    let apps = open_apps(d)
        .filter(|&id| minimized(id))
        .map(|id| DockItem {
            tag: format!("dock:minimized:{}", id.dock_label().to_ascii_lowercase()),
            name: format!("{} (minimized)", id.name()),
            running: false,
            ..builtin_item(shared, d, id)
        });
    let minimized = live_window::v2_minimized();
    let guests = plan.windows.iter().filter(|t| minimized.contains(&t.host_id)).map(|task| DockItem {
        tag: format!("dock:minimized:window:{}", task.host_id.0),
        name: format!("{} (minimized)", guest_name(task)),
        running: false,
        ..guest_item(shared, &plan, task)
    });
    let mut last: Vec<DockItem> = apps.chain(common).chain(guests).take(plan.free).collect();
    let hidden = plan.hidden();
    if hidden > 0 {
        let shared = Rc::clone(shared);
        last.push(DockItem {
            tag: "dock:more".into(),
            name: format!("{hidden} more"),
            icon: AppIcon::More,
            badge: format!("+{hidden}"),
            running: false,
            open: d.dock_overflow_open,
            movable: false,
            on_click: Action::new(move || {
                let mut s = shared.borrow_mut();
                let next = !s.desktop.dock_overflow_open;
                s.desktop.close_popovers();
                s.desktop.dock_overflow_open = next;
                s.notify();
            }),
        });
    }
    let mut groups = vec![kept, running, last];
    for item in groups.iter_mut().flatten() {
        item.open |= d.dock_menu.as_ref() == Some(&item.tag);
    }
    groups
}

/// The open menu of the dock: its name, its left edge and its commands.
pub fn open_menu(shared: &Shared, s: &UiShared) -> Option<(&'static str, f32, Vec<MenuItem>)> {
    let d = &s.desktop;
    let (name, x, items) = if let Some(tag) = &d.dock_menu {
        let groups = dock_groups(shared, s);
        let (left, _) = place(&groups, Size::new(d.screen_w, d.screen_h));
        let center = left + parts::dock_label(&groups, tag)?.1;
        let items = icon_menu(shared, s, tag);
        ("__dock_menu", libm::roundf(center - menu_width(&items) * 0.5), items)
    } else if d.dock_overflow_open {
        ("__dock_overflow", d.screen_w, overflow_menu(shared, &DockPlan::of(s), d))
    } else {
        return None;
    };
    (!items.is_empty()).then_some((name, x, items))
}

fn toggle_menu(shared: &Shared, tag: &str) {
    let has_menu = !icon_menu(shared, &shared.borrow(), tag).is_empty();
    let mut s = shared.borrow_mut();
    let next = (has_menu && s.desktop.dock_menu.as_deref() != Some(tag)).then(|| String::from(tag));
    s.desktop.close_popovers();
    s.desktop.dock_menu = next;
    s.notify();
}

/// Menu of one icon: the windows of the program, its place in the dock, its start and its end.
fn icon_menu(shared: &Shared, s: &UiShared, tag: &str) -> Vec<MenuItem> {
    let d = &s.desktop;
    let plan = DockPlan::of(s);
    let name = tag.strip_prefix("dock:").unwrap_or(tag);
    let name = name.strip_prefix("minimized:").unwrap_or(name);
    let window = name.strip_prefix("window:").and_then(|host| host.parse().ok()).map(HostWindowId);
    let program = if let Some(window) = window {
        let entry = plan.entries.iter().find(|w| w.0 == window);
        entry.and_then(|w| Program::of_entry(&live_window::catalog(), w.1))
    } else {
        let guests = plan.common.iter().cloned().map(Program::Guest);
        let programs = plan.kept.iter().chain(&plan.apps).cloned();
        programs.chain(guests).find(|program| program.name() == name)
    };
    let windows = match (&program, window) {
        // The menu of one window of several shows this window.
        (Some(program), None) => plan.windows_of(program),
        (_, window) => plan.windows.iter().filter(|task| Some(task.host_id) == window).collect(),
    };
    let mut items: Vec<MenuItem> = Vec::new();
    let minimized = live_window::v2_minimized();
    for task in &windows {
        let state = if minimized.contains(&task.host_id) { "Minimized" } else { "" };
        let title = if task.title.is_empty() { guest_name(task) } else { task.title.clone() };
        items.push(
            Command::new(title, act(shared, UiAction::FocusV2Window(task.host_id)))
                .tag(format!("item:window:{}", task.host_id.0))
                .hint(state)
                .checked(task.focused)
                .into(),
        );
    }
    let guests = program.as_ref().map_or_else(Vec::new, |program| plan.guests_of(program));
    let common = d.windows[AppId::Guest.index()];
    for guest in &guests {
        let show = UiAction::ShowGuest { binding: guest.binding, launch: guest.launch, dock: false };
        items.push(
            Command::new(guest.label.clone(), act(shared, show))
                .tag(format!("item:{}", guest_tag(guest)))
                .hint(if guest.shown && common.minimized { "Minimized" } else { "" })
                .checked(guest.shown && d.is_focused(AppId::Guest))
                .into(),
        );
    }
    if let Some(program) = &program {
        if windows.is_empty() && guests.is_empty() {
            items.push(Command::new("Open", act(shared, program.open())).tag("item:open").into());
        }
        if let Some(app) = program.app() {
            items.extend(program_options(shared, app));
        }
    }
    if let Some(Program::Builtin(id)) = program {
        let w = d.windows[id.index()];
        if w.open {
            items.push(MenuItem::Separator);
            if !w.minimized {
                let hide = act(shared, UiAction::WinMinimize(id));
                items.push(Command::new("Hide", hide).tag("item:hide").into());
            }
            items.push(Command::new("Quit", act(shared, quit(id))).tag("item:quit").into());
        }
    } else if !windows.is_empty() || !guests.is_empty() {
        let hosts: Vec<HostWindowId> = windows.iter().map(|task| task.host_id).collect();
        let shown = guests.iter().any(|guest| guest.shown) && common.open && !common.minimized;
        let guests: Vec<CommonGuest> = guests.into_iter().cloned().collect();
        let (label, hint) = match window {
            Some(window) => ("Close Window", close_hint(live_window::closes_program(window).is_some())),
            None => ("Quit", quit_hint(hosts.first().is_some_and(|host| live_window::can_keep_program(*host)))),
        };
        // This window is the only one of its program, so its menu has both commands.
        let ends = window.filter(|_| !hint.is_empty());
        let (menu, shared) = (shared, Rc::clone(shared));
        let close = move || {
            match window {
                Some(window) => live_window::close_v2_window(window),
                None => live_window::quit_programs(&hosts),
            }
            let mut s = shared.borrow_mut();
            for guest in &guests {
                // The other programs of a shared guest go on.
                let goes_on = |launch| crate::zygote_bridge::end_launch(guest.binding, launch);
                if !guest.launch.is_some_and(goes_on) {
                    s.actions.push(quit_guest(guest.binding.surface));
                }
            }
            s.desktop.close_popovers();
            s.notify();
        };
        items.push(MenuItem::Separator);
        if shown {
            let hide = act(&menu, UiAction::WinMinimize(AppId::Guest));
            items.push(Command::new("Hide", hide).tag("item:hide").into());
        }
        items.push(Command::new(label, close).tag("item:quit").hint(hint).into());
        if let Some(window) = ends {
            let quit = act(menu, UiAction::QuitProgram(window));
            items.push(Command::new("Quit", quit).tag("item:quit-program").hint(quit_hint(true)).into());
        }
    }
    items
}

/// Commands for the dock and for the start of the system.
pub fn program_options(shared: &Shared, app: BootApp) -> [MenuItem; 3] {
    let keep = !crate::system_config::dock().contains(&app);
    let label = if keep { "Keep in Dock" } else { "Remove from Dock" };
    let on = crate::system_config::boot_on_start(&app);
    let dock = UiAction::UpdateConfig(ConfigChange::KeepInDock { app: app.clone(), keep });
    let start = UiAction::UpdateConfig(ConfigChange::SetBootOnStart { app, enabled: !on });
    [
        MenuItem::Separator,
        Command::new(label, act(shared, dock)).tag("item:dock").into(),
        Command::new("Open at Startup", act(shared, start)).tag("item:startup").checked(on).into(),
    ]
}

/// Programs that have no place in the dock.
fn overflow_menu(shared: &Shared, plan: &DockPlan, d: &DesktopState) -> Vec<MenuItem> {
    let mut items = Vec::new();
    let others = &plan.apps[plan.layout.vis_dynamic_apps..];
    for program in plan.kept[plan.layout.vis_kept..].iter().chain(others) {
        let shared = Rc::clone(shared);
        let command = match program {
            Program::Builtin(id) => {
                let (id, w) = (*id, d.windows[id.index()]);
                let state = if w.open && w.minimized {
                    String::from("Minimized")
                } else if w.open && w.workspace != d.active_ws {
                    format!("Desktop {}", w.workspace + 1)
                } else {
                    String::new()
                };
                let click = move || shared.borrow_mut().actions.push(UiAction::dock_click(id));
                Command::new(id.name(), click).hint(state)
            }
            Program::Installer => {
                Command::new(BuiltinBootApp::Installer.name(), act(&shared, program.open()))
            }
            Program::Linux { label, .. } | Program::Guest(CommonGuest { label, .. }) => {
                Command::new(label.clone(), act(&shared, program.open()))
            }
        };
        items.push(command.tag(format!("more:{}", program.name())).into());
    }
    for (entry, name) in &plan.programs[plan.layout.vis_running_native..] {
        let handle = entry.status.handle;
        let run = act(shared, UiAction::OpenApplication(handle));
        items.push(Command::new(name.clone(), run).tag(format!("more:run:{handle}")).into());
    }
    let minimized = live_window::v2_minimized();
    for task in &plan.guests[plan.layout.vis_v2_tasks..] {
        let run = act(shared, UiAction::FocusV2Window(task.host_id));
        let state = if minimized.contains(&task.host_id) {
            "Minimized"
        } else if task.blocked_by_modal {
            "Dialog"
        } else {
            ""
        };
        items.push(
            Command::new(guest_name(task), run)
                .tag(format!("more:window:{}", task.host_id.0))
                .hint(state)
                .into(),
        );
    }
    items
}
