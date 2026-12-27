//! Dock at the bottom of the screen: the programs that a person keeps there, the other running
//! programs and the minimized windows. The design crate `cranos-shell` draws it.

use alloc::borrow::Cow;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::desktop_services_hotpath::{
    push_guest_tag_into, write_dock_more_labels_into, write_prefixed_tag_str_into,
};
use cranos_runtime::dock::catalog_index;
use cranos_runtime::focus_contract::{
    DockLayoutPlan, HostWindowId, V2DockTask, compute_dock_layout,
};
use cranos_runtime::kernel_dock_native_vr_storage_pass2_hotpath::{
    DockGeometrySpec, collect_sorted_guest_indices, compute_dock_icon_center_x,
    matches_prefixed_u64, write_dock_desktop_hint_into,
};
use cranos_runtime::kernel_pass3_build_drv_vr_dock_audio_hotpath::append_minimized_suffix_in_place;
use cranos_runtime::kernel_subsys_iommu_zygote_vr_hotpath::{
    collect_unpinned_indices_into, format_minimized_name, matches_guest_tag,
};
use cranos_runtime::kernel_wifi_pci_naga_tls_hotpath::SmallItemList;
use cranos_runtime::system_config::{BootApp, BuiltinBootApp, container_key};
use cranos_runtime::ui_frame_hotpath::write_prefixed_u64_into;
use cranos_shell::controls::Action;
use cranos_shell::icons::AppIcon;
use cranos_shell::menu::{Command, MenuItem, menu_width};
use cranos_shell::shell::{self as parts, Dock, DockEvent, DockItem, DockSink, HoverLabel};
use cranos_shell::theme::metric;
use cranpose::{WindowConfig, WindowFocus, WindowLevel, WindowModifierExt, prelude::*};

use crate::applications::Entry;
use crate::desktop::{ALL_APPS, AppId, DOCK_AREA_H, DesktopState};
use crate::live_window::{self, CommonGuest};
use crate::program_icons;
use crate::shell_ui::{
    Shared, act, app_icon, close_hint, guest_name, program_icon, quit, quit_guest, quit_hint,
    running_programs,
};
use crate::system_config::ConfigChange;
use crate::ui::{UiAction, UiHandle, UiShared};

#[derive(Clone, PartialEq)]
enum Program {
    Builtin(AppId),
    Installer,
    Linux {
        index: usize,
        key: String,
        label: String,
    },
    Guest(CommonGuest),
}

impl Program {
    fn find(app: &BootApp, catalog: &[cranos_runtime::linux_app::Entry]) -> Option<Self> {
        match app {
            BootApp::Builtin(app) => {
                Some(AppId::from_builtin_boot_app(*app).map_or(Self::Installer, Self::Builtin))
            }
            BootApp::Container(key) => Self::of_entry(catalog, catalog_index(catalog, key)?),
            BootApp::App(_) => None,
        }
    }

    fn of_entry(catalog: &[cranos_runtime::linux_app::Entry], index: usize) -> Option<Self> {
        let entry = catalog.get(index)?;
        Some(Self::Linux {
            index,
            key: container_key(entry),
            label: entry.label.clone(),
        })
    }

    fn app(&self) -> Option<BootApp> {
        match self {
            Self::Builtin(id) => id.to_builtin_boot_app().map(BootApp::Builtin),
            Self::Installer => Some(BootApp::Builtin(BuiltinBootApp::Installer)),
            Self::Linux { key, .. } => Some(BootApp::Container(key.clone())),
            Self::Guest(guest) => {
                let catalog = live_window::catalog();
                Some(BootApp::Container(container_key(
                    catalog.get(guest.entry?)?,
                )))
            }
        }
    }

    fn push_name_into(&self, out: &mut String) {
        match self {
            Self::Builtin(id) => out.push_str(id.dock_label_lower()),
            Self::Installer => out.push_str(BuiltinBootApp::Installer.id()),
            Self::Linux { key, .. } => {
                out.push_str("container:");
                out.push_str(key);
            }
            Self::Guest(guest) => {
                push_guest_tag_into(out, guest.binding.surface, guest.launch.map(u64::from))
            }
        }
    }

    fn name_len_hint(&self) -> usize {
        match self {
            Self::Builtin(id) => id.dock_label_lower().len(),
            Self::Installer => BuiltinBootApp::Installer.id().len(),
            Self::Linux { key, .. } => 10 + key.len(),
            Self::Guest(_) => 32,
        }
    }

    fn name(&self) -> String {
        let mut out = String::with_capacity(self.name_len_hint());
        self.push_name_into(&mut out);
        out
    }

    fn prefixed_tag(&self, prefix: &str) -> String {
        let mut out = String::with_capacity(prefix.len() + self.name_len_hint());
        out.push_str(prefix);
        self.push_name_into(&mut out);
        out
    }

    fn matches_name(&self, name: &str) -> bool {
        match self {
            Self::Builtin(id) => name == id.dock_label_lower(),
            Self::Installer => name == BuiltinBootApp::Installer.id(),
            Self::Linux { key, .. } => name.strip_prefix("container:") == Some(key.as_str()),
            Self::Guest(guest) => matches_guest_tag(name, guest.binding.surface, guest.launch),
        }
    }

    fn matches_boot_app(&self, app: &BootApp) -> bool {
        match (self, app) {
            (Self::Builtin(id), BootApp::Builtin(b)) => id.to_builtin_boot_app() == Some(*b),
            (Self::Installer, BootApp::Builtin(BuiltinBootApp::Installer)) => true,
            (Self::Linux { key, .. }, BootApp::Container(other)) => key == other,
            (Self::Guest(guest), BootApp::Container(other)) => {
                let Some(idx) = guest.entry else {
                    return false;
                };
                let catalog = live_window::catalog();
                catalog.get(idx).is_some_and(|e| container_key(e) == *other)
            }
            _ => false,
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
            Self::Guest(guest) => UiAction::ShowGuest {
                binding: guest.binding,
                launch: guest.launch,
                dock: false,
            },
        }
    }
}

fn kept_programs() -> Vec<Program> {
    let catalog = live_window::catalog();
    let dock = crate::system_config::dock();
    let apps = dock.programs();
    let mut out = Vec::with_capacity(apps.len());
    for app in &apps {
        if let Some(program) = Program::find(app, &catalog) {
            out.push(program);
        }
    }
    out
}

/// Built-in apps with a window on a desktop or in the dock. The common window of the guests counts
/// while it shows the page with all containers. Each guest counts for itself.
pub fn open_apps(d: &DesktopState) -> impl Iterator<Item = AppId> + '_ {
    let guest = live_window::common_window_name().is_some();
    ALL_APPS
        .into_iter()
        .filter(move |&id| d.windows[id.index()].open && !(id == AppId::Guest && guest))
}

fn other_apps(d: &DesktopState, kept: &[Program], guests: &[CommonGuest]) -> Vec<Program> {
    let mut out = Vec::with_capacity(ALL_APPS.len().min(4) + guests.len());
    for id in open_apps(d) {
        let app = Program::Builtin(id);
        if !kept.contains(&app) {
            out.push(app);
        }
    }
    if !guests.is_empty() {
        let is_kept = |entry| kept.iter().any(|program| program.is_entry(entry));
        // A guest keeps its place when another one comes to the front.
        let sorted = collect_sorted_guest_indices(guests.len(), |idx| {
            let guest = &guests[idx];
            (!guest.entry.is_some_and(is_kept)).then_some((guest.binding.surface, guest.launch))
        });
        out.extend(
            sorted
                .iter()
                .map(|&idx| Program::Guest(guests[idx].clone())),
        );
    }
    out
}

/// Names of the kept programs and of the other open programs without windows of their own. The tag
/// of an icon is `dock:` with this name.
pub fn program_names(d: &DesktopState) -> Vec<String> {
    let kept = kept_programs();
    let others = other_apps(d, &kept, &live_window::common_guests());
    let mut out = Vec::with_capacity(kept.len() + others.len());
    for program in kept.iter().chain(&others) {
        out.push(program.name());
    }
    out
}

struct DockPlan {
    kept: Vec<Program>,
    apps: Vec<Program>,
    programs: Vec<(Entry, String)>,
    common: Vec<CommonGuest>,
    // Indices into `windows` of Linux programs that a person does not keep in the dock.
    guests: Vec<usize>,
    windows: Vec<V2DockTask>,
    entries: Vec<(HostWindowId, usize)>,
    layout: DockLayoutPlan,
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
        let kept_has_linux = kept.iter().any(|p| matches!(p, Program::Linux { .. }));
        let has_icon = |host: HostWindowId| {
            kept_has_linux
                && entries
                    .iter()
                    .any(|w| w.0 == host && kept.iter().any(|program| program.is_entry(w.1)))
        };
        let mut guests = Vec::with_capacity(windows.len());
        collect_unpinned_indices_into(&windows, |task| has_icon(task.host_id), &mut guests);
        let capacity = parts::dock_capacity(d.screen_w - 2.0 * DOCK_MARGIN);
        let layout = compute_dock_layout(
            capacity,
            kept.len(),
            apps.len(),
            programs.len(),
            guests.len(),
        );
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
            let place = |app: &BootApp| kept.iter().position(|p| p.matches_boot_app(app));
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
        Self {
            kept,
            apps,
            programs,
            common,
            guests,
            windows,
            entries,
            layout,
            free,
        }
    }

    fn hidden(&self) -> usize {
        self.kept.len() - self.layout.vis_kept + self.apps.len() - self.layout.vis_dynamic_apps
            + self.programs.len()
            - self.layout.vis_running_native
            + self.guests.len()
            - self.layout.vis_v2_tasks
    }

    fn window_indices_of(&self, program: &Program) -> SmallItemList<usize, 8> {
        let own = |host| {
            self.entries
                .iter()
                .any(|w| w.0 == host && program.is_entry(w.1))
        };
        let mut out = SmallItemList::new();
        for (idx, task) in self.windows.iter().enumerate() {
            if own(task.host_id) {
                out.push(idx);
            }
        }
        out
    }

    fn entry_of(&self, task: &V2DockTask) -> Option<usize> {
        self.entries
            .iter()
            .find(|w| w.0 == task.host_id)
            .map(|w| w.1)
    }

    fn guest_indices_of(&self, program: &Program) -> SmallItemList<usize, 8> {
        let is_own = |guest: &CommonGuest| match program {
            Program::Guest(own) => guest == own,
            program => guest.entry.is_some_and(|entry| program.is_entry(entry)),
        };
        let mut out = SmallItemList::new();
        for (idx, guest) in self.common.iter().enumerate() {
            if is_own(guest) {
                out.push(idx);
            }
        }
        out
    }

    fn last_guest_of<'a>(common: &'a [CommonGuest], program: &Program) -> Option<&'a CommonGuest> {
        common.iter().rfind(|guest| match program {
            Program::Guest(own) => *guest == own,
            program => guest.entry.is_some_and(|entry| program.is_entry(entry)),
        })
    }
}

#[inline]
fn dock_geom() -> DockGeometrySpec {
    DockGeometrySpec {
        dock_icon: metric::DOCK_ICON,
        dock_gap: metric::DOCK_GAP,
        separator_w: 9.0,
    }
}

fn builtin_item(shared: &Shared, d: &DesktopState, id: AppId) -> DockItem {
    let shared = Rc::clone(shared);
    let lower = id.dock_label_lower();
    let mut tag = String::with_capacity(5 + lower.len());
    write_prefixed_tag_str_into(&mut tag, "dock:", lower);
    DockItem {
        tag,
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

fn program_item_owned(
    shared: &Shared,
    d: &DesktopState,
    common: &[CommonGuest],
    program: Program,
) -> DockItem {
    if let Program::Builtin(id) = program {
        return builtin_item(shared, d, id);
    }
    if matches!(program, Program::Installer) {
        return DockItem {
            tag: String::from("dock:installer"),
            name: String::from(BuiltinBootApp::Installer.name()),
            icon: AppIcon::Installer,
            badge: String::new(),
            running: false,
            open: false,
            movable: false,
            on_click: Action::new(act(shared, UiAction::OpenAppInstaller)),
        };
    }
    let tag = program.prefixed_tag("dock:");
    let click = DockPlan::last_guest_of(common, &program).map_or_else(
        || program.open(),
        |guest| UiAction::ShowGuest {
            binding: guest.binding,
            launch: guest.launch,
            dock: true,
        },
    );
    let (entry, label, running) = match program {
        Program::Linux { index, label, .. } => {
            (Some(index), label, live_window::is_program_running(index))
        }
        Program::Guest(guest) => (guest.entry, guest.label, true),
        Program::Builtin(_) | Program::Installer => unreachable!(),
    };
    let icon = program_icons::icon(entry, &label);
    DockItem {
        tag,
        name: label,
        icon,
        badge: String::new(),
        running,
        open: false,
        movable: false,
        on_click: Action::new(act(shared, click)),
    }
}

/// Dock at the bottom of the screen with the label of the icon under the pointer. A window that
/// reaches the bottom of the screen stays behind it.
#[composable]
pub fn DockArea(rev: u64, handle: UiHandle) {
    let _ = rev;
    let shared = handle.0;
    let hovered = cranpose::rememberMutableStateOf(|| None::<Rc<str>>);
    let (groups, screen, no_label) = {
        let s = shared.borrow();
        let d = &s.desktop;
        let no_label = d.dock_overflow_open || d.dock_menu.is_some() || d.dock_pull.is_some();
        (
            dock_groups(&shared, &s),
            Size::new(d.screen_w, d.screen_h),
            no_label,
        )
    };
    let (left, width) = place(&groups, screen);
    let top = screen.height - DOCK_AREA_H + (DOCK_AREA_H - parts::DOCK_H) * 0.5;
    let groups = Rc::new(groups);
    let label_groups = (!no_label).then(|| Rc::clone(&groups));
    let config = WindowConfig::borderless("__dock", width, parts::DOCK_H)
        .with_position(left, top)
        .with_transparent(true)
        .with_shadow(false)
        .with_level(WindowLevel::AlwaysOnTop)
        .with_focus(WindowFocus::Never);
    Box(
        Modifier::empty()
            .window(config)
            .size_points(width, parts::DOCK_H),
        BoxSpec::default(),
        move || {
            let shared = Rc::clone(&shared);
            let sink = DockSink::new(move |tag, event| match event {
                DockEvent::Hover(true) => {
                    if hovered.get_non_reactive().as_deref() != Some(tag) {
                        hovered.set(Some(Rc::from(tag)));
                    }
                }
                DockEvent::Hover(false) => {
                    if hovered.get_non_reactive().as_deref() == Some(tag) {
                        hovered.set(None);
                    }
                }
                DockEvent::Menu => toggle_menu(&shared, tag),
                DockEvent::Pull(places) => pull(&shared, tag, places),
                DockEvent::Drop { done } => end_pull(&shared, done),
            });
            Dock((*groups).clone(), sink);
        },
    );
    if let Some(groups) = label_groups {
        DockLabel(hovered, groups, left, screen.height - DOCK_AREA_H);
    }
}

fn place(groups: &[Vec<DockItem>], screen: Size) -> (f32, f32) {
    let icons = groups.iter().map(Vec::len).sum();
    let lines = groups.iter().filter(|g| !g.is_empty()).count() - 1;
    let width = parts::dock_width(icons, lines);
    (libm::roundf((screen.width - width) * 0.5), width)
}

#[composable]
fn DockLabel(
    hovered: MutableState<Option<Rc<str>>>,
    groups: Rc<Vec<Vec<DockItem>>>,
    left: f32,
    top: f32,
) {
    let Some((name, center)) = hovered
        .get()
        .and_then(|tag| parts::dock_label(&groups, &tag))
    else {
        return;
    };
    let (width, height) = parts::hover_label_size(&name);
    let config = WindowConfig::borderless("__dock_label", width, height)
        .with_position(
            libm::roundf(left + center - width * 0.5),
            top - height - 2.0,
        )
        .with_shadow(true)
        .with_level(WindowLevel::Overlay)
        .with_focus(WindowFocus::Never);
    Box(
        Modifier::empty()
            .window(config)
            .size_points(width, height)
            .test_tag("dock:label"),
        BoxSpec::default(),
        move || HoverLabel(name.clone()),
    );
}

fn pull(shared: &Shared, tag: &str, places: i32) {
    let mut s = shared.borrow_mut();
    let plan = DockPlan::of(&s);
    let last = plan.layout.vis_kept as i32 - 1;
    let kept = if s.desktop.dock_pull.is_some() {
        kept_programs()
    } else {
        plan.kept
    };
    let Some(from) = tag
        .strip_prefix("dock:")
        .and_then(|name| kept.iter().position(|program| program.matches_name(name)))
    else {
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
    let Some((app, onto)) = &s.desktop.dock_pull else {
        return;
    };
    if done && app != onto {
        let (app, onto) = (app.clone(), onto.clone());
        // The program stays at its new place until the settings have it.
        s.actions
            .push(UiAction::UpdateConfig(ConfigChange::MoveInDock {
                app,
                onto,
            }));
    } else {
        s.desktop.dock_pull = None;
    }
    s.notify();
}

fn dock_groups(shared: &Shared, s: &UiShared) -> Vec<Vec<DockItem>> {
    let d = &s.desktop;
    let plan = DockPlan::of(s);
    let hidden = plan.hidden();
    let vis_kept = plan.layout.vis_kept;
    let vis_dynamic_apps = plan.layout.vis_dynamic_apps;
    let vis_running_native = plan.layout.vis_running_native;
    let vis_v2_tasks = plan.layout.vis_v2_tasks;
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
    let mut kept = Vec::with_capacity(1 + vis_kept);
    kept.push(launcher);

    let minimized_open = |id: AppId| {
        let w = d.windows[id.index()];
        w.open && w.minimized && w.workspace == d.active_ws
    };
    let common_min = plan
        .common
        .iter()
        .filter(|guest| guest.shown && minimized_open(AppId::Guest));
    let common_min = common_min.map(|guest| {
        let mut tag = String::with_capacity(40);
        tag.push_str("dock:minimized:");
        push_guest_tag_into(&mut tag, guest.binding.surface, guest.launch.map(u64::from));
        let click = UiAction::ShowGuest {
            binding: guest.binding,
            launch: guest.launch,
            dock: true,
        };
        DockItem {
            tag,
            name: format_minimized_name(&guest.label),
            icon: program_icons::icon(guest.entry, &guest.label),
            badge: String::new(),
            running: false,
            open: false,
            movable: false,
            on_click: Action::new(act(shared, click)),
        }
    });
    let apps_min = open_apps(d).filter(|&id| minimized_open(id)).map(|id| {
        let shared = Rc::clone(shared);
        let lower = id.dock_label_lower();
        let mut tag = String::with_capacity(15 + lower.len());
        write_prefixed_tag_str_into(&mut tag, "dock:minimized:", lower);
        DockItem {
            tag,
            name: format_minimized_name(id.name()),
            icon: app_icon(id),
            badge: String::new(),
            running: false,
            open: false,
            movable: false,
            on_click: Action::new(move || {
                shared.borrow_mut().actions.push(UiAction::dock_click(id));
            }),
        }
    });
    let v2_minimized = if plan.windows.is_empty() {
        Vec::new()
    } else {
        live_window::v2_minimized()
    };
    let guests_min = plan
        .windows
        .iter()
        .filter(|t| v2_minimized.contains(&t.host_id))
        .map(|task| {
            let label = if task.app_label.is_empty() {
                &task.title
            } else {
                &task.app_label
            };
            let mut tag = String::with_capacity(32);
            write_prefixed_u64_into(&mut tag, "dock:minimized:window:", task.host_id.0);
            let mut name = guest_name(task);
            append_minimized_suffix_in_place(&mut name);
            DockItem {
                tag,
                name,
                icon: program_icons::icon(plan.entry_of(task), label),
                badge: String::new(),
                running: false,
                open: false,
                movable: false,
                on_click: Action::new(act(shared, UiAction::FocusV2Window(task.host_id))),
            }
        });
    let mut last: Vec<DockItem> = Vec::with_capacity(plan.free.min(8) + usize::from(hidden > 0));
    for item in apps_min.chain(common_min).chain(guests_min).take(plan.free) {
        last.push(item);
    }
    if hidden > 0 {
        let shared = Rc::clone(shared);
        let mut more_name = String::with_capacity(16);
        let mut more_badge = String::with_capacity(12);
        write_dock_more_labels_into(&mut more_name, &mut more_badge, hidden);
        last.push(DockItem {
            tag: "dock:more".into(),
            name: more_name,
            icon: AppIcon::More,
            badge: more_badge,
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

    // Consume `plan`'s owned vectors directly into ONE `kept` and ONE `running` Vec.
    for program in plan.kept.into_iter().take(vis_kept) {
        let mut it = program_item_owned(shared, d, &plan.common, program);
        it.movable = true;
        kept.push(it);
    }
    let mut running = Vec::with_capacity(vis_dynamic_apps + vis_running_native + vis_v2_tasks);
    for program in plan.apps.into_iter().take(vis_dynamic_apps) {
        running.push(program_item_owned(shared, d, &plan.common, program));
    }
    for (entry, name) in plan.programs.into_iter().take(vis_running_native) {
        let handle = entry.status.handle;
        let badge = String::from(name.rsplit_once(" #").map_or("", |(_, run)| run));
        let mut tag = String::with_capacity(24);
        write_prefixed_u64_into(&mut tag, "dock:run:", handle);
        running.push(DockItem {
            tag,
            name,
            icon: program_icon(&entry),
            badge,
            running: true,
            open: false,
            movable: false,
            on_click: Action::new(act(shared, UiAction::OpenApplication(handle))),
        });
    }
    for &idx in &plan.guests[..vis_v2_tasks] {
        let task = &plan.windows[idx];
        let label = if task.app_label.is_empty() {
            &task.title
        } else {
            &task.app_label
        };
        let entry_idx = plan
            .entries
            .iter()
            .find(|w| w.0 == task.host_id)
            .map(|w| w.1);
        let mut tag = String::with_capacity(24);
        write_prefixed_u64_into(&mut tag, "dock:window:", task.host_id.0);
        running.push(DockItem {
            tag,
            name: guest_name(task),
            icon: program_icons::icon(entry_idx, label),
            badge: String::new(),
            running: true,
            open: false,
            movable: false,
            on_click: Action::new(act(shared, UiAction::FocusV2Window(task.host_id))),
        });
    }
    let mut groups = vec![kept, running, last];
    for item in groups.iter_mut().flatten() {
        item.open |= d.dock_menu.as_ref() == Some(&item.tag);
    }
    groups
}

fn find_dock_tag_position(
    plan: &DockPlan,
    d: &DesktopState,
    tag: &str,
) -> Option<([usize; 3], usize, usize)> {
    let mut found: Option<(usize, usize)> = None;

    let g0 = 1 + plan.layout.vis_kept;
    if tag == "dock:launcher" {
        found = Some((0, 0));
    } else if let Some(stripped) = tag.strip_prefix("dock:") {
        for (i, p) in plan.kept[..plan.layout.vis_kept].iter().enumerate() {
            if p.matches_name(stripped) {
                found = Some((0, 1 + i));
                break;
            }
        }
    }

    let vis_dyn = plan.layout.vis_dynamic_apps;
    let vis_nat = plan.layout.vis_running_native;
    let vis_v2 = plan.layout.vis_v2_tasks;
    let g1 = vis_dyn + vis_nat + vis_v2;
    if found.is_none() {
        if let Some(stripped) = tag.strip_prefix("dock:") {
            for (i, p) in plan.apps[..vis_dyn].iter().enumerate() {
                if p.matches_name(stripped) {
                    found = Some((1, i));
                    break;
                }
            }
        }
        if found.is_none() {
            for (i, (entry, _)) in plan.programs[..vis_nat].iter().enumerate() {
                if matches_prefixed_u64(tag, "dock:run:", entry.status.handle) {
                    found = Some((1, vis_dyn + i));
                    break;
                }
            }
        }
        if found.is_none() {
            for (i, &idx) in plan.guests[..vis_v2].iter().enumerate() {
                if matches_prefixed_u64(tag, "dock:window:", plan.windows[idx].host_id.0) {
                    found = Some((1, vis_dyn + vis_nat + i));
                    break;
                }
            }
        }
    }

    let minimized_open = |id: AppId| {
        let w = d.windows[id.index()];
        w.open && w.minimized && w.workspace == d.active_ws
    };
    let min_tag = tag.strip_prefix("dock:minimized:");
    let mut g2 = 0usize;
    if plan.free > 0 {
        for id in open_apps(d).filter(|&id| minimized_open(id)) {
            if g2 >= plan.free {
                break;
            }
            if found.is_none() && min_tag == Some(id.dock_label_lower()) {
                found = Some((2, g2));
            }
            g2 += 1;
        }
        if g2 < plan.free {
            for guest in plan
                .common
                .iter()
                .filter(|g| g.shown && minimized_open(AppId::Guest))
            {
                if g2 >= plan.free {
                    break;
                }
                if found.is_none()
                    && min_tag.is_some_and(|rest| {
                        matches_guest_tag(rest, guest.binding.surface, guest.launch)
                    })
                {
                    found = Some((2, g2));
                }
                g2 += 1;
            }
        }
        if g2 < plan.free && !plan.windows.is_empty() {
            let v2_min = live_window::v2_minimized();
            for task in plan.windows.iter().filter(|t| v2_min.contains(&t.host_id)) {
                if g2 >= plan.free {
                    break;
                }
                if found.is_none()
                    && matches_prefixed_u64(tag, "dock:minimized:window:", task.host_id.0)
                {
                    found = Some((2, g2));
                }
                g2 += 1;
            }
        }
    }
    if plan.hidden() > 0 {
        if found.is_none() && tag == "dock:more" {
            found = Some((2, g2));
        }
        g2 += 1;
    }

    found.map(|(hit_g, hit_idx)| ([g0, g1, g2], hit_g, hit_idx))
}

/// The open menu of the dock: its name, its left edge and its commands.
pub fn open_menu(shared: &Shared, s: &UiShared) -> Option<(&'static str, f32, Vec<MenuItem>)> {
    let d = &s.desktop;
    let plan = DockPlan::of(s);
    let (name, x, items) = if let Some(tag) = &d.dock_menu {
        let (group_lens, hit_g, hit_idx) = find_dock_tag_position(&plan, d, tag)?;
        let center =
            compute_dock_icon_center_x(d.screen_w, &group_lens, hit_g, hit_idx, dock_geom())?;
        let items = icon_menu_with_plan(shared, plan, d, tag);
        (
            "__dock_menu",
            libm::roundf(center - menu_width(&items) * 0.5),
            items,
        )
    } else if d.dock_overflow_open {
        (
            "__dock_overflow",
            d.screen_w,
            overflow_menu(shared, plan, d),
        )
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

fn icon_menu(shared: &Shared, s: &UiShared, tag: &str) -> Vec<MenuItem> {
    let d = &s.desktop;
    icon_menu_with_plan(shared, DockPlan::of(s), d, tag)
}

fn icon_menu_with_plan(
    shared: &Shared,
    plan: DockPlan,
    d: &DesktopState,
    tag: &str,
) -> Vec<MenuItem> {
    let name = tag.strip_prefix("dock:").unwrap_or(tag);
    let name = name.strip_prefix("minimized:").unwrap_or(name);
    let window = name
        .strip_prefix("window:")
        .and_then(|host| host.parse().ok())
        .map(HostWindowId);
    enum FoundProgram<'a> {
        Borrowed(&'a Program),
        Owned(Program),
    }
    impl FoundProgram<'_> {
        fn as_program(&self) -> &Program {
            match self {
                Self::Borrowed(p) => p,
                Self::Owned(p) => p,
            }
        }
    }
    let found_program = if let Some(window) = window {
        let entry = plan.entries.iter().find(|w| w.0 == window);
        entry
            .and_then(|w| Program::of_entry(&live_window::catalog(), w.1))
            .map(FoundProgram::Owned)
    } else {
        plan.kept
            .iter()
            .chain(&plan.apps)
            .find(|program| program.matches_name(name))
            .map(FoundProgram::Borrowed)
            .or_else(|| {
                plan.common
                    .iter()
                    .find(|guest| matches_guest_tag(name, guest.binding.surface, guest.launch))
                    .cloned()
                    .map(|g| FoundProgram::Owned(Program::Guest(g)))
            })
    };
    let program = found_program.as_ref().map(FoundProgram::as_program);
    let window_idxs = match (program, window) {
        // The menu of one window of several shows this window.
        (Some(program), None) => plan.window_indices_of(program),
        (_, window) => {
            let mut out = SmallItemList::new();
            for (idx, task) in plan.windows.iter().enumerate() {
                if Some(task.host_id) == window {
                    out.push(idx);
                }
            }
            out
        }
    };
    let mut items: Vec<MenuItem> = Vec::with_capacity(window_idxs.len() + 6);
    let minimized = if window_idxs.is_empty() {
        Vec::new()
    } else {
        live_window::v2_minimized()
    };
    for &idx in window_idxs.iter() {
        let task = &plan.windows[idx];
        let state = if minimized.contains(&task.host_id) {
            "Minimized"
        } else {
            ""
        };
        let title = if task.title.is_empty() {
            guest_name(task)
        } else {
            task.title.clone()
        };
        let mut item_tag = String::with_capacity(24);
        write_prefixed_u64_into(&mut item_tag, "item:window:", task.host_id.0);
        items.push(
            Command::new(title, act(shared, UiAction::FocusV2Window(task.host_id)))
                .tag(item_tag)
                .hint(state)
                .checked(task.focused)
                .into(),
        );
    }
    let guest_idxs =
        program.map_or_else(SmallItemList::new, |program| plan.guest_indices_of(program));
    let common = d.windows[AppId::Guest.index()];
    for &idx in guest_idxs.iter() {
        let guest = &plan.common[idx];
        let show = UiAction::ShowGuest {
            binding: guest.binding,
            launch: guest.launch,
            dock: false,
        };
        let mut item_tag = String::with_capacity(36);
        item_tag.push_str("item:");
        push_guest_tag_into(
            &mut item_tag,
            guest.binding.surface,
            guest.launch.map(u64::from),
        );
        items.push(
            Command::new(guest.label.clone(), act(shared, show))
                .tag(item_tag)
                .hint(if guest.shown && common.minimized {
                    "Minimized"
                } else {
                    ""
                })
                .checked(guest.shown && d.is_focused(AppId::Guest))
                .into(),
        );
    }
    if let Some(program) = program {
        if window_idxs.is_empty() && guest_idxs.is_empty() {
            items.push(
                Command::new("Open", act(shared, program.open()))
                    .tag("item:open")
                    .into(),
            );
        }
        if let Some(app) = program.app() {
            items.extend(program_options(shared, app));
        }
    }
    if let Some(Program::Builtin(id)) = program {
        let id = *id;
        let w = d.windows[id.index()];
        if w.open {
            items.push(MenuItem::Separator);
            if !w.minimized {
                let hide = act(shared, UiAction::WinMinimize(id));
                items.push(Command::new("Hide", hide).tag("item:hide").into());
            }
            items.push(
                Command::new("Quit", act(shared, quit(id)))
                    .tag("item:quit")
                    .into(),
            );
        }
    } else if !window_idxs.is_empty() || !guest_idxs.is_empty() {
        let hosts: Vec<HostWindowId> = if window.is_none() {
            let mut out = Vec::with_capacity(window_idxs.len());
            for &idx in window_idxs.iter() {
                out.push(plan.windows[idx].host_id);
            }
            out
        } else {
            Vec::new()
        };
        let shown = guest_idxs.iter().any(|&idx| plan.common[idx].shown)
            && common.open
            && !common.minimized;
        let mut guests: Vec<CommonGuest> = Vec::with_capacity(guest_idxs.len());
        for &idx in guest_idxs.iter() {
            guests.push(plan.common[idx].clone());
        }
        let can_keep = window_idxs
            .iter()
            .next()
            .is_some_and(|&idx| live_window::can_keep_program(plan.windows[idx].host_id));
        let (label, hint) = match window {
            Some(window) => (
                "Close Window",
                close_hint(live_window::closes_program(window).is_some()),
            ),
            None => ("Quit", quit_hint(can_keep)),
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
            let hide = act(menu, UiAction::WinMinimize(AppId::Guest));
            items.push(Command::new("Hide", hide).tag("item:hide").into());
        }
        items.push(
            Command::new(label, close)
                .tag("item:quit")
                .hint(hint)
                .into(),
        );
        if let Some(window) = ends {
            let quit = act(menu, UiAction::QuitProgram(window));
            items.push(
                Command::new("Quit", quit)
                    .tag("item:quit-program")
                    .hint(quit_hint(true))
                    .into(),
            );
        }
    }
    items
}

/// Commands for the dock and for the start of the system.
pub fn program_options(shared: &Shared, app: BootApp) -> [MenuItem; 3] {
    let keep = !crate::system_config::dock().contains(&app);
    let label = if keep {
        "Keep in Dock"
    } else {
        "Remove from Dock"
    };
    let on = crate::system_config::boot_on_start(&app);
    let dock = UiAction::UpdateConfig(ConfigChange::KeepInDock {
        app: app.clone(),
        keep,
    });
    let start = UiAction::UpdateConfig(ConfigChange::SetBootOnStart { app, enabled: !on });
    [
        MenuItem::Separator,
        Command::new(label, act(shared, dock))
            .tag("item:dock")
            .into(),
        Command::new("Open at Startup", act(shared, start))
            .tag("item:startup")
            .checked(on)
            .into(),
    ]
}

fn overflow_menu(shared: &Shared, plan: DockPlan, d: &DesktopState) -> Vec<MenuItem> {
    let cap = (plan.kept.len() - plan.layout.vis_kept)
        + (plan.apps.len() - plan.layout.vis_dynamic_apps)
        + (plan.programs.len() - plan.layout.vis_running_native)
        + (plan.guests.len() - plan.layout.vis_v2_tasks);
    let mut items = Vec::with_capacity(cap);
    let vis_kept = plan.layout.vis_kept;
    let vis_dyn = plan.layout.vis_dynamic_apps;
    let vis_nat = plan.layout.vis_running_native;
    let vis_v2 = plan.layout.vis_v2_tasks;
    for program in plan
        .kept
        .into_iter()
        .skip(vis_kept)
        .chain(plan.apps.into_iter().skip(vis_dyn))
    {
        let shared_click = Rc::clone(shared);
        let tag = program.prefixed_tag("more:");
        let open_action = program.open();
        let command = match program {
            Program::Builtin(id) => {
                let w = d.windows[id.index()];
                let state: Cow<'static, str> = if w.open && w.minimized {
                    Cow::Borrowed("Minimized")
                } else if w.open && w.workspace != d.active_ws {
                    let mut buf = String::with_capacity(16);
                    write_dock_desktop_hint_into(w.workspace as usize, &mut buf);
                    Cow::Owned(buf)
                } else {
                    Cow::Borrowed("")
                };
                let click = move || {
                    shared_click
                        .borrow_mut()
                        .actions
                        .push(UiAction::dock_click(id))
                };
                Command::new(id.name(), click).hint(state)
            }
            Program::Installer => {
                Command::new(BuiltinBootApp::Installer.name(), act(shared, open_action))
            }
            Program::Linux { label, .. } | Program::Guest(CommonGuest { label, .. }) => {
                Command::new(label, act(shared, open_action))
            }
        };
        items.push(command.tag(tag).into());
    }
    for (entry, name) in plan.programs.into_iter().skip(vis_nat) {
        let handle = entry.status.handle;
        let run = act(shared, UiAction::OpenApplication(handle));
        let mut tag = String::with_capacity(24);
        write_prefixed_u64_into(&mut tag, "more:run:", handle);
        items.push(Command::new(name, run).tag(tag).into());
    }
    let minimized = if vis_v2 < plan.guests.len() {
        live_window::v2_minimized()
    } else {
        Vec::new()
    };
    for &idx in &plan.guests[vis_v2..] {
        let task = &plan.windows[idx];
        let run = act(shared, UiAction::FocusV2Window(task.host_id));
        let state = if minimized.contains(&task.host_id) {
            "Minimized"
        } else if task.blocked_by_modal {
            "Dialog"
        } else {
            ""
        };
        let mut tag = String::with_capacity(24);
        write_prefixed_u64_into(&mut tag, "more:window:", task.host_id.0);
        items.push(
            Command::new(guest_name(task), run)
                .tag(tag)
                .hint(state)
                .into(),
        );
    }
    items
}
