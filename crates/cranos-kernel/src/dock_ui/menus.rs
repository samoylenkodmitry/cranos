use alloc::borrow::Cow;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::desktop_services_hotpath::push_guest_tag_into;
use cranos_runtime::focus_contract::HostWindowId;
use cranos_runtime::kernel_dock_native_vr_storage_pass2_hotpath::{
    compute_dock_icon_center_x, write_dock_desktop_hint_into,
};
use cranos_runtime::kernel_subsys_iommu_zygote_vr_hotpath::matches_guest_tag;
use cranos_runtime::kernel_wifi_pci_naga_tls_hotpath::SmallItemList;
use cranos_runtime::system_config::{BootApp, BuiltinBootApp};
use cranos_runtime::ui_frame_hotpath::write_prefixed_u64_into;
use cranos_shell::menu::{Command, MenuItem, menu_width};

use crate::desktop::{AppId, DesktopState};
use crate::live_window::{self, CommonGuest};
use crate::shell_ui::{Shared, act, close_hint, guest_name, quit, quit_guest, quit_hint};
use crate::system_config::ConfigChange;
use crate::ui::{UiAction, UiShared};

use super::plan::{DockPlan, dock_geom, find_dock_tag_position};
use super::program::Program;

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

pub(super) fn toggle_menu(shared: &Shared, tag: &str) {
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
