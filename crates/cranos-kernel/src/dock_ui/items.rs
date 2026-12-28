use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::desktop_services_hotpath::{
    push_guest_tag_into, write_dock_more_labels_into, write_prefixed_tag_str_into,
};
use cranos_runtime::kernel_pass3_build_drv_vr_dock_audio_hotpath::append_minimized_suffix_in_place;
use cranos_runtime::kernel_subsys_iommu_zygote_vr_hotpath::format_minimized_name;
use cranos_runtime::system_config::BuiltinBootApp;
use cranos_runtime::ui_frame_hotpath::write_prefixed_u64_into;
use cranos_shell::controls::Action;
use cranos_shell::icons::AppIcon;
use cranos_shell::shell::DockItem;

use crate::desktop::{AppId, DesktopState};
use crate::live_window::{self, CommonGuest};
use crate::program_icons;
use crate::shell_ui::{Shared, act, app_icon, guest_name, program_icon};
use crate::ui::{UiAction, UiShared};

use super::plan::DockPlan;
use super::program::{Program, open_apps};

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

pub(super) fn dock_groups(shared: &Shared, s: &UiShared) -> Vec<Vec<DockItem>> {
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
