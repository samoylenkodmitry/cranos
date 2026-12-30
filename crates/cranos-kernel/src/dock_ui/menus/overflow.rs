use alloc::borrow::Cow;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_dock_native_vr_storage_pass2_hotpath::write_dock_desktop_hint_into;
use cranos_runtime::system_config::BuiltinBootApp;
use cranos_runtime::ui_frame_hotpath::write_prefixed_u64_into;
use cranos_shell::menu::{Command, MenuItem};

use crate::desktop::DesktopState;
use crate::dock_ui::plan::DockPlan;
use crate::dock_ui::program::Program;
use crate::live_window::{self, CommonGuest};
use crate::shell_ui::{Shared, act, guest_name};
use crate::ui::UiAction;

pub(super) fn overflow_menu(shared: &Shared, plan: DockPlan, d: &DesktopState) -> Vec<MenuItem> {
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
