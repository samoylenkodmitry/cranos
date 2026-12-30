use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::desktop_services_hotpath::push_guest_tag_into;
use cranos_runtime::focus_contract::HostWindowId;
use cranos_runtime::kernel_subsys_iommu_zygote_vr_hotpath::matches_guest_tag;
use cranos_runtime::kernel_wifi_pci_naga_tls_hotpath::SmallItemList;
use cranos_runtime::ui_frame_hotpath::write_prefixed_u64_into;
use cranos_shell::menu::{Command, MenuItem};

use crate::desktop::{AppId, DesktopState};
use crate::dock_ui::plan::DockPlan;
use crate::dock_ui::program::Program;
use crate::live_window::{self, CommonGuest};
use crate::shell_ui::{Shared, act, close_hint, guest_name, quit, quit_guest, quit_hint};
use crate::ui::UiAction;

use super::options::program_options;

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

pub(super) fn icon_menu_with_plan(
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
