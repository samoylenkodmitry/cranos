use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::focus_contract::{
    DockLayoutPlan, HostWindowId, V2DockTask, compute_dock_layout,
};
use cranos_runtime::kernel_dock_native_vr_storage_pass2_hotpath::{
    DockGeometrySpec, matches_prefixed_u64,
};
use cranos_runtime::kernel_subsys_iommu_zygote_vr_hotpath::{
    collect_unpinned_indices_into, matches_guest_tag,
};
use cranos_runtime::kernel_wifi_pci_naga_tls_hotpath::SmallItemList;
use cranos_runtime::system_config::BootApp;
use cranos_shell::shell as parts;
use cranos_shell::theme::metric;

use crate::applications::Entry;
use crate::desktop::{AppId, DesktopState};
use crate::live_window::{self, CommonGuest};
use crate::shell_ui::running_programs;
use crate::ui::UiShared;

use super::program::{Program, kept_programs, open_apps, other_apps};

const DOCK_MARGIN: f32 = 12.0;

pub(super) struct DockPlan {
    pub(super) kept: Vec<Program>,
    pub(super) apps: Vec<Program>,
    pub(super) programs: Vec<(Entry, String)>,
    pub(super) common: Vec<CommonGuest>,
    // Indices into `windows` of Linux programs that a person does not keep in the dock.
    pub(super) guests: Vec<usize>,
    pub(super) windows: Vec<V2DockTask>,
    pub(super) entries: Vec<(HostWindowId, usize)>,
    pub(super) layout: DockLayoutPlan,
    pub(super) free: usize,
}

impl DockPlan {
    pub(super) fn of(s: &UiShared) -> Self {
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

    pub(super) fn hidden(&self) -> usize {
        self.kept.len() - self.layout.vis_kept + self.apps.len() - self.layout.vis_dynamic_apps
            + self.programs.len()
            - self.layout.vis_running_native
            + self.guests.len()
            - self.layout.vis_v2_tasks
    }

    pub(super) fn window_indices_of(&self, program: &Program) -> SmallItemList<usize, 8> {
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

    pub(super) fn entry_of(&self, task: &V2DockTask) -> Option<usize> {
        self.entries
            .iter()
            .find(|w| w.0 == task.host_id)
            .map(|w| w.1)
    }

    pub(super) fn guest_indices_of(&self, program: &Program) -> SmallItemList<usize, 8> {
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

    pub(super) fn last_guest_of<'a>(
        common: &'a [CommonGuest],
        program: &Program,
    ) -> Option<&'a CommonGuest> {
        common.iter().rfind(|guest| match program {
            Program::Guest(own) => *guest == own,
            program => guest.entry.is_some_and(|entry| program.is_entry(entry)),
        })
    }
}

#[inline]
pub(super) fn dock_geom() -> DockGeometrySpec {
    DockGeometrySpec {
        dock_icon: metric::DOCK_ICON,
        dock_gap: metric::DOCK_GAP,
        separator_w: 9.0,
    }
}

pub(super) fn find_dock_tag_position(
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
