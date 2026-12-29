use cranos_runtime::focus_contract::{HostWindowId, WindowKind, resolve_global_bar_app_label_str};
use cranos_runtime::kernel_60hz_livewin_gpu_hotpath::resolve_v2_display_title_into;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::{
    assign_str_reuse, is_dock_eligible_node, join_comma_strs_into,
};
use cranos_runtime::live_surface_batch::SmallCopyBatch;
use cranos_runtime::surface::Binding;

use crate::desktop::WinRect;

use super::super::*;

/// The last used guest has windows of its own. The common window has nothing to show for it.
pub fn last_guest_has_own_windows() -> bool {
    let recovery = crate::win_agent_host::recovery_desktop_binding();
    windows()
        .items
        .last()
        .is_some_and(|w| !w.uses_common_window(recovery))
}

/// The common window shows a guest, not the page with all containers.
pub fn shows_guest() -> bool {
    windows().shown_guest().is_some()
}

/// The guest in the common window got windows of its own. The next [`sync`] closes this window, so
/// nothing takes the place of the guest until then.
pub fn common_window_ends() -> bool {
    let slot = windows();
    slot.shown.is_some() && !slot.menu && slot.common().is_none()
}

/// Program in a guest without windows of its own. All these guests share one window.
#[derive(Clone, PartialEq)]
pub struct CommonGuest {
    pub binding: Binding,
    /// Number of the program in a shared guest.
    pub launch: Option<u32>,
    pub label: String,
    /// Entry of the Linux catalog.
    pub entry: Option<usize>,
    /// The common window shows this guest with this program in front, or nobody knows which one is in front.
    pub shown: bool,
    /// A second click in the dock hides the window. CranOS must know that this program is in front.
    pub hides: bool,
}

/// Programs that use the common window, the guest in front last. A guest leaves the list when a
/// person closes it. It can need seconds for its end.
pub fn common_guests() -> Vec<CommonGuest> {
    let guests: Vec<_> = {
        let slot = windows();
        if slot.commons().next().is_none() {
            return Vec::new();
        }
        let catalog = catalog();
        let shown = slot.shown_guest().map(|w| w.channel.id);
        slot.commons()
            .map(|w| {
                (
                    w.channel.id,
                    w.label(&catalog),
                    w.app,
                    shown == Some(w.channel.id),
                    w.front_launch,
                )
            })
            .collect()
    };
    let catalog = catalog();
    let mut programs = Vec::with_capacity(guests.len());
    for (binding, label, entry, shown, front) in guests {
        let members = crate::zygote_bridge::programs_of(&catalog, binding);
        if members.is_empty() {
            programs.push(CommonGuest {
                binding,
                launch: None,
                label,
                entry,
                shown,
                hides: true,
            });
            continue;
        }
        let front = members
            .iter()
            .map(|member| member.0)
            .find(|&launch| launch == front);
        let hides = front.is_some() || members.len() == 1;
        programs.extend(
            members
                .into_iter()
                .map(|(launch, label, entry)| CommonGuest {
                    binding,
                    launch: Some(launch),
                    label,
                    entry,
                    shown: shown && front.is_none_or(|front| front == launch),
                    hides,
                }),
        );
    }
    programs
}

/// Name of what the common window of the guests shows. `None` stands for the page with all
/// containers.
pub fn common_window_name() -> Option<String> {
    let (binding, label, front) = {
        let slot = windows();
        let shown = slot.shown_guest()?;
        let catalog = catalog();
        (shown.channel.id, shown.label(&catalog), shown.front_launch)
    };
    let catalog = catalog();
    let programs = crate::zygote_bridge::programs_of(&catalog, binding);
    if programs.is_empty() {
        return Some(label);
    }
    if let Some(pos) = programs.iter().position(|program| program.0 == front) {
        return Some(programs.into_iter().nth(pos).map(|p| p.1).unwrap_or(label));
    }
    let mut joined = String::with_capacity(programs.len() * 16);
    join_comma_strs_into(&mut joined, programs.iter().map(|p| p.1.as_str()));
    Some(joined)
}

pub(in crate::live_window) fn resolve_v2_window_app_label_into(
    binding: Binding,
    launch_id: u32,
    wayland_app_id: &str,
    out: &mut String,
) {
    let launch_lbl = crate::zygote_bridge::app_label_for_launch(binding, launch_id)
        .or_else(|| crate::win_agent_host::app_label_for_launch(binding, launch_id));
    if let Some(lbl) = launch_lbl
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        assign_str_reuse(out, lbl);
        return;
    }
    let cat = catalog();
    let slot = windows();
    let session_lbl = slot
        .items
        .iter()
        .find(|w| w.channel.id == binding)
        .and_then(|w| {
            if let Some(idx) = w.app {
                cat.get(idx).map(|e| e.label.as_str())
            } else {
                w.shared_title.as_deref()
            }
        });
    let chosen = resolve_global_bar_app_label_str(None, session_lbl, Some(wayland_app_id));
    assign_str_reuse(out, chosen);
}

fn resolve_v2_window_app_label(binding: Binding, launch_id: u32, wayland_app_id: &str) -> String {
    let mut out = String::new();
    resolve_v2_window_app_label_into(binding, launch_id, wayland_app_id, &mut out);
    out
}

/// Application name and session of a guest window, focused or not.
pub fn v2_app_label(hid: HostWindowId) -> Option<(String, Binding)> {
    let rec_binding = crate::win_agent_host::recovery_desktop_binding();
    let mut app_id_stack = [0u8; 96];
    let mut app_id_heap: Option<String> = None;
    let (binding, launch_id, app_id_len) = {
        let st = V2_HOST_WINDOWS.lock();
        let w = st.windows.iter().find(|w| w.host_id == hid)?;
        if rec_binding == Some(w.binding) {
            return None;
        }
        let bytes = w.app_id.as_bytes();
        let len = if bytes.len() <= app_id_stack.len() {
            app_id_stack[..bytes.len()].copy_from_slice(bytes);
            bytes.len()
        } else {
            app_id_heap = Some(w.app_id.clone());
            0
        };
        (w.binding, w.launch_id, len)
    };
    let app_id = match app_id_heap.as_deref() {
        Some(s) => s,
        None => core::str::from_utf8(&app_id_stack[..app_id_len]).unwrap_or(""),
    };
    Some((
        resolve_v2_window_app_label(binding, launch_id, app_id),
        binding,
    ))
}

fn v2_program_windows_with_mode_nodes() -> SmallCopyBatch<(HostWindowId, usize, bool, bool), 32> {
    let mut mapped: SmallCopyBatch<(HostWindowId, Binding, u32, bool), 32> = SmallCopyBatch::new();
    {
        let st = V2_HOST_WINDOWS.lock();
        with_v2_focus_nodes(&st.windows, None, |nodes| {
            for (w, node) in st.windows.iter().zip(nodes.iter()) {
                if is_dock_eligible_node(node) {
                    mapped.push((w.host_id, w.binding, w.launch_id, w.minimized));
                }
            }
        });
    }
    let mut sessions: SmallCopyBatch<(Binding, Option<usize>, bool), 16> = SmallCopyBatch::new();
    {
        let slot = windows();
        for w in &slot.items {
            sessions.push((w.channel.id, w.app, w.saved));
        }
    }
    let catalog = catalog();
    let mut out = SmallCopyBatch::new();
    mapped.for_each(|(host_id, binding, launch_id, minimized)| {
        let mut session = None;
        sessions.for_each(|(id, app, saved)| {
            if id == binding && session.is_none() {
                session = Some((app, saved));
            }
        });
        if let Some(index) = crate::zygote_bridge::entry_of_launch(&catalog, binding, launch_id)
            .or_else(|| session.and_then(|s| s.0))
        {
            let saved = session.is_some_and(|s| s.1);
            out.push((host_id, index, saved, minimized));
        }
    });
    out
}

/// Guest windows with the catalog entry of their program, the highest window last. In a shared
/// guest the launch names the program.
pub fn v2_program_windows() -> Vec<(HostWindowId, usize)> {
    let batch = v2_program_windows_with_mode_nodes();
    let mut out = Vec::with_capacity(batch.len());
    batch.for_each(|(host_id, index, _, _)| out.push((host_id, index)));
    out
}

/// Window that a person means with a running program in the requested persistence mode: its highest
/// one on the desktop, or the highest one in the dock when all of them are there.
pub fn window_of_program_mode(index: usize, saved: bool) -> Option<HostWindowId> {
    let batch = v2_program_windows_with_mode_nodes();
    let mut last_visible = None;
    let mut last_minimized = None;
    batch.for_each(|(host_id, idx, is_saved, minimized)| {
        if idx == index && is_saved == saved {
            if minimized {
                last_minimized = Some(host_id);
            } else {
                last_visible = Some(host_id);
            }
        }
    });
    last_visible.or(last_minimized)
}

/// Highest top-level guest window belonging to `binding` (on the desktop first, then minimized).
/// When `index` is `Some`, a shared-guest launch requires a positive catalog match (never raising
/// a sibling or unknown launch); a single-program binding falls back to its own `w.app` index.
pub fn window_of_binding(binding: Binding, index: Option<usize>) -> Option<HostWindowId> {
    let mut mapped: SmallCopyBatch<(HostWindowId, u32, bool), 32> = SmallCopyBatch::new();
    {
        let st = V2_HOST_WINDOWS.lock();
        with_v2_focus_nodes(&st.windows, None, |nodes| {
            for (w, node) in st.windows.iter().zip(nodes.iter()) {
                if is_dock_eligible_node(node) && w.binding == binding {
                    mapped.push((w.host_id, w.launch_id, w.minimized));
                }
            }
        });
    }
    let binding_app = windows()
        .items
        .iter()
        .find(|w| w.channel.id == binding)
        .and_then(|w| w.app);
    let cat = index.map(|_| catalog());
    let mut last_visible = None;
    let mut last_minimized = None;
    mapped.for_each(|(host_id, launch_id, minimized)| {
        let matches = index.is_none_or(|want| {
            let entries = cat.as_deref().unwrap_or(&[]);
            crate::zygote_bridge::entry_of_launch(entries, binding, launch_id).or(binding_app)
                == Some(want)
        });
        if matches {
            if minimized {
                last_minimized = Some(host_id);
            } else {
                last_visible = Some(host_id);
            }
        }
    });
    last_visible.or(last_minimized)
}

/// Returns live screen-space descriptors of all mapped Normal/Dialog v2 windows for CranVR.
pub fn v2_host_windows_for_bridge() -> Vec<(HostWindowId, Binding, String, WinRect)> {
    let st = V2_HOST_WINDOWS.lock();
    st.windows
        .iter()
        .filter(|w| matches!(w.kind, WindowKind::Normal | WindowKind::Dialog))
        .map(|w| {
            let lbl = if !w.cached_display_title.is_empty() {
                w.cached_display_title.clone()
            } else {
                let mut s = String::with_capacity(w.title.len().max(24));
                resolve_v2_display_title_into(&w.title, &w.app_id, w.local_win_id, &mut s);
                s
            };
            (w.host_id, w.binding, lbl, w.rect)
        })
        .collect()
}
