use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::window_of_session_nodes;
use cranos_runtime::surface::{Binding, SHOW};
use cranpose_ui::ImageBitmap;

use crate::cpu;

use super::super::*;
use super::metadata::front_window;
use super::windows_impl::windows;

/// Shows the guest `to`. A zero target toggles the page with all containers. `from` is the last
/// used guest or the one in the common window. A stale action cannot switch a replacement surface
/// or revive a cancelled instance.
pub fn select(from: u64, to: u64) -> bool {
    let target = {
        let mut slots = windows();
        let surface = |w: Option<&Window>| w.map_or(0, |w| w.channel.id.surface);
        if from != surface(slots.common()) && from != surface(slots.items.last()) {
            return false;
        }
        if slots.items.last().is_none_or(|w| !w.is_app_window()) {
            return false;
        }
        if to == 0 {
            slots.menu = !slots.menu;
            return true;
        }
        slots
            .items
            .iter()
            .find(|w| w.channel.id.surface == to)
            .map(|w| w.channel.id)
    };
    target.is_some_and(focus_live_surface)
}

/// Shows the page with all containers in the common window.
pub fn show_containers() {
    let mut slot = windows();
    slot.menu = !slot.items.is_empty();
}

/// The common window has a guest that can give its place to the page with all containers.
pub fn has_common_app() -> bool {
    windows().common().is_some_and(Window::is_app_window)
}

/// Brings an existing live guest surface (e.g. a shared Zygote group host) to the foreground, also
/// one that a person closed.
pub fn focus_surface(target_surface: u64) -> bool {
    let mut slots = windows();
    let Some(i) = slots
        .items
        .iter()
        .position(|w| w.channel.id.surface == target_surface)
    else {
        return false;
    };
    slots.bring_to_front(i);
    true
}

/// Brings a program that runs to the front: its own window, or its window in the picture that the programs of
/// a guest share. `launches` has the numbers of the program in a shared guest, see
/// [`crate::zygote_bridge::launches_of`]. The last one with a window wins. Each control for a running program
/// calls this function.
pub fn show_program(binding: Binding, launches: &[u32]) -> bool {
    if !focus_live_surface(binding) {
        return false;
    }
    for &launch in launches {
        if let Some(window) = front_window(binding, Some(launch)) {
            let _ = activate_v2_dock_task(window);
            continue;
        }
        show_in_guest(binding, launch);
    }
    true
}

/// The guest continues from its memory, and the person opened this launch in it.
pub fn continue_with(binding: Binding, launch: u32) {
    if let Some(w) = windows().find(binding) {
        w.v2.comes_first(launch);
    }
    show_in_guest(binding, launch);
}

// Asks a guest to bring one of its programs to the front of the picture that they share.
fn show_in_guest(binding: Binding, launch: u32) {
    // The process is not known before the program starts. Its first window comes to the front itself.
    let Some(process) = crate::zygote_bridge::process_of(binding, launch) else {
        return;
    };
    if let Some(w) = windows().find(binding) {
        w.channel
            .push(binding, SHOW, process, launch, cpu::now_nanos());
    }
    wake_guests();
}

/// Shows the guest of this surface. See [`focus_live_surface`].
pub fn focus_session(surface: u64) -> bool {
    let binding = windows()
        .items
        .iter()
        .find(|w| w.channel.id.surface == surface)
        .map(|w| w.channel.id);
    binding.is_some_and(focus_live_surface)
}

/// Metadata for one live Linux or remote window surface, keyed by its monotonic [`Binding`].
#[derive(Clone, Debug)]
pub struct LiveSurfaceInfo {
    pub binding: Binding,
    pub title: String,
    pub app_index: Option<usize>,
    pub saved: bool,
    pub size: (u32, u32),
}

/// Result of reading one isolated live window surface by its generation-checked [`Binding`].
pub enum LiveSurfaceCapture {
    Missing,
    Unchanged,
    Ready {
        seq: u64,
        width: u32,
        height: u32,
        bitmap: ImageBitmap,
    },
}

/// Lists all active live guest surfaces in front-to-back order (foreground first) with their
/// individual `Binding` identities so distinct apps are never conflated under `AppId::Guest`.
pub fn list_live_surfaces() -> Vec<LiveSurfaceInfo> {
    let slot = windows();
    if slot.items.is_empty() {
        return Vec::new();
    }
    let cat = slot
        .items
        .iter()
        .any(|w| w.channel.id.instance != 0)
        .then(catalog);
    slot.items
        .iter()
        .rev()
        .map(|w| {
            let title = if w.channel.id.instance == 0 {
                String::from("Remote display")
            } else {
                w.app
                    .and_then(|i| cat.as_deref()?.get(i))
                    .map_or_else(|| String::from("Linux"), |a| a.label.clone())
            };
            LiveSurfaceInfo {
                binding: w.channel.id,
                title,
                app_index: w.app,
                saved: w.saved,
                size: w.size,
            }
        })
        .collect()
}

/// Brings the live surface identified by `binding` to the foreground of the guest viewport. A
/// guest with windows of its own shows one of them, also when all of them are in the dock.
/// Returns `false` if the surface was closed or its binding is stale.
pub fn focus_live_surface(binding: Binding) -> bool {
    let mut slot = windows();
    let Some(i) = slot.items.iter().position(|w| w.channel.id == binding) else {
        return false;
    };
    slot.bring_to_front(i);
    drop(slot);
    if crate::win_agent_host::recovery_desktop_binding() != Some(binding) {
        let window = {
            let st = V2_HOST_WINDOWS.lock();
            with_v2_focus_nodes(&st.windows, None, |nodes| {
                window_of_session_nodes(nodes, binding.surface)
            })
        };
        if let Some(host_id) = window {
            let _ = activate_v2_dock_task(host_id);
        }
    }
    true
}

/// Returns an `Arc`-cloned isolated RGBA8 `ImageBitmap` for `binding` if its frame sequence
/// exceeds `after_seq`, preventing overlapping windows from leaking pixels into lifted VR panels.
pub fn capture_live_surface(binding: Binding, after_seq: u64) -> LiveSurfaceCapture {
    let stale_raw = {
        let slot = windows();
        let Some(w) = slot.items.iter().find(|w| w.channel.id == binding) else {
            return LiveSurfaceCapture::Missing;
        };
        if w.seq == 0 || w.size.0 == 0 || w.size.1 == 0 {
            return LiveSurfaceCapture::Unchanged;
        }
        if w.seq <= after_seq {
            return LiveSurfaceCapture::Unchanged;
        }
        if w.front_seq == w.seq
            && let Some(bitmap) = w.front.clone()
        {
            return LiveSurfaceCapture::Ready {
                seq: w.seq,
                width: w.size.0,
                height: w.size.1,
                bitmap,
            };
        }
        match w.raw_rgba.as_ref() {
            Some(raw) => Some((w.seq, w.size, raw.clone())),
            None => match w.front.clone() {
                Some(bitmap) => {
                    return LiveSurfaceCapture::Ready {
                        seq: w.seq,
                        width: w.size.0,
                        height: w.size.1,
                        bitmap,
                    };
                }
                None => return LiveSurfaceCapture::Unchanged,
            },
        }
    };
    let Some((seq, (width, height), raw)) = stale_raw else {
        return LiveSurfaceCapture::Unchanged;
    };
    let Ok(bitmap) = ImageBitmap::from_rgba8(width, height, raw) else {
        return LiveSurfaceCapture::Unchanged;
    };
    {
        let mut slot = windows();
        if let Some(w) = slot
            .items
            .iter_mut()
            .find(|w| w.channel.id == binding && w.seq == seq)
        {
            w.front = Some(bitmap.clone());
            w.front_seq = seq;
        }
    }
    LiveSurfaceCapture::Ready {
        seq,
        width,
        height,
        bitmap,
    }
}
