use crate::cpu;
use crate::live_window::{V2_HOST_WINDOWS, catalog, request_v2_window_close, windows, windows_of};
use cranos_runtime::close_wait::CloseWait;
use cranos_runtime::focus_contract::HostWindowId;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::small_batch_contains;
use cranos_runtime::live_surface_batch::SmallCopyBatch;
use cranos_runtime::silence::Why;
use cranos_runtime::surface::Binding;

use super::pending_close::{is_closing, track_pending_close};
use super::silence::QUESTIONS;

/// Closes a guest. CranOS keeps a copy of its memory, so the program comes back where it was. A program
/// without a copy quits. Returns true when the window can go away now. A program has to show first that it
/// still answers, see [`cranos_runtime::silence`].
pub fn close(surface: u64) -> bool {
    let asks = windows()
        .items
        .iter()
        .find(|w| w.channel.id.surface == surface && w.pings && w.is_app_window() && w.has_shown())
        .map(|w| w.channel.id);
    match asks {
        Some(id) if crate::home_mark::can_keep(surface) => {
            if !is_closing(id) {
                QUESTIONS.lock().ask(id, Why::Close);
            }
            false
        }
        _ => close_now(surface),
    }
}

pub(super) fn close_now(surface: u64) -> bool {
    end_guest(surface, |id| {
        // The next program of a shared container starts in its memory, also without a window.
        let is_empty = !crate::zygote_bridge::is_zygote_host(id)
            && windows().find(id).is_some_and(|w| w.sight().is_empty());
        let mut why = is_empty
            .then_some("it has no window")
            .or_else(|| crate::home_mark::why_not(surface));
        let save = why.is_none() && crate::home_mark::save(surface, true);
        if !save {
            let why = why.get_or_insert("the order did not reach it");
            crate::kprintln!(
                "[close] {}: CranOS keeps no memory, because {why}",
                guest_label(id)
            );
        }
        if save {
            let wait = CloseWait::new(crate::cpu::now_nanos(), crate::home_mark::wait_ns());
            track_pending_close(id, wait);
        }
        save
    })
}

/// See [`crate::session_end::quit`]. Returns true when the window can go away now.
pub fn quit(surface: u64) -> bool {
    end_guest(surface, |id| {
        crate::kprintln!(
            "[close] {}: CranOS keeps no memory after Quit",
            guest_label(id)
        );
        false
    })
}

/// The name of the program or of the container in the log.
pub fn guest_label(id: Binding) -> String {
    windows()
        .find(id)
        .map_or_else(String::new, |w| w.label(&catalog()))
}

/// Quits the programs of these windows in order. The other programs of a shared guest go on.
pub fn quit_programs(hosts: &[HostWindowId]) {
    let mut programs: SmallCopyBatch<(Binding, u32), 16> = SmallCopyBatch::new();
    for window in V2_HOST_WINDOWS
        .lock()
        .windows
        .iter()
        .filter(|w| hosts.contains(&w.host_id))
    {
        let program = (window.binding, window.launch_id);
        if !small_batch_contains(&programs, &program) {
            programs.push(program);
        }
    }
    let catalog = catalog();
    programs.for_each(|(id, launch)| {
        if windows().find(id).is_none_or(|w| w.fixed_mode) {
            // A program of Windows.
            ask_program_to_close(id, launch);
        } else if crate::zygote_bridge::programs_of(&catalog, id)
            .iter()
            .any(|other| other.0 != launch)
        {
            crate::session_end::quit_one_of(id, launch);
        } else {
            quit(id.surface);
        }
    });
}

/// Asks the windows of one program to close. The program can show a question and stay.
pub fn ask_program_to_close(id: Binding, launch: u32) {
    let mut own: SmallCopyBatch<HostWindowId, 32> = SmallCopyBatch::new();
    for w in windows_of(&V2_HOST_WINDOWS.lock(), id, Some(launch)) {
        own.push(w.host_id);
    }
    own.for_each(request_v2_window_close);
}

fn end_guest(surface: u64, closes: impl FnOnce(Binding) -> bool) -> bool {
    let target = windows()
        .items
        .iter()
        .find(|w| w.channel.id.surface == surface)
        .map(|w| (w.channel.id, w.is_app_window(), w.has_shown(), w.fixed_mode));
    let Some((id, app, shown, fixed_mode)) = target else {
        return true;
    };
    if id.instance == 0 {
        crate::remote_window::close_active(true);
    } else if fixed_mode {
        crate::session_end::quit_windows();
        return false;
    } else if !app || !shown && crate::zygote_bridge::cancel_before_ready(id) {
        // A build, or a program without any work yet.
        crate::tools::close_guest(id.instance, app);
    } else if !closes(id) {
        crate::session_end::quit(surface);
        return false;
    }
    true
}

/// Closes a guest with [`close`] or [`quit`]. The common window shows the next one, or it closes at
/// the next [`crate::live_window::sync`]. A guest can need seconds for its end, so it leaves the window first. It stays
/// while its program can still show a question.
pub fn close_and_show_next(surface: u64, close: fn(u64) -> bool) {
    if !close(surface) {
        return;
    }
    let mut slot = windows();
    if let Some(at) = slot
        .items
        .iter()
        .position(|w| w.channel.id.surface == surface)
    {
        let mut closed = slot.items.remove(at);
        closed.leaves = true;
        closed.focus(false, cpu::now_nanos());
        slot.items.insert(0, closed);
    }
}

/// Makes the guest of `binding` the last used one. A person asked for the common window that shows
/// it.
pub fn use_guest(binding: Binding) {
    windows().use_guest(binding);
}

/// Closes a live guest surface only if its generation-checked [`Binding`] is still active.
pub fn close_binding(binding: Binding) -> bool {
    windows().find(binding).is_some() && close(binding.surface)
}
