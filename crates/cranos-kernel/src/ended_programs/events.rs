use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::ended_program::{End, Notice, is_clean};
use cranos_runtime::kernel_policy_tail_hotpath::write_container_early_exit_reason_into;
use cranos_runtime::linux_app::Entry;
use cranos_runtime::surface::Binding;
use cranos_runtime::user_message::{app_launch_failure, app_launch_failure_into};

use crate::{live_window, session_end, zygote_bridge};

use super::memory_wait::was_ended_by_memory_panel;
use super::state::{add, add_closed_home};

/// Returns true when the person ends this guest, or this launch in it, in any way.
pub fn is_wanted(guest: Binding, launch: Option<u32>) -> bool {
    session_end::is_wanted(guest, launch)
        || live_window::is_closing(guest)
        || (launch.is_none() && was_ended_by_memory_panel(guest))
}

/// Writes the error of a guest into the log. The processes of a closed program can end with an error too. This
/// is no failure.
pub fn log_error(guest: Binding, name: &str, reason: &str) {
    let what = if is_wanted(guest, None) {
        "ended after its close"
    } else {
        "failed"
    };
    crate::kprintln!("[guest-app] '{name}' {what}: {reason}");
}

/// A guest ended with an error. `programs` ran in it: the name and the catalog entry. Returns the
/// text for a guest that never had a window.
pub fn guest_ended(
    guest: Binding,
    programs: Vec<(String, Option<Entry>)>,
    reason: &str,
) -> Option<String> {
    let end = End {
        shown: live_window::has_shown(guest, None),
        wanted: is_wanted(guest, None),
    };
    match end.notice() {
        Notice::None => None,
        Notice::CouldNotStart => {
            let closed = programs.iter().filter(|(name, entry)| {
                entry
                    .as_ref()
                    .is_some_and(|entry| add_closed_home(name, entry))
            });
            if closed.count() > 0 {
                return None;
            }
            let (name, _) = programs.first()?;
            Some(app_launch_failure(name, reason))
        }
        Notice::Ended => {
            programs
                .into_iter()
                .for_each(|(name, entry)| add(name, entry));
            None
        }
    }
}

/// One program of a shared guest ended. The other programs of the guest go on.
pub fn launch_ended(guest: Binding, launch: u32, exit_code: i32) {
    if is_clean(exit_code) {
        return;
    }
    let end = End {
        shown: live_window::has_shown(guest, Some(launch)),
        wanted: is_wanted(guest, Some(launch)),
    };
    let notice = end.notice();
    if notice == Notice::None {
        return;
    }
    let catalog = live_window::catalog();
    let programs = zygote_bridge::programs_of(&catalog, guest);
    let Some((_, name, app)) = programs.into_iter().find(|program| program.0 == launch) else {
        return;
    };
    if notice == Notice::Ended {
        add(name, app.and_then(|app| catalog.get(app).cloned()));
    } else {
        let mut reason = String::with_capacity(name.len() + 64);
        write_container_early_exit_reason_into(&name, &mut reason);
        let mut notice = String::with_capacity(name.len() + reason.len() + 32);
        app_launch_failure_into(&name, &reason, &mut notice);
        zygote_bridge::set_notice(notice);
    }
}
