//! The panels for programs that ended without a wish of the person. See
//! [`cranos_runtime::ended_program`].

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::ended_program::{End, Notice, Panels, is_clean};
use cranos_runtime::linux_app::Entry;
use cranos_runtime::surface::Binding;
use cranos_runtime::user_message::{app_ended, app_launch_failure};

use crate::sync::SpinMutex;
use crate::{live_window, session_end, tools, zygote_bridge};

static PANELS: SpinMutex<Panels<Entry>> = SpinMutex::new(Panels::new());

/// The panels for the desktop: the number, the title and if the program can open again.
pub fn panels() -> Vec<(u64, String, bool)> {
    PANELS.lock().iter().map(|panel| (panel.id, app_ended(&panel.name), panel.program.is_some())).collect()
}

pub fn close(id: u64) {
    PANELS.lock().take(id);
}

/// The place of a program in the catalog of now. The entry can have other settings than at its start.
/// A temporary start of a program with a home has no place, because a new start would use the home.
fn place_of(entry: &Entry) -> Option<usize> {
    live_window::catalog().iter().position(|other| {
        other.image() == entry.image() && other.program() == entry.program() && other.home_dir == entry.home_dir
    })
}

fn add(name: String, entry: Option<Entry>) {
    let entry = entry.filter(|entry| place_of(entry).is_some());
    PANELS.lock().add(name, entry);
}

/// Starts the program of a panel. Its kept memory can hold the same fault, so the program starts
/// without it. Other programs of a shared guest go on.
pub fn open_again(id: u64) -> Result<(), String> {
    let Some(entry) = PANELS.lock().take(id).and_then(|panel| panel.program) else { return Ok(()) };
    let Some(app) = place_of(&entry) else {
        return Err(app_launch_failure(&entry.label, "unknown linux application"));
    };
    let answer = if zygote_bridge::find_home_host(&entry).is_some() {
        tools::start_guest(Some(app), false)
    } else {
        session_end::start_fresh(app)
    };
    match answer.strip_prefix("error:") {
        Some(reason) => Err(app_launch_failure(&entry.label, reason)),
        None => Ok(()),
    }
}

/// A guest ended with an error. `programs` ran in it: the name and the catalog entry. Returns the
/// text for a guest that never had a window.
pub fn guest_ended(guest: Binding, programs: Vec<(String, Option<Entry>)>, reason: &str) -> Option<String> {
    let end = End {
        shown: live_window::has_shown(guest, None),
        wanted: session_end::is_wanted(guest, None) || live_window::is_closing(guest),
    };
    match end.notice() {
        Notice::None => None,
        Notice::CouldNotStart => {
            let (name, _) = programs.first()?;
            Some(app_launch_failure(name, reason))
        }
        Notice::Ended => {
            programs.into_iter().for_each(|(name, entry)| add(name, entry));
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
        wanted: session_end::is_wanted(guest, Some(launch)) || live_window::is_closing(guest),
    };
    let notice = end.notice();
    if notice == Notice::None {
        return;
    }
    let catalog = live_window::catalog();
    let programs = zygote_bridge::programs_of(&catalog, guest);
    let Some((_, name, app)) = programs.into_iter().find(|program| program.0 == launch) else { return };
    if notice == Notice::Ended {
        add(name, app.and_then(|app| catalog.get(app).cloned()));
    } else {
        let reason = format!("Linux container '{name}' exited with status 14: ended before a frame");
        zygote_bridge::set_notice(app_launch_failure(&name, &reason));
    }
}
