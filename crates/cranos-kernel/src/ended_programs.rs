//! The panels for programs that ended without a wish of the person, for programs whose home is closed,
//! and for guests that wait for memory. See [`cranos_runtime::ended_program`].

use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::ended_program::{End, Notice, Panel, Panels, is_clean};
use cranos_runtime::kernel_policy_tail_hotpath::{
    write_closed_home_text_into, write_container_early_exit_reason_into, write_waiting_title_into,
};
use cranos_runtime::linux_app::Entry;
use cranos_runtime::surface::Binding;
use cranos_runtime::user_message::{
    app_ended_into, app_launch_failure, app_launch_failure_into, home_closed_into, memory_refusal,
};

use crate::sync::SpinMutex;
use crate::{live_window, session_end, storage_bridge, tools, zygote_bridge};

static PANELS: SpinMutex<Panels<Entry>> = SpinMutex::new(Panels::new());

/// A guest that stands still, because CranOS has no memory for it.
struct Waiting {
    guest: Binding,
    name: String,
    /// The person closed the panel.
    seen: bool,
}

static WAITING: SpinMutex<Vec<Waiting>> = SpinMutex::new(Vec::new());
/// The panels of [`WAITING`] have the numbers from here on. A panel of [`PANELS`] never has one.
const WAITING_ID: u64 = 1 << 63;

/// The last program that did not start, because the memory belongs to the open programs.
static REFUSED: SpinMutex<Option<Shown>> = SpinMutex::new(None);
const REFUSED_ID: u64 = 1 << 62;

/// Shows a panel in place of this message when it is a refusal because of the memory.
pub fn refused(message: &str) -> bool {
    let Some((title, text)) = memory_refusal(message) else { return false };
    *REFUSED.lock() = Some(Shown { id: REFUSED_ID, title, text, button: Some("Show Open Programs") });
    true
}

/// A program started, so the old refusal says nothing any more.
pub fn forget_refusal() {
    REFUSED.lock().take();
}

/// The button of this panel shows the open programs.
pub const fn shows_programs(id: u64) -> bool {
    id == REFUSED_ID
}

/// The question of a guest for memory. It leaves the desktop when the guest goes on or ends.
pub struct MemoryQuestion(Binding);

impl MemoryQuestion {
    pub fn new(guest: Binding, name: &str) -> Self {
        WAITING.lock().push(Waiting { guest, name: name.into(), seen: false });
        Self(guest)
    }
}

impl Drop for MemoryQuestion {
    fn drop(&mut self) {
        WAITING.lock().retain(|one| one.guest != self.0);
    }
}

fn waiting_id(guest: Binding) -> u64 {
    WAITING_ID | guest.instance
}

/// What the desktop shows for a program.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shown {
    pub id: u64,
    pub title: String,
    pub text: String,
    /// The button that starts the program, or that helps in another way.
    pub button: Option<&'static str>,
}

pub fn panels() -> Vec<Shown> {
    let shown = |panel: &Panel<Entry>| {
        let mut title = String::new();
        let (text, button) = match &panel.closed_home {
            Some(why) => {
                home_closed_into(&panel.name, &mut title);
                let mut text = String::new();
                write_closed_home_text_into(why, &mut text);
                (text, "Open Temporary")
            }
            None => {
                app_ended_into(&panel.name, &mut title);
                (String::from("Changes that it did not save are lost."), "Open Again")
            }
        };
        Shown { id: panel.id, title, text, button: panel.program.is_some().then_some(button) }
    };
    let mut panels: Vec<Shown> = {
        let guard = PANELS.lock();
        let mut out = Vec::with_capacity(guard.iter().count() + 1);
        out.extend(guard.iter().map(shown));
        out
    };
    {
        let waiting = WAITING.lock();
        for one in waiting.iter().filter(|one| !one.seen) {
            let mut title = String::new();
            write_waiting_title_into(&one.name, &mut title);
            panels.push(Shown {
                id: waiting_id(one.guest),
                title,
                text: String::from("The memory is full. Close another program and it goes on. If you end it, its changes that are not saved are lost."),
                button: Some("End It"),
            });
        }
    }
    if let Some(refused) = REFUSED.lock().as_ref() {
        panels.push(refused.clone());
    }
    panels
}

pub fn close(id: u64) {
    REFUSED.lock().take_if(|refused| refused.id == id);
    PANELS.lock().take(id);
    WAITING.lock().iter_mut().filter(|one| waiting_id(one.guest) == id).for_each(|one| one.seen = true);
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
    PANELS.lock().add(name, entry, None);
}

/// Adds a panel when the service only reads on the volume with the home of this program.
fn add_closed_home(name: &str, entry: &Entry) -> bool {
    let Some(why) = entry.home_dir.as_deref().and_then(storage_bridge::why_home_is_closed) else { return false };
    PANELS.lock().add(name.into(), Some(entry.clone()), Some(why));
    true
}

/// Starts the program of a panel, or ends a guest that waits for memory. A program with a closed home starts without its files. The kept
/// memory of a program that ended can hold the same fault, so the program starts without it. Other
/// programs of a shared guest go on.
pub fn open_again(id: u64) -> Result<(), String> {
    if WAITING.lock().iter().any(|one| waiting_id(one.guest) == id) {
        crate::svm_uefi::request_stop();
        return Ok(());
    }
    let Some(panel) = PANELS.lock().take(id) else { return Ok(()) };
    let Some(entry) = panel.program else { return Ok(()) };
    let answer = match place_of(&entry) {
        Some(app) if panel.closed_home.is_some() => tools::start_guest(Some(app), true),
        // A program of a profile has no place in the catalog.
        None if panel.closed_home.is_some() => tools::start_custom_guest_entry_for_profile(entry.clone(), true, None, None),
        None => return Err(app_launch_failure(&entry.label, "unknown linux application")),
        Some(app) if zygote_bridge::find_home_host(&entry).is_some() => tools::start_guest(Some(app), false),
        Some(app) => session_end::start_fresh(app),
    };
    match answer.strip_prefix("error:") {
        Some(reason) => Err(app_launch_failure(&entry.label, reason)),
        None => Ok(()),
    }
}

/// A person has closed this guest, or the session ends.
fn is_wanted(guest: Binding, launch: Option<u32>) -> bool {
    session_end::is_wanted(guest, launch) || live_window::is_closing(guest)
}

/// Writes the error of a guest into the log. The processes of a closed program can end with an error too. This
/// is no failure.
pub fn log_error(guest: Binding, name: &str, reason: &str) {
    let what = if is_wanted(guest, None) { "ended after its close" } else { "failed" };
    crate::kprintln!("[guest-app] '{name}' {what}: {reason}");
}

/// A guest ended with an error. `programs` ran in it: the name and the catalog entry. Returns the
/// text for a guest that never had a window.
pub fn guest_ended(guest: Binding, programs: Vec<(String, Option<Entry>)>, reason: &str) -> Option<String> {
    let end = End {
        shown: live_window::has_shown(guest, None),
        wanted: is_wanted(guest, None),
    };
    match end.notice() {
        Notice::None => None,
        Notice::CouldNotStart => {
            let closed = programs.iter().filter(|(name, entry)| entry.as_ref().is_some_and(|entry| add_closed_home(name, entry)));
            if closed.count() > 0 {
                return None;
            }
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
        wanted: is_wanted(guest, Some(launch)),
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
        let mut reason = String::new();
        write_container_early_exit_reason_into(&name, &mut reason);
        let mut notice = String::new();
        app_launch_failure_into(&name, &reason, &mut notice);
        zygote_bridge::set_notice(notice);
    }
}
