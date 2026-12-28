//! The panels for programs that ended without a wish of the person, for programs whose home is closed,
//! and for guests that wait for memory. See [`cranos_runtime::ended_program`].

use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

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
static HAS_PANELS: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy, PartialEq, Eq)]
enum WaitingKind {
    Uefi,
    Linux { is_app: bool },
}

struct Waiting {
    guest: Binding,
    name: String,
    seen: bool,
    kind: WaitingKind,
}

static WAITING: SpinMutex<Vec<Waiting>> = SpinMutex::new(Vec::new());
static HAS_WAITING: AtomicBool = AtomicBool::new(false);
const WAITING_ID: u64 = 1 << 63;
static ENDED_BY_MEMORY: SpinMutex<Vec<Binding>> = SpinMutex::new(Vec::new());
static HAS_ENDED_BY_MEMORY: AtomicBool = AtomicBool::new(false);

static REFUSED: SpinMutex<Option<Shown>> = SpinMutex::new(None);
static HAS_REFUSED: AtomicBool = AtomicBool::new(false);
const REFUSED_ID: u64 = 1 << 62;

/// Shows a panel in place of this message when it is a refusal because of the memory.
pub fn refused(message: &str) -> bool {
    let Some((title, text)) = memory_refusal(message) else {
        return false;
    };
    let mut refused = REFUSED.lock();
    *refused = Some(Shown {
        id: REFUSED_ID,
        title,
        text,
        button: Some("Show Open Programs"),
    });
    HAS_REFUSED.store(true, Ordering::Release);
    true
}

/// A program started, so the old refusal says nothing any more.
pub fn forget_refusal() {
    if !HAS_REFUSED.load(Ordering::Acquire) {
        return;
    }
    let mut refused = REFUSED.lock();
    refused.take();
    HAS_REFUSED.store(false, Ordering::Release);
}

/// The button of this panel shows the open programs.
pub const fn shows_programs(id: u64) -> bool {
    id == REFUSED_ID
}

/// The question of a guest for memory. It leaves the desktop when the guest goes on or ends.
pub struct MemoryQuestion(Binding);

impl MemoryQuestion {
    pub fn new(guest: Binding, name: &str) -> Self {
        Self::register(guest, name, WaitingKind::Uefi)
    }

    pub fn new_linux(guest: Binding, name: &str, is_app: bool) -> Self {
        Self::register(guest, name, WaitingKind::Linux { is_app })
    }

    fn register(guest: Binding, name: &str, kind: WaitingKind) -> Self {
        let mut waiting = WAITING.lock();
        waiting.push(Waiting {
            guest,
            name: name.into(),
            seen: false,
            kind,
        });
        HAS_WAITING.store(true, Ordering::Release);
        Self(guest)
    }
}

impl Drop for MemoryQuestion {
    fn drop(&mut self) {
        let mut waiting = WAITING.lock();
        waiting.retain(|one| one.guest != self.0);
        HAS_WAITING.store(!waiting.is_empty(), Ordering::Release);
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
    let has_panels = HAS_PANELS.load(Ordering::Acquire);
    let has_waiting = HAS_WAITING.load(Ordering::Acquire);
    let has_refused = HAS_REFUSED.load(Ordering::Acquire);
    if !has_panels && !has_waiting && !has_refused {
        return Vec::new();
    }
    let shown = |panel: &Panel<Entry>| {
        let mut title = String::with_capacity(panel.name.len() + 32);
        let (text, button) = match &panel.closed_home {
            Some(why) => {
                home_closed_into(&panel.name, &mut title);
                let mut text = String::with_capacity(128);
                write_closed_home_text_into(why, &mut text);
                (text, "Open Temporary")
            }
            None => {
                app_ended_into(&panel.name, &mut title);
                (
                    String::from("Changes that it did not save are lost."),
                    "Open Again",
                )
            }
        };
        Shown {
            id: panel.id,
            title,
            text,
            button: panel.program.is_some().then_some(button),
        }
    };
    let mut panels: Vec<Shown> = if has_panels {
        let guard = PANELS.lock();
        let mut out = Vec::with_capacity(guard.iter().count() + 1);
        out.extend(guard.iter().map(shown));
        out
    } else {
        Vec::with_capacity(usize::from(has_waiting) + usize::from(has_refused))
    };
    if has_waiting {
        let waiting = WAITING.lock();
        for one in waiting.iter().filter(|one| !one.seen) {
            let mut title = String::with_capacity(one.name.len() + 32);
            write_waiting_title_into(&one.name, &mut title);
            panels.push(Shown {
                id: waiting_id(one.guest),
                title,
                text: String::from("The memory is full. Close another program and it goes on. If you end it, its changes that are not saved are lost."),
                button: Some("End It"),
            });
        }
    }
    if has_refused && let Some(refused) = REFUSED.lock().as_ref() {
        panels.push(refused.clone());
    }
    panels
}

pub fn close(id: u64) {
    if id == REFUSED_ID {
        if HAS_REFUSED.load(Ordering::Acquire) {
            let mut refused = REFUSED.lock();
            refused.take_if(|refused| refused.id == id);
            HAS_REFUSED.store(refused.is_some(), Ordering::Release);
        }
        return;
    }
    if (id & WAITING_ID) != 0 {
        if HAS_WAITING.load(Ordering::Acquire) {
            WAITING
                .lock()
                .iter_mut()
                .filter(|one| waiting_id(one.guest) == id)
                .for_each(|one| one.seen = true);
        }
        return;
    }
    if HAS_PANELS.load(Ordering::Acquire) {
        let mut panels = PANELS.lock();
        panels.take(id);
        HAS_PANELS.store(panels.iter().next().is_some(), Ordering::Release);
    }
}

fn place_of(entry: &Entry) -> Option<usize> {
    live_window::catalog().iter().position(|other| {
        other.image() == entry.image()
            && other.program() == entry.program()
            && other.home_dir == entry.home_dir
    })
}

fn add(name: String, entry: Option<Entry>) {
    let entry = entry.filter(|entry| place_of(entry).is_some());
    let mut panels = PANELS.lock();
    panels.add(name, entry, None);
    HAS_PANELS.store(true, Ordering::Release);
}

fn add_closed_home(name: &str, entry: &Entry) -> bool {
    let Some(why) = entry
        .home_dir
        .as_deref()
        .and_then(storage_bridge::why_home_is_closed)
    else {
        return false;
    };
    let mut panels = PANELS.lock();
    panels.add(name.into(), Some(entry.clone()), Some(why));
    HAS_PANELS.store(true, Ordering::Release);
    true
}

/// Starts the program of a panel, or ends a guest that waits for memory. A program with a closed home starts without its files. The kept
/// memory of a program that ended can hold the same fault, so the program starts without it. Other
/// programs of a shared guest go on.
pub fn open_again(id: u64) -> Result<(), String> {
    if (id & WAITING_ID) != 0 && HAS_WAITING.load(Ordering::Acquire) {
        let target = {
            let mut waiting = WAITING.lock();
            waiting
                .iter_mut()
                .find(|one| waiting_id(one.guest) == id)
                .map(|one| {
                    if matches!(one.kind, WaitingKind::Linux { .. }) {
                        one.seen = true;
                    }
                    (one.guest, one.kind)
                })
        };
        if let Some((guest, kind)) = target {
            match kind {
                WaitingKind::Uefi => {
                    let _ = crate::svm_uefi::request_stop();
                }
                WaitingKind::Linux { is_app } => {
                    {
                        let mut ended = ENDED_BY_MEMORY.lock();
                        if ended.len() >= 32 {
                            ended.remove(0);
                        }
                        ended.push(guest);
                        HAS_ENDED_BY_MEMORY.store(true, Ordering::Release);
                    }
                    tools::close_guest(guest.instance, is_app);
                }
            }
            return Ok(());
        }
    }
    if !HAS_PANELS.load(Ordering::Acquire) {
        return Ok(());
    }
    let panel = {
        let mut panels = PANELS.lock();
        let panel = panels.take(id);
        HAS_PANELS.store(panels.iter().next().is_some(), Ordering::Release);
        panel
    };
    let Some(panel) = panel else { return Ok(()) };
    let Some(entry) = panel.program else {
        return Ok(());
    };
    let answer = match place_of(&entry) {
        Some(app) if panel.closed_home.is_some() => tools::start_guest(Some(app), true),
        // A program of a profile has no place in the catalog.
        None if panel.closed_home.is_some() => {
            tools::start_custom_guest_entry_for_profile(entry.clone(), true, None, None)
        }
        None => {
            return Err(app_launch_failure(
                &entry.label,
                "unknown linux application",
            ));
        }
        Some(app) if zygote_bridge::find_home_host(&entry).is_some() => {
            tools::start_guest(Some(app), false)
        }
        Some(app) => session_end::start_fresh(app),
    };
    match answer.strip_prefix("error:") {
        Some(reason) => Err(app_launch_failure(&entry.label, reason)),
        None => Ok(()),
    }
}

fn was_ended_by_memory_panel(guest: Binding) -> bool {
    if !HAS_ENDED_BY_MEMORY.load(Ordering::Acquire) {
        return false;
    }
    let mut ended = ENDED_BY_MEMORY.lock();
    let found = ended.iter().position(|&b| b == guest);
    if let Some(idx) = found {
        ended.swap_remove(idx);
        HAS_ENDED_BY_MEMORY.store(!ended.is_empty(), Ordering::Release);
        true
    } else {
        false
    }
}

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
