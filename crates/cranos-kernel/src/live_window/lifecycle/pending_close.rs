use crate::live_window::{catalog, windows};
use crate::sync::SpinMutex;
use cranos_runtime::close_wait::{CloseWait, Step};
use cranos_runtime::linux_app;
use cranos_runtime::surface::Binding;
use cranos_runtime::vr_livewin_gpucomp_hotpath::write_still_saving_notice_into;

use super::silence::{QUESTIONS, poll_questions};

struct PendingClose {
    id: Binding,
    wait: CloseWait,
    again: Option<usize>,
}

static PENDING_CLOSES: SpinMutex<Vec<PendingClose>> = SpinMutex::new(Vec::new());

struct PendingCloseScratch {
    steps: Vec<(Binding, Step, String)>,
    starts: Vec<usize>,
}

impl PendingCloseScratch {
    const fn new() -> Self {
        Self {
            steps: Vec::new(),
            starts: Vec::new(),
        }
    }
}

static PENDING_CLOSE_SCRATCH: SpinMutex<PendingCloseScratch> =
    SpinMutex::new(PendingCloseScratch::new());

pub(super) fn track_pending_close(id: Binding, wait: CloseWait) {
    let mut closes = PENDING_CLOSES.lock();
    if closes.iter().all(|old| old.id != id) {
        closes.push(PendingClose {
            id,
            wait,
            again: None,
        });
    }
}

/// Returns true after a person closed the window of this guest.
pub fn is_closing(id: Binding) -> bool {
    QUESTIONS.lock().closes(id)
        || PENDING_CLOSES.lock().iter().any(|close| close.id == id)
        || windows().find(id).is_some_and(|w| w.leaves)
}

/// A person starts a program that still saves its memory after a close. It starts again after its end
/// and continues. After a Quit it starts new, because its kept memory goes first. Returns false when the
/// program is not in this state, and for a temporary session beside the saved home of the program.
pub fn open_after_close(app: usize, temporary: bool, profile_id: Option<&str>) -> bool {
    let has_home = catalog()
        .get(app)
        .is_some_and(linux_app::Entry::has_persistent_home);
    if temporary && has_home {
        return false;
    }
    let want_saved = !temporary && has_home;
    let last = windows()
        .items
        .iter()
        .rev()
        .find(|w| {
            w.app == Some(app)
                && w.saved == want_saved
                && profile_id.is_none_or(|pid| w.profile_id.as_deref().is_none_or(|p| p == pid))
        })
        .map(|w| (w.channel.id, w.leaves, w.is_open()));
    let Some((id, leaves, open)) = last else {
        return false;
    };
    if !leaves {
        return !open && crate::session_end::start_after_quit(id.surface, app);
    }
    let mut closes = PENDING_CLOSES.lock();
    let Some(close) = closes.iter_mut().find(|close| close.id == id) else {
        return false;
    };
    close.again = Some(app);
    true
}

/// Returns true when a program of this guest, or this launch in it, had a window. The common picture
/// of an X11 display does not name its launch, so it counts for each of them.
pub fn has_shown(id: Binding, launch: Option<u32>) -> bool {
    windows().find(id).is_some_and(|w| match launch {
        Some(launch) if !w.shown_launches.is_empty() => w.shown_launches.contains(&launch),
        _ => w.channel.frames > 0 || !w.shown_launches.is_empty(),
    })
}

/// Works on the windows that a person closed. See [`cranos_runtime::close_wait`]. Returns the surfaces
/// of programs without a copy. Such a program needs its window again, because it can show a question.
pub fn poll_pending_closes(now_ns: u64) -> Vec<u64> {
    poll_questions(now_ns);
    let cannot_save = crate::home_mark::poll(now_ns);
    if PENDING_CLOSES.lock().is_empty() {
        return Vec::new();
    }
    let cat = catalog();
    let mut scratch = core::mem::replace(
        &mut *PENDING_CLOSE_SCRATCH.lock(),
        PendingCloseScratch::new(),
    );
    scratch.steps.clear();
    scratch.starts.clear();
    PENDING_CLOSES
        .lock()
        .retain_mut(|PendingClose { id, wait, again }| {
            let Some(label) = windows().find(*id).map(|w| w.label(&cat)) else {
                scratch.starts.extend(*again);
                return false;
            };
            if cannot_save.contains(&id.surface) {
                wait.cannot_save(now_ns);
            }
            let step = wait.update(now_ns, crate::home_mark::save_order(id.surface));
            if step != Step::Wait {
                scratch.steps.push((*id, step, label));
            }
            step != Step::Quit
        });
    let mut stay = Vec::new();
    for (id, step, label) in scratch.steps.drain(..) {
        crate::kprintln!("[close] {label}: {step:?}");
        match step {
            Step::TellSlow => {
                let mut msg = String::with_capacity(label.len() + 24);
                write_still_saving_notice_into(&mut msg, &label);
                crate::zygote_bridge::set_notice(msg);
            }
            Step::Quit => {
                crate::session_end::quit(id.surface);
                stay.push(id.surface);
            }
            Step::Wait => {}
        }
    }
    for app in scratch.starts.drain(..) {
        let temporary = cat
            .get(app)
            .is_some_and(crate::system_config::default_temporary);
        let answer = crate::tools::start_guest(Some(app), temporary);
        if let Some(why) = answer.strip_prefix("error:") {
            crate::zygote_bridge::set_notice(why.trim().into());
        }
    }
    if scratch.steps.capacity() <= 32 && scratch.starts.capacity() <= 32 {
        let mut slot = PENDING_CLOSE_SCRATCH.lock();
        if slot.steps.capacity() <= scratch.steps.capacity() {
            *slot = scratch;
        }
    }
    stay
}
