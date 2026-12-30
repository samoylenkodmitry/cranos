use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::memory_check::{Report, Round};

use crate::desktop::AppId;
use crate::sync::SpinMutex;
use crate::ui_kit::Shared;
use crate::{cpu, mem};

use super::progress::Progress;

pub(super) static READING_LIST: AtomicBool = AtomicBool::new(false);
static PROGRESS: SpinMutex<Option<Progress>> = SpinMutex::new(None);

/// One turn of the desktop loop, directly before its sleep.
pub fn turn() {
    let now = cpu::now_nanos();
    let mut progress = PROGRESS.lock();
    progress.get_or_insert_with(|| Progress::new(now)).turn(now);
}

/// One step of the read of the list. Returns true while it runs.
pub fn poll() -> bool {
    if !READING_LIST.load(Ordering::Acquire) {
        return false;
    }
    let mut progress = PROGRESS.lock();
    let Some(progress) = progress.as_mut() else {
        READING_LIST.store(false, Ordering::Release);
        return false;
    };
    if let Some((list, told)) = progress.reading.poll() {
        progress.take_list(list, told);
    }
    let running = progress.reading.is_running();
    READING_LIST.store(running, Ordering::Release);
    running
}

/// Starts a new round. The bad pages stay out of use.
pub fn again() {
    let round = Round::new(mem::check_areas());
    if let Some(progress) = PROGRESS.lock().as_mut().filter(|progress| !progress.runs) {
        (
            progress.round,
            progress.runs,
            progress.began,
            progress.changed,
        ) = (round, true, 0, true);
        progress.notices.next_round();
    }
}

pub fn report() -> Report {
    PROGRESS.lock().as_ref().map_or_else(
        || Report {
            runs: true,
            ..Report::default()
        },
        Progress::report,
    )
}

/// Shows the notice and new numbers on an open Diagnostics page.
pub fn tell(shared: &Shared) {
    let (notice, changed) = match PROGRESS.lock().as_mut() {
        Some(progress) => (
            progress.notice.take(),
            core::mem::take(&mut progress.changed),
        ),
        None => return,
    };
    if let Some(notice) = notice {
        shared.borrow_mut().desktop.notices.list.ask(
            notice,
            crate::system_ui::DIAGNOSTICS,
            cpu::now_nanos(),
        );
    }
    if notice.is_some() || (changed && shared.borrow().desktop.is_visible(AppId::Triage)) {
        shared.borrow_mut().notify();
    }
}
