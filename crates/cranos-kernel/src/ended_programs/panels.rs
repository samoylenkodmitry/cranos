use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::ended_program::Panel;
use cranos_runtime::kernel_policy_tail_hotpath::{
    write_closed_home_text_into, write_waiting_title_into,
};
use cranos_runtime::linux_app::Entry;
use cranos_runtime::user_message::{app_ended_into, app_launch_failure, home_closed_into};

use crate::{session_end, tools, zygote_bridge};

use super::state::{
    ENDED_BY_MEMORY, HAS_ENDED_BY_MEMORY, HAS_PANELS, HAS_REFUSED, HAS_WAITING, PANELS, REFUSED,
    REFUSED_ID, Shown, WAITING, WAITING_ID, WaitingKind, place_of, waiting_id,
};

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
