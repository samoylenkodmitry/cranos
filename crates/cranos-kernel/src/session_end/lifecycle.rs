use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::gpu_audio_session_hotpath::{
    write_session_error_json_into, write_session_remote_answer_json_into,
};
use cranos_runtime::session_end::{Disks, Goal, Origin, Outcome, Step};
use cranos_runtime::silence::Why;
use cranos_runtime::surface::Binding;

use crate::cpu::now_nanos;
use crate::net::RemoteEnd;
use crate::{app_installer, file_ops, live_window, storage_bridge, svm_uefi, tools, zygote_bridge};

use super::programs::programs;
use super::quits::end_program;
use super::state::{
    ACTIVE, ANSWER_NS, BEGAN_NS, COMPILER, FILES, FINISH, HAS_QUITS, INSTALL, KEPT, ONE_OF, QUITS,
    SAVES_DISKS, SESSION, SHADERS, SHOW, SILENT, STATE, STEPS_SCRATCH, WINDOWS, is_active, stays,
};

pub fn request(goal: Goal, origin: Origin) -> Result<(), &'static str> {
    let now = now_nanos();
    let mut state = STATE.lock();
    if !state.is_active() {
        BEGAN_NS.store(now, Ordering::Release);
    }
    state.request(goal, origin, now)?;
    ACTIVE.store(true, Ordering::Release);
    let dropped_quits = {
        let mut quits = QUITS.lock();
        let taken = core::mem::take(&mut *quits);
        HAS_QUITS.store(false, Ordering::Release);
        taken
    };
    for quit in dropped_quits {
        stays(quit.id);
    }
    crate::kprintln!("[session] {} for {origin:?}", goal.verb());
    Ok(())
}

/// `panel`: a number from [`super::panels`].
pub fn cancel(panel: u64) {
    if panel & (SILENT | ONE_OF) == SILENT {
        live_window::decide_silent(panel & !SILENT);
        return;
    }
    if panel != SESSION {
        let mut quits = QUITS.lock();
        quits.retain(|quit| quit.id != panel);
        if quits.is_empty() {
            HAS_QUITS.store(false, Ordering::Release);
        }
        drop(quits);
        stays(panel);
        return;
    }
    let mut steps = core::mem::take(&mut *STEPS_SCRATCH.lock());
    STATE.lock().cancel_into(&mut steps);
    run(&steps);
    steps.clear();
    *STEPS_SCRATCH.lock() = steps;
    leave();
}

pub fn anyway(panel: u64) {
    if panel & (SILENT | ONE_OF) == SILENT {
        end_silent(panel & !SILENT);
        return;
    }
    if panel == SESSION {
        STATE.lock().anyway(now_nanos());
    } else if let Some(quit) = QUITS.lock().iter_mut().find(|quit| quit.id == panel) {
        quit.end.anyway(now_nanos());
    }
}

fn end_silent(surface: u64) {
    let Some((why, app)) = live_window::decide_silent(surface) else {
        return;
    };
    end_program(surface, None, app.filter(|_| why == Why::Start));
    if let Some(quit) = QUITS.lock().iter_mut().find(|quit| quit.id == surface) {
        quit.force = true;
    }
}

/// Works on the end of the session. Returns the goal when nothing holds the computer any more. `rests_ns`: the time
/// since the last input of a person.
pub fn poll(rests_ns: u64) -> Option<Goal> {
    if !is_active() {
        return None;
    }
    if !SAVES_DISKS.load(Ordering::Acquire) {
        crate::kept_cards::wake_all();
    }
    let programs = programs(true);
    let disks = if SAVES_DISKS.load(Ordering::Acquire) {
        match storage_bridge::poll_last_eject() {
            // The last pictures, settings, and kernel updates go to the FAT volumes.
            Disks::Clean
                if crate::vr_captures::is_saving()
                    || crate::fat32::is_saving()
                    || crate::boot_slots::is_busy() =>
            {
                Disks::Saving
            }
            disks => disks,
        }
    } else {
        Disks::InUse
    };
    let now = now_nanos();
    let mut steps = core::mem::take(&mut *STEPS_SCRATCH.lock());
    {
        let mut state = STATE.lock();
        state.used(now.saturating_sub(rests_ns));
        state.update_into(now, &programs, disks, &mut steps);
    }
    run(&steps);
    steps.clear();
    *STEPS_SCRATCH.lock() = steps;
    leave();
    let answered = now_nanos() >= BEGAN_NS.load(Ordering::Acquire) + ANSWER_NS;
    FINISH.lock().take_if(|_| answered)
}

fn leave() {
    if STATE.lock().is_active() || !ACTIVE.swap(false, Ordering::AcqRel) {
        return;
    }
    SAVES_DISKS.store(false, Ordering::Release);
    crate::kept_cards::forget_woken();
    storage_bridge::forget_last_eject();
    let mut state = STATE.lock();
    if let Some(message) = state.take_message() {
        zygote_bridge::set_notice(message);
    }
    if !matches!(state.outcome(), Outcome::None) {
        crate::card_test::forget();
    }
    if let Outcome::OutOfTime(names) = state.outcome() {
        crate::kprintln!("[session] no restart. Still open: {}", names.join(", "));
    }
}

pub(super) fn run(steps: &[Step]) {
    for &step in steps {
        crate::kprintln!("[session] {step:?}");
        match step {
            Step::Ask(id) | Step::Save(id) | Step::Write(id) | Step::End(id) => {
                crate::svm_smp::set_ending(id, true);
            }
            Step::GoOn(id) => crate::svm_smp::set_ending(id, false),
            _ => {}
        }
        match step {
            Step::Ask(WINDOWS) => {
                svm_uefi::request_graceful_shutdown();
            }
            Step::Ask(id) => with_guest(id, live_window::ask_to_close),
            // A program shows its own question. The person answers it there.
            Step::GoOn(_) => {}
            Step::Show(id) => *SHOW.lock() = Some(id),
            Step::Save(id) => {
                crate::home_mark::save(id, true);
            }
            Step::Write(WINDOWS) => stop(WINDOWS),
            Step::Write(id) => with_guest(id, |guest| {
                // A silent group had no order to end yet.
                if !zygote_bridge::end_programs(guest) && !zygote_bridge::request_shutdown(guest) {
                    crate::home_mark::write_files(id);
                }
            }),
            Step::End(WINDOWS) => stop(WINDOWS),
            Step::End(id) => with_guest(id, |guest| {
                if !zygote_bridge::request_shutdown(guest) && !live_window::end_display(guest) {
                    tools::close_guest(guest.instance, true);
                }
            }),
            Step::Stop(id) => stop(id),
            Step::Eject => {
                tools::stop_background_guests();
                svm_uefi::windows_base::stop();
                SAVES_DISKS.store(true, Ordering::Release);
                storage_bridge::begin_last_eject();
            }
            Step::DropCopies => {
                crate::vm_snapshot_store::save::abandon();
                crate::prepare::abandon();
            }
            Step::Finish(goal) => *FINISH.lock() = Some(goal),
        }
    }
}

fn with_guest(id: u64, act: impl FnOnce(Binding)) {
    if let Some(guest) = live_window::running()
        .into_iter()
        .find(|guest| guest.id.surface == id)
    {
        act(guest.id);
    }
}

fn stop(id: u64) {
    match id {
        COMPILER => tools::stop_build(),
        WINDOWS => {
            svm_uefi::request_stop();
        }
        FILES => file_ops::stop_all(),
        // Its wait has a limit of its own.
        SHADERS => {}
        id if id & INSTALL != 0 => {
            if let Err(why) = app_installer::cancel_install(id & !INSTALL) {
                crate::kprintln!("[session] {why}");
            }
        }
        id if id & KEPT != 0 => {
            let cards = crate::gpu_bridge::parking::parked();
            for card in cards.iter().filter(|card| KEPT | card.since_ns == id) {
                crate::gpu_bridge::parking::end(&card.program);
            }
        }
        id => {
            if let Some(guest) = live_window::running()
                .iter()
                .find(|guest| guest.id.surface == id)
            {
                tools::close_guest(guest.id.instance, guest.app);
            }
        }
    }
}

/// The answer to `GET /reboot`.
pub fn status_json() -> String {
    let mut out = String::with_capacity(256);
    STATE.lock().write_status_json_into(now_nanos(), &mut out);
    out
}

fn open_program_names() -> Vec<String> {
    let open = programs(true);
    let mut names = Vec::with_capacity(open.len());
    for program in open {
        names.push(program.name);
    }
    names
}

/// Works on `POST /reboot` and `POST /poweroff` and returns the answer. Nobody sits at the computer, so
/// the request ends without a restart when a program stays open.
pub fn remote(wish: RemoteEnd) -> String {
    let (goal, names, begun) = match wish {
        RemoteEnd::Cancel => {
            cancel(SESSION);
            return status_json();
        }
        RemoteEnd::Begin(goal) => {
            let names = open_program_names();
            (goal, names, request(goal, Origin::Remote))
        }
        RemoteEnd::TestCard(test) => {
            let names = open_program_names();
            (
                Goal::Restart { entry: None },
                names,
                crate::card_test::ask(test),
            )
        }
    };
    match begun {
        Ok(()) => remote_answer(goal, names),
        Err(why) => {
            let mut out = String::with_capacity(32 + why.len());
            write_session_error_json_into(&mut out, why);
            out
        }
    }
}

/// `names`: the programs that end first. `GET /reboot` tells how it goes.
pub fn remote_answer(goal: Goal, names: Vec<String>) -> String {
    let cap = 64 + names.iter().map(|n| n.len() + 4).sum::<usize>();
    let mut out = String::with_capacity(cap);
    write_session_remote_answer_json_into(
        &mut out,
        goal,
        names.is_empty(),
        names.iter().map(String::as_str),
    );
    out
}
