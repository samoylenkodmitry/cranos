use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::session_end::{
    Disks, Goal, Origin, Program, ProgramRef, SessionEnd, Step, Way,
};
use cranos_runtime::surface::Binding;

use crate::cpu::now_nanos;
use crate::{live_window, tools, zygote_bridge};

use super::lifecycle::{cancel, run};
use super::memory::start_fresh;
use super::programs::programs;
use super::state::{
    FRESH, HAS_QUITS, ONE_OF, QUIT_STEPS_SCRATCH, QUITS, Quit, SHOW, STEPS_SCRATCH, WINDOWS,
    is_active, stays,
};

/// Ends one program in the ordinary way. It can show a question and stay. CranOS deletes its kept
/// memory, so the next start is fresh.
pub fn quit(surface: u64) {
    end_program(surface, None, None);
}

/// Ends the running UEFI / Windows guest via ACPI power button (when ready) or the Force Quit panel.
pub fn quit_windows() {
    end_program(WINDOWS, None, None);
}

/// Quits one program of a guest. The other programs of this guest go on.
pub fn quit_one_of(guest: Binding, launch: u32) {
    let id = ONE_OF | guest.surface << 32 | u64::from(launch);
    end_program(id, Some((guest, launch)), None);
}

/// Quits a program. Then it starts again. See [`super::start_fresh`].
pub fn relaunch(surface: u64, app: usize) {
    end_program(surface, None, Some(app));
}

/// Starts a program after the end of a run that a person has quit. Returns false for a run without a Quit.
pub fn start_after_quit(surface: u64, app: usize) -> bool {
    let mut quits = QUITS.lock();
    let quit = quits.iter_mut().find(|quit| quit.id == surface);
    quit.map(|quit| quit.relaunch = Some(app)).is_some()
}

pub(super) fn end_program(id: u64, one_of: Option<(Binding, u32)>, relaunch: Option<usize>) {
    // The end of the session already asks each program.
    if is_active() {
        return;
    }
    let mut quits = QUITS.lock();
    if let Some(quit) = quits.iter_mut().find(|quit| quit.id == id) {
        quit.relaunch = relaunch;
        return;
    }
    let mut end = SessionEnd::new();
    if end.request(Goal::Quit, Origin::Person, now_nanos()).is_ok() {
        quits.push(Quit {
            id,
            one_of,
            end,
            relaunch,
            force: false,
        });
        HAS_QUITS.store(true, Ordering::Release);
        if one_of.is_none() && id != WINDOWS {
            FRESH.lock().push(id);
        }
    }
}

/// Returns true when the person ends this guest, or this launch in it.
pub fn is_wanted(guest: Binding, launch: Option<u32>) -> bool {
    is_active()
        || (HAS_QUITS.load(Ordering::Acquire)
            && QUITS.lock().iter().any(|quit| match quit.one_of {
                Some(one) => Some(one) == launch.map(|launch| (guest, launch)),
                None => quit.id == guest.surface,
            }))
}

pub fn poll_quits() {
    if !HAS_QUITS.load(Ordering::Acquire) {
        return;
    }
    if QUITS.lock().is_empty() {
        HAS_QUITS.store(false, Ordering::Release);
        return;
    }
    let running = programs(false);
    let mut steps = core::mem::take(&mut *STEPS_SCRATCH.lock());
    let mut quit_steps = core::mem::take(&mut *QUIT_STEPS_SCRATCH.lock());
    let (mut ends_of_one, mut starts) = (Vec::new(), Vec::new());
    let mut matched_refs: Vec<ProgramRef<'_>> = Vec::new();
    QUITS.lock().retain_mut(|quit| {
        let now = now_nanos();
        match quit.one_of {
            Some((guest, launch)) => {
                if let Some(one) = one_of(quit.id, guest, launch) {
                    let single = [ProgramRef::from(&one)];
                    quit.end
                        .update_refs_into(now, &single, &Disks::Clean, &mut quit_steps);
                } else {
                    quit.end
                        .update_refs_into(now, &[], &Disks::Clean, &mut quit_steps);
                }
            }
            None => {
                matched_refs.clear();
                let mut first_match: Option<ProgramRef<'_>> = None;
                for p in &running {
                    if p.id == quit.id {
                        if first_match.is_none() && matched_refs.is_empty() {
                            first_match = Some(ProgramRef::from(p));
                        } else {
                            if let Some(prev) = first_match.take() {
                                matched_refs.push(prev);
                            }
                            matched_refs.push(ProgramRef::from(p));
                        }
                    }
                }
                if let Some(single) = first_match {
                    let one = [single];
                    quit.end
                        .update_refs_into(now, &one, &Disks::Clean, &mut quit_steps);
                } else {
                    quit.end
                        .update_refs_into(now, &matched_refs, &Disks::Clean, &mut quit_steps);
                }
            }
        }
        if core::mem::take(&mut quit.force) {
            quit.end.anyway(now_nanos());
        }
        let ended = quit_steps.contains(&Step::Finish(Goal::Quit));
        quit_steps.retain(|step| *step != Step::Finish(Goal::Quit));
        match quit.one_of {
            Some((guest, launch)) => {
                ends_of_one.extend(quit_steps.drain(..).map(|step| (guest, launch, step)));
            }
            None => steps.append(&mut quit_steps),
        }
        if ended {
            starts.extend(quit.relaunch);
        } else if !quit.end.is_active() {
            stays(quit.id);
        }
        !ended && quit.end.is_active()
    });
    if QUITS.lock().is_empty() {
        HAS_QUITS.store(false, Ordering::Release);
    }
    run(&steps);
    steps.clear();
    *STEPS_SCRATCH.lock() = steps;
    quit_steps.clear();
    *QUIT_STEPS_SCRATCH.lock() = quit_steps;
    for (guest, launch, step) in ends_of_one {
        end_one_of(guest, launch, step);
    }
    for app in starts {
        if let Some(text) = tools::start_error(Some(app), &start_fresh(app)) {
            zygote_bridge::set_notice(text);
        }
    }
}

fn one_of(id: u64, guest: Binding, launch: u32) -> Option<Program> {
    let own = |program: &(u32, String, Option<usize>)| program.0 == launch;
    let (_, name, _) = zygote_bridge::programs_of(&live_window::catalog(), guest)
        .into_iter()
        .find(own)?;
    let open = live_window::v2_launch_ids_for_binding(guest).contains(&launch);
    let picture = Some(live_window::program_picture(guest, launch));
    Some(Program {
        id,
        name,
        way: Way::Request,
        alive_ns: now_nanos(),
        open,
        ignores_end: false,
        picture,
    })
}

fn end_one_of(guest: Binding, launch: u32, step: Step) {
    crate::kprintln!("[session] launch {launch}: {step:?}");
    match step {
        Step::Ask(_) => live_window::ask_program_to_close(guest, launch),
        // The supervisor of the guest uses force when the program does not end.
        Step::End(_) | Step::Write(_) => {
            let left = zygote_bridge::programs_of(&live_window::catalog(), guest);
            let is_last = left.iter().any(|program| program.0 == launch) && left.len() == 1;
            if is_last {
                run(&[Step::End(guest.surface)]);
            } else {
                zygote_bridge::end_launch(guest, launch);
            }
        }
        // The supervisor does nothing, so the whole guest hangs. The person decides about it.
        Step::Stop(id) => {
            cancel(id);
            quit(guest.surface);
        }
        Step::Show(id) => *SHOW.lock() = Some(id),
        _ => {}
    }
}
