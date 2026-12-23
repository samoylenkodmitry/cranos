//! Carries out [`cranos_runtime::session_end`]: finds the programs that run, asks them to end, ejects
//! the volumes and restarts the computer or turns it off. It also quits one program.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cranos_runtime::session_end::{
    Disks, Goal, Origin, Outcome, Program, SessionEnd, Step, View, Way,
};
use cranos_runtime::surface::Binding;

use crate::cpu::now_nanos;
use crate::live_window::{self, Running};
use crate::net::RemoteEnd;
use crate::sync::SpinMutex;
use crate::{app_installer, storage_bridge, svm_uefi, tools, zygote_bridge};

static STATE: SpinMutex<SessionEnd> = SpinMutex::new(SessionEnd::new());
/// Copies of the state for a caller that holds other locks.
static ACTIVE: AtomicBool = AtomicBool::new(false);
static SAVES_DISKS: AtomicBool = AtomicBool::new(false);
static BEGAN_NS: AtomicU64 = AtomicU64::new(0);
static FINISH: SpinMutex<Option<Goal>> = SpinMutex::new(None);
/// The programs that a person quits, with the numbers of their surfaces.
static QUITS: SpinMutex<Vec<(u64, SessionEnd)>> = SpinMutex::new(Vec::new());
/// The surfaces of the programs that start fresh the next time.
static FRESH: SpinMutex<Vec<u64>> = SpinMutex::new(Vec::new());

/// The answer to a remote caller leaves the computer before the network stops.
const ANSWER_NS: u64 = 300_000_000;
const READ_NS: u64 = 5_000_000_000;

/// The surface of a guest is the number of its program. These have no surface.
const COMPILER: u64 = u64::MAX;
const WINDOWS: u64 = u64::MAX - 1;
const INSTALL: u64 = 1 << 63;
/// The number of the panel for the whole session. No surface has it.
pub const SESSION: u64 = 0;

/// Refuses a new program during a restart.
pub fn may_start() -> Result<(), &'static str> {
    if ACTIVE.load(Ordering::Acquire) {
        return Err("The computer restarts or shuts down. Cancel this first.");
    }
    Ok(())
}

/// Refuses to mount the volumes again after the last eject.
pub fn may_use_disks() -> Result<(), &'static str> {
    if SAVES_DISKS.load(Ordering::Acquire) {
        return Err("The computer restarts or shuts down. The disks are not in use any more.");
    }
    Ok(())
}

pub fn is_active() -> bool {
    ACTIVE.load(Ordering::Acquire)
}

/// Returns true when the person had time to read the names on the panel. A fast third press of a key
/// must not end a program by force.
pub fn panel_was_read() -> bool {
    now_nanos() >= BEGAN_NS.load(Ordering::Acquire) + READ_NS
}

/// The panels with their numbers. A program has the number of its surface.
pub fn panels() -> Vec<(u64, View)> {
    let now = now_nanos();
    let session = STATE.lock().view(now).map(|view| (SESSION, view));
    let quits = QUITS.lock();
    let quits = quits.iter().filter_map(|(id, end)| Some((*id, end.view(now)?)));
    session.into_iter().chain(quits).collect()
}

/// Ends one program in the ordinary way. It can show a question and stay. CranOS deletes the copy of
/// its memory, so the next start is fresh.
pub fn quit(guest: Binding) {
    let id = guest.surface;
    // The end of the session already asks each program.
    if is_active() {
        return;
    }
    let mut quits = QUITS.lock();
    if quits.iter().any(|(quit, _)| *quit == id) {
        return;
    }
    let mut end = SessionEnd::new();
    if end.request(Goal::Quit, Origin::Person, now_nanos()).is_ok() {
        quits.push((id, end));
        FRESH.lock().push(id);
    }
}

pub fn poll_quits() {
    if QUITS.lock().is_empty() {
        return;
    }
    let running = programs();
    let mut steps = Vec::new();
    QUITS.lock().retain_mut(|(id, end)| {
        let mut program: Vec<Program> = running.iter().filter(|p| p.id == *id).cloned().collect();
        for program in &mut program {
            if let Way::Snapshot { kept } = &mut program.way {
                *kept = false;
            }
        }
        let mut next = end.update(now_nanos(), program, Disks::Clean);
        let ended = next.contains(&Step::Finish(Goal::Quit));
        next.retain(|step| *step != Step::Finish(Goal::Quit));
        steps.extend(next);
        if !ended && !end.is_active() {
            stays(*id);
        }
        !ended && end.is_active()
    });
    run(steps);
}

/// The program goes on, so a later close can keep its memory again.
fn stays(id: u64) {
    FRESH.lock().retain(|fresh| *fresh != id);
}

/// Deletes the copy of a program at its end when the person has quit it.
pub struct CopyOf {
    surface: u64,
    slot: String,
}

impl CopyOf {
    pub fn new(surface: u64, slot: &str) -> Self {
        Self { surface, slot: slot.into() }
    }
}

impl Drop for CopyOf {
    fn drop(&mut self) {
        let mut fresh = FRESH.lock();
        let count = fresh.len();
        fresh.retain(|id| *id != self.surface);
        if fresh.len() == count {
            return;
        }
        drop(fresh);
        let _ = crate::vm_snapshot_host::delete_snapshot(&format!("app:{}", self.slot));
        let _ = crate::vm_snapshot_store::delete_slot(&self.slot);
    }
}

pub fn request(goal: Goal, origin: Origin) -> Result<(), &'static str> {
    let now = now_nanos();
    let mut state = STATE.lock();
    if !state.is_active() {
        BEGAN_NS.store(now, Ordering::Release);
    }
    state.request(goal, origin, now)?;
    ACTIVE.store(true, Ordering::Release);
    for (id, _) in core::mem::take(&mut *QUITS.lock()) {
        stays(id);
    }
    crate::kprintln!("[session] {} for {origin:?}", goal.verb());
    Ok(())
}

/// `panel`: a number from [`panels`].
pub fn cancel(panel: u64) {
    if panel != SESSION {
        QUITS.lock().retain(|(id, _)| *id != panel);
        stays(panel);
        return;
    }
    let steps = STATE.lock().cancel();
    run(steps);
    leave();
}

pub fn anyway(panel: u64) {
    if panel == SESSION {
        STATE.lock().anyway(now_nanos());
    } else if let Some((_, end)) = QUITS.lock().iter_mut().find(|(id, _)| *id == panel) {
        end.anyway(now_nanos());
    }
}

/// Works on the end of the session. Returns the goal when nothing holds the computer any more.
pub fn poll() -> Option<Goal> {
    if !is_active() {
        return None;
    }
    let programs = programs();
    let disks = if SAVES_DISKS.load(Ordering::Acquire) {
        storage_bridge::poll_last_eject()
    } else {
        Disks::InUse
    };
    let steps = STATE.lock().update(now_nanos(), programs, disks);
    run(steps);
    leave();
    let answered = now_nanos() >= BEGAN_NS.load(Ordering::Acquire) + ANSWER_NS;
    FINISH.lock().take_if(|_| answered)
}

/// The state forgets a request after a cancel or without an answer in time.
fn leave() {
    if STATE.lock().is_active() || !ACTIVE.swap(false, Ordering::AcqRel) {
        return;
    }
    SAVES_DISKS.store(false, Ordering::Release);
    storage_bridge::forget_last_eject();
    if let Outcome::OutOfTime(names) = STATE.lock().outcome() {
        crate::kprintln!("[session] no restart. Still open: {}", names.join(", "));
    }
}

fn run(steps: Vec<Step>) {
    for step in steps {
        crate::kprintln!("[session] {step:?}");
        match step {
            Step::Ask(WINDOWS) => {
                svm_uefi::request_graceful_shutdown();
            }
            Step::Ask(id) => with_guest(id, live_window::ask_to_close),
            // A program shows its own question. The person answers it there.
            Step::GoOn(_) => {}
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
            Step::End(id) => with_guest(id, |guest| {
                if !zygote_bridge::request_shutdown(guest) && !live_window::end_display(guest) {
                    tools::close_guest(guest.instance, true);
                }
            }),
            Step::Stop(id) => stop(id),
            Step::Eject => {
                tools::stop_background_guests();
                SAVES_DISKS.store(true, Ordering::Release);
                storage_bridge::begin_last_eject();
            }
            Step::DropCopies => crate::vm_snapshot_store::save::abandon(),
            Step::Finish(goal) => *FINISH.lock() = Some(goal),
        }
    }
}

fn with_guest(id: u64, act: impl FnOnce(Binding)) {
    if let Some(guest) = live_window::running().into_iter().find(|guest| guest.id.surface == id) {
        act(guest.id);
    }
}

fn stop(id: u64) {
    match id {
        COMPILER => tools::stop_build(),
        WINDOWS => {
            svm_uefi::request_stop();
        }
        id if id & INSTALL != 0 => {
            if let Err(why) = app_installer::cancel_install(id & !INSTALL) {
                crate::kprintln!("[session] {why}");
            }
        }
        id => {
            if let Some(guest) = live_window::running().iter().find(|guest| guest.id.surface == id) {
                tools::close_guest(guest.id.instance, guest.app);
            }
        }
    }
}

fn programs() -> Vec<Program> {
    let now = now_nanos();
    let without_window = |id, name: String, way| Program { id, name, way, alive_ns: now, open: true };
    let mut out: Vec<Program> = live_window::running()
        .into_iter()
        .filter(|guest| app_installer::builder_job_for_session(guest.id.instance) == 0)
        .map(program)
        .collect();
    if let Some(install) = app_installer::snapshot().active_install {
        let name = format!("The install of {}", install.package);
        out.push(without_window(INSTALL | install.job_id, name, Way::Nothing));
    }
    if svm_uefi::is_running() {
        out.push(without_window(WINDOWS, "Windows".into(), Way::Request));
    }
    if tools::is_building() && out.iter().all(|program| program.id != COMPILER) {
        out.push(without_window(COMPILER, "The compiler".into(), Way::Nothing));
    }
    out
}

fn program(guest: Running) -> Program {
    // A group takes a request without a list of its windows, because its supervisor ends the programs.
    let way = if !guest.app {
        Way::Nothing
    } else if guest.asks_windows || !guest.open || zygote_bridge::is_zygote_host(guest.id) {
        Way::Request
    } else {
        let copies = crate::home_mark::save_order(guest.id.surface).is_some_and(|order| order.copies());
        Way::Snapshot { kept: copies && crate::vm_snapshot_store::is_open() }
    };
    // The window of a build belongs to the compiler.
    let id = if guest.app { guest.id.surface } else { COMPILER };
    Program { id, name: guest.name, way, alive_ns: guest.alive_ns, open: guest.open }
}

/// The answer to `GET /reboot`.
pub fn status_json() -> String {
    let state = STATE.lock();
    let view = state.view(now_nanos());
    let (outcome, names) = match state.outcome() {
        Outcome::None => ("none", state.waiting_for()),
        Outcome::Cancelled => ("cancelled", Vec::new()),
        Outcome::OutOfTime(names) => ("out_of_time", names.clone()),
    };
    let lines = view.as_ref().map_or_else(Vec::new, |view| view.lines.clone());
    format!(
        "{}\n",
        serde_json::json!({
            "ok": true,
            "active": state.is_active(),
            "outcome": outcome,
            "waiting_for": names,
            "lines": lines,
        })
    )
}

/// Works on `POST /reboot` and `POST /poweroff` and returns the answer. Nobody sits at the computer, so
/// the request ends without a restart when a program stays open.
pub fn remote(wish: RemoteEnd) -> String {
    let RemoteEnd::Begin(goal) = wish else {
        cancel(SESSION);
        return status_json();
    };
    let names = programs().into_iter().map(|program| program.name).collect();
    match request(goal, Origin::Remote) {
        Ok(()) => remote_answer(goal, names),
        Err(why) => format!("{}\n", serde_json::json!({"ok": false, "error": why})),
    }
}

/// `names`: the programs that end first. `GET /reboot` tells how it goes.
pub fn remote_answer(goal: Goal, names: Vec<String>) -> String {
    let key = if goal == Goal::PowerOff { "powering_off" } else { "rebooting" };
    let mut answer = serde_json::json!({"ok": true, (key): names.is_empty()});
    if let Goal::Restart { entry: Some(id) } = goal {
        answer["boot_next"] = format!("{id:04X}").into();
    }
    if !names.is_empty() {
        answer["waiting_for"] = names.into();
        answer["status"] = "GET /reboot".into();
    }
    format!("{answer}\n")
}
