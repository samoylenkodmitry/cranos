//! Carries out [`cranos_runtime::session_end`]: finds the programs that run, asks them to end, ejects
//! the volumes and restarts the computer or turns it off. It also quits one program.

use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cranos_runtime::focus_contract::HostWindowId;
use cranos_runtime::gpu_audio_session_hotpath::{
    write_session_error_json_into, write_session_remote_answer_json_into,
};
use cranos_runtime::kernel_boot_s3_search_hotpath::{
    format_prefixed_str, write_group_container_key_into, write_install_program_name_into,
    write_service_home_path_into, write_shared_container_name_into,
};
use cranos_runtime::linux_app::Entry;
use cranos_runtime::session_end::{
    Area, Disks, Goal, Origin, Outcome, Program, ProgramRef, SessionEnd, Step, View, Way,
};
use cranos_runtime::silence::Why;
use cranos_runtime::surface::Binding;

use crate::cpu::now_nanos;
use crate::live_window::{self, Running};
use crate::net::RemoteEnd;
use crate::sync::SpinMutex;
use crate::ui::UiAction;
use crate::{app_installer, file_ops, storage_bridge, svm_uefi, tools, zygote_bridge};

static STATE: SpinMutex<SessionEnd> = SpinMutex::new(SessionEnd::new());
static ACTIVE: AtomicBool = AtomicBool::new(false);
static SAVES_DISKS: AtomicBool = AtomicBool::new(false);
static BEGAN_NS: AtomicU64 = AtomicU64::new(0);
static FINISH: SpinMutex<Option<Goal>> = SpinMutex::new(None);
static QUITS: SpinMutex<Vec<Quit>> = SpinMutex::new(Vec::new());
static HAS_QUITS: AtomicBool = AtomicBool::new(false);
static SHOW: SpinMutex<Option<u64>> = SpinMutex::new(None);
static FRESH: SpinMutex<Vec<u64>> = SpinMutex::new(Vec::new());
static STEPS_SCRATCH: SpinMutex<Vec<Step>> = SpinMutex::new(Vec::new());
static QUIT_STEPS_SCRATCH: SpinMutex<Vec<Step>> = SpinMutex::new(Vec::new());

const ANSWER_NS: u64 = 300_000_000;
const READ_NS: u64 = 5_000_000_000;

const COMPILER: u64 = u64::MAX;
const WINDOWS: u64 = u64::MAX - 1;
const FILES: u64 = u64::MAX - 2;
const SHADERS: u64 = u64::MAX - 3;
const INSTALL: u64 = 1 << 63;
const ONE_OF: u64 = 1 << 62;
const KEPT: u64 = 1 << 61;
const SILENT: u64 = 1 << 60;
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

/// The number of the programs that still hold a restart or a shutdown.
pub fn open_programs() -> usize {
    STATE.lock().waiting_names().count()
}

/// A restart or a shutdown, without the ends of single programs.
pub fn session_view() -> Option<View> {
    STATE.lock().view(now_nanos())
}

/// The panels with their numbers. A guest has the number of its surface.
pub fn panels() -> Vec<(u64, View)> {
    let now = now_nanos();
    let mut out = Vec::with_capacity(4);
    if let Some(view) = STATE.lock().view(now) {
        out.push((SESSION, view));
    }
    if HAS_QUITS.load(Ordering::Acquire) {
        let quits = QUITS.lock();
        for quit in quits.iter() {
            if let Some(view) = quit.end.view(now) {
                out.push((quit.id, view));
            }
        }
    }
    for (surface, view) in live_window::silent_programs() {
        out.push((SILENT | surface, view));
    }
    out
}

/// Brings the next program of a panel to the front that waits for the person.
pub fn show(panel: u64) {
    let next = if panel == SESSION {
        STATE.lock().show_next()
    } else {
        let mut quits = QUITS.lock();
        quits
            .iter_mut()
            .find(|quit| quit.id == panel)
            .and_then(|quit| quit.end.show_next())
    };
    if next.is_some() {
        *SHOW.lock() = next;
    }
}

/// The action that brings a program with a question to the front.
pub fn take_show() -> Option<UiAction> {
    let id = SHOW.lock().take()?;
    let (binding, window) = window_of(id)?;
    let launch = QUITS
        .lock()
        .iter()
        .find(|quit| quit.id == id)
        .and_then(|quit| quit.one_of)
        .map(|(_, launch)| launch);
    Some(window.map_or(
        UiAction::ShowGuest {
            binding,
            launch,
            dock: false,
        },
        UiAction::FocusV2Window,
    ))
}

fn window_of(id: u64) -> Option<(Binding, Option<HostWindowId>)> {
    if id == WINDOWS {
        let (guest, _, _) = live_window::fixed_mode_guest()?;
        return Some((guest, live_window::front_window(guest, None)));
    }
    let one_of = QUITS
        .lock()
        .iter()
        .find(|quit| quit.id == id)
        .and_then(|quit| quit.one_of);
    let (guest, launch) = match one_of {
        Some((guest, launch)) => (guest, Some(launch)),
        None => (
            live_window::running()
                .into_iter()
                .find(|guest| guest.id.surface == id)?
                .id,
            None,
        ),
    };
    Some((guest, live_window::front_window(guest, launch)))
}

/// The place of the window with the question. `common`: the place of the common window.
pub fn question_place(common: Option<Area>) -> Option<Area> {
    let front = STATE.lock().front();
    let front = front.or_else(|| QUITS.lock().iter().find_map(|quit| quit.end.front()))?;
    let Some(window) = window_of(front)?.1 else {
        return common;
    };
    live_window::window_place(window).map(|[x, y, w, h]| Area { x, y, w, h })
}

struct Quit {
    id: u64,
    one_of: Option<(Binding, u32)>,
    end: SessionEnd,
    relaunch: Option<usize>,
    force: bool,
}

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

/// Quits a program. Then it starts again. See [`start_fresh`].
pub fn relaunch(surface: u64, app: usize) {
    end_program(surface, None, Some(app));
}

/// Starts a program after the end of a run that a person has quit. Returns false for a run without a Quit.
pub fn start_after_quit(surface: u64, app: usize) -> bool {
    let mut quits = QUITS.lock();
    let quit = quits.iter_mut().find(|quit| quit.id == surface);
    quit.map(|quit| quit.relaunch = Some(app)).is_some()
}

fn end_program(id: u64, one_of: Option<(Binding, u32)>, relaunch: Option<usize>) {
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

/// Starts a program that does not run without its kept memory. Returns the answer of
/// [`tools::start_guest`].
pub fn start_fresh(app: usize) -> String {
    if let Some(entry) = live_window::catalog().get(app) {
        let name = memory_name(entry);
        crate::prepare::start_fresh(entry);
        delete_memory(&name);
    }
    tools::start_guest(Some(app), false)
}

/// The name of the kept memory of a program. Programs with one home have one guest and one name.
pub fn memory_name(entry: &Entry) -> String {
    if crate::app_registry::shares_home(entry)
        && let Some(host) = entry.group_host()
    {
        return own_name(&host);
    }
    own_name(entry)
}

/// The name of the prepared memory for the next Temporary start.
pub fn temporary_name(entry: &Entry) -> String {
    cranos_runtime::vm_snapshot::temporary_slot(&cranos_runtime::system_config::container_key(entry))
}

/// All names that a copy of this program can have: alone, with the other programs of its home and for a Temporary
/// start. The profiles and the catalog do not change at the same moment.
pub fn memory_names(entry: &Entry) -> impl Iterator<Item = String> + use<> {
    let host = entry.group_host().filter(|host| host.home_dir.is_some());
    let temporary = entry.has_persistent_home().then(|| temporary_name(entry));
    [Some(own_name(entry)), host.map(|host| own_name(&host)), temporary]
        .into_iter()
        .flatten()
}

/// The name of one program, also when it shares its guest with others.
pub fn own_name(entry: &Entry) -> String {
    use cranos_runtime::{
        system_config::container_key, vfs_bridge::parse_host_path, vm_snapshot::app_slot,
    };
    let home = entry
        .home_dir
        .as_deref()
        .and_then(|path| parse_host_path(path).ok());
    let home = home
        .and_then(|path| path.service_path())
        .map(|(volume, path)| {
            let mut s = String::with_capacity(1 + volume.len() + path.len());
            write_service_home_path_into(&mut s, &volume, &path);
            s
        });
    let group = entry
        .share_group
        .as_deref()
        .filter(|_| entry.program() == "zygote");
    let key = match group {
        None => container_key(entry),
        Some(group) => {
            let base = container_key(entry);
            let mut s = String::with_capacity(base.len() + 1 + group.len());
            write_group_container_key_into(&mut s, &base, group);
            s
        }
    };
    app_slot(&key, home.as_deref())
}

fn forget_memory(name: &str) {
    crate::prepare::look_again();
    // A program without a home starts from its prepared copy again.
    if crate::vm_snapshot_host::is_prepared(name) {
        return;
    }
    delete_memory(name);
}

pub fn delete_memory(name: &str) {
    let snap = format_prefixed_str("app:", name);
    let _ = crate::vm_snapshot_host::delete_snapshot(&snap);
    let _ = crate::vm_snapshot_store::delete_slot(name);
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

fn stays(id: u64) {
    FRESH.lock().retain(|fresh| *fresh != id);
}

/// Deletes the kept memory of a program at its end when the person has quit it.
pub struct KeptMemory {
    surface: u64,
    name: String,
}

impl KeptMemory {
    pub fn new(surface: u64, name: &str) -> Self {
        Self {
            surface,
            name: name.into(),
        }
    }
}

impl Drop for KeptMemory {
    fn drop(&mut self) {
        let mut fresh = FRESH.lock();
        let count = fresh.len();
        fresh.retain(|id| *id != self.surface);
        if fresh.len() == count {
            return;
        }
        drop(fresh);
        forget_memory(&self.name);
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

/// `panel`: a number from [`panels`].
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

fn run(steps: &[Step]) {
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

fn programs(keeps: bool) -> Vec<Program> {
    let now = now_nanos();
    let without_window = |id, name, way| Program {
        id,
        name,
        way,
        alive_ns: now,
        open: true,
        ignores_end: false,
        picture: None,
    };
    let running = live_window::running();
    let mut out: Vec<Program> = Vec::with_capacity(running.len() + 4);
    for guest in running {
        if app_installer::builder_job_for_session(guest.id.instance) == 0 {
            out.push(program(guest, keeps));
        }
    }
    for (closed_ns, name) in crate::kept_cards::asleep() {
        out.push(without_window(KEPT | closed_ns, name, Way::Nothing));
    }
    if let Some(install) = app_installer::snapshot().active_install {
        let mut name = String::with_capacity(15 + install.package.len());
        write_install_program_name_into(&mut name, &install.package);
        out.push(without_window(INSTALL | install.job_id, name, Way::Nothing));
    }
    if svm_uefi::is_running() && !svm_uefi::is_preparing() {
        let way = if svm_uefi::accepts_graceful_shutdown() {
            Way::Request
        } else {
            Way::Nothing
        };
        let (name, picture) = live_window::fixed_mode_guest().map_or_else(
            || (String::from("Windows"), None),
            |(_, name, frames)| (name, Some(frames)),
        );
        out.push(Program {
            id: WINDOWS,
            name,
            way,
            alive_ns: now,
            open: true,
            ignores_end: false,
            picture,
        });
    }
    if file_ops::is_busy() {
        out.push(without_window(
            FILES,
            "The change in Files".into(),
            Way::Nothing,
        ));
    }
    if tools::is_building() && out.iter().all(|program| program.id != COMPILER) {
        out.push(without_window(
            COMPILER,
            "The compiler".into(),
            Way::Nothing,
        ));
    }
    // The programs that end last also leave compiled shaders.
    if out.is_empty() && is_active() && crate::compiled_shaders::is_busy() {
        out.push(without_window(SHADERS, crate::compiled_shaders::title(), Way::Nothing));
    }
    out
}

fn program(mut guest: Running, keeps: bool) -> Program {
    let wakes = crate::kept_cards::is_waking(guest.id.surface);
    guest.open |= wakes;
    let copies = || {
        crate::home_mark::can_keep_over_restart(guest.id.surface)
            && crate::vm_snapshot_store::is_open()
    };
    let way = if !guest.app || wakes || crate::svm_smp::waits_for_memory(guest.id.surface) {
        Way::Nothing
    } else if !guest.open {
        Way::Request
    } else if keeps && copies() {
        // The same as a close: the program comes back with its unsaved work, so it asks nothing.
        Way::Snapshot { kept: true }
    } else if guest.asks_windows {
        Way::Request
    } else if zygote_bridge::is_zygote_host(guest.id) {
        // Its supervisor asks each program.
        Way::Signal
    } else {
        Way::Snapshot { kept: false }
    };
    // The window of a build belongs to the compiler.
    let id = if guest.app {
        guest.id.surface
    } else {
        COMPILER
    };
    let name = shared_name(guest.id).unwrap_or(guest.name);
    let picture = guest.app.then_some(guest.picture);
    let alive_ns = if crate::svm_smp::waits_for_disk(guest.id.surface) {
        now_nanos()
    } else {
        guest.alive_ns
    };
    Program {
        id,
        name,
        way,
        alive_ns,
        open: guest.open,
        ignores_end: guest.ignores_end,
        picture,
    }
}

fn shared_name(guest: Binding) -> Option<String> {
    let mut names: Vec<String> = Vec::new();
    for (_, name, _) in zygote_bridge::programs_of(&live_window::catalog(), guest) {
        if !names.contains(&name) {
            names.push(name);
        }
    }
    if names.is_empty() {
        return None;
    }
    let cap: usize = 24 + names.iter().map(|n| n.len() + 2).sum::<usize>();
    let mut out = String::with_capacity(cap);
    write_shared_container_name_into(&mut out, &names).then_some(out)
}

/// The answer to `GET /reboot`.
pub fn status_json() -> String {
    let mut out = String::with_capacity(256);
    STATE.lock().write_status_json_into(now_nanos(), &mut out);
    out
}

/// Works on `POST /reboot` and `POST /poweroff` and returns the answer. Nobody sits at the computer, so
/// the request ends without a restart when a program stays open.
pub fn remote(wish: RemoteEnd) -> String {
    if matches!(wish, RemoteEnd::Cancel) {
        cancel(SESSION);
        return status_json();
    }
    let open = programs(true);
    let mut names = Vec::with_capacity(open.len());
    for program in open {
        names.push(program.name);
    }
    let (goal, begun) = match wish {
        RemoteEnd::Cancel => unreachable!(),
        RemoteEnd::Begin(goal) => (goal, request(goal, Origin::Remote)),
        RemoteEnd::TestCard(test) => (Goal::Restart { entry: None }, crate::card_test::ask(test)),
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
