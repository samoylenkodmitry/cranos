//! One stored Windows for all Windows programs (#415 point 102).
//!
//! After the start of CranOS a Windows starts once and shows nothing. CranOS stores it when its agent is
//! ready and Windows is quiet, see [`super::stored`]. Programs open in a container that goes on from this
//! copy, so no program waits for a start of Windows. A click before that waits until the copy is there. This
//! early copy still has work of the start before it, and each container repeats this work. So CranOS prepares
//! Windows again when no Windows program is open. The new copy takes the place of the early one. A click ends
//! this second preparation and opens from the early copy.
//!
//! CranOS prepares Windows in the same way after the person changed its number of processors. The copy with the old
//! number stays in use until the new one is complete.
//!
//! The quiet copy also goes to the disk, see [`super::stored::disk`]. After the next power-on CranOS reads it
//! from there, and no Windows starts.

use super::*;
use crate::store_key::{self, Kind};
use cranos_runtime::kernel_cfg_winbase_hotpath::{
    format_too_few_cores_reason, format_windows_ended_before_ready,
};
use cranos_runtime::kernel_pass3_svm_uefi_hw_hotpath::is_normal_uefi_shutdown_reason;

type Load = Pin<Box<dyn Future<Output = Result<(), Missing>> + Send>>;

const LOOK_NS: u64 = 250_000_000;
/// The desktop and the programs of a person start first.
const FIRST_NS: u64 = 20_000_000_000;
/// A failed preparation starts again after this time, or at once after a click.
const AGAIN_NS: u64 = 600_000_000_000;
const STOP_LOOK_NS: u64 = 10_000_000;
/// A container without a window and without a waiting program ends after this time.
const EMPTY_NS: u64 = 60_000_000_000;
pub(super) const STANDS_STILL: &str = "Windows stands still";

struct Base {
    next_look_ns: u64,
    next_try_ns: u64,
    /// The container for the programs that wait in the queue of the agent.
    wanted: Option<UefiVmLaunchConfig>,
    /// The last container. An early copy came from its Windows.
    last: Option<UefiVmLaunchConfig>,
    ended: Option<(Role, Result<(), String>)>,
    /// The copy did not fit the wanted container, for example after a change of its disk.
    refused: bool,
    /// The last preparation stood still.
    stood_still: bool,
    /// The disk had its turn, and it gave no copy. CranOS prepares Windows now.
    disk_asked: bool,
    next_load_ns: u64,
    empty_since_ns: Option<u64>,
    /// The number of processors of the last preparation.
    prepared_for: usize,
    /// How this preparation ended.
    last_end: String,
    /// `(wanted, guest_aps)` pair already logged for fewer processors than chosen.
    too_few_key: Option<(usize, usize)>,
    /// Why Windows programs cannot open.
    problem: String,
}

static BASE: SpinMutex<Base> = SpinMutex::new(Base {
    next_look_ns: 0,
    next_try_ns: 0,
    wanted: None,
    last: None,
    ended: None,
    refused: false,
    stood_still: false,
    disk_asked: false,
    next_load_ns: 0,
    empty_since_ns: None,
    prepared_for: 0,
    last_end: String::new(),
    too_few_key: None,
    problem: String::new(),
});

/// The copy on its way from the disk.
static LOAD: SpinMutex<Option<Load>> = SpinMutex::new(None);

pub(super) fn is_loading() -> bool {
    LOAD.lock().is_some()
}

/// What a person can know about the Windows of all programs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum State {
    Nothing,
    Prepares,
    Ready,
    Failed(String),
}

impl State {
    pub fn name(&self) -> &str {
        match self {
            Self::Nothing => "nothing",
            Self::Prepares => "prepares",
            Self::Ready => "ready",
            Self::Failed(why) => why,
        }
    }
}

pub fn state() -> State {
    if stored::is_there() {
        return State::Ready;
    }
    if is_preparing() || is_loading() {
        return State::Prepares;
    }
    match &BASE.lock().problem {
        why if why.is_empty() => State::Nothing,
        why => State::Failed(why.clone()),
    }
}

/// Borrows the last preparation end string without allocating when read directly.
#[inline]
pub(super) fn with_last_end<R>(f: impl FnOnce(&str) -> R) -> R {
    f(&BASE.lock().last_end)
}

/// Names the container for the programs in the queue of the agent. The running container takes them, or
/// this one opens. A person clicked, so nobody waits for the next try. The caller puts the program into
/// the queue.
pub fn open(container: UefiVmLaunchConfig) -> Result<(), &'static str> {
    let mut base = BASE.lock();
    // The answer of an earlier guest belongs to the programs that waited for it, not to this click.
    base.take_end(cpu::now_nanos());
    match (
        base.wanted.as_ref().and_then(|cfg| cfg.backing_override.as_ref()),
        container.backing_override.as_ref(),
    ) {
        (Some(waiting), Some(new)) => {
            cranos_runtime::win_lifecycle::check_running_windows_reuse(Some(waiting), new)?;
        }
        _ => {
            base.last = Some(container.clone());
            base.wanted = Some(container);
        }
    }
    // The next try gives its own answer.
    base.problem.clear();
    base.next_look_ns = 0;
    base.next_try_ns = 0;
    Ok(())
}

/// The computer goes off, or a person stops the work.
pub fn stop() {
    if is_preparing() {
        request_stop();
    }
}

pub(super) fn ended(role: Role, result: Result<(), String>) {
    BASE.lock().ended = Some((role, result));
}

/// Goes on with the copy from the disk.
fn step_load() {
    // The load looks at the programs that wait and at the memory, so it runs without a lock.
    let Some(mut load) = LOAD.lock().take() else { return };
    let Poll::Ready(result) = load.as_mut().poll(&mut Context::from_waker(Waker::noop())) else {
        *LOAD.lock() = Some(load);
        return;
    };
    let mut base = BASE.lock();
    base.next_look_ns = 0;
    let Err(why) = result else { return };
    kprintln!("[windows-base] no Windows from the disk: {}", why.text());
    match why {
        // The next copy takes the place of a useless one.
        Missing::NoCopy | Missing::Useless(_) | Missing::Unfit => {}
        // The copy on the disk is good. Nobody waits, so it can come later.
        Missing::NotNow(_) if base.wanted.is_none() => {
            base.disk_asked = false;
            base.next_load_ns = cpu::now_nanos() + EMPTY_NS;
        }
        Missing::NotNow(_) => {}
    }
}

pub fn poll() {
    step_load();
    if is_loading() {
        return;
    }
    let now = cpu::now_nanos();
    let mut base = BASE.lock();
    if now < base.next_look_ns {
        return;
    }
    base.next_look_ns = now + LOOK_NS;
    if base.next_try_ns == 0 && base.wanted.is_none() {
        base.next_try_ns = now + FIRST_NS;
    }
    stored::disk::save();
    stored::disk::save_pages();
    if stored::is_there() {
        base.disk_asked = false;
        // A program can need the memory of the copy. Its start comes before the next load.
        base.next_load_ns = now + FIRST_NS;
    }
    let (wanted, guest_aps, count) = processors::poll_core_policy();
    let next_key = (count != wanted).then_some((wanted, guest_aps));
    if base.too_few_key != next_key {
        if let Some(why) = format_too_few_cores_reason(wanted, guest_aps) {
            kprintln!("[windows-base] {why}");
        }
        base.too_few_key = next_key;
    }
    if is_running() {
        let role = *UEFI_ROLE.lock();
        let ends = || crate::win_agent_host::is_waited_for() || base.prepared_for != count;
        if role == Role::Programs {
            base.end_when_empty(now);
        } else if role == Role::Preparation && stored::is_there() && ends() {
            // The program opens from the copy that is there, or the person changed the number of processors again.
            request_stop();
            base.next_look_ns = now + STOP_LOOK_NS;
        }
        return;
    }
    base.take_end(now);
    if crate::session_end::may_start().is_err() {
        return;
    }
    match (crate::win_agent_host::is_waited_for(), &base.wanted) {
        (true, None) => crate::win_agent_host::drop_waiting("no Windows 11 VM is currently running"),
        (false, Some(_)) => base.wanted = None,
        _ => {}
    }
    if !stored::is_there() && !base.disk_asked && stored::disk::waits_for_key() {
        // The start of another Windows would take longer than the password.
        if store_key::state() == store_key::State::Locked && base.wanted.take().is_some() {
            crate::win_agent_host::drop_waiting(cranos_runtime::user_message::MEMORY_LOCKED);
        }
        return;
    }
    if !stored::is_there() && !base.disk_asked && store_key::can_save(Kind::Systems) {
        // The programs of the person come first after a power-on.
        if base.wanted.is_none() && (now < base.next_load_ns || !crate::vm_snapshot_store::prefetch_is_done()) {
            return;
        }
        let candidate = base
            .wanted
            .as_ref()
            .or(base.last.as_ref())
            .map(preparation)
            .or_else(|| crate::app_registry::first_windows_container().map(into_preparation));
        match candidate {
            Some(prep) => {
                base.disk_asked = true;
                *LOAD.lock() = Some(Box::pin(stored::disk::load(prep)));
            }
            None => base.next_load_ns = now + FIRST_NS,
        }
        return;
    }
    let next = match &base.wanted {
        Some(container) if stored::is_there() => container.clone(),
        Some(container) => preparation(container),
        None if stored::is_current(count) || now < base.next_try_ns => return,
        None => match base
            .last
            .as_ref()
            .filter(|_| stored::is_there())
            .map(preparation)
            .or_else(|| crate::app_registry::first_windows_container().map(into_preparation))
        {
            Some(prep) => prep,
            None => {
                base.next_try_ns = now + FIRST_NS;
                return;
            }
        },
    };
    let role = next.role;
    if role == Role::Preparation {
        base.prepared_for = count;
    }
    drop(base);
    if let Err(why) = spawn_background(next) {
        ended(role, Err(why));
    }
}

/// The same Windows before it has a program. It has the network card of the container and reaches only
/// CranOS, so the copy holds no open connection.
fn into_preparation(mut container: UefiVmLaunchConfig) -> UefiVmLaunchConfig {
    container.role = Role::Preparation;
    container.network = GuestNetwork::AgentOnly;
    container.open_window = false;
    container.title = None;
    container
}

fn preparation(container: &UefiVmLaunchConfig) -> UefiVmLaunchConfig {
    into_preparation(container.clone())
}

/// The desktop has messages of its own for these errors of the disk layer.
const DISK_ERRORS: [&str; 4] = ["cow_overlay_full", "host_memory_low", "alloc_failed", "cow_write_failed"];

fn error_of_last_guest() -> Option<String> {
    let st = UEFI_STATUS.lock();
    (!is_normal_uefi_shutdown_reason(&st.shutdown_reason)).then(|| st.shutdown_reason.clone())
}

impl Base {
    fn take_end(&mut self, now: u64) {
        if let Some((role, result)) = self.ended.take() {
            self.after(role, result, now);
        }
    }

    fn after(&mut self, role: Role, result: Result<(), String>, now: u64) {
        self.empty_since_ns = None;
        // The programs wait for one more start. A second one that stands still is a fault.
        let still = role == Role::Preparation && result.is_ok() && UEFI_STATUS.lock().shutdown_reason == STANDS_STILL;
        let again = still && !self.stood_still && !stored::is_there();
        self.stood_still = again;
        if again {
            kprintln!("[windows-base] Windows stood still, CranOS starts it again");
            self.next_try_ns = now;
            return;
        }
        let why = match (role, result) {
            (Role::Preparation, result) if stored::is_there() => {
                // Without a better copy the early one stays, so a person hears nothing about it.
                let end = result.err().unwrap_or_else(|| UEFI_STATUS.lock().shutdown_reason.clone());
                let kind = if stored::is_quiet() { "quiet" } else { "early" };
                let count = stored::processors().unwrap_or_default();
                kprintln!("[windows-base] the stored Windows is {kind} with {count} processors, the preparation ended: {end}");
                self.problem.clear();
                let soon = end == "stored" || self.prepared_for != processors::poll_core_policy().2;
                self.next_try_ns = now + if soon { FIRST_NS } else { AGAIN_NS };
                self.last_end = end;
                return;
            }
            (Role::Programs, Ok(())) => {
                self.refused = false;
                self.next_try_ns = now + FIRST_NS;
                // A program can wait already, because its click came near the end of the container.
                let Some(why) = error_of_last_guest() else { return };
                kprintln!("[windows-base] the container ended: {why}");
                // The next container could end in the same way, so CranOS waits for the next click.
                if crate::win_agent_host::is_waited_for() {
                    let msg = format_windows_ended_before_ready(&why);
                    crate::win_agent_host::drop_waiting(&msg);
                } else if !DISK_ERRORS.contains(&why.as_str()) {
                    *UEFI_PENDING_TOAST_ERR.lock() = Some(String::from(cranos_runtime::user_message::WINDOWS_ENDED));
                }
                return;
            }
            // The programs wait for a new copy. A second refusal in a row is a fault.
            (Role::Programs, Err(why)) if why.starts_with(NO_COPY) && !self.refused => {
                kprintln!("[windows-base] {why}");
                stored::forget();
                self.refused = true;
                return;
            }
            (_, Err(why)) => why,
            (Role::Preparation, Ok(())) => {
                let st = UEFI_STATUS.lock();
                let words = [&st.stop_error, &st.last_error, &st.shutdown_reason];
                let why = words.into_iter().find(|why| !why.is_empty()).map_or("", String::as_str);
                format_windows_ended_before_ready(why)
            }
            _ => return,
        };
        kprintln!("[windows-base] {why}");
        self.refused = false;
        self.wanted = None;
        self.next_try_ns = now + AGAIN_NS;
        crate::win_agent_host::drop_waiting(&why);
        self.problem = why;
    }

    /// The changes of a container live as long as the container. Its last program is closed, so nobody
    /// needs them.
    fn end_when_empty(&mut self, now: u64) {
        if crate::win_agent_host::has_work() {
            self.empty_since_ns = None;
            return;
        }
        if now - *self.empty_since_ns.get_or_insert(now) > EMPTY_NS {
            kprintln!("[windows-base] the last program is closed");
            request_stop();
        }
    }
}
