use alloc::string::String;

use crate::cpu;
use crate::sync::SpinMutex;

use super::super::api::{GuestNetwork, Role, UefiVmLaunchConfig, is_preparing, request_stop};
use super::super::stored;
use super::disk_load::is_loading;

pub(super) const LOOK_NS: u64 = 250_000_000;
pub(super) const FIRST_NS: u64 = 20_000_000_000;
pub(super) const AGAIN_NS: u64 = 600_000_000_000;
pub(super) const STOP_LOOK_NS: u64 = 10_000_000;
pub(super) const EMPTY_NS: u64 = 60_000_000_000;
pub(in super::super) const STANDS_STILL: &str = "Windows stands still";

pub(super) struct Base {
    pub(super) next_look_ns: u64,
    pub(super) next_try_ns: u64,
    pub(super) wanted: Option<UefiVmLaunchConfig>,
    pub(super) last: Option<UefiVmLaunchConfig>,
    pub(super) ended: Option<(Role, Result<(), String>)>,
    pub(super) refused: bool,
    pub(super) stood_still: bool,
    pub(super) disk_asked: bool,
    pub(super) next_load_ns: u64,
    pub(super) empty_since_ns: Option<u64>,
    pub(super) prepared_for: usize,
    pub(super) last_end: String,
    pub(super) too_few_key: Option<(usize, usize)>,
    pub(super) problem: String,
}

pub(super) static BASE: SpinMutex<Base> = SpinMutex::new(Base {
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

#[inline]
pub(in super::super) fn with_last_end<R>(f: impl FnOnce(&str) -> R) -> R {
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
        base.wanted
            .as_ref()
            .and_then(|cfg| cfg.backing_override.as_ref()),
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

pub(in super::super) fn ended(role: Role, result: Result<(), String>) {
    BASE.lock().ended = Some((role, result));
}

pub(super) fn into_preparation(mut container: UefiVmLaunchConfig) -> UefiVmLaunchConfig {
    container.role = Role::Preparation;
    container.network = GuestNetwork::AgentOnly;
    container.open_window = false;
    container.title = None;
    container
}

pub(super) fn preparation(container: &UefiVmLaunchConfig) -> UefiVmLaunchConfig {
    into_preparation(container.clone())
}
