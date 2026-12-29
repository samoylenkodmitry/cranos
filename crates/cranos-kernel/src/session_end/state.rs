use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cranos_runtime::session_end::{Goal, SessionEnd, Step, View};
use cranos_runtime::surface::Binding;

use crate::cpu::now_nanos;
use crate::sync::SpinMutex;

pub(super) static STATE: SpinMutex<SessionEnd> = SpinMutex::new(SessionEnd::new());
pub(super) static ACTIVE: AtomicBool = AtomicBool::new(false);
pub(super) static SAVES_DISKS: AtomicBool = AtomicBool::new(false);
pub(super) static BEGAN_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static FINISH: SpinMutex<Option<Goal>> = SpinMutex::new(None);
pub(super) static QUITS: SpinMutex<Vec<Quit>> = SpinMutex::new(Vec::new());
pub(super) static HAS_QUITS: AtomicBool = AtomicBool::new(false);
pub(super) static SHOW: SpinMutex<Option<u64>> = SpinMutex::new(None);
pub(super) static FRESH: SpinMutex<Vec<u64>> = SpinMutex::new(Vec::new());
pub(super) static STEPS_SCRATCH: SpinMutex<Vec<Step>> = SpinMutex::new(Vec::new());
pub(super) static QUIT_STEPS_SCRATCH: SpinMutex<Vec<Step>> = SpinMutex::new(Vec::new());

pub(super) const ANSWER_NS: u64 = 300_000_000;
const READ_NS: u64 = 5_000_000_000;

pub(super) const COMPILER: u64 = u64::MAX;
pub(super) const WINDOWS: u64 = u64::MAX - 1;
pub(super) const FILES: u64 = u64::MAX - 2;
pub(super) const SHADERS: u64 = u64::MAX - 3;
pub(super) const INSTALL: u64 = 1 << 63;
pub(super) const ONE_OF: u64 = 1 << 62;
pub(super) const KEPT: u64 = 1 << 61;
pub(super) const SILENT: u64 = 1 << 60;

/// The number of the panel for the whole session. No surface has it.
pub const SESSION: u64 = 0;

pub(super) struct Quit {
    pub(super) id: u64,
    pub(super) one_of: Option<(Binding, u32)>,
    pub(super) end: SessionEnd,
    pub(super) relaunch: Option<usize>,
    pub(super) force: bool,
}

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

pub(super) fn stays(id: u64) {
    FRESH.lock().retain(|fresh| *fresh != id);
}
