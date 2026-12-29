use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;

use cranpose::WindowState;

use crate::cpu;
use crate::cranscript;
use cranos_runtime::cranscript::RevisionProgramCache;
use cranos_runtime::generated_app::{AppRegistry, AppStateSnapshot, EvaluatedFrame, LiveTelemetry};
use cranos_runtime::tasks::Sensor;

use super::actions::tick_timers;
use super::apps::app_ram_path;

pub(in crate::compose_rt) const APP_DIR_PREFIX: &str = "/ram/apps/";
pub(in crate::compose_rt) const APP_EXT: &str = ".cp.cs";

pub(in crate::compose_rt) struct ComposeManager {
    pub(in crate::compose_rt) registry: AppRegistry,
    pub(in crate::compose_rt) program_cache: RevisionProgramCache,
    pub(in crate::compose_rt) active_name: Option<String>,
    pub(in crate::compose_rt) state_gen: u64,
    last_evals: Vec<(String, EvaluatedFrame)>,
    pub(in crate::compose_rt) window_states: Vec<(u64, WindowState)>,
}

impl ComposeManager {
    pub(super) fn set_last_eval(&mut self, name: &str, frame: EvaluatedFrame) {
        if let Some((_, slot)) = self.last_evals.iter_mut().find(|(n, _)| n == name) {
            *slot = frame;
        } else {
            self.last_evals.push((String::from(name), frame));
        }
    }

    pub(super) fn last_eval(&self, name: &str) -> Option<&EvaluatedFrame> {
        self.last_evals
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, f)| f)
    }
}

pub(in crate::compose_rt) static MANAGER: Mutex<ComposeManager> = Mutex::new(ComposeManager {
    registry: AppRegistry::new(),
    program_cache: RevisionProgramCache::new(),
    active_name: None,
    state_gen: 1,
    last_evals: Vec::new(),
    window_states: Vec::new(),
});
pub(super) static SOURCE_REV: AtomicU64 = AtomicU64::new(1);
pub(in crate::compose_rt) static WINDOW_REV: AtomicU64 = AtomicU64::new(0);
pub(in crate::compose_rt) static HAS_ACTIVE_ANIMS: AtomicBool = AtomicBool::new(false);
pub(in crate::compose_rt) static HAS_PERIODIC_TIMERS: AtomicBool = AtomicBool::new(false);
pub(in crate::compose_rt) static NEEDS_RECOMPOSE: AtomicBool = AtomicBool::new(false);

pub(in crate::compose_rt) fn now_ms() -> u64 {
    cpu::now_nanos() / 1_000_000
}

pub(super) struct KernelTelemetry;

impl LiveTelemetry for KernelTelemetry {
    fn sensor(&self, s: Sensor) -> Option<u32> {
        crate::tasks::sensor_reading(s)
    }

    fn task_value(&self, name: &str, field: &str) -> Result<Option<u32>, &'static str> {
        crate::tasks::value(name, field)
    }
}

pub(in crate::compose_rt) fn persist_to_ram(
    name: &str,
    code: &str,
    _state: &AppStateSnapshot,
) -> Result<(), String> {
    cranscript::ram_write(&app_ram_path(name), code)
        .map(|_| ())
        .map_err(String::from)
}

pub(super) fn persist_noop(
    _name: &str,
    _code: &str,
    _state: &AppStateSnapshot,
) -> Result<(), String> {
    Ok(())
}

/// Returns `true` when the currently displayed Cranpose script has running spring/tween motion.
pub fn has_active_animations() -> bool {
    HAS_ACTIVE_ANIMS.load(Ordering::Acquire)
}

/// Atomically takes the dirty flag raised by asynchronous interactive script callbacks,
/// advancing any active periodic timer-driven generated actions first via a lock-free fast path.
pub fn take_needs_recompose() -> bool {
    if HAS_PERIODIC_TIMERS.load(Ordering::Acquire) {
        let _ = tick_timers();
    }
    NEEDS_RECOMPOSE.swap(false, Ordering::AcqRel)
}

pub fn view_revision() -> u64 {
    WINDOW_REV.load(Ordering::Acquire)
}
