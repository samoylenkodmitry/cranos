use core::sync::atomic::{AtomicBool, Ordering};

use cranos_boot_info::watchdog::{WatchdogDeadline, WatchdogPolicy};
use cranos_runtime::kernel_wregs_gsp_nvbg_vrb_hotpath::{
    HwWatchdogStateSnapshot, project_hw_watchdog_status_with_kind,
};

use super::backend::HardwareWatchdog;
use crate::sync::SpinMutex;

pub(super) struct State {
    pub(super) policy: WatchdogPolicy,
    pub(super) dev: Option<HardwareWatchdog>,
    pub(super) armed: bool,
    pub(super) suspended_armed: bool,
    pub(super) fired_prev: bool,
    pub(super) hw_timeout_secs: u32,
    pub(super) pets: u64,
}

impl State {
    const fn empty() -> Self {
        Self {
            policy: WatchdogPolicy::new(0, 0, false),
            dev: None,
            armed: false,
            suspended_armed: false,
            fired_prev: false,
            hw_timeout_secs: 0,
            pets: 0,
        }
    }
}

pub(super) static HW_ARMED: AtomicBool = AtomicBool::new(false);
pub(super) static STATE: SpinMutex<State> = SpinMutex::new(State::empty());

#[derive(Clone, Copy, Debug)]
pub struct HwWatchdogStatus {
    pub kind: &'static str,
    pub bdf: Option<(u8, u8, u8)>,
    pub armed: bool,
    pub fired_prev: bool,
    pub hw_timeout_secs: u32,
    pub active_timeout_secs: u32,
    pub explicit_timeout_secs: u32,
    pub trial_timeout_secs: u32,
    pub pets: u64,
}

impl HwWatchdogStatus {
    #[inline]
    pub const fn is_present(&self) -> bool {
        !matches!(self.kind.as_bytes(), b"none" | b"")
    }
}

pub fn active_timeout_secs() -> u32 {
    STATE.lock().policy.effective_secs()
}

pub fn check_elapsed(elapsed_secs: u32) -> WatchdogDeadline {
    STATE.lock().policy.check_elapsed(elapsed_secs)
}

pub fn pet() {
    if !HW_ARMED.load(Ordering::Acquire) {
        return;
    }
    let mut st = STATE.lock();
    if st.armed
        && let Some(ref mut dev) = st.dev
    {
        dev.pet(false);
        st.pets = st.pets.saturating_add(1);
    }
}

pub fn claimed_pci_bdf() -> Option<(u8, u8, u8)> {
    STATE
        .lock()
        .dev
        .as_ref()
        .and_then(HardwareWatchdog::pci_bdf)
}

pub fn status() -> HwWatchdogStatus {
    let st = STATE.lock();
    let kind = st.dev.as_ref().map(HardwareWatchdog::kind);
    let bdf = st.dev.as_ref().and_then(HardwareWatchdog::pci_bdf);
    let view = project_hw_watchdog_status_with_kind(
        kind,
        &HwWatchdogStateSnapshot {
            bdf,
            armed: st.armed,
            fired_prev: st.fired_prev,
            hw_timeout_secs: st.hw_timeout_secs,
            active_timeout_secs: st.policy.effective_secs(),
            explicit_timeout_secs: st.policy.explicit_secs,
            trial_timeout_secs: if st.policy.trial_active {
                st.policy.trial_secs
            } else {
                0
            },
            pets: st.pets,
        },
    );
    HwWatchdogStatus {
        kind: view.kind,
        bdf: view.bdf,
        armed: view.armed,
        fired_prev: view.fired_prev,
        hw_timeout_secs: view.hw_timeout_secs,
        active_timeout_secs: view.active_timeout_secs,
        explicit_timeout_secs: view.explicit_timeout_secs,
        trial_timeout_secs: view.trial_timeout_secs,
        pets: view.pets,
    }
}
