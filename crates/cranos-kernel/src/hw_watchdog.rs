//! Kernel driver for hardware-backed watchdogs armed by `cranos-boot`.
//!
//! Tracks explicit ESP unattended watchdog policy separately from disposable Slot B trial
//! deadlines, keeps a detected Intel 6300ESB (`8086:25ab`) watchdog fed from the healthy desktop
//! main loop, exposes whether the previous boot ended via hardware watchdog expiry, and ends only
//! the trial deadline on promotion while preserving any explicit unattended policy.

use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_boot_info::watchdog::{
    I6300ESB_DEVICE_ID, I6300ESB_VENDOR_ID, I6300EsbIo, PromotionWatchdogAction, WatchdogDeadline,
    WatchdogPolicy, arm_i6300esb, clear_i6300esb_fired_flag, disarm_i6300esb,
    i6300esb_bar0_mmio_base, pet_i6300esb, probe_i6300esb,
};
use cranos_runtime::kernel_wregs_gsp_nvbg_vrb_hotpath::{
    HwWatchdogStateSnapshot, project_hw_watchdog_status, should_rearm_watchdog_after_s3,
};

use crate::sync::SpinMutex;
use crate::{kprintln, net, pci, ring0};

#[derive(Clone, Copy)]
struct KernelI6300Esb {
    bus: u8,
    dev: u8,
    func: u8,
    mmio_base: u64,
}

impl I6300EsbIo for KernelI6300Esb {
    fn read_cfg16(&mut self, offset: u8) -> u16 {
        pci::pci_read16(self.bus, self.dev, self.func, offset)
    }

    fn write_cfg16(&mut self, offset: u8, val: u16) {
        pci::pci_write16(self.bus, self.dev, self.func, offset, val);
    }

    fn read_cfg8(&mut self, offset: u8) -> u8 {
        pci::pci_read8(self.bus, self.dev, self.func, offset)
    }

    fn write_cfg8(&mut self, offset: u8, val: u8) {
        pci::pci_write8(self.bus, self.dev, self.func, offset, val);
    }

    fn read_mmio16(&mut self, offset: usize) -> u16 {
        unsafe { read_volatile((self.mmio_base as usize + offset) as *const u16) }
    }

    fn write_mmio16(&mut self, offset: usize, val: u16) {
        unsafe { write_volatile((self.mmio_base as usize + offset) as *mut u16, val) }
    }

    fn write_mmio32(&mut self, offset: usize, val: u32) {
        unsafe { write_volatile((self.mmio_base as usize + offset) as *mut u32, val) }
    }
}

struct State {
    policy: WatchdogPolicy,
    dev: Option<KernelI6300Esb>,
    armed: bool,
    suspended_armed: bool,
    fired_prev: bool,
    hw_timeout_secs: u32,
    pets: u64,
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

static HW_ARMED: AtomicBool = AtomicBool::new(false);
static STATE: SpinMutex<State> = SpinMutex::new(State::empty());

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

pub fn init(explicit_secs: u32, trial_secs: u32, trial_active: bool) {
    let policy = WatchdogPolicy::new(explicit_secs, trial_secs, trial_active);
    let effective_secs = policy.effective_secs();
    {
        let mut st = STATE.lock();
        st.policy = policy;
    }

    let found = pci::devices()
        .iter()
        .find(|d| d.vendor == I6300ESB_VENDOR_ID && d.device == I6300ESB_DEVICE_ID);
    let Some(d) = found else {
        return;
    };
    let bar0 = pci::pci_read32(d.bus, d.dev, d.func, 0x10);
    let Some(mmio_base) = i6300esb_bar0_mmio_base(bar0) else {
        kprintln!(
            "[watchdog] Intel 6300ESB @ {:02x}:{:02x}.{} has invalid BAR0={:#010x}; ignoring",
            d.bus,
            d.dev,
            d.func,
            bar0
        );
        return;
    };
    if let Err(err) = ring0::map_mmio_uc(mmio_base, 0x1000) {
        kprintln!(
            "[watchdog] Failed to map Intel 6300ESB MMIO {:#x}: {}",
            mmio_base,
            err
        );
        return;
    }

    let mut io = KernelI6300Esb {
        bus: d.bus,
        dev: d.dev,
        func: d.func,
        mmio_base,
    };
    let probe = match probe_i6300esb(&mut io) {
        Ok(p) => p,
        Err(err) => {
            kprintln!(
                "[watchdog] Intel 6300ESB @ {:02x}:{:02x}.{} probe failed: {:?}",
                d.bus,
                d.dev,
                d.func,
                err
            );
            return;
        }
    };

    let fired_prev = probe.fired_prev;
    let armed = if effective_secs > 0 {
        if probe.armed && probe.reboot_enabled {
            // Already armed by cranos-boot: pet once and clear the sticky previous-reset latch.
            pet_i6300esb(&mut io, true);
            true
        } else {
            match arm_i6300esb(&mut io, effective_secs) {
                Ok(_) => {
                    pet_i6300esb(&mut io, true);
                    true
                }
                Err(err) => {
                    kprintln!(
                        "[watchdog] Intel 6300ESB arm ({}s) failed: {:?}",
                        effective_secs,
                        err
                    );
                    false
                }
            }
        }
    } else {
        if fired_prev {
            clear_i6300esb_fired_flag(&mut io);
        }
        if probe.armed {
            // No watchdog timeout requested on this boot: disarm if unlocked; if firmware locked it
            // nowayout, keep tracking armed=true so the main loop feeds it instead of rebooting.
            match disarm_i6300esb(&mut io) {
                Ok(()) => false,
                Err(_) => {
                    pet_i6300esb(&mut io, false);
                    true
                }
            }
        } else {
            false
        }
    };

    let mut st = STATE.lock();
    st.dev = Some(io);
    st.armed = armed;
    HW_ARMED.store(armed, Ordering::Release);
    st.fired_prev = fired_prev;
    st.hw_timeout_secs = if armed { effective_secs } else { 0 };
    st.pets = 0;
    drop(st);

    kprintln!(
        "[watchdog] Hardware i6300esb @ {:02x}:{:02x}.{} BAR0={:#x} armed={} timeout={}s (explicit={}s trial={}s) fired_prev={}",
        d.bus,
        d.dev,
        d.func,
        mmio_base,
        armed,
        if armed { effective_secs } else { 0 },
        policy.explicit_secs,
        if policy.trial_active {
            policy.trial_secs
        } else {
            0
        },
        fired_prev
    );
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
        && let Some(mut io) = st.dev
    {
        pet_i6300esb(&mut io, false);
        st.pets = st.pets.saturating_add(1);
    }
}

/// Pauses an unlocked hardware watchdog before entering ACPI S3 sleep so it does not trigger a
/// spurious reset while the CPU is suspended.
pub fn suspend_for_s3() {
    let mut st = STATE.lock();
    st.suspended_armed = st.armed;
    if st.armed
        && let Some(mut io) = st.dev
    {
        if disarm_i6300esb(&mut io).is_ok() {
            st.armed = false;
            HW_ARMED.store(false, Ordering::Release);
        } else {
            pet_i6300esb(&mut io, false);
        }
    }
}

/// Re-arms and pets the hardware watchdog after ACPI S3 resume if it was armed before sleep.
pub fn resume_after_s3() {
    let mut st = STATE.lock();
    let secs = st.policy.effective_secs();
    let should_arm = should_rearm_watchdog_after_s3(st.suspended_armed, st.armed, secs);
    st.suspended_armed = false;
    if should_arm && let Some(mut io) = st.dev {
        let _ = arm_i6300esb(&mut io, secs);
        pet_i6300esb(&mut io, true);
        st.armed = true;
        HW_ARMED.store(true, Ordering::Release);
        st.hw_timeout_secs = secs;
    }
}

/// Arms, pets, or disarms the hardware watchdog immediately before jumping into a warm-handed-off
/// kernel so a trial boot receives the same safety deadline as a cold `cranos-boot` handoff.
pub fn prepare_for_warm_handoff(effective_secs: u32) {
    let mut st = STATE.lock();
    let Some(mut io) = st.dev else {
        return;
    };
    if effective_secs > 0 {
        match arm_i6300esb(&mut io, effective_secs) {
            Ok(_) => {
                pet_i6300esb(&mut io, false);
                st.armed = true;
                HW_ARMED.store(true, Ordering::Release);
                st.hw_timeout_secs = effective_secs;
            }
            Err(_) if st.armed => {
                pet_i6300esb(&mut io, false);
            }
            Err(_) => {}
        }
    } else if st.armed {
        if disarm_i6300esb(&mut io).is_ok() {
            st.armed = false;
            HW_ARMED.store(false, Ordering::Release);
            st.hw_timeout_secs = 0;
        } else {
            pet_i6300esb(&mut io, false);
        }
    }
}
/// Ends only the Slot B trial deadline after promotion, preserving any explicit ESP watchdog.
pub fn on_trial_promoted() {
    let mut st = STATE.lock();
    let action = st.policy.on_trial_promoted();
    match action {
        PromotionWatchdogAction::Disarm => {
            if st.armed
                && let Some(mut io) = st.dev
            {
                match disarm_i6300esb(&mut io) {
                    Ok(()) => {
                        st.armed = false;
                        HW_ARMED.store(false, Ordering::Release);
                        st.hw_timeout_secs = 0;
                        drop(st);
                        net::set_watchdog_left_s(0);
                        kprintln!(
                            "[watchdog] Trial promoted: hardware i6300esb and trial timer disarmed"
                        );
                        return;
                    }
                    Err(err) => {
                        drop(st);
                        net::set_watchdog_left_s(0);
                        kprintln!(
                            "[watchdog] Trial promoted: hardware i6300esb disarm failed ({:?}); keeping fed",
                            err
                        );
                        return;
                    }
                }
            }
            drop(st);
            net::set_watchdog_left_s(0);
            kprintln!("[watchdog] Trial promoted: trial timer disarmed");
        }
        PromotionWatchdogAction::RearmExplicit(explicit_secs) => {
            if let Some(mut io) = st.dev {
                match arm_i6300esb(&mut io, explicit_secs) {
                    Ok(_) => {
                        st.armed = true;
                        HW_ARMED.store(true, Ordering::Release);
                        st.hw_timeout_secs = explicit_secs;
                        drop(st);
                        net::set_watchdog_left_s(explicit_secs);
                        kprintln!(
                            "[watchdog] Trial promoted: preserved explicit {}s unattended watchdog (hardware i6300esb re-armed)",
                            explicit_secs
                        );
                        return;
                    }
                    Err(err) => {
                        drop(st);
                        net::set_watchdog_left_s(explicit_secs);
                        kprintln!(
                            "[watchdog] Trial promoted: explicit {}s watchdog active (i6300esb re-arm failed: {:?})",
                            explicit_secs,
                            err
                        );
                        return;
                    }
                }
            }
            drop(st);
            net::set_watchdog_left_s(explicit_secs);
            kprintln!(
                "[watchdog] Trial promoted: preserved explicit {}s unattended watchdog",
                explicit_secs
            );
        }
        PromotionWatchdogAction::KeepArmed(explicit_secs) => {
            if st.armed
                && let Some(mut io) = st.dev
            {
                pet_i6300esb(&mut io, false);
                st.pets = st.pets.saturating_add(1);
                st.hw_timeout_secs = explicit_secs;
            }
            drop(st);
            net::set_watchdog_left_s(explicit_secs);
            kprintln!(
                "[watchdog] Trial promoted: explicit {}s unattended watchdog remains armed",
                explicit_secs
            );
        }
    }
}

pub fn claimed_pci_bdf() -> Option<(u8, u8, u8)> {
    STATE.lock().dev.map(|d| (d.bus, d.dev, d.func))
}

pub fn status() -> HwWatchdogStatus {
    let st = STATE.lock();
    let view = project_hw_watchdog_status(&HwWatchdogStateSnapshot {
        bdf: st.dev.map(|d| (d.bus, d.dev, d.func)),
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
    });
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
