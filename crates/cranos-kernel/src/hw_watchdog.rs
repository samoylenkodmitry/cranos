//! Kernel driver for hardware-backed watchdogs armed by `cranos-boot`.
//!
//! Supports both Intel 6300ESB (`8086:25ab`) PCI watchdogs and firmware ACPI `WDAT` v1.0
//! platform watchdogs (MMIO or x86 I/O ports). Tracks explicit ESP unattended watchdog policy
//! separately from disposable Slot B trial deadlines, keeps the hardware timer fed from the
//! healthy desktop main loop, exposes whether the previous boot ended via hardware watchdog
//! expiry, and ends only the trial deadline on promotion while preserving any explicit unattended
//! policy.

use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_boot_info::watchdog::{
    I6300ESB_DEVICE_ID, I6300ESB_VENDOR_ID, I6300EsbIo, PromotionWatchdogAction, WatchdogDeadline,
    WatchdogError, WatchdogPolicy, arm_i6300esb, clear_i6300esb_fired_flag, disarm_i6300esb,
    i6300esb_bar0_mmio_base, pet_i6300esb, probe_i6300esb,
};
use cranos_boot_info::wdat::{
    WdatIo, WdatTable, arm_wdat, clear_wdat_status, disarm_wdat, pet_wdat, probe_wdat,
};
use cranos_runtime::kernel_wregs_gsp_nvbg_vrb_hotpath::{
    HwWatchdogStateSnapshot, project_hw_watchdog_status_with_kind, should_rearm_watchdog_after_s3,
};

use crate::sync::SpinMutex;
use crate::{acpi, kprintln, net, pci, ring0, serial};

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

struct KernelWdatIo;

impl WdatIo for KernelWdatIo {
    fn read_mem8(&mut self, addr: u64) -> u8 {
        unsafe { read_volatile(addr as *const u8) }
    }

    fn write_mem8(&mut self, addr: u64, val: u8) {
        unsafe { write_volatile(addr as *mut u8, val) }
    }

    fn read_mem16(&mut self, addr: u64) -> u16 {
        unsafe { read_volatile(addr as *const u16) }
    }

    fn write_mem16(&mut self, addr: u64, val: u16) {
        unsafe { write_volatile(addr as *mut u16, val) }
    }

    fn read_mem32(&mut self, addr: u64) -> u32 {
        unsafe { read_volatile(addr as *const u32) }
    }

    fn write_mem32(&mut self, addr: u64, val: u32) {
        unsafe { write_volatile(addr as *mut u32, val) }
    }

    fn read_io8(&mut self, port: u16) -> u8 {
        unsafe { serial::inb(port) }
    }

    fn write_io8(&mut self, port: u16, val: u8) {
        unsafe { serial::outb(port, val) }
    }

    fn read_io16(&mut self, port: u16) -> u16 {
        unsafe { pci::inw(port) }
    }

    fn write_io16(&mut self, port: u16, val: u16) {
        unsafe { pci::outw(port, val) }
    }

    fn read_io32(&mut self, port: u16) -> u32 {
        unsafe { pci::inl(port) }
    }

    fn write_io32(&mut self, port: u16, val: u32) {
        unsafe { pci::outl(port, val) }
    }
}

#[allow(clippy::large_enum_variant)]
enum HardwareWatchdog {
    I6300Esb(KernelI6300Esb),
    AcpiWdat(WdatTable),
}

struct ProbeSummary {
    armed: bool,
    reboot_enabled: bool,
    fired_prev: bool,
}

impl HardwareWatchdog {
    const fn kind(&self) -> &'static str {
        match self {
            Self::I6300Esb(_) => "i6300esb",
            Self::AcpiWdat(_) => "acpi-wdat",
        }
    }

    const fn pci_bdf(&self) -> Option<(u8, u8, u8)> {
        match self {
            Self::I6300Esb(esb) => Some((esb.bus, esb.dev, esb.func)),
            Self::AcpiWdat(table) => table.pci_bdf(),
        }
    }

    fn probe(&mut self) -> Result<ProbeSummary, WatchdogError> {
        match self {
            Self::I6300Esb(esb) => probe_i6300esb(esb).map(|p| ProbeSummary {
                armed: p.armed,
                reboot_enabled: p.reboot_enabled,
                fired_prev: p.fired_prev,
            }),
            Self::AcpiWdat(table) => probe_wdat(table, &mut KernelWdatIo).map(|p| ProbeSummary {
                armed: p.armed,
                reboot_enabled: p.reboot_enabled,
                fired_prev: p.fired_prev,
            }),
        }
    }

    fn arm(&mut self, timeout_secs: u32) -> Result<u32, WatchdogError> {
        match self {
            Self::I6300Esb(esb) => arm_i6300esb(esb, timeout_secs).map(|_| timeout_secs),
            Self::AcpiWdat(table) => arm_wdat(table, &mut KernelWdatIo, timeout_secs)
                .map(|info| info.actual_timeout_secs),
        }
    }

    fn pet(&mut self, clear_fired_flag: bool) {
        match self {
            Self::I6300Esb(esb) => pet_i6300esb(esb, clear_fired_flag),
            Self::AcpiWdat(table) => pet_wdat(table, &mut KernelWdatIo, clear_fired_flag),
        }
    }

    fn clear_fired_flag(&mut self) {
        match self {
            Self::I6300Esb(esb) => clear_i6300esb_fired_flag(esb),
            Self::AcpiWdat(table) => clear_wdat_status(table, &mut KernelWdatIo),
        }
    }

    fn disarm(&mut self) -> Result<(), WatchdogError> {
        match self {
            Self::I6300Esb(esb) => disarm_i6300esb(esb),
            Self::AcpiWdat(table) => disarm_wdat(table, &mut KernelWdatIo),
        }
    }
}

struct State {
    policy: WatchdogPolicy,
    dev: Option<HardwareWatchdog>,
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

impl HwWatchdogStatus {
    #[inline]
    pub const fn is_present(&self) -> bool {
        !matches!(self.kind.as_bytes(), b"none" | b"")
    }
}

fn discover_device() -> Option<HardwareWatchdog> {
    if let Some(d) = pci::devices()
        .iter()
        .find(|d| d.vendor == I6300ESB_VENDOR_ID && d.device == I6300ESB_DEVICE_ID)
    {
        let bar0 = pci::pci_read32(d.bus, d.dev, d.func, 0x10);
        if let Some(mmio_base) = i6300esb_bar0_mmio_base(bar0) {
            match ring0::map_mmio_uc(mmio_base, 0x1000) {
                Ok(()) => {
                    return Some(HardwareWatchdog::I6300Esb(KernelI6300Esb {
                        bus: d.bus,
                        dev: d.dev,
                        func: d.func,
                        mmio_base,
                    }));
                }
                Err(err) => {
                    kprintln!(
                        "[watchdog] Failed to map Intel 6300ESB MMIO {:#x}: {}",
                        mmio_base,
                        err
                    );
                }
            }
        } else {
            kprintln!(
                "[watchdog] Intel 6300ESB @ {:02x}:{:02x}.{} has invalid BAR0={:#010x}; ignoring",
                d.bus,
                d.dev,
                d.func,
                bar0
            );
        }
    }

    let wdat_bytes = acpi::find_table_bytes(b"WDAT")?;
    let Some(table) = WdatTable::parse(&wdat_bytes) else {
        kprintln!("[watchdog] ACPI WDAT table rejected by validator; ignoring");
        return None;
    };
    let (pages, page_count) = table.collect_mmio_pages();
    for &page in &pages[..page_count] {
        if let Err(err) = ring0::map_mmio_uc(page, 0x1000) {
            kprintln!(
                "[watchdog] Failed to map ACPI WDAT MMIO page {:#x}: {}",
                page,
                err
            );
            return None;
        }
    }
    Some(HardwareWatchdog::AcpiWdat(table))
}

pub fn init(explicit_secs: u32, trial_secs: u32, trial_active: bool) {
    let policy = WatchdogPolicy::new(explicit_secs, trial_secs, trial_active);
    let effective_secs = policy.effective_secs();
    {
        let mut st = STATE.lock();
        st.policy = policy;
    }

    let Some(mut dev) = discover_device() else {
        return;
    };

    let probe = match dev.probe() {
        Ok(p) => p,
        Err(err) => {
            kprintln!("[watchdog] Hardware {} probe failed: {:?}", dev.kind(), err);
            return;
        }
    };

    let fired_prev = probe.fired_prev;
    let (armed, hw_timeout_secs) = if effective_secs > 0 {
        if probe.armed && probe.reboot_enabled {
            // Already armed by cranos-boot: pet once and clear the sticky previous-reset latch.
            dev.pet(true);
            let actual = match &dev {
                HardwareWatchdog::I6300Esb(_) => effective_secs,
                HardwareWatchdog::AcpiWdat(table) => table.countdown_for_secs(effective_secs).1,
            };
            (true, actual)
        } else {
            match dev.arm(effective_secs) {
                Ok(actual) => {
                    dev.pet(true);
                    (true, actual)
                }
                Err(err) => {
                    kprintln!(
                        "[watchdog] Hardware {} arm ({}s) failed: {:?}",
                        dev.kind(),
                        effective_secs,
                        err
                    );
                    (false, 0)
                }
            }
        }
    } else {
        if fired_prev {
            dev.clear_fired_flag();
        }
        if probe.armed {
            // No watchdog timeout requested on this boot: disarm if unlocked; if firmware locked it
            // nowayout, keep tracking armed=true so the main loop feeds it instead of rebooting.
            match dev.disarm() {
                Ok(()) => (false, 0),
                Err(_) => {
                    dev.pet(false);
                    (true, 0)
                }
            }
        } else {
            (false, 0)
        }
    };

    let kind = dev.kind();
    let trial_display = if policy.trial_active {
        policy.trial_secs
    } else {
        0
    };
    match &dev {
        HardwareWatchdog::I6300Esb(esb) => {
            kprintln!(
                "[watchdog] Hardware {} @ {:02x}:{:02x}.{} BAR0={:#x} armed={} timeout={}s (explicit={}s trial={}s) fired_prev={}",
                kind,
                esb.bus,
                esb.dev,
                esb.func,
                esb.mmio_base,
                armed,
                hw_timeout_secs,
                policy.explicit_secs,
                trial_display,
                fired_prev
            );
        }
        HardwareWatchdog::AcpiWdat(table) => {
            kprintln!(
                "[watchdog] Hardware {} period={}ms range={}..={} entries={} stopped_in_sleep={} armed={} timeout={}s (explicit={}s trial={}s) fired_prev={}",
                kind,
                table.timer_period_ms,
                table.min_count,
                table.max_count,
                table.entries().len(),
                table.stopped_in_sleep(),
                armed,
                hw_timeout_secs,
                policy.explicit_secs,
                trial_display,
                fired_prev
            );
        }
    }

    let mut st = STATE.lock();
    st.dev = Some(dev);
    st.armed = armed;
    HW_ARMED.store(armed, Ordering::Release);
    st.fired_prev = fired_prev;
    st.hw_timeout_secs = hw_timeout_secs;
    st.pets = 0;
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

/// Pauses an unlocked hardware watchdog before entering ACPI S3 sleep so it does not trigger a
/// spurious reset while the CPU is suspended.
pub fn suspend_for_s3() {
    let mut st = STATE.lock();
    st.suspended_armed = st.armed;
    if st.armed
        && let Some(ref mut dev) = st.dev
    {
        if dev.disarm().is_ok() {
            st.armed = false;
            HW_ARMED.store(false, Ordering::Release);
        } else {
            dev.pet(false);
        }
    }
}

/// Re-arms and pets the hardware watchdog after ACPI S3 resume if it was armed before sleep.
pub fn resume_after_s3() {
    let mut st = STATE.lock();
    let secs = st.policy.effective_secs();
    let should_arm = should_rearm_watchdog_after_s3(st.suspended_armed, st.armed, secs);
    st.suspended_armed = false;
    if should_arm && let Some(ref mut dev) = st.dev {
        let actual = dev.arm(secs).unwrap_or(secs);
        dev.pet(true);
        st.armed = true;
        HW_ARMED.store(true, Ordering::Release);
        st.hw_timeout_secs = actual;
    }
}

/// Arms, pets, or disarms the hardware watchdog immediately before jumping into a warm-handed-off
/// kernel so a trial boot receives the same safety deadline as a cold `cranos-boot` handoff.
pub fn prepare_for_warm_handoff(effective_secs: u32) {
    let mut st = STATE.lock();
    let armed = st.armed;
    let Some(ref mut dev) = st.dev else {
        return;
    };
    if effective_secs > 0 {
        match dev.arm(effective_secs) {
            Ok(actual) => {
                dev.pet(false);
                st.armed = true;
                HW_ARMED.store(true, Ordering::Release);
                st.hw_timeout_secs = actual;
            }
            Err(_) if armed => {
                dev.pet(false);
            }
            Err(_) => {}
        }
    } else if armed {
        if dev.disarm().is_ok() {
            st.armed = false;
            HW_ARMED.store(false, Ordering::Release);
            st.hw_timeout_secs = 0;
        } else {
            dev.pet(false);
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
                && let Some(ref mut dev) = st.dev
            {
                let kind = dev.kind();
                match dev.disarm() {
                    Ok(()) => {
                        st.armed = false;
                        HW_ARMED.store(false, Ordering::Release);
                        st.hw_timeout_secs = 0;
                        drop(st);
                        net::set_watchdog_left_s(0);
                        kprintln!(
                            "[watchdog] Trial promoted: hardware {} and trial timer disarmed",
                            kind
                        );
                        return;
                    }
                    Err(err) => {
                        drop(st);
                        net::set_watchdog_left_s(0);
                        kprintln!(
                            "[watchdog] Trial promoted: hardware {} disarm failed ({:?}); keeping fed",
                            kind,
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
            if let Some(ref mut dev) = st.dev {
                let kind = dev.kind();
                match dev.arm(explicit_secs) {
                    Ok(actual) => {
                        st.armed = true;
                        HW_ARMED.store(true, Ordering::Release);
                        st.hw_timeout_secs = actual;
                        drop(st);
                        net::set_watchdog_left_s(explicit_secs);
                        kprintln!(
                            "[watchdog] Trial promoted: preserved explicit {}s unattended watchdog (hardware {} re-armed)",
                            explicit_secs,
                            kind
                        );
                        return;
                    }
                    Err(err) => {
                        drop(st);
                        net::set_watchdog_left_s(explicit_secs);
                        kprintln!(
                            "[watchdog] Trial promoted: explicit {}s watchdog active ({} re-arm failed: {:?})",
                            explicit_secs,
                            kind,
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
                && let Some(ref mut dev) = st.dev
            {
                dev.pet(false);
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
