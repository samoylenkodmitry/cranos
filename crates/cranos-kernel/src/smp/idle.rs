use core::arch::asm;
use core::arch::x86_64::__cpuid;
use core::cell::Cell;
use core::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use crate::cpu;
use cranos_runtime::audio::spare_core;

use super::dispatch::{DISPATCH, MAX_WORKERS};
use super::lapic::{
    LAPIC_TICKS_PER_MS, PRIMARY_APIC_IDS, ap_lapic_ticks_per_ms, arm_ap_oneshot_timer_ticks,
    current_lapic, wake_ap,
};
use super::lifecycle::online_cores;

pub(super) static USE_MWAIT_IDLE: AtomicBool = AtomicBool::new(false);
pub(super) static AMD_CC6_IO_PORT: AtomicU16 = AtomicU16::new(0);
static AMD_CSTATE_BASE_MSR: AtomicU64 = AtomicU64::new(0);
pub(super) static AMD_CSTATE_CFG_MSR: AtomicU64 = AtomicU64::new(0);
static AMD_IDLE_MAX_PSTATE: AtomicU32 = AtomicU32::new(u32::MAX);
pub(super) static AP_CSTATE_SYNCED: AtomicU32 = AtomicU32::new(0);
pub(super) static AP_IN_CC6: [AtomicBool; MAX_WORKERS] =
    [const { AtomicBool::new(false) }; MAX_WORKERS];

const MSR_AMD_CSTATE_BASE_ADDR: u32 = 0xC001_0073;
const MSR_AMD_CSTATE_CFG: u32 = 0xC001_0296;
const MSR_AMD_HWCR: u32 = 0xC001_0015;
const MSR_AMD_PSTATE_CTL: u32 = 0xC001_0062;
const MSR_AMD_PSTATE_STS: u32 = 0xC001_0063;
const MSR_AMD_PSTATE_DEF_BASE: u32 = 0xC001_0064;
const HWCR_CPB_DIS: u64 = 1 << 25;
pub(super) const AP_IDLE_SPINS: u32 = 16_000;
const SOUND_SLOT: usize = 1;

#[repr(align(64))]
pub(super) struct CoreIdleSlot {
    pub(super) apic_id: AtomicU32,
    flags: AtomicU32,
    sleep_entry_tsc: AtomicU64,
    sleep_returns: AtomicU64,
    sleep_tsc: AtomicU64,
    last_hw_state: AtomicU32,
}

const CORE_IDLE_ONLINE_BIT: u32 = 1 << 0;
const CORE_IDLE_PRIMARY_BIT: u32 = 1 << 1;

impl CoreIdleSlot {
    const fn new() -> Self {
        Self {
            apic_id: AtomicU32::new(u32::MAX),
            flags: AtomicU32::new(0),
            sleep_entry_tsc: AtomicU64::new(0),
            sleep_returns: AtomicU64::new(0),
            sleep_tsc: AtomicU64::new(0),
            last_hw_state: AtomicU32::new(0),
        }
    }

    pub(super) fn mark_online(&self, primary: bool) {
        let bits = CORE_IDLE_ONLINE_BIT | if primary { CORE_IDLE_PRIMARY_BIT } else { 0 };
        self.flags.store(bits, Ordering::Release);
    }
}

pub(super) static CORE_IDLE: [CoreIdleSlot; MAX_WORKERS] =
    [const { CoreIdleSlot::new() }; MAX_WORKERS];
pub(super) static NEXT_LOGICAL_SLOT: AtomicUsize = AtomicUsize::new(1);

thread_local! {
    static PHYSICAL_SLOT: Cell<usize> = const { Cell::new(0) };
    static LOGICAL_SLOT: Cell<usize> = const { Cell::new(0) };
}

pub(super) fn set_local_slots(physical_slot: usize, logical_slot: usize) {
    PHYSICAL_SLOT.with(|c| c.set(physical_slot));
    LOGICAL_SLOT.with(|c| c.set(logical_slot));
}

/// Returns the physical core slot (`0` on BSP, `1..phys` on pooled APs) of the calling processor.
#[inline]
pub fn current_physical_slot() -> usize {
    PHYSICAL_SLOT.with(Cell::get)
}

// Reads AMD Zen hardware P-state control/status (0xC001_0062, 0xC001_0063) and HWCR.CpbDis
// (0xC001_0015 bit 25) locally on the calling thread and stores the packed state in
// CORE_IDLE[logical_slot].
pub fn record_local_hw_clock_state() {
    if !crate::power::has_amd_pstates() && AMD_IDLE_MAX_PSTATE.load(Ordering::Relaxed) == u32::MAX {
        return;
    }
    let Some(ctl) = crate::idt::safe_rdmsr_local(MSR_AMD_PSTATE_CTL) else {
        return;
    };
    let Some(sts) = crate::idt::safe_rdmsr_local(MSR_AMD_PSTATE_STS) else {
        return;
    };
    let Some(hwcr) = crate::idt::safe_rdmsr_local(MSR_AMD_HWCR) else {
        return;
    };
    let packed = cranos_runtime::core_idle::pack_hw_clock_state(
        (ctl & 0x7) as u8,
        (sts & 0x7) as u8,
        (hwcr & HWCR_CPB_DIS) != 0,
    );
    let slot = LOGICAL_SLOT.with(Cell::get);
    if slot < MAX_WORKERS {
        CORE_IDLE[slot]
            .last_hw_state
            .store(packed, Ordering::Relaxed);
    }
}

#[inline]
pub(super) fn record_sleep_enter(entry_tsc: u64) {
    let slot = LOGICAL_SLOT.with(Cell::get);
    if slot < MAX_WORKERS {
        CORE_IDLE[slot]
            .sleep_entry_tsc
            .store(entry_tsc.max(1), Ordering::Release);
    }
}

#[inline]
pub(super) fn clear_sleep_enter() {
    let slot = LOGICAL_SLOT.with(Cell::get);
    if slot < MAX_WORKERS {
        CORE_IDLE[slot].sleep_entry_tsc.store(0, Ordering::Release);
    }
}

#[inline]
pub(super) fn record_sleep_return(elapsed_tsc: u64) {
    let slot = LOGICAL_SLOT.with(Cell::get);
    if slot < MAX_WORKERS {
        let entry = &CORE_IDLE[slot];
        entry.sleep_entry_tsc.store(0, Ordering::Release);
        entry.sleep_returns.fetch_add(1, Ordering::Relaxed);
        entry.sleep_tsc.fetch_add(elapsed_tsc, Ordering::Relaxed);
    }
    record_local_hw_clock_state();
}

pub(super) fn sync_amd_cstate_msrs_on_ap() {
    // Exercise the lock-free per-core MSR fixup on every AP before readiness
    // (never touches BSP's `FAULT_RECOVERY_ACTIVE` slot).
    let _ = crate::idt::safe_rdmsr_local(0xC000_0080);
    let want_base = AMD_CSTATE_BASE_MSR.load(Ordering::Acquire);
    if want_base != 0
        && let Some(cur) = crate::idt::safe_rdmsr_local(MSR_AMD_CSTATE_BASE_ADDR)
        && cur != want_base
    {
        unsafe { cpu::wrmsr(MSR_AMD_CSTATE_BASE_ADDR, want_base) };
        AP_CSTATE_SYNCED.fetch_add(1, Ordering::Relaxed);
    }
    let want_cfg = AMD_CSTATE_CFG_MSR.load(Ordering::Acquire);
    if want_cfg != 0
        && let Some(cur) = crate::idt::safe_rdmsr_local(MSR_AMD_CSTATE_CFG)
        && cur != want_cfg
    {
        unsafe { cpu::wrmsr(MSR_AMD_CSTATE_CFG, want_cfg) };
    }
}

pub(super) fn throttle_parked_ap_pstate() {
    let max_p = AMD_IDLE_MAX_PSTATE.load(Ordering::Acquire);
    if max_p != u32::MAX {
        if let Some(hwcr) = crate::idt::safe_rdmsr_local(MSR_AMD_HWCR) {
            let next = hwcr | HWCR_CPB_DIS;
            if next != hwcr {
                unsafe { cpu::wrmsr(MSR_AMD_HWCR, next) };
            }
        }
        unsafe { cpu::wrmsr(MSR_AMD_PSTATE_CTL, u64::from(max_p)) };
    }
}

/// Enters hardware AMD CC6 deep sleep (I/O C2 trigger port) when available on bare metal,
/// otherwise falls back to architectural `sti; hlt; cli`.
///
/// The `sti` interrupt shadow guarantees the immediately following `in al, dx` or `hlt`
/// executes atomically before any pending maskable interrupt fires, preventing missed wakeups.
#[inline]
pub fn enter_deep_idle_sti() {
    let port = AMD_CC6_IO_PORT.load(Ordering::Acquire);
    let t0 = unsafe { core::arch::x86_64::_rdtsc() };
    record_sleep_enter(t0);
    if port != 0 {
        unsafe {
            asm!(
                "sti",
                "in al, dx",
                "in al, 0x80",
                "cli",
                in("dx") port,
                out("al") _,
                options(nomem, nostack),
            );
        }
    } else {
        unsafe { asm!("sti; hlt; cli", options(nomem, nostack)) };
    }
    let dt = unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t0);
    record_sleep_return(dt);
}

pub(super) fn park_forever_deep() -> ! {
    if let Some(lapic) = current_lapic() {
        lapic.mask_non_timer_lvts();
        lapic.stop_timer(crate::idt::AP_SVM_WAKE_VECTOR as u32);
    }
    record_local_hw_clock_state();
    let port = AMD_CC6_IO_PORT.load(Ordering::Acquire);
    loop {
        let t0 = unsafe { core::arch::x86_64::_rdtsc() };
        record_sleep_enter(t0);
        if port != 0 {
            unsafe {
                asm!(
                    "cli",
                    "in al, dx",
                    "in al, 0x80",
                    in("dx") port,
                    out("al") _,
                    options(nomem, nostack),
                );
            }
        } else {
            unsafe { asm!("cli; hlt", options(nomem, nostack)) };
        }
        let dt = unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t0);
        record_sleep_return(dt);
    }
}

pub(super) fn probe_amd_cc6_port(is_hypervisor: bool) -> u16 {
    if is_hypervisor {
        return 0;
    }
    let leaf0 = __cpuid(0);
    let mut vendor = [0u8; 12];
    vendor[0..4].copy_from_slice(&leaf0.ebx.to_le_bytes());
    vendor[4..8].copy_from_slice(&leaf0.edx.to_le_bytes());
    vendor[8..12].copy_from_slice(&leaf0.ecx.to_le_bytes());
    if &vendor != b"AuthenticAMD" {
        return 0;
    }
    let leaf1 = __cpuid(1);
    let base_fam = (leaf1.eax >> 8) & 0xF;
    let ext_fam = (leaf1.eax >> 20) & 0xFF;
    let family = if base_fam == 0xF {
        base_fam + ext_fam
    } else {
        base_fam
    };
    if !matches!(family, 0x17 | 0x19 | 0x1A) {
        return 0;
    }
    let Ok(msr) = crate::ring0::safe_rdmsr(MSR_AMD_CSTATE_BASE_ADDR) else {
        return 0;
    };
    let base = (msr & 0xFFFF) as u16;
    if (0x100..=0xFFFE).contains(&base) {
        AMD_CSTATE_BASE_MSR.store(msr, Ordering::Release);
        if let Ok(cfg) = crate::ring0::safe_rdmsr(MSR_AMD_CSTATE_CFG) {
            AMD_CSTATE_CFG_MSR.store(cfg, Ordering::Release);
        }
        let mut valid_max = u32::MAX;
        for p in 0u32..8 {
            if let Ok(def) = crate::ring0::safe_rdmsr(MSR_AMD_PSTATE_DEF_BASE + p)
                && (def & (1u64 << 63)) != 0
            {
                valid_max = p;
            }
        }
        if valid_max != u32::MAX {
            AMD_IDLE_MAX_PSTATE.store(valid_max, Ordering::Release);
        }
        base + 1
    } else {
        0
    }
}

/// Only an interrupt ends the sleep of a core on this computer. A processor with CC6 works this way. A
/// processor without MWAIT has only `hlt`, and each emulator hides MWAIT.
pub fn sleeps_until_interrupt() -> bool {
    AMD_CC6_IO_PORT.load(Ordering::Acquire) != 0 || !USE_MWAIT_IDLE.load(Ordering::Acquire)
}

/// Returns true while this core sleeps until an interrupt.
pub fn sleeps(slot: usize) -> bool {
    slot < MAX_WORKERS && AP_IN_CC6[slot].load(Ordering::SeqCst)
}

pub(super) fn cares_for_sound(slot: usize) -> bool {
    slot == SOUND_SLOT
        && LAPIC_TICKS_PER_MS.load(Ordering::Acquire) != 0
        && crate::hda::stream::needs_spare_core()
}

/// Each worker of a long job calls this between two pieces of its share. The desktop core waits for the
/// job and no core is idle, so the physical sound core looks after the sound.
pub fn between_pieces(_worker: usize) {
    if cares_for_sound(current_physical_slot()) {
        crate::hda::stream::spare_core_looks(false);
    }
}

pub(super) fn sound_turn(last_epoch: u64) {
    crate::hda::stream::spare_core_looks(true);
    let turn = (spare_core::TURN_NS / 1_000_000) as u32;
    arm_ap_oneshot_timer_ticks(ap_lapic_ticks_per_ms().saturating_mul(turn));
    // New work sends an interrupt to a core that sleeps.
    AP_IN_CC6[SOUND_SLOT].store(true, Ordering::SeqCst);
    if DISPATCH.epoch.load(Ordering::SeqCst) == last_epoch {
        enter_deep_idle_sti();
    }
    AP_IN_CC6[SOUND_SLOT].store(false, Ordering::Release);
}

/// The sound starts. The core that looks after the device can be in a sleep without an end.
pub fn wake_sound_core() {
    // A write to this line ends a sleep in MWAIT.
    DISPATCH.epoch.fetch_add(0, Ordering::SeqCst);
    wake_sleeping_ap(SOUND_SLOT);
}

pub(super) fn wake_sleeping_ap(slot: usize) {
    if sleeps(slot) {
        let apic_id = PRIMARY_APIC_IDS[slot].load(Ordering::Acquire);
        if apic_id != u32::MAX {
            wake_ap(apic_id);
        }
    }
}

/// Appends the per-logical-thread `"core_idle"` telemetry array into a `/vm/status` JSON object.
pub fn append_core_idle_field_to_vm_status_json(out: &mut alloc::string::String) {
    use cranos_runtime::core_idle::{
        CoreIdleSample, append_core_idle_field_to_json_object, tsc_ticks_to_us,
        unpack_hw_clock_state,
    };

    let tsc_hz = cpu::tsc_hz();
    let now_tsc = unsafe { core::arch::x86_64::_rdtsc() };
    let total = online_cores().min(MAX_WORKERS);
    let mut samples = [CoreIdleSample {
        id: 0,
        apic_id: 0,
        primary: true,
        asleep_now: false,
        current_sleep_us: 0,
        sleep_returns: 0,
        sleep_us: 0,
        hw_clock: None,
    }; MAX_WORKERS];
    let mut count = 0usize;
    for (idx, slot) in CORE_IDLE.iter().take(total).enumerate() {
        let flags = slot.flags.load(Ordering::Acquire);
        if (flags & CORE_IDLE_ONLINE_BIT) == 0 && idx > 0 {
            continue;
        }
        let apic_id = slot.apic_id.load(Ordering::Relaxed);
        let entry_tsc = slot.sleep_entry_tsc.load(Ordering::Acquire);
        let asleep_now = entry_tsc != 0;
        let current_sleep_us = if asleep_now {
            tsc_ticks_to_us(now_tsc.saturating_sub(entry_tsc), tsc_hz)
        } else {
            0
        };
        samples[count] = CoreIdleSample {
            id: idx as u8,
            apic_id: if apic_id == u32::MAX { 0 } else { apic_id },
            primary: (flags & CORE_IDLE_PRIMARY_BIT) != 0 || idx == 0,
            asleep_now,
            current_sleep_us,
            sleep_returns: slot.sleep_returns.load(Ordering::Relaxed),
            sleep_us: tsc_ticks_to_us(slot.sleep_tsc.load(Ordering::Relaxed), tsc_hz),
            hw_clock: unpack_hw_clock_state(slot.last_hw_state.load(Ordering::Relaxed)),
        };
        count += 1;
    }
    append_core_idle_field_to_json_object(out, &samples[..count]);
}
