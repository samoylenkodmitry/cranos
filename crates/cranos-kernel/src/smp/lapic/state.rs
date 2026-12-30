use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use super::super::dispatch::MAX_WORKERS;
use super::regs::Lapic;

pub(super) const IA32_APIC_BASE_MSR: u32 = 0x1B;
pub(super) const IA32_X2APIC_ID_MSR: u32 = 0x802;
pub(super) const IA32_X2APIC_EOI_MSR: u32 = 0x80B;
pub(super) const IA32_X2APIC_SIVR_MSR: u32 = 0x80F;
pub(super) const IA32_X2APIC_ICR_MSR: u32 = 0x830;
pub(super) const IA32_X2APIC_LVT_TIMER_MSR: u32 = 0x832;
pub(super) const IA32_X2APIC_LVT_THERMAL_MSR: u32 = 0x833;
pub(super) const IA32_X2APIC_LVT_PERF_MSR: u32 = 0x834;
pub(super) const IA32_X2APIC_LVT_LINT0_MSR: u32 = 0x835;
pub(super) const IA32_X2APIC_LVT_LINT1_MSR: u32 = 0x836;
pub(super) const IA32_X2APIC_LVT_ERR_MSR: u32 = 0x837;
pub(super) const IA32_X2APIC_TIMER_INIT_MSR: u32 = 0x838;
pub(super) const IA32_X2APIC_TIMER_CUR_MSR: u32 = 0x839;
pub(super) const IA32_X2APIC_TIMER_DCR_MSR: u32 = 0x83E;

pub(super) const LAPIC_ID: usize = 0x020;
pub(super) const LAPIC_EOI: usize = 0x0B0;
pub(super) const LAPIC_SVR: usize = 0x0F0;
pub(super) const LAPIC_ICR_LO: usize = 0x300;
pub(super) const LAPIC_ICR_HI: usize = 0x310;
pub(super) const LAPIC_LVT_TIMER: usize = 0x320;
pub(super) const LAPIC_LVT_THERMAL: usize = 0x330;
pub(super) const LAPIC_LVT_PERF: usize = 0x340;
pub(super) const LAPIC_LVT_LINT0: usize = 0x350;
pub(super) const LAPIC_LVT_LINT1: usize = 0x360;
pub(super) const LAPIC_LVT_ERR: usize = 0x370;
pub(super) const LAPIC_TIMER_INIT: usize = 0x380;
pub(super) const LAPIC_TIMER_CUR: usize = 0x390;
pub(super) const LAPIC_TIMER_DCR: usize = 0x3E0;
pub(in super::super) const LAPIC_TIMER_VECTOR: u32 = 0x40;

pub(in super::super) static LAPIC_READY: AtomicBool = AtomicBool::new(false);
pub(in super::super) static LAPIC_X2APIC: AtomicBool = AtomicBool::new(false);
pub(in super::super) static LAPIC_MMIO: AtomicU64 = AtomicU64::new(0);
pub(in super::super) static LAPIC_TIMER_READY: AtomicBool = AtomicBool::new(false);
pub(in super::super) static LAPIC_TICKS_PER_MS: AtomicU32 = AtomicU32::new(0);
pub(in super::super) static BSP_APIC_ID: AtomicU32 = AtomicU32::new(0);
pub(in super::super) static PRIMARY_APIC_IDS: [AtomicU32; MAX_WORKERS] =
    [const { AtomicU32::new(u32::MAX) }; MAX_WORKERS];
pub(in super::super) static PRIMARY_L3_IDS: [AtomicU32; MAX_WORKERS] =
    [const { AtomicU32::new(0) }; MAX_WORKERS];
pub(in super::super) static ALL_AP_APIC_IDS: [AtomicU32; MAX_WORKERS] =
    [const { AtomicU32::new(u32::MAX) }; MAX_WORKERS];
pub(in super::super) static ALL_AP_COUNT: AtomicUsize = AtomicUsize::new(0);

pub(in super::super) fn current_lapic() -> Option<Lapic> {
    if !LAPIC_READY.load(Ordering::Acquire) {
        return None;
    }
    Some(Lapic {
        mmio: LAPIC_MMIO.load(Ordering::Relaxed),
        x2apic: LAPIC_X2APIC.load(Ordering::Relaxed),
    })
}

pub fn lapic_timer_ready() -> bool {
    LAPIC_TIMER_READY.load(Ordering::Acquire)
}

/// Returns the Local APIC ID of the boot processor (Core 0) for physical MSI/MSI-X targeting.
pub fn bsp_apic_id() -> u32 {
    BSP_APIC_ID.load(Ordering::Acquire)
}
