mod ipi;
mod regs;
mod state;
mod timer;

pub(super) use ipi::wake_all_primary_aps;
pub use ipi::{
    idle_wait_tick, interrupt_core, lapic_eoi, stop_bsp_lapic_for_warm_handoff, wake_ap, wake_bsp,
};
pub(super) use regs::Lapic;
pub(super) use state::{
    ALL_AP_APIC_IDS, ALL_AP_COUNT, BSP_APIC_ID, LAPIC_MMIO, LAPIC_READY, LAPIC_TICKS_PER_MS,
    LAPIC_TIMER_READY, LAPIC_TIMER_VECTOR, LAPIC_X2APIC, PRIMARY_APIC_IDS, PRIMARY_L3_IDS,
    current_lapic,
};
pub use state::{bsp_apic_id, lapic_timer_ready};
pub use timer::{
    ap_lapic_ticks_per_ms, ap_oneshot_timer_running, arm_ap_oneshot_timer_ticks, correct_timers,
    restore_ap_periodic_timer,
};
