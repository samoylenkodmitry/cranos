mod amd;
mod sleep;
mod slots;
mod sound;
mod telemetry;

pub(super) use amd::{
    AMD_CC6_IO_PORT, AMD_CSTATE_CFG_MSR, AP_CSTATE_SYNCED, probe_amd_cc6_port,
    sync_amd_cstate_msrs_on_ap, throttle_parked_ap_pstate,
};
pub(super) use sleep::{
    AP_IDLE_SPINS, AP_IN_CC6, USE_MWAIT_IDLE, park_forever_deep, wake_sleeping_ap,
};
pub use sleep::{enter_deep_idle_sti, sleeps, sleeps_until_interrupt};
pub(super) use slots::{
    CORE_IDLE, NEXT_LOGICAL_SLOT, clear_sleep_enter, record_sleep_enter, record_sleep_return,
    set_local_slots,
};
pub use slots::{current_physical_slot, record_local_hw_clock_state};
pub use sound::{between_pieces, wake_sound_core};
pub(super) use sound::{cares_for_sound, sound_turn};
pub use telemetry::append_core_idle_field_to_vm_status_json;
