mod bringup;
mod dispatch;
mod idle;
mod lapic;
mod lifecycle;
mod trampoline;

pub use dispatch::{
    ApHandle, alloc_dedicated_ap, alloc_dedicated_aps_clustered, ap_l3_domain,
    available_dedicated_aps, cancel_unstarted_ap, cpu_relax, dedicated_ap_apic_id, guest_aps,
    has_reserved_dedicated_aps, is_ap_done, is_dedicated_ap_done, parallel_run,
    parallel_worker_snapshot, release_dedicated_ap, release_dedicated_ap_handle, sleeping_core,
    spawn_dedicated_ap, start_dedicated_aps, wake_dedicated_ap, wake_for_spare_work,
    wake_reserved_dedicated_aps, wake_sleeping_core,
};
pub use idle::{
    append_core_idle_field_to_vm_status_json, between_pieces, current_physical_slot,
    enter_deep_idle_sti, record_local_hw_clock_state, sleeps, sleeps_until_interrupt,
    wake_sound_core,
};
pub use lapic::{
    ap_lapic_ticks_per_ms, ap_oneshot_timer_running, arm_ap_oneshot_timer_ticks, bsp_apic_id,
    correct_timers, idle_wait_tick, interrupt_core, lapic_eoi, lapic_timer_ready,
    restore_ap_periodic_timer, stop_bsp_lapic_for_warm_handoff, wake_ap, wake_bsp,
};
pub use lifecycle::{
    begin_init, finish_init, online_cores, park_aps_for_warm_handoff, physical_cores,
    resume_after_s3, suspend_aps,
};
