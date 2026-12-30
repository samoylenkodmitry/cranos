mod dedicated;
mod gpu_service;
mod parallel;
mod state;

pub use dedicated::{
    alloc_dedicated_ap, alloc_dedicated_aps_clustered, ap_l3_domain, available_dedicated_aps,
    cancel_unstarted_ap, guest_aps, has_reserved_dedicated_aps, is_ap_done,
    release_dedicated_ap_handle, sleeping_core, start_dedicated_aps, wake_for_spare_work,
    wake_reserved_dedicated_aps, wake_sleeping_core,
};
pub use gpu_service::{
    dedicated_ap_apic_id, is_dedicated_ap_done, release_dedicated_ap, spawn_dedicated_ap,
    wake_dedicated_ap,
};
pub use parallel::{cpu_relax, parallel_run, parallel_worker_snapshot};
pub use state::ApHandle;
pub(super) use state::{DEDICATED_SLOTS, DISPATCH, DONE, MAX_WORKERS, WorkFn};
