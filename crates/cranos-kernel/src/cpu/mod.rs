mod calibrate;
mod clock;
mod features;
mod paging;
mod power;

pub use calibrate::{calibrate_tsc, hypervisor_lapic_div16_hz};
pub use clock::{
    begin_rate, busy_wait_us, clock_json, clock_source_name, clock_text, final_rate, moment,
    now_nanos, poll_rate, reanchor_clock_after_resume, tsc_hz,
};
pub use cranos_x86::regs::CpuFeatures;
pub use features::{
    cycles, cycles_since, detect_features, enable_nxe_on_current_core, enable_simd_on_current_core,
    rdmsr, wrmsr,
};
pub use paging::{PAT_UC_BITS, PAT_WC_BITS, configure_pat_wc, set_identity_range_cache_attr};
pub use power::{finish, reboot, reset_now};
