mod bar1_guard;
mod control_pages;
mod probe;
mod types;
mod uart;
mod vmcb_io;
mod xsave_vmrun;

pub(in crate::svm) use bar1_guard::{
    DisplayBar1InnerGuard, DisplayBar1OuterGuard, configure_gpu_service_screen_info,
};
pub(crate) use control_pages::{ControlPagesLease, SvmProbePages, get_or_alloc_pages};
pub(in crate::svm) use control_pages::{map_npt_2mib, write_linux_e820, write_mp_tables_to_guest};
pub(crate) use probe::require_svm_caps;
pub use probe::{is_supported, probe, quiesce_for_warm_handoff, run_vmrun_probe};
pub(crate) use types::{
    AP_GPU_BLK_CHANNEL, GPU_SERVICE_LINUX_CMDLINE, LAST_WINDOW_H, LAST_WINDOW_PRESENTS,
    LAST_WINDOW_W,
};
pub(in crate::svm) use types::{
    AP_GPU_STOP, ActiveVrGuestGuard, DEFAULT_LINUX_CMDLINE, GuestRamBacking, LAST_EXIT_CODE,
    LAST_GUEST_RAX, PROBE_RUNS, PROGRAM_LINUX_CMDLINE, PROGRAM_LINUX_CMDLINE_ONE_CPU,
    SERVICE_EXIT_STAT_COUNT, SERVICE_EXIT_STATS, SERVICE_HALT_POLL_MAX_US,
    SERVICE_HALT_POLL_START_US, ServiceExitStat, service_exit_stats_snap,
};
pub use types::{
    DisposableGuestRam, GuestRegs, GuestRunResult, VmExecOutput, gpu_service_ap_needs_bsp_tick,
    has_active_vr_guest,
};
pub(crate) use uart::Uart16550;
pub(crate) use vmcb_io::{
    rd_u8, rd_u16, rd_u32, rd_u64, rdmsr, read_seg, read_vmcb_decode_assist_insn, wr_u8, wr_u16,
    wr_u32, wr_u64, write_seg, wrmsr,
};
pub(crate) use xsave_vmrun::{
    HostXsaveCaps, XsaveState, execute_vmrun_regs, handle_guest_xsetbv, probe_host_xsave_avx,
    run_vmrun_with_state,
};
