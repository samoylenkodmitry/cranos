#![forbid(unsafe_code)]
//! Live kernel endpoints for CranOS's unified Ring-3 VMM guest profile registry
//! (`GET /vmm/profiles`) and deterministic in-kernel verification (`POST /vmm/profiles/selftest`).

use alloc::string::String;

use cranos_runtime::vmm_guest_profiles::{
    VmmGuestProfilesSelftestReport, WindowsLiveReadiness, run_vmm_guest_profiles_selftest,
    write_vmm_profiles_json_into, write_vmm_selftest_json_into,
};

use crate::sync::SpinMutex;

struct VmmProfilesKernelState {
    selftest_runs: u64,
    last_report: Option<VmmGuestProfilesSelftestReport>,
}

impl VmmProfilesKernelState {
    const fn new() -> Self {
        Self {
            selftest_runs: 0,
            last_report: None,
        }
    }
}

static STATE: SpinMutex<VmmProfilesKernelState> = SpinMutex::new(VmmProfilesKernelState::new());

fn live_windows_readiness() -> WindowsLiveReadiness<'static> {
    let ovmf_path = crate::svm_uefi::resolve_default_firmware_path();
    WindowsLiveReadiness {
        hardware_virt_backend: crate::build_service::active_linux_guest_backend().unwrap_or("none"),
        ovmf_firmware_present: ovmf_path.is_some(),
        ovmf_firmware_path: ovmf_path,
        stored_snapshot_present: crate::svm_uefi::stored::is_there(),
        uefi_running: crate::svm_uefi::is_running(),
        agent_mode_enabled: crate::svm_uefi::is_agent_mode_enabled(),
    }
}

pub fn profiles_json() -> String {
    let win_live = live_windows_readiness();
    let (runs, last_passed) = {
        let st = STATE.lock();
        (st.selftest_runs, st.last_report.map(|r| r.passed))
    };
    let mut out = String::with_capacity(1536);
    write_vmm_profiles_json_into(&mut out, &win_live, runs, last_passed);
    out
}

pub fn selftest_json() -> String {
    let arena_before = crate::mem::vm_arena_used_bytes() as u64;
    let report = run_vmm_guest_profiles_selftest();
    let arena_after = crate::mem::vm_arena_used_bytes() as u64;
    let win_live = live_windows_readiness();
    let runs = {
        let mut st = STATE.lock();
        st.selftest_runs = st.selftest_runs.saturating_add(1);
        st.last_report = Some(report);
        st.selftest_runs
    };
    let mut out = String::with_capacity(1024);
    write_vmm_selftest_json_into(
        &mut out,
        &report,
        &win_live,
        runs,
        arena_before,
        arena_after,
    );
    out
}
