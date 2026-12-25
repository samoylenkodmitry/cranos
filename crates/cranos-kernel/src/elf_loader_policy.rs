#![forbid(unsafe_code)]
//! Kernel diagnostics and deterministic self-test endpoints for CranOS's hardened Ring-3
//! ELF binary admission (`W^X`, NX-stack, RELRO, ELF-bomb defense) and ASLR layout planner.

use alloc::format;
use alloc::string::String;

use crate::sync::SpinMutex;
use cranos_runtime::elf_loader_policy::{ElfLoaderPolicy, LoaderSelftestReport, run_selftest};

struct LoaderPolicyKernelState {
    policy: ElfLoaderPolicy,
    last_selftest: Option<LoaderSelftestReport>,
    selftest_runs: u64,
}

impl LoaderPolicyKernelState {
    const fn new() -> Self {
        Self {
            policy: ElfLoaderPolicy {
                require_wx_strict: true,
                require_pie_for_untrusted: true,
                require_relro_bind_now: true,
                require_aslr_entropy: true,
                stack_guard_pages: 4,
                max_memsz_mib: [512, 1_024, 512, 128],
            },
            last_selftest: None,
            selftest_runs: 0,
        }
    }
}

static LOADER_POLICY_STATE: SpinMutex<LoaderPolicyKernelState> =
    SpinMutex::new(LoaderPolicyKernelState::new());

/// Returns read-only JSON status for the hardened Ring-3 ELF loader policy.
pub fn status_json() -> String {
    let st = LOADER_POLICY_STATE.lock();
    st.policy
        .status_json(st.selftest_runs, st.last_selftest.as_ref())
}

/// Runs the deterministic in-memory ELF loader policy self-test and returns its JSON report.
pub fn selftest_json() -> String {
    let report = run_selftest();
    let body = format!("{}\n", report.to_json_object());
    let mut st = LOADER_POLICY_STATE.lock();
    st.selftest_runs = st.selftest_runs.saturating_add(1);
    st.last_selftest = Some(report);
    body
}
