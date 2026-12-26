//! Kernel status and self-test diagnostics wrapper for
//! [`cranos_runtime::print_spool_policy`].

use alloc::string::String;

use cranos_runtime::kernel_tail_apps_pol_hotpath::{
    PrintSpoolKernelView, write_print_spool_policy_json, write_print_spool_selftest_json,
};
use cranos_runtime::print_spool_policy::{
    MAX_COPIES_PER_JOB, PrintSpoolPolicyConfig, PrintSpoolSelftestReport, run_selftest,
};

use crate::sync::SpinMutex;
use crate::{lock_screen, net};

struct KernelPrintSpoolState {
    policy: PrintSpoolPolicyConfig,
    last_selftest: Option<PrintSpoolSelftestReport>,
    queries: u64,
}

impl KernelPrintSpoolState {
    const fn new() -> Self {
        Self {
            policy: PrintSpoolPolicyConfig {
                generation: 1,
                default_target_id: 1,
                require_confirm_for_physical_print: true,
                block_lan_on_airgap: true,
                redact_titles_on_lock: true,
                max_pages_per_job: cranos_runtime::print_spool_policy::DEFAULT_MAX_PAGES_PER_JOB,
                max_payload_kib: cranos_runtime::print_spool_policy::DEFAULT_MAX_PAYLOAD_KIB,
                max_jobs_per_submitter:
                    cranos_runtime::print_spool_policy::DEFAULT_MAX_JOBS_PER_SUBMITTER,
                max_copies: MAX_COPIES_PER_JOB,
            },
            last_selftest: None,
            queries: 0,
        }
    }
}

static PRINT_SPOOL_STATE: SpinMutex<KernelPrintSpoolState> =
    SpinMutex::new(KernelPrintSpoolState::new());

/// Returns live lock-screen/airgap print portal status and `CRNPRN01` quotas
/// (`GET /desktop/print/policy`).
pub fn policy_json() -> String {
    let lock_screen_active = lock_screen::is_locked();
    let airgap_enabled = net::is_airgap();

    let (queries, cfg, last_selftest) = {
        let mut st = PRINT_SPOOL_STATE.lock();
        st.queries = st.queries.saturating_add(1);
        (st.queries, st.policy, st.last_selftest.clone())
    };

    let mut out = String::new();
    write_print_spool_policy_json(
        &mut out,
        &PrintSpoolKernelView {
            queries,
            policy: &cfg,
            lock_screen_active,
            airgap_enabled,
            last_selftest: last_selftest.as_ref(),
        },
    );
    out
}

/// Runs the built-in print portal, isolation, print-bomb quota, and `CRNPRN01` self-test
/// (`POST /desktop/print/selftest`).
pub fn selftest_json() -> Result<String, String> {
    let report = run_selftest();
    let passed = report.passed;
    let mut body = String::new();
    write_print_spool_selftest_json(&mut body, &report);
    {
        let mut st = PRINT_SPOOL_STATE.lock();
        st.last_selftest = Some(report);
    }
    if passed { Ok(body) } else { Err(body) }
}
