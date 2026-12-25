//! Kernel status and self-test diagnostics wrapper for
//! [`cranos_runtime::print_spool_policy`].

use alloc::format;
use alloc::string::String;

use cranos_runtime::print_spool_policy::{
    MAX_COPIES_PER_JOB, MAX_SPOOL_JOBS, PRINT_POLICY_VERSION, PrintSpoolPolicyConfig,
    PrintSpoolSelftestReport, run_selftest,
};
use serde_json::json;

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
        let selftest = st.last_selftest.as_ref().map(|r| {
            json!({
                "passed": r.passed,
                "airgap_lan_block_verified": r.airgap_lan_block_verified,
                "physical_confirm_and_isolation_verified": r.physical_confirm_and_isolation_verified,
                "quota_and_payload_guard_verified": r.quota_and_payload_guard_verified,
                "title_sanitize_and_lock_redact_verified": r.title_sanitize_and_lock_redact_verified,
                "codec_crc_verified": r.codec_crc_verified,
                "detail": r.detail,
            })
        });
        (st.queries, st.policy, selftest)
    };

    let out = json!({
        "ok": true,
        "queries": queries,
        "codec": {
            "magic": "CRNPRN01",
            "version": PRINT_POLICY_VERSION,
            "generation": cfg.generation,
        },
        "policy": {
            "default_target_id": cfg.default_target_id,
            "require_confirm_for_physical_print": cfg.require_confirm_for_physical_print,
            "block_lan_on_airgap": cfg.block_lan_on_airgap,
            "redact_titles_on_lock": cfg.redact_titles_on_lock,
            "max_pages_per_job": cfg.max_pages_per_job,
            "max_payload_kib": cfg.max_payload_kib,
            "max_jobs_per_submitter": cfg.max_jobs_per_submitter,
            "max_copies": cfg.max_copies,
            "spool_ring_capacity": MAX_SPOOL_JOBS,
        },
        "portal_guards": {
            "container_physical_confirm_mandatory": true,
            "cross_container_job_isolation": true,
            "offline_pdf_export_available": true,
            "executable_magic_blocked": true,
        },
        "live_environment": {
            "lock_screen_active": lock_screen_active,
            "airgap_enabled": airgap_enabled,
            "lan_ipp_blocked": airgap_enabled && cfg.block_lan_on_airgap,
            "physical_dispatch_paused": lock_screen_active,
            "job_titles_redacted": lock_screen_active && cfg.redact_titles_on_lock,
        },
        "last_selftest": last_selftest,
    })
    .to_string();
    format!("{out}\n")
}

/// Runs the built-in print portal, isolation, print-bomb quota, and `CRNPRN01` self-test
/// (`POST /desktop/print/selftest`).
pub fn selftest_json() -> Result<String, String> {
    let report = run_selftest();
    let passed = report.passed;
    let body = format!("{}\n", report.to_json());
    {
        let mut st = PRINT_SPOOL_STATE.lock();
        st.last_selftest = Some(report);
    }
    if passed { Ok(body) } else { Err(body) }
}
