//! Kernel status and self-test endpoints for Track F Stage 3 hermetic Ring-3 proc-macro &
//! `build.rs` execution sandboxing, env-scrubbing determinism, and macro-expansion bomb guard
//! (`GET /toolchain/proc-macro/policy`, `POST /toolchain/proc-macro/selftest`).

use alloc::format;
use alloc::string::String;

use cranos_runtime::proc_macro_sandbox::{
    DEFAULT_MAX_CARGO_DIRECTIVES, DEFAULT_MAX_MEMORY_MIB, DEFAULT_MAX_OUTPUT_KIB,
    DEFAULT_MAX_WALL_MS, DEFAULT_SOURCE_DATE_EPOCH, MAX_EXPANSION_CACHE_ENTRIES,
    PROC_MACRO_SANDBOX_ABI_VERSION, ProcMacroSandboxConfig, ProcMacroSandboxSelftestReport,
    run_selftest,
};

use crate::sync::SpinMutex;

struct ProcMacroSandboxKernelState {
    selftest_runs: u64,
    last_selftest: Option<ProcMacroSandboxSelftestReport>,
}

impl ProcMacroSandboxKernelState {
    const fn new() -> Self {
        Self {
            selftest_runs: 0,
            last_selftest: None,
        }
    }
}

static STATE: SpinMutex<ProcMacroSandboxKernelState> =
    SpinMutex::new(ProcMacroSandboxKernelState::new());

fn format_selftest(report: &ProcMacroSandboxSelftestReport) -> String {
    format!(
        "{{\"passed\":{},\"fs_and_ring_jail_verified\":{},\"env_scrub_determinism_verified\":{},\"bomb_and_quota_reclaim_verified\":{},\"expansion_cache_verified\":{},\"adversarial_probes_tested\":{},\"adversarial_probes_denied\":{},\"unauthorized_escapes\":{},\"leaked_invocation_slots\":{},\"codec_roundtrip_verified\":{}}}",
        report.passed,
        report.fs_and_ring_jail_verified,
        report.env_scrub_determinism_verified,
        report.bomb_and_quota_reclaim_verified,
        report.expansion_cache_verified,
        report.adversarial_probes_tested,
        report.adversarial_probes_denied,
        report.unauthorized_escapes,
        report.leaked_invocation_slots,
        report.codec_roundtrip_verified,
    )
}

/// JSON policy status payload for `GET /toolchain/proc-macro/policy`.
pub fn status_json() -> String {
    let default_crc32 = ProcMacroSandboxConfig::default().crc32().unwrap_or(0);
    let (selftest_runs, last_selftest) = {
        let guard = STATE.lock();
        (guard.selftest_runs, guard.last_selftest)
    };
    let last_json = match last_selftest {
        Some(ref report) => format_selftest(report),
        None => String::from("null"),
    };
    format!(
        "{{\"ok\":true,\"abi_version\":\"{PROC_MACRO_SANDBOX_ABI_VERSION:#018x}\",\"policy_magic\":\"CRNPMX01\",\"default_policy_crc32\":\"{default_crc32:#010x}\",\"ring3_only\":true,\"network_forbidden\":true,\"zero_alloc_hot_path\":true,\"expansion_cache_capacity\":{MAX_EXPANSION_CACHE_ENTRIES},\"defaults\":{{\"max_wall_ms\":{DEFAULT_MAX_WALL_MS},\"max_memory_mib\":{DEFAULT_MAX_MEMORY_MIB},\"max_output_kib\":{DEFAULT_MAX_OUTPUT_KIB},\"max_cargo_directives\":{DEFAULT_MAX_CARGO_DIRECTIVES},\"allow_build_script_subproc\":true,\"strict_env_scrubbing\":true,\"source_date_epoch\":{DEFAULT_SOURCE_DATE_EPOCH}}},\"selftest_runs\":{selftest_runs},\"last_selftest\":{last_json}}}\n"
    )
}

/// Run the deterministic proc-macro sandbox self-test for `POST /toolchain/proc-macro/selftest`.
pub fn selftest_json() -> String {
    let report = run_selftest();
    let selftest_runs = {
        let mut guard = STATE.lock();
        guard.selftest_runs = guard.selftest_runs.saturating_add(1);
        guard.last_selftest = Some(report);
        guard.selftest_runs
    };
    let report_json = format_selftest(&report);
    format!(
        "{{\"ok\":{},\"selftest_runs\":{selftest_runs},\"ring3_only\":true,\"network_forbidden\":true,\"report\":{report_json}}}\n",
        report.passed
    )
}
