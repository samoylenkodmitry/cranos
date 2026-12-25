//! Kernel status and self-test endpoints for the Track F Section 9 differential compiler parity,
//! 3x clean-build determinism, 100-cancel zero-leak, and `<50 ms` desktop responsiveness harness
//! (`GET /toolchain/differential/status`, `POST /toolchain/differential/selftest`).

use alloc::format;
use alloc::string::String;

use cranos_runtime::compiler_differential::{
    COMPILER_DIFFERENTIAL_ABI_VERSION, DESKTOP_P99_BUDGET_US, DifferentialAcceptanceReport,
    MAX_CANCEL_REVOCATION_MS, MIN_CANCEL_STRESS_CYCLES, MIN_DIFFERENTIAL_PROGRAMS,
    REQUIRED_CLEAN_BUILDS, run_selftest,
};

use crate::sync::SpinMutex;

struct CompilerDifferentialState {
    selftest_runs: u64,
    last_report: Option<DifferentialAcceptanceReport>,
}

impl CompilerDifferentialState {
    const fn new() -> Self {
        Self {
            selftest_runs: 0,
            last_report: None,
        }
    }
}

static STATE: SpinMutex<CompilerDifferentialState> =
    SpinMutex::new(CompilerDifferentialState::new());

fn hex_32(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

fn format_report(report: &DifferentialAcceptanceReport) -> String {
    let crc = report.crc32();
    let corpus_hex = hex_32(&report.corpus_digest);
    let artifact_hex = hex_32(&report.artifact_sha256);
    format!(
        "{{\"passed\":{},\"codec_magic\":\"CRNDIF01\",\"crc32\":\"{crc:#010x}\",\"programs_tested\":{},\"programs_matched\":{},\"compile_fail_verified\":{},\"clean_builds_verified\":{},\"worst_perf_ratio_permille\":{},\"total_network_calls\":{},\"total_linux_guest_launches\":{},\"cancel_cycles_completed\":{},\"max_revocation_ms\":{},\"leaked_pages\":{},\"leaked_grants\":{},\"leaked_fds\":{},\"leaked_handles\":{},\"latency_samples\":{},\"latency_p50_us\":{},\"latency_p95_us\":{},\"latency_p99_us\":{},\"latency_max_us\":{},\"throttle_events\":{},\"pause_events\":{},\"corpus_digest\":\"{corpus_hex}\",\"artifact_sha256\":\"{artifact_hex}\"}}",
        report.passed,
        report.programs_tested,
        report.programs_matched,
        report.compile_fail_verified,
        report.clean_builds_verified,
        report.worst_perf_ratio_permille,
        report.total_network_calls,
        report.total_linux_guest_launches,
        report.cancel_cycles_completed,
        report.max_revocation_ms,
        report.leaked_pages,
        report.leaked_grants,
        report.leaked_fds,
        report.leaked_handles,
        report.latency_samples,
        report.latency_p50_us,
        report.latency_p95_us,
        report.latency_p99_us,
        report.latency_max_us,
        report.throttle_events,
        report.pause_events,
    )
}

/// JSON status payload for `GET /toolchain/differential/status`.
pub fn status_json() -> String {
    let (selftest_runs, last_report) = {
        let guard = STATE.lock();
        (guard.selftest_runs, guard.last_report)
    };
    let last_json = match last_report {
        Some(ref report) => format_report(report),
        None => String::from("null"),
    };
    format!(
        "{{\"ok\":true,\"abi_version\":\"{COMPILER_DIFFERENTIAL_ABI_VERSION:#018x}\",\"report_magic\":\"CRNDIF01\",\"gates\":{{\"min_differential_programs\":{MIN_DIFFERENTIAL_PROGRAMS},\"required_clean_builds\":{REQUIRED_CLEAN_BUILDS},\"max_perf_ratio_permille\":1500,\"max_cancel_revocation_ms\":{MAX_CANCEL_REVOCATION_MS},\"min_cancel_stress_cycles\":{MIN_CANCEL_STRESS_CYCLES},\"desktop_p99_budget_us\":{DESKTOP_P99_BUDGET_US},\"max_network_calls\":0,\"max_linux_guest_launches\":0}},\"selftest_runs\":{selftest_runs},\"last_report\":{last_json}}}\n"
    )
}

/// Run the deterministic Section 9 compiler differential acceptance self-test for
/// `POST /toolchain/differential/selftest`.
pub fn selftest_json() -> String {
    let report = run_selftest();
    let selftest_runs = {
        let mut guard = STATE.lock();
        guard.selftest_runs = guard.selftest_runs.saturating_add(1);
        guard.last_report = Some(report);
        guard.selftest_runs
    };
    let report_json = format_report(&report);
    format!(
        "{{\"ok\":{},\"selftest_runs\":{selftest_runs},\"report\":{report_json}}}\n",
        report.passed
    )
}
