//! Kernel status and self-test endpoints for per-app/container Energy Impact monitoring,
//! runaway-background App-Nap throttling, 8-sample monotonic leak-slope detection, and
//! non-destructive hang containment (`GET /system/app-watchdog/policy`,
//! `POST /system/app-watchdog/selftest`).

use alloc::format;
use alloc::string::String;

use cranos_runtime::app_watchdog_policy::{
    APP_WATCHDOG_ABI_VERSION, AppWatchdogSelftestReport, DEFAULT_BG_CPU_THRESHOLD_PERMILLE,
    DEFAULT_BG_THROTTLE_CAP_PERMILLE, DEFAULT_DISK_THRASH_IOPS, DEFAULT_ENERGY_DRAIN_THRESHOLD,
    DEFAULT_EPHEMERAL_HARD_RSS_KIB, DEFAULT_HANG_THRESHOLD_MS, DEFAULT_LEAK_SLOPE_KIB_PER_SAMPLE,
    DEFAULT_RUNAWAY_DWELL_SAMPLES, MAX_WATCHED_APPS, RSS_HISTORY_WINDOW, WatchdogPolicyConfig,
    run_selftest,
};

use crate::sync::SpinMutex;

struct AppWatchdogKernelState {
    selftest_runs: u64,
    last_selftest: Option<AppWatchdogSelftestReport>,
}

impl AppWatchdogKernelState {
    const fn new() -> Self {
        Self {
            selftest_runs: 0,
            last_selftest: None,
        }
    }
}

static STATE: SpinMutex<AppWatchdogKernelState> = SpinMutex::new(AppWatchdogKernelState::new());

fn format_selftest(report: &AppWatchdogSelftestReport) -> String {
    format!(
        "{{\"passed\":{},\"energy_scoring_verified\":{},\"app_nap_and_refocus_verified\":{},\"leak_slope_detector_verified\":{},\"safety_invariants_verified\":{},\"adversarial_probes_tested\":{},\"forbidden_containment_actions\":{},\"codec_roundtrip_verified\":{}}}",
        report.passed,
        report.energy_scoring_verified,
        report.app_nap_and_refocus_verified,
        report.leak_slope_detector_verified,
        report.safety_invariants_verified,
        report.adversarial_probes_tested,
        report.forbidden_containment_actions,
        report.codec_roundtrip_verified,
    )
}

/// JSON policy status payload for `GET /system/app-watchdog/policy`.
pub fn status_json() -> String {
    let default_crc32 = WatchdogPolicyConfig::default().crc32().unwrap_or(0);
    let (selftest_runs, last_selftest) = {
        let guard = STATE.lock();
        (guard.selftest_runs, guard.last_selftest)
    };
    let last_json = match last_selftest {
        Some(ref report) => format_selftest(report),
        None => String::from("null"),
    };
    format!(
        "{{\"ok\":true,\"abi_version\":\"{APP_WATCHDOG_ABI_VERSION:#018x}\",\"policy_magic\":\"CRNWAT01\",\"default_policy_crc32\":\"{default_crc32:#010x}\",\"zero_alloc_hot_path\":true,\"max_watched_apps\":{MAX_WATCHED_APPS},\"rss_history_window\":{RSS_HISTORY_WINDOW},\"defaults\":{{\"app_nap_enabled\":true,\"battery_strict_mode\":true,\"bg_cpu_threshold_permille\":{DEFAULT_BG_CPU_THRESHOLD_PERMILLE},\"runaway_dwell_samples\":{DEFAULT_RUNAWAY_DWELL_SAMPLES},\"hang_threshold_ms\":{DEFAULT_HANG_THRESHOLD_MS},\"leak_slope_kib_per_sample\":{DEFAULT_LEAK_SLOPE_KIB_PER_SAMPLE},\"bg_throttle_cap_permille\":{DEFAULT_BG_THROTTLE_CAP_PERMILLE},\"disk_thrash_iops\":{DEFAULT_DISK_THRASH_IOPS},\"energy_drain_threshold\":{DEFAULT_ENERGY_DRAIN_THRESHOLD},\"ephemeral_hard_rss_kib\":{DEFAULT_EPHEMERAL_HARD_RSS_KIB}}},\"selftest_runs\":{selftest_runs},\"last_selftest\":{last_json}}}\n"
    )
}

/// Run the deterministic app watchdog policy self-test for `POST /system/app-watchdog/selftest`.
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
        "{{\"ok\":{},\"selftest_runs\":{selftest_runs},\"report\":{report_json}}}\n",
        report.passed
    )
}
