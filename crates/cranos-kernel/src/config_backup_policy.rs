// Kernel status and selftest endpoints for the portable configuration backup bundle,
// transactional rollback restore, and two-step factory-reset guard (`GET /system/backup/policy`
// and `POST /system/backup/selftest`, #7 / #274 / #1).

use alloc::{format, string::String};

use cranos_runtime::config_backup_policy::{
    CONFIG_BACKUP_VERSION, ConfigBackupSelftestReport, ConfigDomain, ConfigStore,
    MAX_BUNDLE_PAYLOAD_BYTES, MAX_RESET_CHALLENGE_TTL_SECS, MAX_SECTION_PAYLOAD_BYTES,
    run_selftest,
};

use crate::sync::SpinMutex;

#[derive(Clone, Copy, Default)]
struct ConfigBackupKernelState {
    runs: u64,
    last_report: Option<ConfigBackupSelftestReport>,
}

static CONFIG_BACKUP_STATE: SpinMutex<ConfigBackupKernelState> =
    SpinMutex::new(ConfigBackupKernelState {
        runs: 0,
        last_report: None,
    });

// Returns read-only policy capabilities and selftest status for `GET /system/backup/policy`.
pub(crate) fn status_json() -> String {
    let store = ConfigStore::new();
    let (preserve_files, preserve_mem, preserve_snaps, wiped) = store.user_data_state();
    let locked = crate::lock_screen::is_locked();

    let guard = CONFIG_BACKUP_STATE.lock();
    let last_selftest = match &guard.last_report {
        Some(rep) => {
            let trimmed = rep.to_json();
            String::from(trimmed.trim_end())
        }
        None => String::from("null"),
    };

    format!(
        "{{\"ok\":true,\"codec_magic\":\"CRNBCK01\",\"codec_version\":{},\"domains\":{},\"max_section_bytes\":{},\"max_bundle_bytes\":{},\"max_challenge_ttl_secs\":{},\"screen_locked\":{},\"user_data_preserved\":{{\"files\":{},\"saved_memory\":{},\"snapshots\":{},\"factory_wiped\":{}}},\"selftest_runs\":{},\"last_selftest\":{}}}\n",
        CONFIG_BACKUP_VERSION,
        ConfigDomain::ALL.len(),
        MAX_SECTION_PAYLOAD_BYTES,
        MAX_BUNDLE_PAYLOAD_BYTES,
        MAX_RESET_CHALLENGE_TTL_SECS,
        locked,
        preserve_files,
        preserve_mem,
        preserve_snaps,
        wiped,
        guard.runs,
        last_selftest,
    )
}

// Runs `cranos_runtime::config_backup_policy::run_selftest` inside kernel space and returns JSON.
pub(crate) fn selftest_json() -> Result<String, String> {
    let report = run_selftest();
    let ok = report.ok;
    let json = report.to_json();
    let runs = {
        let mut guard = CONFIG_BACKUP_STATE.lock();
        guard.runs = guard.runs.saturating_add(1);
        guard.last_report = Some(report);
        guard.runs
    };
    let with_runs = match json.trim_end().strip_suffix('}') {
        Some(prefix) => format!("{prefix},\"runs\":{runs}}}\n"),
        None => json,
    };
    if ok { Ok(with_runs) } else { Err(with_runs) }
}
