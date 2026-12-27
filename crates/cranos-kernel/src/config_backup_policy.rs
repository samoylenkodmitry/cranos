// Kernel status and selftest endpoints for the portable configuration backup bundle,
// transactional rollback restore, and two-step factory-reset guard (`GET /system/backup/policy`
// and `POST /system/backup/selftest`, #7 / #274 / #1).

use alloc::string::String;

use cranos_runtime::config_backup_policy::{ConfigBackupSelftestReport, ConfigStore, run_selftest};
use cranos_runtime::kernel_svmuefi_syscfg_policies_hotpath::{
    ConfigBackupStatusView, append_config_backup_selftest_json_into,
    append_config_backup_status_json_into,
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
    let (preserve_files, preserve_saved_memory, preserve_snapshots, factory_wiped) =
        store.user_data_state();
    let screen_locked = crate::lock_screen::is_locked();

    let (runs, last_report) = {
        let guard = CONFIG_BACKUP_STATE.lock();
        (guard.runs, guard.last_report)
    };

    let mut out = String::with_capacity(512);
    append_config_backup_status_json_into(
        &mut out,
        &ConfigBackupStatusView {
            screen_locked,
            preserve_files,
            preserve_saved_memory,
            preserve_snapshots,
            factory_wiped,
            selftest_runs: runs,
            last_report: last_report.as_ref(),
        },
    );
    out
}

// Runs `cranos_runtime::config_backup_policy::run_selftest` inside kernel space and returns JSON.
pub(crate) fn selftest_json() -> Result<String, String> {
    let report = run_selftest();
    let ok = report.ok;
    let runs = {
        let mut guard = CONFIG_BACKUP_STATE.lock();
        guard.runs = guard.runs.saturating_add(1);
        guard.last_report = Some(report);
        guard.runs
    };
    let mut out = String::with_capacity(160);
    append_config_backup_selftest_json_into(&mut out, &report, Some(runs), true);
    if ok { Ok(out) } else { Err(out) }
}
