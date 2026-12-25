//! Kernel status and self-test diagnostics wrapper for
//! [`cranos_runtime::volume_health_policy`].

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::volume_health_policy::{
    VOLUME_POLICY_VERSION, VolumeHealthSelftestReport, VolumePolicyTable, run_selftest,
};

use crate::sync::SpinMutex;
use crate::{boot_slots, fat32, ntfs, sticks};

struct VolumeHealthKernelState {
    policy_table: VolumePolicyTable,
    last_selftest: Option<VolumeHealthSelftestReport>,
    queries: u64,
}

impl VolumeHealthKernelState {
    const fn new() -> Self {
        Self {
            policy_table: VolumePolicyTable::new(),
            last_selftest: None,
            queries: 0,
        }
    }
}

static VOLUME_HEALTH_STATE: SpinMutex<VolumeHealthKernelState> =
    SpinMutex::new(VolumeHealthKernelState::new());

/// Returns JSON status covering mounted ESP/FAT32/NTFS/removable stick health state and
/// latest `CRNVHL01` policy metadata (`GET /storage/volumes/health`).
pub fn health_json() -> String {
    let esp_mounted = boot_slots::mounted();
    let active_slot = boot_slots::active_slot_label();
    let esp_total_bytes = fat32::esp_total_bytes();
    let fat32_data_mounts = fat32::data_mounts();
    let ntfs_count = ntfs::volume_count();
    let ntfs_summary = ntfs::summary_line();
    let sticks_busy = sticks::is_busy();
    let open_sticks = sticks::open_volumes();
    let stick_rows: Vec<serde_json::Value> = sticks::rows()
        .into_iter()
        .map(|row| {
            let ro_reason = sticks::read_only(&row.vol);
            serde_json::json!({
                "vol": row.vol,
                "title": row.title,
                "open": row.open,
                "ends": row.ends,
                "read_only_reason": ro_reason,
            })
        })
        .collect();

    let (queries, policy_gen, policy_rules, last_selftest) = {
        let mut st = VOLUME_HEALTH_STATE.lock();
        st.queries = st.queries.saturating_add(1);
        (
            st.queries,
            st.policy_table.generation,
            st.policy_table.rules.len(),
            st.last_selftest.as_ref().map(|r| {
                serde_json::json!({
                    "passed": r.passed,
                    "ntfs_hibernated_downgraded": r.ntfs_hibernated_downgraded,
                    "esp_privilege_enforced": r.esp_privilege_enforced,
                    "safe_eject_verified": r.safe_eject_verified,
                    "surprise_removal_dirty_verified": r.surprise_removal_dirty_verified,
                    "io_degrade_verified": r.io_degrade_verified,
                    "codec_crc_verified": r.codec_crc_verified,
                    "probes_denied": r.probes_denied,
                    "detail": r.detail,
                })
            }),
        )
    };

    let out = serde_json::json!({
        "ok": true,
        "queries": queries,
        "policy": {
            "magic": "CRNVHL01",
            "version": VOLUME_POLICY_VERSION,
            "generation": policy_gen,
            "rules": policy_rules,
        },
        "esp": {
            "mounted": esp_mounted,
            "active_slot": active_slot,
            "total_bytes": esp_total_bytes,
            "requires_system_update_for_rw": true,
        },
        "fat32_data_mounts": fat32_data_mounts,
        "ntfs": {
            "volume_count": ntfs_count,
            "summary": ntfs_summary,
        },
        "removable_sticks": {
            "busy": sticks_busy,
            "open_volumes": open_sticks,
            "rows": stick_rows,
        },
        "last_selftest": last_selftest,
    })
    .to_string();
    format!("{out}\n")
}

/// Runs the built-in multi-filesystem volume health, safe-eject, I/O-degrade, and `CRNVHL01`
/// codec self-test (`POST /storage/volumes/selftest`).
pub fn selftest_json() -> Result<String, String> {
    let report = run_selftest();
    let passed = report.passed;
    let body = format!("{}\n", report.to_json());
    {
        let mut st = VOLUME_HEALTH_STATE.lock();
        st.last_selftest = Some(report);
    }
    if passed { Ok(body) } else { Err(body) }
}
