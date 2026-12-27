//! Kernel status and self-test diagnostics wrapper for
//! [`cranos_runtime::volume_health_policy`].

use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_policy_tail_hotpath::{
    StickRowView, VolumeHealthKernelView, write_volume_health_selftest_json,
    write_volume_health_status_json,
};
use cranos_runtime::volume_health_policy::{
    VolumeHealthSelftestReport, VolumePolicyTable, run_selftest,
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
    let raw_rows = sticks::rows();
    let mut ro_reasons: Vec<Option<String>> = Vec::with_capacity(raw_rows.len());
    for row in &raw_rows {
        ro_reasons.push(sticks::read_only(&row.vol));
    }
    let mut stick_views: Vec<StickRowView<'_>> = Vec::with_capacity(raw_rows.len());
    for (row, ro) in raw_rows.iter().zip(ro_reasons.iter()) {
        stick_views.push(StickRowView {
            vol: &row.vol,
            title: &row.title,
            open: row.open,
            ends: row.ends,
            read_only_reason: ro.as_deref(),
        });
    }

    let mut out = String::with_capacity(1024 + raw_rows.len() * 128);
    {
        let mut st = VOLUME_HEALTH_STATE.lock();
        st.queries = st.queries.saturating_add(1);
        write_volume_health_status_json(
            &mut out,
            &VolumeHealthKernelView {
                queries: st.queries,
                policy_generation: st.policy_table.generation,
                policy_rules: st.policy_table.rules.len(),
                esp_mounted,
                active_slot,
                esp_total_bytes,
                fat32_data_mounts: &fat32_data_mounts,
                ntfs_volume_count: ntfs_count,
                ntfs_summary: &ntfs_summary,
                sticks_busy,
                open_volumes: &open_sticks,
                stick_rows: &stick_views,
                last_selftest: st.last_selftest.as_ref(),
            },
        );
    }
    out
}

/// Runs the built-in multi-filesystem volume health, safe-eject, I/O-degrade, and `CRNVHL01`
/// codec self-test (`POST /storage/volumes/selftest`).
pub fn selftest_json() -> Result<String, String> {
    let report = run_selftest();
    let passed = report.passed;
    let mut body = String::with_capacity(384);
    write_volume_health_selftest_json(&mut body, &report);
    {
        let mut st = VOLUME_HEALTH_STATE.lock();
        st.last_selftest = Some(report);
    }
    if passed { Ok(body) } else { Err(body) }
}
