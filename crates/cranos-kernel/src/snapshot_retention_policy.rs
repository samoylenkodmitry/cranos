//! Kernel status and self-test diagnostics wrapper for
//! [`cranos_runtime::snapshot_retention_policy`].

use alloc::string::String;

use cranos_runtime::kernel_policy_tail_hotpath::{
    SnapshotRetentionKernelView, parse_snapshot_store_summary,
    write_snapshot_retention_selftest_json, write_snapshot_retention_status_json,
};
use cranos_runtime::snapshot_retention_policy::{
    MIB, SnapshotRetentionPolicy, SnapshotRetentionSelftestReport, StoreGeometry, plan_compaction,
    run_selftest,
};

use crate::sync::SpinMutex;
use crate::{storage_bridge, vm_snapshot_store};

struct KernelSnapshotRetentionState {
    policy: SnapshotRetentionPolicy,
    last_selftest: Option<SnapshotRetentionSelftestReport>,
    queries: u64,
}

impl KernelSnapshotRetentionState {
    const fn new() -> Self {
        Self {
            policy: SnapshotRetentionPolicy {
                generation: 1,
                keep_revisions_per_app:
                    cranos_runtime::snapshot_retention_policy::DEFAULT_KEEP_REVISIONS_PER_APP,
                compaction_threshold_ppm:
                    cranos_runtime::snapshot_retention_policy::DEFAULT_COMPACTION_THRESHOLD_PPM,
                max_compaction_chunks_per_tick:
                    cranos_runtime::snapshot_retention_policy::DEFAULT_MAX_COMPACTION_CHUNKS_PER_TICK,
                grow_step_mib: cranos_runtime::snapshot_retention_policy::DEFAULT_GROW_STEP_MIB,
                max_store_capacity_mib:
                    cranos_runtime::snapshot_retention_policy::DEFAULT_MAX_STORE_CAPACITY_MIB,
                min_host_free_reserve_mib:
                    cranos_runtime::snapshot_retention_policy::DEFAULT_MIN_HOST_FREE_RESERVE_MIB,
                auto_evict_optional_prewarm: true,
            },
            last_selftest: None,
            queries: 0,
        }
    }
}

static SNAPSHOT_RETENTION_STATE: SpinMutex<KernelSnapshotRetentionState> =
    SpinMutex::new(KernelSnapshotRetentionState::new());

/// Returns live snapshot store retention, geometry, protection counts, and `CRNSNP01` policy JSON
/// (`GET /storage/snapshots/retention`).
pub fn status_json() -> String {
    let store_open = vm_snapshot_store::is_open();
    let notes_count = vm_snapshot_store::notes().len();
    let vol0_writable = storage_bridge::active_service_vol("vol0").map(|(_, writable)| writable);
    let raw_store = vm_snapshot_store::status_json();
    let summary = parse_snapshot_store_summary(&raw_store);

    let geometry = StoreGeometry {
        capacity_mib: summary.capacity_mib,
        live_bytes: summary.live_bytes,
        dead_reclaimable_bytes: 0,
        free_contiguous_bytes: summary
            .capacity_mib
            .saturating_mul(MIB)
            .saturating_sub(summary.live_bytes),
        host_volume_free_mib: 0,
        store_wipes_in_progress: summary.wipes,
        open_copies_sealing: summary.open_copies.is_some_and(|c| c > 0),
    };

    let mut out = String::with_capacity(1024);
    {
        let mut st = SNAPSHOT_RETENTION_STATE.lock();
        st.queries = st.queries.saturating_add(1);
        let compaction = match plan_compaction(&geometry, &st.policy, false) {
            cranos_runtime::snapshot_retention_policy::CompactionAction::NoCompactionNeeded => {
                "none_needed"
            }
            cranos_runtime::snapshot_retention_policy::CompactionAction::Deferred(_) => "deferred",
            cranos_runtime::snapshot_retention_policy::CompactionAction::CompactDeadChunks {
                ..
            } => "compact_dead_chunks",
        };
        write_snapshot_retention_status_json(
            &mut out,
            &SnapshotRetentionKernelView {
                queries: st.queries,
                policy: st.policy,
                store_open,
                vol0_writable,
                summary,
                geometry,
                notes_count,
                compaction_action: compaction,
                last_selftest: st.last_selftest.as_ref(),
            },
        );
    }
    out
}

/// Runs the built-in snapshot retention, compaction, growth-reserve, promotion, and `CRNSNP01`
/// codec self-test (`POST /storage/snapshots/retention/selftest`).
pub fn selftest_json() -> Result<String, String> {
    let report = run_selftest();
    let passed = report.passed;
    let mut body = String::with_capacity(384);
    write_snapshot_retention_selftest_json(&mut body, &report);
    {
        let mut st = SNAPSHOT_RETENTION_STATE.lock();
        st.last_selftest = Some(report);
    }
    if passed { Ok(body) } else { Err(body) }
}
