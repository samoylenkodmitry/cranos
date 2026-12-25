//! Kernel status and self-test diagnostics wrapper for
//! [`cranos_runtime::snapshot_retention_policy`].

use alloc::format;
use alloc::string::String;

use cranos_runtime::snapshot_retention_policy::{
    MIB, SNAPSHOT_RETENTION_VERSION, SnapshotClass, SnapshotRetentionPolicy,
    SnapshotRetentionSelftestReport, StoreGeometry, plan_compaction, run_selftest,
};
use serde_json::{Value, json};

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
    let raw_store: Option<Value> = serde_json::from_str(&vm_snapshot_store::status_json()).ok();

    let mounted = raw_store
        .as_ref()
        .and_then(|v| v.get("mounted"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let capacity_mib = raw_store
        .as_ref()
        .and_then(|v| v.get("capacity_mib"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let wipes = raw_store
        .as_ref()
        .and_then(|v| v.get("wipes"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let open_copies = raw_store
        .as_ref()
        .and_then(|v| v.get("open_copies"))
        .and_then(Value::as_u64);

    let mut live_bytes = 0u64;
    let mut slot_count = 0usize;
    let mut protected_user_slots = 0usize;
    let mut prewarm_base_slots = 0usize;
    let mut optional_prewarm_slots = 0usize;

    if let Some(slots) = raw_store
        .as_ref()
        .and_then(|v| v.get("slots"))
        .and_then(Value::as_array)
    {
        slot_count = slots.len();
        for s in slots {
            let app_key = s.get("app_key").and_then(Value::as_str).unwrap_or("");
            let prepared = s.get("prepared").and_then(Value::as_bool).unwrap_or(false);
            let mib = s.get("mib").and_then(Value::as_u64).unwrap_or(0);
            live_bytes = live_bytes.saturating_add(mib.saturating_mul(MIB));

            let class = if prepared {
                if app_key.starts_with("base:") {
                    SnapshotClass::PinnedPrewarmBase
                } else {
                    SnapshotClass::OptionalPrewarmCache
                }
            } else {
                SnapshotClass::classify_slot_key(app_key, false, false, false)
            };
            match class {
                SnapshotClass::FactoryRecovery
                | SnapshotClass::EncryptedLockedUserMemory
                | SnapshotClass::UserSavedAppState => protected_user_slots += 1,
                SnapshotClass::PinnedPrewarmBase => prewarm_base_slots += 1,
                _ => optional_prewarm_slots += 1,
            }
        }
    }

    let (queries, policy, last_selftest) = {
        let mut st = SNAPSHOT_RETENTION_STATE.lock();
        st.queries = st.queries.saturating_add(1);
        let selftest = st.last_selftest.as_ref().map(|r| {
            json!({
                "passed": r.passed,
                "reclaim_priority_order_verified": r.reclaim_priority_order_verified,
                "user_memory_protection_verified": r.user_memory_protection_verified,
                "compaction_budget_verified": r.compaction_budget_verified,
                "safe_growth_guard_verified": r.safe_growth_guard_verified,
                "promotion_integrity_verified": r.promotion_integrity_verified,
                "codec_crc_verified": r.codec_crc_verified,
                "detail": r.detail,
            })
        });
        (st.queries, st.policy, selftest)
    };

    let geometry = StoreGeometry {
        capacity_mib,
        live_bytes,
        dead_reclaimable_bytes: 0,
        free_contiguous_bytes: capacity_mib.saturating_mul(MIB).saturating_sub(live_bytes),
        host_volume_free_mib: 0,
        store_wipes_in_progress: wipes,
        open_copies_sealing: open_copies.is_some_and(|c| c > 0),
    };
    let compaction = match plan_compaction(&geometry, &policy, false) {
        cranos_runtime::snapshot_retention_policy::CompactionAction::NoCompactionNeeded => {
            "none_needed"
        }
        cranos_runtime::snapshot_retention_policy::CompactionAction::Deferred(_) => "deferred",
        cranos_runtime::snapshot_retention_policy::CompactionAction::CompactDeadChunks {
            ..
        } => "compact_dead_chunks",
    };

    let out = json!({
        "ok": true,
        "queries": queries,
        "codec": {
            "magic": "CRNSNP01",
            "version": SNAPSHOT_RETENTION_VERSION,
            "generation": policy.generation,
        },
        "policy": {
            "keep_revisions_per_app": policy.keep_revisions_per_app,
            "compaction_threshold_ppm": policy.compaction_threshold_ppm,
            "max_compaction_chunks_per_tick": policy.max_compaction_chunks_per_tick,
            "grow_step_mib": policy.grow_step_mib,
            "max_store_capacity_mib": policy.max_store_capacity_mib,
            "min_host_free_reserve_mib": policy.min_host_free_reserve_mib,
            "auto_evict_optional_prewarm": policy.auto_evict_optional_prewarm,
        },
        "store": {
            "open": store_open,
            "mounted": mounted,
            "vol0_writable": vol0_writable,
            "capacity_mib": capacity_mib,
            "live_bytes": live_bytes,
            "dead_ratio_ppm": geometry.dead_ratio_ppm(),
            "wipes_in_progress": wipes,
            "open_copies_sealing": open_copies,
            "slot_count": slot_count,
            "protected_user_slots": protected_user_slots,
            "prewarm_base_slots": prewarm_base_slots,
            "optional_prewarm_slots": optional_prewarm_slots,
            "notes_count": notes_count,
            "compaction_action": compaction,
        },
        "last_selftest": last_selftest,
    })
    .to_string();
    format!("{out}\n")
}

/// Runs the built-in snapshot retention, compaction, growth-reserve, promotion, and `CRNSNP01`
/// codec self-test (`POST /storage/snapshots/retention/selftest`).
pub fn selftest_json() -> Result<String, String> {
    let report = run_selftest();
    let passed = report.passed;
    let body = format!("{}\n", report.to_json());
    {
        let mut st = SNAPSHOT_RETENTION_STATE.lock();
        st.last_selftest = Some(report);
    }
    if passed { Ok(body) } else { Err(body) }
}
