use alloc::format;
use alloc::string::String;

use cranos_runtime::memory_pressure_policy::{
    MAX_RECLAIM_ACTIONS, MEMORY_PRESSURE_VERSION, MemoryPressurePolicy,
    MemoryPressureSelftestReport, MemorySnapshot, PressureState, ReclaimAction, TenantId,
    TenantMemoryInfo, TenantRole, evaluate_pressure_into, run_selftest,
};
use serde_json::{Value, json};

use crate::mem;
use crate::sync::SpinMutex;

struct KernelMemoryPressureState {
    policy: MemoryPressurePolicy,
    pressure: PressureState,
    selftest_runs: u64,
    last_report: Option<MemoryPressureSelftestReport>,
}

impl KernelMemoryPressureState {
    const fn new() -> Self {
        Self {
            policy: MemoryPressurePolicy {
                elevated_enter_pct: 18,
                elevated_exit_pct: 22,
                high_enter_pct: 10,
                high_exit_pct: 14,
                critical_enter_pct: 4,
                critical_exit_pct: 7,
                max_compressed_pool_pct: 12,
                default_balloon_floor_pct: 35,
                max_reclaim_actions: 16,
                allow_compression: true,
            },
            pressure: PressureState::new(),
            selftest_runs: 0,
            last_report: None,
        }
    }
}

static MEMORY_PRESSURE_STATE: SpinMutex<KernelMemoryPressureState> =
    SpinMutex::new(KernelMemoryPressureState::new());

fn report_json(r: MemoryPressureSelftestReport) -> Value {
    json!({
        "hysteresis_verified": r.hysteresis_verified,
        "staged_reclaim_verified": r.staged_reclaim_verified,
        "balloon_floor_verified": r.balloon_floor_verified,
        "system_oom_immunity_verified": r.system_oom_immunity_verified,
        "codec_verified": r.codec_verified,
    })
}

pub(crate) fn status_json() -> String {
    let stats = mem::stats();
    let free_guest_bytes = mem::free_guest_ram_bytes();
    let vm_arena_bytes = mem::vm_arena_used_bytes();
    let sparse_guest_bytes = mem::sparse_guest_ram_bytes();

    let total_ram_mib = ((stats.total_bytes >> 20).max(1)).min(u32::MAX as usize) as u32;
    let approx_free_bytes = stats
        .total_bytes
        .saturating_sub(stats.allocated_bytes)
        .saturating_sub(stats.model_arena_used)
        .saturating_sub(vm_arena_bytes)
        .saturating_sub(sparse_guest_bytes)
        .max(free_guest_bytes);
    let free_ram_mib = ((approx_free_bytes >> 20).min(total_ram_mib as usize)) as u32;

    let snapshot = MemorySnapshot {
        total_ram_mib,
        free_ram_mib,
        clean_cache_mib: 0,
        llm_optional_cache_mib: 0,
        compressed_pool_used_mib: 0,
    };

    let host_kernel_mib = (stats.allocated_bytes >> 20).min(u32::MAX as usize) as u32;
    let model_mib = (stats.model_arena_used >> 20).min(u32::MAX as usize) as u32;
    let guests_mib =
        (vm_arena_bytes.saturating_add(sparse_guest_bytes) >> 20).min(u32::MAX as usize) as u32;

    let live_tenants = [
        TenantMemoryInfo {
            tenant_id: TenantId(1),
            role: TenantRole::HostKernel,
            rss_mib: host_kernel_mib,
            min_working_set_mib: host_kernel_mib,
            balloon_reclaimable_mib: 0,
            cold_compressible_mib: 0,
            has_unsaved_user_data: false,
            active_recently: true,
            protection_override: None,
        },
        TenantMemoryInfo {
            tenant_id: TenantId(2),
            role: TenantRole::LoadedLlmModel,
            rss_mib: model_mib,
            min_working_set_mib: model_mib,
            balloon_reclaimable_mib: 0,
            cold_compressible_mib: 0,
            has_unsaved_user_data: false,
            active_recently: model_mib > 0,
            protection_override: None,
        },
        TenantMemoryInfo {
            tenant_id: TenantId(3),
            role: TenantRole::BackgroundContainer,
            rss_mib: guests_mib,
            min_working_set_mib: guests_mib / 2,
            balloon_reclaimable_mib: 0,
            cold_compressible_mib: 0,
            has_unsaved_user_data: false,
            active_recently: guests_mib > 0,
            protection_override: None,
        },
    ];

    let mut actions = [ReclaimAction::TrimCleanCache {
        target_reclaim_mib: 0,
    }; MAX_RECLAIM_ACTIONS];

    let (policy, eval, pressure, runs, last) = {
        let mut guard = MEMORY_PRESSURE_STATE.lock();
        let policy = guard.policy;
        let eval = evaluate_pressure_into(
            &policy,
            &mut guard.pressure,
            &snapshot,
            &live_tenants,
            &mut actions,
        )
        .ok();
        (
            policy,
            eval,
            guard.pressure,
            guard.selftest_runs,
            guard.last_report,
        )
    };

    let body = json!({
        "ok": true,
        "version": MEMORY_PRESSURE_VERSION,
        "snapshot": {
            "total_ram_mib": snapshot.total_ram_mib,
            "free_ram_mib": snapshot.free_ram_mib,
            "free_pct_tenths": snapshot.free_pct_tenths(),
            "model_arena_used_mib": model_mib,
            "guest_ram_used_mib": guests_mib,
        },
        "state": {
            "tier": pressure.tier().as_str(),
            "transitions": pressure.transitions(),
            "oom_terminations_planned": pressure.oom_terminations_planned(),
            "unkillable_exhaustions": pressure.unkillable_exhaustions(),
            "planned_actions": eval.map_or(0, |r| r.action_count),
            "deficit_mib": eval.map_or(0, |r| r.deficit_mib),
            "critical_unkillable_exhaustion": eval.is_some_and(|r| r.critical_unkillable_exhaustion),
        },
        "policy": {
            "elevated_enter_pct": policy.elevated_enter_pct,
            "elevated_exit_pct": policy.elevated_exit_pct,
            "high_enter_pct": policy.high_enter_pct,
            "high_exit_pct": policy.high_exit_pct,
            "critical_enter_pct": policy.critical_enter_pct,
            "critical_exit_pct": policy.critical_exit_pct,
            "max_compressed_pool_pct": policy.max_compressed_pool_pct,
            "default_balloon_floor_pct": policy.default_balloon_floor_pct,
            "max_reclaim_actions": policy.max_reclaim_actions,
            "allow_compression": policy.allow_compression,
        },
        "selftest": {
            "runs": runs,
            "last": last.map(report_json),
        },
    })
    .to_string();
    format!("{body}\n")
}

pub(crate) fn selftest_json() -> Result<String, String> {
    let report = run_selftest().map_err(|e| format!("{e}"))?;
    let runs = {
        let mut guard = MEMORY_PRESSURE_STATE.lock();
        guard.selftest_runs = guard.selftest_runs.saturating_add(1);
        guard.last_report = Some(report);
        guard.selftest_runs
    };
    let body = json!({
        "ok": true,
        "version": MEMORY_PRESSURE_VERSION,
        "selftest_runs": runs,
        "report": report_json(report),
    })
    .to_string();
    Ok(format!("{body}\n"))
}
