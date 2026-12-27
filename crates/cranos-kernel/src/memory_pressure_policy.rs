use alloc::string::String;

use cranos_runtime::fb_kvm_stream_hotpath::{
    MemoryPressureKernelStatusView, write_memory_pressure_kernel_selftest_json,
    write_memory_pressure_kernel_status_json,
};
use cranos_runtime::kernel_audio_acpi_native_hotpath::display_to_string;
use cranos_runtime::memory_pressure_policy::{
    MAX_RECLAIM_ACTIONS, MemoryPressurePolicy, MemoryPressureSelftestReport, MemorySnapshot,
    PressureState, ReclaimAction, TenantId, TenantMemoryInfo, TenantRole, evaluate_pressure_into,
    run_selftest,
};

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

    let mut out = String::with_capacity(768);
    let mut report_scratch = String::with_capacity(if last.is_some() { 384 } else { 0 });
    write_memory_pressure_kernel_status_json(
        &mut out,
        &mut report_scratch,
        &MemoryPressureKernelStatusView {
            snapshot,
            model_arena_used_mib: model_mib,
            guest_ram_used_mib: guests_mib,
            pressure,
            eval,
            policy,
            selftest_runs: runs,
            last_report: last,
        },
    );
    out
}

pub(crate) fn selftest_json() -> Result<String, String> {
    let report = run_selftest().map_err(|e| display_to_string(&e, 64))?;
    let runs = {
        let mut guard = MEMORY_PRESSURE_STATE.lock();
        guard.selftest_runs = guard.selftest_runs.saturating_add(1);
        guard.last_report = Some(report);
        guard.selftest_runs
    };
    let mut out = String::with_capacity(384);
    let mut report_scratch = String::with_capacity(384);
    write_memory_pressure_kernel_selftest_json(&mut out, &mut report_scratch, runs, &report);
    Ok(out)
}
