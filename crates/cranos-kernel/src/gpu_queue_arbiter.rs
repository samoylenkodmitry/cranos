use alloc::string::String;

use cranos_runtime::gpu_queue_arbiter::{
    GpuArbiter, GpuArbiterPolicy, GpuArbiterSelftestReport, GpuTenantClass, GpuTenantId,
    VramRebalanceAction, run_selftest,
};
use cranos_runtime::kernel_audio_acpi_native_hotpath::display_to_string;
use cranos_runtime::kernel_policy_endpoints_hotpath::{
    GpuArbiterStatusView, write_gpu_arbiter_selftest_json_into, write_gpu_arbiter_status_json_into,
};

use crate::sync::SpinMutex;
use crate::vram_arbiter;

struct KernelGpuArbiterState {
    policy: GpuArbiterPolicy,
    selftest_runs: u64,
    last_report: Option<GpuArbiterSelftestReport>,
}

impl KernelGpuArbiterState {
    const fn new() -> Self {
        Self {
            policy: GpuArbiterPolicy {
                driver_gsp_reserve_mib: 512,
                safety_headroom_mib: 128,
                vr_slice_us: 4_000,
                venus_slice_us: 8_000,
                idle_llm_slice_us: 16_000,
                starvation_age_us: 32_000,
                max_queued_jobs_per_tenant: 16,
            },
            selftest_runs: 0,
            last_report: None,
        }
    }
}

static GPU_ARBITER_STATE: SpinMutex<KernelGpuArbiterState> =
    SpinMutex::new(KernelGpuArbiterState::new());

pub(crate) fn status_json() -> String {
    let (policy, runs, last) = {
        let guard = GPU_ARBITER_STATE.lock();
        (guard.policy, guard.selftest_runs, guard.last_report)
    };
    let budget = vram_arbiter::current_ui_vram_budget();
    let total_vram_mib = ((budget.total_vram_bytes >> 20).max(1024)).min(u32::MAX as u64) as u32;
    let desktop_mib = ((budget.ui_reserve_bytes >> 20).max(64)).min(total_vram_mib as u64) as u32;

    let mut actions = [VramRebalanceAction::ShrinkElasticCache {
        tenant_id: GpuTenantId(0),
        previous_cache_mib: 0,
        target_cache_mib: 0,
        freed_mib: 0,
    }; 8];

    let live_tel = GpuArbiter::new(total_vram_mib, policy).ok().map(|mut arb| {
        let _ = arb.register_tenant_into(
            GpuTenantId(1),
            GpuTenantClass::DesktopCompositor,
            desktop_mib,
            0,
            &mut actions,
        );
        arb.telemetry()
    });

    let view = GpuArbiterStatusView {
        policy,
        total_vram_mib,
        desktop_pinned_mib: desktop_mib,
        compositor_active: vram_arbiter::compositor_active(),
        free_vram_mib: live_tel.map_or(0, |t| t.free_vram_mib),
        selftest_runs: runs,
        last_report: last,
    };
    let mut out = String::with_capacity(768);
    write_gpu_arbiter_status_json_into(&mut out, &view);
    out
}

pub(crate) fn selftest_json() -> Result<String, String> {
    let report = run_selftest().map_err(|e| display_to_string(&e, 96))?;
    let runs = {
        let mut guard = GPU_ARBITER_STATE.lock();
        guard.selftest_runs = guard.selftest_runs.saturating_add(1);
        guard.last_report = Some(report);
        guard.selftest_runs
    };
    let mut out = String::with_capacity(384);
    write_gpu_arbiter_selftest_json_into(&mut out, runs, &report);
    Ok(out)
}
