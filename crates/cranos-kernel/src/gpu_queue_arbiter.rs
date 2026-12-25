use alloc::format;
use alloc::string::String;

use cranos_runtime::gpu_queue_arbiter::{
    DESKTOP_SLICE_US, GPU_ARBITER_VERSION, GpuArbiter, GpuArbiterPolicy, GpuArbiterSelftestReport,
    GpuTenantClass, GpuTenantId, VramRebalanceAction, run_selftest,
};
use serde_json::{Value, json};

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

fn report_json(r: GpuArbiterSelftestReport) -> Value {
    json!({
        "solo_llm_cache_mib": r.solo_llm_cache_mib,
        "shrunk_llm_cache_mib": r.shrunk_llm_cache_mib,
        "regrown_llm_cache_mib": r.regrown_llm_cache_mib,
        "vram_conservation_verified": r.vram_conservation_verified,
        "realtime_preemption_verified": r.realtime_preemption_verified,
        "anti_starvation_verified": r.anti_starvation_verified,
        "queue_flood_contained": r.queue_flood_contained,
        "codec_verified": r.codec_verified,
    })
}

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

    let body = json!({
        "ok": true,
        "version": GPU_ARBITER_VERSION,
        "policy": {
            "driver_gsp_reserve_mib": policy.driver_gsp_reserve_mib,
            "safety_headroom_mib": policy.safety_headroom_mib,
            "desktop_slice_us": DESKTOP_SLICE_US,
            "vr_slice_us": policy.vr_slice_us,
            "venus_slice_us": policy.venus_slice_us,
            "idle_llm_slice_us": policy.idle_llm_slice_us,
            "starvation_age_us": policy.starvation_age_us,
            "max_queued_jobs_per_tenant": policy.max_queued_jobs_per_tenant,
        },
        "live": {
            "total_vram_mib": total_vram_mib,
            "desktop_pinned_mib": desktop_mib,
            "compositor_active": vram_arbiter::compositor_active(),
            "free_vram_mib": live_tel.map_or(0, |t| t.free_vram_mib),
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
        let mut guard = GPU_ARBITER_STATE.lock();
        guard.selftest_runs = guard.selftest_runs.saturating_add(1);
        guard.last_report = Some(report);
        guard.selftest_runs
    };
    let body = json!({
        "ok": true,
        "version": GPU_ARBITER_VERSION,
        "selftest_runs": runs,
        "report": report_json(report),
    })
    .to_string();
    Ok(format!("{body}\n"))
}
