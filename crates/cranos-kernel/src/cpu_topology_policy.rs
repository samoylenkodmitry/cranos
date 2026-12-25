use alloc::format;
use alloc::string::String;

use cranos_runtime::cpu_topology_policy::{
    CPU_TOPOLOGY_POLICY_VERSION, CorePoolArbiter, CpuTopology, CpuTopologyPolicy,
    CpuTopologySelftestReport, PlacementRequest, WorkloadClass, run_selftest,
};
use serde_json::{Value, json};

use crate::cpu;
use crate::power;
use crate::smp;
use crate::sync::SpinMutex;

struct KernelCpuTopologyState {
    policy: CpuTopologyPolicy,
    selftest_runs: u64,
    last_report: Option<CpuTopologySelftestReport>,
}

impl KernelCpuTopologyState {
    const fn new() -> Self {
        Self {
            policy: CpuTopologyPolicy {
                acoustic_mode: cranos_runtime::cpu_topology_policy::AcousticMode::BalancedAuto,
                min_interactive_reserve: 2,
                burst_dwell_ms: 1500,
                max_fan_pct_quiet: 45,
                critical_c: 95,
                smt_for_simd: false,
            },
            selftest_runs: 0,
            last_report: None,
        }
    }
}

static CPU_TOPOLOGY_STATE: SpinMutex<KernelCpuTopologyState> =
    SpinMutex::new(KernelCpuTopologyState::new());

fn report_json(r: CpuTopologySelftestReport) -> Value {
    json!({
        "ryzen_llm_physical_workers": r.ryzen_llm_physical_workers,
        "ryzen_llm_smt_free": r.ryzen_llm_smt_free,
        "ryzen_bg_isolated_from_core0_ccx": r.ryzen_bg_isolated_from_core0_ccx,
        "intel_bg_efficiency_cores": r.intel_bg_efficiency_cores,
        "core0_denials": r.core0_denials,
        "floor_denials": r.floor_denials,
        "burst_filter_verified": r.burst_filter_verified,
        "critical_override_verified": r.critical_override_verified,
        "codec_verified": r.codec_verified,
    })
}

pub(crate) fn status_json() -> String {
    let (policy, runs, last) = {
        let guard = CPU_TOPOLOGY_STATE.lock();
        (guard.policy, guard.selftest_runs, guard.last_report)
    };
    let smp_snap = smp::parallel_worker_snapshot();
    let pwr = power::snapshot();
    let feats = cpu::detect_features();
    let phys_cores = smp_snap.phys_cores.max(1);
    let envelope = policy.acoustic_envelope();

    let (llm_cpus, vr_cpus, bg_cpus) = CpuTopology::uniform_smp(phys_cores)
        .and_then(|topo| CorePoolArbiter::new(topo, policy))
        .map(|arbiter| {
            let llm = arbiter
                .plan_placement(PlacementRequest {
                    class: WorkloadClass::LlmSimdWorker,
                    desired_workers: phys_cores.min(64) as u8,
                    reserved_mask: smp_snap.reserved_mask,
                    allow_smt_overflow: false,
                })
                .map(|p| p.cpus().to_vec())
                .unwrap_or_default();
            let vr = arbiter
                .plan_placement(PlacementRequest {
                    class: WorkloadClass::RealtimeVrAudio,
                    desired_workers: 2,
                    reserved_mask: smp_snap.reserved_mask,
                    allow_smt_overflow: false,
                })
                .map(|p| p.cpus().to_vec())
                .unwrap_or_default();
            let bg = arbiter
                .plan_placement(PlacementRequest {
                    class: WorkloadClass::BackgroundBuildOrPack,
                    desired_workers: phys_cores.min(64) as u8,
                    reserved_mask: smp_snap.reserved_mask,
                    allow_smt_overflow: false,
                })
                .map(|p| p.cpus().to_vec())
                .unwrap_or_default();
            (llm, vr, bg)
        })
        .unwrap_or_default();

    let body = json!({
        "ok": true,
        "version": CPU_TOPOLOGY_POLICY_VERSION,
        "host": {
            "brand": feats.brand_str(),
            "avx2": feats.avx2,
            "fma": feats.fma,
            "phys_cores": smp_snap.phys_cores,
            "unreserved_cores": smp_snap.unreserved_cores,
            "reserved_mask": format!("0x{:x}", smp_snap.reserved_mask),
            "cpu_c": pwr.temp_c,
            "cpu_mhz": pwr.pstate_mhz,
            "cpu_w": pwr.cpu_w,
            "fan_duty": pwr.fan_duty,
        },
        "policy": {
            "acoustic_mode": policy.acoustic_mode.as_str(),
            "min_interactive_reserve": policy.min_interactive_reserve,
            "burst_dwell_ms": policy.burst_dwell_ms,
            "max_fan_pct_quiet": policy.max_fan_pct_quiet,
            "critical_c": policy.critical_c,
            "smt_for_simd": policy.smt_for_simd,
        },
        "acoustic_envelope": {
            "package_ppt_watts": envelope.package_ppt_watts,
            "target_temp_c": envelope.target_temp_c,
            "quiet_floor_fan_pct": envelope.quiet_floor_fan_pct,
            "max_fan_pct": envelope.max_fan_pct,
            "emergency_bypass_c": envelope.emergency_bypass_c,
            "max_ramp_up_pct_per_sec": envelope.max_ramp_up_pct_per_sec,
            "max_ramp_down_pct_per_sec": envelope.max_ramp_down_pct_per_sec,
            "prefer_deep_cc6_coalescing": envelope.prefer_deep_cc6_coalescing,
        },
        "live_plans": {
            "llm_simd_workers": llm_cpus,
            "realtime_vr_audio": vr_cpus,
            "background_build_or_pack": bg_cpus,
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
        let mut guard = CPU_TOPOLOGY_STATE.lock();
        guard.selftest_runs = guard.selftest_runs.saturating_add(1);
        guard.last_report = Some(report);
        guard.selftest_runs
    };
    let body = json!({
        "ok": true,
        "version": CPU_TOPOLOGY_POLICY_VERSION,
        "selftest_runs": runs,
        "report": report_json(report),
    })
    .to_string();
    Ok(format!("{body}\n"))
}
