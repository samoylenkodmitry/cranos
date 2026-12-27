use alloc::string::String;

use cranos_runtime::cpu_topology_policy::{
    CorePoolArbiter, CpuTopology, CpuTopologyPolicy, CpuTopologySelftestReport, PlacementRequest,
    WorkloadClass, run_selftest,
};
use cranos_runtime::fb_kvm_stream_hotpath::{
    CpuTopologyKernelStatusView, write_cpu_topology_kernel_selftest_json,
    write_cpu_topology_kernel_status_json,
};
use cranos_runtime::kernel_audio_acpi_native_hotpath::display_to_string;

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

    let (llm_plan, vr_plan, bg_plan) = CpuTopology::uniform_smp(phys_cores)
        .and_then(|topo| CorePoolArbiter::new(topo, policy))
        .map(|arbiter| {
            let llm = arbiter
                .plan_placement(PlacementRequest {
                    class: WorkloadClass::LlmSimdWorker,
                    desired_workers: phys_cores.min(64) as u8,
                    reserved_mask: smp_snap.reserved_mask,
                    allow_smt_overflow: false,
                })
                .ok();
            let vr = arbiter
                .plan_placement(PlacementRequest {
                    class: WorkloadClass::RealtimeVrAudio,
                    desired_workers: 2,
                    reserved_mask: smp_snap.reserved_mask,
                    allow_smt_overflow: false,
                })
                .ok();
            let bg = arbiter
                .plan_placement(PlacementRequest {
                    class: WorkloadClass::BackgroundBuildOrPack,
                    desired_workers: phys_cores.min(64) as u8,
                    reserved_mask: smp_snap.reserved_mask,
                    allow_smt_overflow: false,
                })
                .ok();
            (llm, vr, bg)
        })
        .unwrap_or((None, None, None));

    let mut out = String::with_capacity(1024);
    let mut report_scratch = String::with_capacity(if last.is_some() { 384 } else { 0 });
    write_cpu_topology_kernel_status_json(
        &mut out,
        &mut report_scratch,
        &CpuTopologyKernelStatusView {
            brand: feats.brand_str(),
            avx2: feats.avx2,
            fma: feats.fma,
            phys_cores: smp_snap.phys_cores,
            unreserved_cores: smp_snap.unreserved_cores,
            reserved_mask: smp_snap.reserved_mask,
            cpu_c: pwr.temp_c,
            cpu_mhz: pwr.pstate_mhz,
            cpu_w: pwr.cpu_w,
            fan_duty: pwr.fan_duty,
            policy,
            envelope,
            llm_plan,
            vr_plan,
            bg_plan,
            selftest_runs: runs,
            last_report: last,
        },
    );
    out
}

pub(crate) fn selftest_json() -> Result<String, String> {
    let report = run_selftest().map_err(|e| display_to_string(&e, 64))?;
    let runs = {
        let mut guard = CPU_TOPOLOGY_STATE.lock();
        guard.selftest_runs = guard.selftest_runs.saturating_add(1);
        guard.last_report = Some(report);
        guard.selftest_runs
    };
    let mut out = String::with_capacity(384);
    let mut report_scratch = String::with_capacity(384);
    write_cpu_topology_kernel_selftest_json(&mut out, &mut report_scratch, runs, &report);
    Ok(out)
}
