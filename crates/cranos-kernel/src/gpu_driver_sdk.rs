//! Kernel status, adversarial isolation probe, and deterministic FLR reset endpoints for the
//! capability-mediated Ring-3 GPU driver SDK (`GET /drivers/gpu/status`,
//! `POST /drivers/gpu/probe`, `POST /drivers/gpu/reset`, Track F Stage 4 Priority #6).

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_boot_info::digest::sha256;
use cranos_runtime::gpu_driver_sdk::{
    GPU_DRIVER_ABI_VERSION, GPU_DRIVER_SDK_VERSION, GpuDriverHarness, GpuDriverId,
    GpuDriverLifecycle, GpuDriverManifest, GpuFaultReason, GpuSdkProbeSummary, MAX_BAR0_SIZE,
    MAX_BAR1_SIZE, MAX_COMMAND_RING_ENTRIES, MAX_DMA_BUDGET_BYTES, MAX_FIRMWARE_RPC_PAYLOAD,
    MAX_INFLIGHT_SUBMISSIONS, MAX_VRAM_BUDGET_BYTES, SimulatedGpuDevice,
    run_adversarial_and_recovery_probe,
};
use serde_json::{Value, json};

use crate::cpu;
use crate::sync::SpinMutex;

const KERNEL_PROBE_ADVERSARIAL_ITERS: u32 = 120;
const KERNEL_PROBE_RECOVERY_CYCLES: u32 = 12;

struct GpuDriverSdkState {
    harness: Option<GpuDriverHarness>,
    probe_runs: u64,
    reset_runs: u64,
    last_probe: Option<GpuSdkProbeSummary>,
    last_reset_flr: u64,
    last_reset_tlb_flushes: u64,
}

impl GpuDriverSdkState {
    const fn new() -> Self {
        Self {
            harness: None,
            probe_runs: 0,
            reset_runs: 0,
            last_probe: None,
            last_reset_flr: 0,
            last_reset_tlb_flushes: 0,
        }
    }

    fn ensure_harness(&mut self, now_ms: u64) -> Result<&mut GpuDriverHarness, String> {
        if self.harness.is_none() {
            let digest = sha256(b"cranos-kernel-ring3-gpu-sdk-default-v1");
            let manifest = GpuDriverManifest::default_turing("nv_turing_ring3", digest, 1);
            let mut harness =
                GpuDriverHarness::new(GpuDriverId(1), SimulatedGpuDevice::new_turing());
            harness
                .start(manifest, now_ms)
                .map_err(|e| format!("{e}"))?;
            self.harness = Some(harness);
        }
        Ok(self.harness.as_mut().unwrap())
    }
}

static GPU_SDK_STATE: SpinMutex<GpuDriverSdkState> = SpinMutex::new(GpuDriverSdkState::new());

fn probe_summary_json(s: GpuSdkProbeSummary) -> Value {
    json!({
        "adversarial_probes": s.adversarial_probes,
        "unauthorized_blocked": s.unauthorized_blocked,
        "unauthorized_succeeded": s.unauthorized_succeeded,
        "fault_recovery_cycles": s.fault_recovery_cycles,
        "post_recovery_commands_completed": s.post_recovery_commands_completed,
        "flr_resets": s.flr_resets,
        "iommu_tlb_flushes": s.iommu_tlb_flushes,
        "leaked_vram_bytes": s.leaked_vram_bytes,
        "leaked_dma_bytes": s.leaked_dma_bytes,
        "leaked_handles": s.leaked_handles,
    })
}

pub(crate) fn status_json() -> String {
    let gpus: Vec<Value> = crate::pci::devices()
        .iter()
        .filter(|d| d.class == 0x03)
        .map(|d| {
            json!({
                "bdf": format!("{:02x}:{:02x}.{:x}", d.bus, d.dev, d.func),
                "bus": d.bus,
                "dev": d.dev,
                "func": d.func,
                "vendor_id": d.vendor,
                "device_id": d.device,
                "subclass": d.subclass,
                "class_name": d.class_name(),
            })
        })
        .collect();

    let (
        lifecycle,
        telemetry,
        recent_receipts,
        probe_runs,
        reset_runs,
        last_probe,
        last_reset_flr,
        last_reset_tlb,
    ) = {
        let mut st = GPU_SDK_STATE.lock();
        let now_ms = cpu::now_nanos() / 1_000_000;
        let _ = st.ensure_harness(now_ms);
        let (lc, tel, rcpts) = match &st.harness {
            Some(h) => {
                let tail: Vec<Value> = h
                    .receipts()
                    .iter()
                    .rev()
                    .take(8)
                    .map(|r| {
                        json!({
                            "id": r.id,
                            "lifecycle": r.lifecycle.as_str(),
                            "action": r.action.as_str(),
                            "detail": r.detail,
                        })
                    })
                    .collect();
                (h.lifecycle(), Some(h.telemetry()), tail)
            }
            None => (GpuDriverLifecycle::Unbound, None, Vec::new()),
        };
        (
            lc,
            tel,
            rcpts,
            st.probe_runs,
            st.reset_runs,
            st.last_probe,
            st.last_reset_flr,
            st.last_reset_tlb_flushes,
        )
    };

    let telemetry_val = telemetry.map(|t| {
        json!({
            "bar_reads": t.bar_reads,
            "bar_writes": t.bar_writes,
            "bar_denied": t.bar_denied,
            "commands_submitted": t.commands_submitted,
            "commands_completed": t.commands_completed,
            "commands_cancelled": t.commands_cancelled,
            "rpc_sent": t.rpc_sent,
            "rpc_completed": t.rpc_completed,
            "total_unauthorized_denied": t.total_unauthorized_denied,
            "fault_count": t.fault_count,
            "flr_resets": t.flr_resets,
            "iommu_tlb_flushes": t.iommu_tlb_flushes,
            "successful_recoveries": t.successful_recoveries,
            "current_vram_bytes": t.current_vram_bytes,
            "current_dma_bytes": t.current_dma_bytes,
            "active_allocations": t.active_allocations,
            "active_doorbells": t.active_doorbells,
            "inflight_fences": t.inflight_fences,
            "active_grants": t.active_grants,
        })
    });

    let body = json!({
        "ok": true,
        "sdk_version": GPU_DRIVER_SDK_VERSION,
        "abi_version": format!("0x{GPU_DRIVER_ABI_VERSION:016x}"),
        "mediated_ring3_only": true,
        "iommu_hw_present": crate::driver_host::iommu_hw_present(),
        "iommu_pci_isolatable": crate::driver_host::iommu_pci_isolatable(),
        "iommu_driver_domain_active": crate::driver_host::iommu_driver_domain_active(),
        "lifecycle": lifecycle.as_str(),
        "bounds": {
            "max_bar0_size": MAX_BAR0_SIZE,
            "max_bar1_size": MAX_BAR1_SIZE,
            "max_vram_budget_bytes": MAX_VRAM_BUDGET_BYTES,
            "max_dma_budget_bytes": MAX_DMA_BUDGET_BYTES,
            "max_ring_entries": MAX_COMMAND_RING_ENTRIES,
            "max_inflight_submissions": MAX_INFLIGHT_SUBMISSIONS,
            "max_rpc_payload_bytes": MAX_FIRMWARE_RPC_PAYLOAD,
        },
        "pci_display_controllers": gpus,
        "telemetry": telemetry_val,
        "probe": {
            "runs": probe_runs,
            "last": last_probe.map(probe_summary_json),
        },
        "reset": {
            "runs": reset_runs,
            "flr_count": last_reset_flr,
            "iommu_tlb_flushes": last_reset_tlb,
        },
        "recent_receipts": recent_receipts,
    })
    .to_string();
    format!("{body}\n")
}

pub(crate) fn probe_json() -> Result<String, String> {
    let summary = run_adversarial_and_recovery_probe(
        KERNEL_PROBE_ADVERSARIAL_ITERS,
        KERNEL_PROBE_RECOVERY_CYCLES,
    )
    .map_err(|e| format!("{e}"))?;
    if summary.unauthorized_succeeded != 0
        || summary.leaked_vram_bytes != 0
        || summary.leaked_dma_bytes != 0
        || summary.leaked_handles != 0
    {
        return Err(format!(
            "gpu driver sdk probe failed invariants: escapes={} leaked_vram={} leaked_dma={} leaked_handles={}",
            summary.unauthorized_succeeded,
            summary.leaked_vram_bytes,
            summary.leaked_dma_bytes,
            summary.leaked_handles
        ));
    }
    let runs = {
        let mut st = GPU_SDK_STATE.lock();
        st.probe_runs = st.probe_runs.saturating_add(1);
        st.last_probe = Some(summary);
        st.probe_runs
    };
    let body = json!({
        "ok": true,
        "sdk_version": GPU_DRIVER_SDK_VERSION,
        "probe_runs": runs,
        "summary": probe_summary_json(summary),
    })
    .to_string();
    Ok(format!("{body}\n"))
}

pub(crate) fn reset_json() -> Result<String, String> {
    let now_ms = cpu::now_nanos() / 1_000_000;
    let (report, runs, lifecycle) = {
        let mut st = GPU_SDK_STATE.lock();
        let harness = st.ensure_harness(now_ms)?;
        let report = harness
            .fault_and_recover(GpuFaultReason::OperatorReset, now_ms)
            .map_err(|e| format!("{e}"))?;
        let lc = harness.lifecycle();
        st.reset_runs = st.reset_runs.saturating_add(1);
        st.last_reset_flr = report.flr_count;
        st.last_reset_tlb_flushes = report.iommu_tlb_flushes;
        (report, st.reset_runs, lc)
    };
    let body = json!({
        "ok": true,
        "sdk_version": GPU_DRIVER_SDK_VERSION,
        "reset_runs": runs,
        "lifecycle": lifecycle.as_str(),
        "new_epoch": report.new_token.epoch(),
        "new_doorbell": report.new_doorbell.0,
        "cancelled_fences": report.cancelled_fences,
        "cancelled_rpcs": report.cancelled_rpcs,
        "reclaimed_vram_bytes": report.reclaimed_vram_bytes,
        "unmapped_dma_bytes": report.unmapped_dma_bytes,
        "flr_count": report.flr_count,
        "iommu_tlb_flushes": report.iommu_tlb_flushes,
        "leaked_vram_bytes": report.leaked_vram_bytes,
        "leaked_dma_bytes": report.leaked_dma_bytes,
        "leaked_handles": report.leaked_handles,
    })
    .to_string();
    Ok(format!("{body}\n"))
}
