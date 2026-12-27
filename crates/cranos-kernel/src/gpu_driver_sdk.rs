//! Kernel status, adversarial isolation probe, and deterministic FLR reset endpoints for the
//! capability-mediated Ring-3 GPU driver SDK (`GET /drivers/gpu/status`,
//! `POST /drivers/gpu/probe`, `POST /drivers/gpu/reset`, Track F Stage 4 Priority #6).

use alloc::string::String;

use cranos_boot_info::digest::sha256;
use cranos_runtime::gpu_audio_session_hotpath::{
    GpuDriverSdkStatusView, GpuReceiptView, PciDisplayControllerView,
    write_gpu_driver_sdk_probe_json_into, write_gpu_driver_sdk_reset_json_into,
    write_gpu_driver_sdk_status_json_into,
};
use cranos_runtime::gpu_driver_sdk::{
    GpuDriverHarness, GpuDriverId, GpuDriverLifecycle, GpuDriverManifest, GpuFaultReason,
    GpuSdkError, GpuSdkProbeSummary, SimulatedGpuDevice, run_adversarial_and_recovery_probe,
};
use cranos_runtime::kernel_policy_sdk_arbiter_hotpath::write_gpu_probe_invariant_err_into;
use cranos_runtime::kernel_tail_13mod_hotpath::append_gpu_sdk_error_into;

use crate::cpu;
use crate::sync::SpinMutex;

fn gpu_err_string(err: GpuSdkError) -> String {
    let mut msg = String::with_capacity(72);
    append_gpu_sdk_error_into(&err, &mut msg);
    msg
}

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
            harness.start(manifest, now_ms).map_err(gpu_err_string)?;
            self.harness = Some(harness);
        }
        Ok(self.harness.as_mut().unwrap())
    }
}

static GPU_SDK_STATE: SpinMutex<GpuDriverSdkState> = SpinMutex::new(GpuDriverSdkState::new());

pub(crate) fn status_json() -> String {
    let iommu_hw_present = crate::driver_host::iommu_hw_present();
    let iommu_pci_isolatable = crate::driver_host::iommu_pci_isolatable();
    let iommu_driver_domain_active = crate::driver_host::iommu_driver_domain_active();
    let pci_devs = crate::pci::devices();
    let now_ms = cpu::now_nanos() / 1_000_000;

    let mut out = String::with_capacity(2048);
    let mut st = GPU_SDK_STATE.lock();
    let _ = st.ensure_harness(now_ms);
    let (lifecycle, telemetry) = match &st.harness {
        Some(h) => (h.lifecycle(), Some(h.telemetry())),
        None => (GpuDriverLifecycle::Unbound, None),
    };
    let view = GpuDriverSdkStatusView {
        iommu_hw_present,
        iommu_pci_isolatable,
        iommu_driver_domain_active,
        lifecycle,
        telemetry,
        probe_runs: st.probe_runs,
        last_probe: st.last_probe,
        reset_runs: st.reset_runs,
        last_reset_flr: st.last_reset_flr,
        last_reset_tlb_flushes: st.last_reset_tlb_flushes,
    };
    let gpus = pci_devs
        .iter()
        .filter(|d| d.class == 0x03)
        .map(|d| PciDisplayControllerView {
            bus: d.bus,
            dev: d.dev,
            func: d.func,
            vendor_id: d.vendor,
            device_id: d.device,
            subclass: d.subclass,
            class_name: d.class_name(),
        });
    let receipts = st
        .harness
        .as_ref()
        .into_iter()
        .flat_map(|h| h.receipts().iter().rev().take(8))
        .map(|r| GpuReceiptView {
            id: r.id,
            lifecycle: r.lifecycle.as_str(),
            action: r.action.as_str(),
            detail: &r.detail,
        });
    write_gpu_driver_sdk_status_json_into(&mut out, &view, gpus, receipts);
    out
}

pub(crate) fn probe_json() -> Result<String, String> {
    let summary = run_adversarial_and_recovery_probe(
        KERNEL_PROBE_ADVERSARIAL_ITERS,
        KERNEL_PROBE_RECOVERY_CYCLES,
    )
    .map_err(gpu_err_string)?;
    if summary.unauthorized_succeeded != 0
        || summary.leaked_vram_bytes != 0
        || summary.leaked_dma_bytes != 0
        || summary.leaked_handles != 0
    {
        let mut msg = String::with_capacity(96);
        write_gpu_probe_invariant_err_into(&mut msg, summary);
        return Err(msg);
    }
    let runs = {
        let mut st = GPU_SDK_STATE.lock();
        st.probe_runs = st.probe_runs.saturating_add(1);
        st.last_probe = Some(summary);
        st.probe_runs
    };
    let mut out = String::with_capacity(512);
    write_gpu_driver_sdk_probe_json_into(&mut out, runs, summary);
    Ok(out)
}

pub(crate) fn reset_json() -> Result<String, String> {
    let now_ms = cpu::now_nanos() / 1_000_000;
    let (report, runs, lifecycle) = {
        let mut st = GPU_SDK_STATE.lock();
        let harness = st.ensure_harness(now_ms)?;
        let report = harness
            .fault_and_recover(GpuFaultReason::OperatorReset, now_ms)
            .map_err(gpu_err_string)?;
        let lc = harness.lifecycle();
        st.reset_runs = st.reset_runs.saturating_add(1);
        st.last_reset_flr = report.flr_count;
        st.last_reset_tlb_flushes = report.iommu_tlb_flushes;
        (report, st.reset_runs, lc)
    };
    let mut out = String::with_capacity(512);
    write_gpu_driver_sdk_reset_json_into(&mut out, runs, lifecycle, &report);
    Ok(out)
}
