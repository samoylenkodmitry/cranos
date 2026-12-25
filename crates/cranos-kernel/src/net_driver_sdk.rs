//! Kernel status and selftest endpoints for the mediated Ring-3 PCI/IOMMU network adapter
//! driver SDK (`GET /drivers/net/status` and `POST /drivers/net/selftest`, Track F Stage 4).

use alloc::{format, string::String, vec::Vec};

use cranos_runtime::driver_sdk::MAX_DRIVER_DMA_BYTES;
use cranos_runtime::net_driver_sdk::{
    MAX_ETH_FRAME_BYTES, MAX_MTU, MAX_NAPI_POLL_BUDGET, MAX_RING_DESCRIPTORS, MIN_ETH_FRAME_BYTES,
    MIN_MTU, NET_DRIVER_SDK_VERSION, NetDriverSelftestSummary, run_kernel_selftest,
};

use crate::sync::SpinMutex;

#[derive(Clone, Copy, Default)]
struct NetSdkKernelReport {
    selftest_runs: u64,
    last_summary: Option<NetDriverSelftestSummary>,
}

static NET_SDK_REPORT: SpinMutex<NetSdkKernelReport> = SpinMutex::new(NetSdkKernelReport {
    selftest_runs: 0,
    last_summary: None,
});

/// Returns read-only JSON telemetry describing PCI NIC candidates, live IOMMU readiness, SDK bounds,
/// and the latest recorded `POST /drivers/net/selftest` summary.
pub(crate) fn status_json() -> String {
    let esc = crate::tools::json_escape;
    let nics: Vec<String> = crate::pci::devices()
        .iter()
        .filter(|d| d.class == 0x02)
        .map(|d| {
            format!(
                "{{\"bdf\":\"{:02x}:{:02x}.{:x}\",\"bus\":{},\"dev\":{},\"func\":{},\"vendor_id\":{},\"device_id\":{},\"subclass\":{},\"class_name\":\"{}\"}}",
                d.bus,
                d.dev,
                d.func,
                d.bus,
                d.dev,
                d.func,
                d.vendor,
                d.device,
                d.subclass,
                esc(d.class_name())
            )
        })
        .collect();

    let report = *NET_SDK_REPORT.lock();
    let selftest_json = match report.last_summary {
        Some(s) => format!(
            "{{\"runs\":{},\"tx_packets\":{},\"rx_packets\":{},\"blocked_invalid_requests\":{},\"fault_recovery_cycles\":{},\"leaked_dma_bytes\":{},\"active_grants_after\":{},\"active_leases_after\":{}}}",
            report.selftest_runs,
            s.tx_packets,
            s.rx_packets,
            s.blocked_invalid_requests,
            s.fault_recovery_cycles,
            s.leaked_dma_bytes,
            s.active_grants_after,
            s.active_leases_after
        ),
        None => format!("{{\"runs\":{},\"last\":null}}", report.selftest_runs),
    };

    format!(
        "{{\"ok\":true,\"sdk_version\":{},\"mediated_ring3_only\":true,\"iommu_hw_present\":{},\"iommu_pci_isolatable\":{},\"iommu_driver_domain_active\":{},\"bounds\":{{\"max_dma_bytes\":{},\"max_ring_descriptors\":{},\"napi_poll_budget\":{},\"min_mtu\":{},\"max_mtu\":{},\"min_frame_bytes\":{},\"max_frame_bytes\":{}}},\"pci_network_controllers\":[{}],\"selftest\":{}}}\n",
        NET_DRIVER_SDK_VERSION,
        crate::driver_host::iommu_hw_present(),
        crate::driver_host::iommu_pci_isolatable(),
        crate::driver_host::iommu_driver_domain_active(),
        MAX_DRIVER_DMA_BYTES,
        MAX_RING_DESCRIPTORS,
        MAX_NAPI_POLL_BUDGET,
        MIN_MTU,
        MAX_MTU,
        MIN_ETH_FRAME_BYTES,
        MAX_ETH_FRAME_BYTES,
        nics.join(","),
        selftest_json,
    )
}

/// Executes [`cranos_runtime::net_driver_sdk::run_kernel_selftest`] inside kernel space, stores the
/// verified zero-leak telemetry, and returns structured JSON for `POST /drivers/net/selftest`.
pub(crate) fn selftest_json() -> Result<String, String> {
    let summary = run_kernel_selftest()?;
    let runs = {
        let mut guard = NET_SDK_REPORT.lock();
        guard.selftest_runs = guard.selftest_runs.saturating_add(1);
        guard.last_summary = Some(summary);
        guard.selftest_runs
    };
    Ok(format!(
        "{{\"ok\":true,\"sdk_version\":{},\"selftest_runs\":{},\"tx_packets\":{},\"rx_packets\":{},\"blocked_invalid_requests\":{},\"fault_recovery_cycles\":{},\"leaked_dma_bytes\":{},\"active_grants_after\":{},\"active_leases_after\":{}}}\n",
        NET_DRIVER_SDK_VERSION,
        runs,
        summary.tx_packets,
        summary.rx_packets,
        summary.blocked_invalid_requests,
        summary.fault_recovery_cycles,
        summary.leaked_dma_bytes,
        summary.active_grants_after,
        summary.active_leases_after,
    ))
}
