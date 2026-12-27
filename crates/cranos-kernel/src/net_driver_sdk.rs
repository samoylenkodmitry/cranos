//! Kernel status and selftest endpoints for the mediated Ring-3 PCI/IOMMU network adapter
//! driver SDK (`GET /drivers/net/status` and `POST /drivers/net/selftest`, Track F Stage 4).

use alloc::string::String;

use cranos_runtime::kernel_policy_sdk_arbiter_hotpath::{
    NetDriverSdkStatusView, PciNetControllerView, write_net_driver_sdk_selftest_json_into,
    write_net_driver_sdk_status_json_into,
};
use cranos_runtime::net_driver_sdk::NetDriverSelftestSummary;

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
    let report = *NET_SDK_REPORT.lock();
    let view = NetDriverSdkStatusView {
        iommu_hw_present: crate::driver_host::iommu_hw_present(),
        iommu_pci_isolatable: crate::driver_host::iommu_pci_isolatable(),
        iommu_driver_domain_active: crate::driver_host::iommu_driver_domain_active(),
        selftest_runs: report.selftest_runs,
        last_summary: report.last_summary,
    };
    let devs = crate::pci::devices();
    let nics = devs
        .iter()
        .filter(|d| d.class == 0x02)
        .map(|d| PciNetControllerView {
            bus: d.bus,
            dev: d.dev,
            func: d.func,
            vendor_id: d.vendor,
            device_id: d.device,
            subclass: d.subclass,
            class_name: d.class_name(),
        });
    let mut out = String::with_capacity(1024);
    write_net_driver_sdk_status_json_into(&mut out, &view, nics);
    out
}

/// Executes [`cranos_runtime::net_driver_sdk::run_kernel_selftest`] inside kernel space, stores the
/// verified zero-leak telemetry, and returns structured JSON for `POST /drivers/net/selftest`.
pub(crate) fn selftest_json() -> Result<String, String> {
    let summary = cranos_runtime::net_driver_sdk::run_kernel_selftest()?;
    let runs = {
        let mut guard = NET_SDK_REPORT.lock();
        guard.selftest_runs = guard.selftest_runs.saturating_add(1);
        guard.last_summary = Some(summary);
        guard.selftest_runs
    };
    let mut out = String::with_capacity(256);
    write_net_driver_sdk_selftest_json_into(&mut out, runs, summary);
    Ok(out)
}
