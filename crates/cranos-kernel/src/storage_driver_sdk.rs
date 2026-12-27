//! Kernel telemetry and deterministic self-test endpoints for the mediated Ring-3 secondary
//! storage block driver SDK (`GET /drivers/storage/status`, `POST /drivers/storage/selftest`).

use alloc::string::String;

use cranos_runtime::kernel_policy_sdk_arbiter_hotpath::{
    StorageDriverSdkStatusView, write_storage_driver_sdk_selftest_json_into,
    write_storage_driver_sdk_status_json_into,
};
use cranos_runtime::storage_driver_sdk::{StorageSelftestReport, run_selftest};

use crate::sync::SpinMutex;

struct StorageDriverSdkKernelState {
    selftest_runs: u64,
    last_selftest: Option<StorageSelftestReport>,
}

impl StorageDriverSdkKernelState {
    const fn new() -> Self {
        Self {
            selftest_runs: 0,
            last_selftest: None,
        }
    }
}

static STATE: SpinMutex<StorageDriverSdkKernelState> =
    SpinMutex::new(StorageDriverSdkKernelState::new());

/// JSON status payload for `GET /drivers/storage/status`.
pub fn status_json() -> String {
    let (selftest_runs, last_selftest) = {
        let guard = STATE.lock();
        (guard.selftest_runs, guard.last_selftest)
    };
    let view = StorageDriverSdkStatusView {
        iommu_hw_present: crate::iommu::hw_present(),
        iommu_pci_isolatable: crate::iommu::pci_isolatable(),
        iommu_quarantined: crate::iommu::is_quarantined(),
        active_driver_domain_bdf: crate::iommu::active_driver_domain_bdf(),
        selftest_runs,
        last_selftest,
    };
    let mut out = String::with_capacity(1024);
    write_storage_driver_sdk_status_json_into(&mut out, &view);
    out
}

/// Run the deterministic storage driver SDK isolation and power-loss recovery self-test for
/// `POST /drivers/storage/selftest`.
pub fn selftest_json() -> String {
    let report = run_selftest();
    let selftest_runs = {
        let mut guard = STATE.lock();
        guard.selftest_runs = guard.selftest_runs.saturating_add(1);
        guard.last_selftest = Some(report);
        guard.selftest_runs
    };
    let mut out = String::with_capacity(512);
    write_storage_driver_sdk_selftest_json_into(
        &mut out,
        selftest_runs,
        crate::iommu::hw_present(),
        crate::iommu::pci_isolatable(),
        &report,
    );
    out
}
