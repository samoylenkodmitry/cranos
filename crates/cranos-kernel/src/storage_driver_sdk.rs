//! Kernel telemetry and deterministic self-test endpoints for the mediated Ring-3 secondary
//! storage block driver SDK (`GET /drivers/storage/status`, `POST /drivers/storage/selftest`).

use alloc::format;
use alloc::string::String;

use cranos_runtime::storage_driver_sdk::{
    MAX_STORAGE_DMA_BYTES, MAX_STORAGE_DMA_LEASES_PER_DRIVER, MAX_STORAGE_GRANTS_PER_DRIVER,
    MAX_STORAGE_IO_SECTORS, MAX_STORAGE_QUEUE_DEPTH, STORAGE_DRIVER_ABI_VERSION,
    STORAGE_PAGE_BYTES, STORAGE_SECTOR_BYTES, StorageSelftestReport, run_selftest,
};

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

fn format_selftest_report(report: &StorageSelftestReport) -> String {
    format!(
        "{{\"passed\":{},\"iommu_denials_verified\":{},\"boot_device_denials_verified\":{},\"adversarial_requests_tested\":{},\"adversarial_requests_denied\":{},\"unauthorized_accesses\":{},\"power_loss_cycles_completed\":{},\"committed_flushes_verified\":{},\"leaked_grants\":{},\"leaked_dma_leases\":{},\"leaked_dma_bytes\":{},\"leaked_queue_slots\":{},\"final_barrier_seq\":{},\"final_committed_crc32\":{}}}",
        report.passed,
        report.iommu_denials_verified,
        report.boot_device_denials_verified,
        report.adversarial_requests_tested,
        report.adversarial_requests_denied,
        report.unauthorized_accesses,
        report.power_loss_cycles_completed,
        report.committed_flushes_verified,
        report.leaked_grants,
        report.leaked_dma_leases,
        report.leaked_dma_bytes,
        report.leaked_queue_slots,
        report.final_barrier_seq,
        report.final_committed_crc32,
    )
}

/// JSON status payload for `GET /drivers/storage/status`.
pub fn status_json() -> String {
    let iommu_hw_present = crate::iommu::hw_present();
    let iommu_pci_isolatable = crate::iommu::pci_isolatable();
    let iommu_quarantined = crate::iommu::is_quarantined();
    let active_bdf_json = match crate::iommu::active_driver_domain_bdf() {
        Some((bus, dev, func)) => format!("\"{bus:02x}:{dev:02x}.{func}\""),
        None => String::from("null"),
    };

    let (selftest_runs, last_selftest) = {
        let guard = STATE.lock();
        (guard.selftest_runs, guard.last_selftest)
    };
    let last_json = match last_selftest {
        Some(ref report) => format_selftest_report(report),
        None => String::from("null"),
    };

    format!(
        "{{\"ok\":true,\"abi_version\":\"{STORAGE_DRIVER_ABI_VERSION:#018x}\",\"iommu_mandatory\":true,\"boot_critical_denied\":true,\"iommu_hw_present\":{iommu_hw_present},\"iommu_pci_isolatable\":{iommu_pci_isolatable},\"iommu_quarantined\":{iommu_quarantined},\"active_driver_domain_bdf\":{active_bdf_json},\"limits\":{{\"sector_bytes\":{STORAGE_SECTOR_BYTES},\"page_bytes\":{STORAGE_PAGE_BYTES},\"max_queue_depth\":{MAX_STORAGE_QUEUE_DEPTH},\"max_io_sectors\":{MAX_STORAGE_IO_SECTORS},\"max_dma_bytes\":{MAX_STORAGE_DMA_BYTES},\"max_grants_per_driver\":{MAX_STORAGE_GRANTS_PER_DRIVER},\"max_dma_leases_per_driver\":{MAX_STORAGE_DMA_LEASES_PER_DRIVER}}},\"selftest_runs\":{selftest_runs},\"last_selftest\":{last_json}}}\n"
    )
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
    let iommu_hw_present = crate::iommu::hw_present();
    let iommu_pci_isolatable = crate::iommu::pci_isolatable();
    let report_json = format_selftest_report(&report);

    format!(
        "{{\"ok\":{},\"selftest_runs\":{selftest_runs},\"iommu_hw_present\":{iommu_hw_present},\"iommu_pci_isolatable\":{iommu_pci_isolatable},\"report\":{report_json}}}\n",
        report.passed
    )
}
