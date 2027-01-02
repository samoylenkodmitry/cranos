use alloc::string::String;

use crate::worker::DriverRunOutcome;

pub(in crate::driver_service) const SERVICE_SLICE_MS: u64 = 1;
pub(in crate::driver_service) const SERVICE_IDLE_POLL_NS: u64 = 10_000_000; // 100 Hz background hardware poll when idle
pub(in crate::driver_service) const SERVICE_STARTUP_BURST_SLICES: u32 = 8;

#[derive(Clone, Debug)]
pub(in crate::driver_service) struct BootServiceTarget {
    pub(in crate::driver_service) name: String,
    pub(in crate::driver_service) revision: u32,
    pub(in crate::driver_service) elf_sha256: [u8; 32],
}

#[derive(Clone, Copy, Debug, Default)]
pub(in crate::driver_service) struct ServiceTeardownSnapshot {
    pub(in crate::driver_service) exit_code: i32,
    pub(in crate::driver_service) fault_vector: Option<u64>,
    pub(in crate::driver_service) granted_ops: u64,
    pub(in crate::driver_service) unauthorized_attempts: u64,
    pub(in crate::driver_service) total_revoked: u64,
    pub(in crate::driver_service) active_grants_after: usize,
    pub(in crate::driver_service) leaked_bytes: usize,
    pub(in crate::driver_service) iommu_had_domain: bool,
    pub(in crate::driver_service) iommu_evt_count: u32,
    pub(in crate::driver_service) iommu_io_page_fault: bool,
    pub(in crate::driver_service) iommu_quarantined: bool,
    pub(in crate::driver_service) iommu_ram_reusable: bool,
    pub(in crate::driver_service) iommu_flr_attempted: usize,
    pub(in crate::driver_service) iommu_flr_ok: bool,
}

impl ServiceTeardownSnapshot {
    pub(in crate::driver_service) fn from_outcome(out: &DriverRunOutcome) -> Self {
        Self {
            exit_code: out.worker.exit_code,
            fault_vector: out.worker.fault_vector,
            granted_ops: out.granted_ops,
            unauthorized_attempts: out.unauthorized_attempts,
            total_revoked: out.total_revoked,
            active_grants_after: out.active_grants_after,
            leaked_bytes: out.leaked_bytes,
            iommu_had_domain: out.pci_teardown.had_iommu,
            iommu_evt_count: out.pci_teardown.evt_count,
            iommu_io_page_fault: out.pci_teardown.io_page_fault,
            iommu_quarantined: out.pci_teardown.quarantined,
            iommu_ram_reusable: out.pci_teardown.ram_reusable,
            iommu_flr_attempted: out.pci_teardown.flr_attempted,
            iommu_flr_ok: out.pci_teardown.flr_ok,
        }
    }

    pub(in crate::driver_service) fn hardware_quarantined(&self) -> bool {
        self.iommu_quarantined
            || self.iommu_io_page_fault
            || self.iommu_evt_count > 0
            || (self.iommu_had_domain && !self.iommu_ram_reusable)
    }
}
