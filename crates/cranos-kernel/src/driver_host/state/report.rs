use alloc::string::String;
use core::sync::atomic::AtomicU64;

use cranos_runtime::driver_sdk::DriverManifest;

use crate::worker::DriverRunOutcome;

use super::store::bytes_into_utf8_string;

#[derive(Default)]
pub(in super::super) struct DriverJobReport {
    pub(in super::super) cancelled: bool,
    pub(in super::super) error: Option<String>,
    pub(in super::super) name: String,
    pub(in super::super) revision: u32,
    pub(in super::super) elf_sha256: String,
    pub(in super::super) passed: bool,
    pub(in super::super) exit_code: i32,
    pub(in super::super) fault_vector: Option<u64>,
    pub(in super::super) fault_rip: u64,
    pub(in super::super) granted_ops: u64,
    pub(in super::super) unauthorized_attempts: u64,
    pub(in super::super) total_revoked: u64,
    pub(in super::super) active_grants_after: usize,
    pub(in super::super) leaked_bytes: usize,
    pub(in super::super) fault_rounds_completed: u32,
    pub(in super::super) crash_recoveries: u32,
    pub(in super::super) sim_resets: u64,
    pub(in super::super) stdout: String,
    pub(in super::super) stderr: String,
    pub(in super::super) cpu_ns: u64,
    pub(in super::super) syscalls: u64,
    pub(in super::super) peak_bytes: usize,
    pub(in super::super) iommu_had_domain: bool,
    pub(in super::super) iommu_evt_count: u32,
    pub(in super::super) iommu_io_page_fault: bool,
    pub(in super::super) iommu_quarantined: bool,
    pub(in super::super) iommu_ram_reusable: bool,
    pub(in super::super) iommu_cmd_restored: bool,
    pub(in super::super) iommu_flr_attempted: usize,
    pub(in super::super) iommu_flr_ok: bool,
}

impl DriverJobReport {
    pub(in super::super) fn cancelled() -> Self {
        Self {
            cancelled: true,
            exit_code: -1,
            ..Self::default()
        }
    }

    pub(in super::super) fn failed(
        name: String,
        revision: u32,
        elf_sha256: String,
        error: String,
    ) -> Self {
        Self {
            error: Some(error),
            name,
            revision,
            elf_sha256,
            exit_code: -1,
            ..Self::default()
        }
    }

    pub(in super::super) fn from_outcome(
        manifest: DriverManifest,
        elf_sha256: String,
        passed: bool,
        out: DriverRunOutcome,
        stdout: String,
    ) -> Self {
        Self {
            name: manifest.name,
            revision: manifest.revision,
            elf_sha256,
            passed,
            exit_code: out.worker.exit_code,
            fault_vector: out.worker.fault_vector,
            fault_rip: out.worker.fault_rip,
            granted_ops: out.granted_ops,
            unauthorized_attempts: out.unauthorized_attempts,
            total_revoked: out.total_revoked,
            active_grants_after: out.active_grants_after,
            leaked_bytes: out.leaked_bytes,
            stdout,
            stderr: bytes_into_utf8_string(out.worker.stderr),
            cpu_ns: out.worker.cpu_ns,
            syscalls: out.worker.syscalls,
            peak_bytes: out.worker.peak_bytes,
            iommu_had_domain: out.pci_teardown.had_iommu,
            iommu_evt_count: out.pci_teardown.evt_count,
            iommu_io_page_fault: out.pci_teardown.io_page_fault,
            iommu_quarantined: out.pci_teardown.quarantined,
            iommu_ram_reusable: out.pci_teardown.ram_reusable,
            iommu_cmd_restored: out.pci_teardown.cmd_restored,
            iommu_flr_attempted: out.pci_teardown.flr_attempted,
            iommu_flr_ok: out.pci_teardown.flr_ok,
            ..Self::default()
        }
    }
}

static DRIVER_SLOT: std::sync::Mutex<crate::build_job::Slot<DriverJobReport>> =
    std::sync::Mutex::new(crate::build_job::Slot::new());
pub(in super::super) static NEXT_JOB_ID: AtomicU64 = AtomicU64::new(1);

pub(in super::super) fn driver_slot()
-> std::sync::MutexGuard<'static, crate::build_job::Slot<DriverJobReport>> {
    DRIVER_SLOT.lock().unwrap_or_else(|e| e.into_inner())
}
