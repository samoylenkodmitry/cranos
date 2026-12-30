use alloc::string::String;

use cranos_runtime::driver_sdk::{DeviceMatch, HidReport};
use cranos_runtime::ui_apps_drvhost_hotpath::{
    CompletedTrialSummaryView, write_completed_trial_summary_into,
};

use crate::iommu;

use super::host::HOST;
use super::report::driver_slot;
use super::store::hex_decode_32;

pub(crate) type PendingTrialInfo = (u32, [u8; 32], Option<[u8; 32]>, bool);

pub(crate) fn pending_trial_info(name: &str) -> Option<PendingTrialInfo> {
    let host = HOST.lock();
    let pending = host.pending_trials.get(name)?;
    let is_pci = matches!(pending.manifest.device, DeviceMatch::Pci { .. });
    Some((
        pending.manifest.revision,
        pending.manifest.elf_sha256,
        pending.manifest.source_sha256,
        is_pci,
    ))
}

pub(crate) fn installed_driver_is_pci(name: &str) -> bool {
    let host = HOST.lock();
    host.registry
        .installed(name)
        .is_some_and(|m| matches!(m.device, DeviceMatch::Pci { .. }))
}

pub(crate) fn installed_driver_sha256(name: &str) -> Option<[u8; 32]> {
    let host = HOST.lock();
    host.registry.installed(name).map(|m| m.elf_sha256)
}

pub(crate) fn completed_trial_summary(id: u64) -> Option<(bool, [u8; 32], String)> {
    let slot = driver_slot();
    if slot.running_id() == Some(id) {
        return None;
    }
    let receipt = slot.lookup(id)?;
    let rep = receipt.result()?;
    let sha = hex_decode_32(&rep.elf_sha256).unwrap_or([0; 32]);
    let mut detail = String::with_capacity(64);
    write_completed_trial_summary_into(
        &mut detail,
        &CompletedTrialSummaryView {
            id,
            passed: rep.passed,
            exit_code: rep.exit_code,
            fault_vector: rep.fault_vector,
            granted_ops: rep.granted_ops,
            leaked_bytes: rep.leaked_bytes,
            error: rep.error.as_deref(),
        },
    );
    Some((rep.passed, sha, detail))
}

/// Returns whether ACPI AMD-Vi or Intel VT-d IOMMU hardware is present and not quarantined.
pub fn iommu_hw_present() -> bool {
    iommu::hw_present()
}

/// Returns whether this host can attach a live 4 KiB per-driver hardware IOMMU isolation domain.
pub fn iommu_pci_isolatable() -> bool {
    iommu::pci_isolatable()
}

/// Returns whether a dedicated per-driver hardware IOMMU DMA isolation domain is currently active.
pub fn iommu_driver_domain_active() -> bool {
    iommu::active_driver_domain_bdf().is_some()
}

/// Enqueues a mediated nonessential USB HID report from kernel xHCI without exposing raw MMIO/DMA.
pub fn push_hid_report(report: HidReport) {
    HOST.lock().hid_queue.push(report);
}
