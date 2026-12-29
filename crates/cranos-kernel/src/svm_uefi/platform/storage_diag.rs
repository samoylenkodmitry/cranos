use alloc::string::String;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::{
    NvmePciSummaryFields, write_cow_full_error_into, write_nvme_pci_summary_into,
};
use cranos_runtime::surface::Binding;
use cranos_runtime::virtual_nvme::{CowReject, CowRejectReason, VirtualNvme};
use cranos_runtime::virtual_pci::VirtualPciBus;
use cranos_runtime::win_lifecycle::{
    ActiveWindowsBacking, TempDiskContainer, TempDiskOverlayId, TempDiskUsage,
};

use super::super::api::{TEMP_DISK_TRACKER, cow_reject_view};
use super::super::disks::UefiDiskSet;

pub(super) fn write_nvme_pci_summary(out: &mut String, pci: &VirtualPciBus, nvme: &VirtualNvme) {
    let s = pci.nvme_pci_state();
    out.clear();
    write_nvme_pci_summary_into(
        out,
        &NvmePciSummaryFields {
            command: s.command,
            bar0: s.bar0,
            bar0_enabled: s.bar0_enabled,
            msi_enabled: s.msi_enabled,
            msi_masked: s.msi_masked,
            msi_pending: s.msi_pending,
            msi_addr: s.msi_addr,
            msi_data: s.msi_data,
            intx_disabled: s.intx_disabled,
            csts: nvme.read32(0x1C),
            intms: nvme.read32(0x0C),
            irq_asserted: nvme.irq_asserted(),
            posts: nvme.interrupting_cqe_posts(),
        },
    );
}

fn format_cow_full_error(reject: CowReject, disk: &UefiDiskSet) -> String {
    let mut out = String::with_capacity(128);
    write_cow_full_error_into(
        &mut out,
        &cow_reject_view(reject),
        disk.cow_pages(),
        disk.cow_cap_pages(),
        disk.cow_allocated_bytes(),
    );
    out
}

pub(in crate::svm_uefi) fn resolve_overlay_container(
    overlay_id: TempDiskOverlayId,
    backing: &ActiveWindowsBacking,
    explicit_label: Option<&str>,
) -> TempDiskContainer {
    let shared = matches!(
        backing,
        ActiveWindowsBacking::ManagedImage { shared: true, .. }
            | ActiveWindowsBacking::PhysicalPartitionEphemeral { shared: true, .. }
    );
    let container_name = explicit_label
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .unwrap_or_else(|| match backing {
            ActiveWindowsBacking::ManagedImage {
                profile_id,
                shared: true,
                ..
            }
            | ActiveWindowsBacking::PhysicalPartitionEphemeral {
                profile_id,
                shared: true,
                ..
            } => crate::app_registry::container_label(profile_id)
                .unwrap_or_else(|| String::from("Shared Windows")),
            ActiveWindowsBacking::ManagedImage { shared: false, .. }
            | ActiveWindowsBacking::PhysicalPartitionEphemeral { shared: false, .. } => {
                String::from("Dedicated Windows")
            }
            ActiveWindowsBacking::LegacyWholeDisk { .. } => String::from("Windows Desktop"),
        });
    TempDiskContainer {
        overlay_id,
        container_name,
        shared,
    }
}

pub(in crate::svm_uefi) fn sync_temp_disk_tracker(
    overlay_id: TempDiskOverlayId,
    agent_mode: bool,
    binding: Binding,
    disk: &UefiDiskSet,
) {
    let usage = TempDiskUsage {
        used_pages: disk.cow_pages(),
        cap_pages: disk.cow_cap_pages(),
    };
    let collect_labels = agent_mode
        && usage.is_low_space()
        && TEMP_DISK_TRACKER
            .lock()
            .needs_affected_apps(overlay_id, usage);
    if collect_labels {
        let active_ids = crate::live_window::v2_launch_ids_for_binding(binding);
        let apps = crate::win_agent_host::app_labels_for_binding(binding, &active_ids);
        TEMP_DISK_TRACKER
            .lock()
            .update_usage(overlay_id, usage, apps);
    } else {
        TEMP_DISK_TRACKER
            .lock()
            .update_usage_pages_only(overlay_id, usage);
    }
}

pub(in crate::svm_uefi) fn record_fatal_cow_stop(
    overlay_id: TempDiskOverlayId,
    reject: CowReject,
    disk: &UefiDiskSet,
) -> (String, String) {
    let shutdown_reason = match reject.reason {
        CowRejectReason::BudgetExceeded => String::from("cow_overlay_full"),
        CowRejectReason::HostMemoryLow => String::from("host_memory_low"),
        CowRejectReason::AllocFailed => String::from("alloc_failed"),
        CowRejectReason::BackingReadFailed | CowRejectReason::InvalidRange => {
            String::from("cow_write_failed")
        }
    };
    let diag_err = format_cow_full_error(reject, disk);
    TEMP_DISK_TRACKER
        .lock()
        .record_fatal_stop(overlay_id, reject.reason);
    (shutdown_reason, diag_err)
}
