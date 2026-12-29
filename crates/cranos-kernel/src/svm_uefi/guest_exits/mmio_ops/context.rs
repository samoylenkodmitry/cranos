use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::guest_apics::Apics;
use cranos_runtime::guest_eth::GuestNetRecovery;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::ioapic::{IOAPIC_MMIO_BASE, IOAPIC_MMIO_SIZE};
use cranos_runtime::surface::Binding;
use cranos_runtime::virtual_e1000::VIRTUAL_E1000_BAR0_SIZE;
use cranos_runtime::virtual_nvme::VIRTUAL_NVME_BAR0_SIZE;
use cranos_runtime::virtual_xhci::VIRTUAL_XHCI_BAR0_SIZE;
use cranos_runtime::win_platform::{HPET_MMIO_BASE, HPET_MMIO_SIZE};

use crate::svm_uefi::api::{LAPIC_BASE, LAPIC_END, MmioCounts, UefiExecBox};
use crate::svm_uefi::disks::UefiDiskSet;

pub(in crate::svm_uefi::guest_exits) struct MmioDispatchCtx<'a> {
    pub(in crate::svm_uefi::guest_exits) vmcb: u64,
    pub(in crate::svm_uefi::guest_exits) vmcb_clean: &'a mut u32,
    pub(in crate::svm_uefi::guest_exits) me: usize,
    pub(in crate::svm_uefi::guest_exits) assist_page: u64,
    pub(in crate::svm_uefi::guest_exits) lazy_eoi_active: &'a mut bool,
    pub(in crate::svm_uefi::guest_exits) vm_id: SparseVmId,
    pub(in crate::svm_uefi::guest_exits) exits: u64,
    pub(in crate::svm_uefi::guest_exits) mmio_now: u64,
    pub(in crate::svm_uefi::guest_exits) mmio_tsc: u64,
    pub(in crate::svm_uefi::guest_exits) nvme_bar: u64,
    pub(in crate::svm_uefi::guest_exits) xhci_bar: u64,
    pub(in crate::svm_uefi::guest_exits) e1000_bar: u64,
    pub(in crate::svm_uefi::guest_exits) bochs_mmio_bar: u64,
    pub(in crate::svm_uefi::guest_exits) ecam_base: u64,
    pub(in crate::svm_uefi::guest_exits) ecam_size: u64,
    pub(in crate::svm_uefi::guest_exits) win_binding: Option<Binding>,
    pub(in crate::svm_uefi::guest_exits) exec: &'a mut UefiExecBox,
    pub(in crate::svm_uefi::guest_exits) apics: &'a mut Apics,
    pub(in crate::svm_uefi::guest_exits) guest_mem: &'a GuestMemTable,
    pub(in crate::svm_uefi::guest_exits) disk: &'a mut UefiDiskSet,
    pub(in crate::svm_uefi::guest_exits) agent_host: &'a mut crate::win_agent_host::WinAgentHost,
    pub(in crate::svm_uefi::guest_exits) net_lease: &'a mut Option<crate::net::guest::Lease>,
    pub(in crate::svm_uefi::guest_exits) net_recovery: &'a mut GuestNetRecovery,
    pub(in crate::svm_uefi::guest_exits) nvme_trace: &'a mut Vec<String>,
    pub(in crate::svm_uefi::guest_exits) mmio_counts: &'a mut MmioCounts,
    pub(in crate::svm_uefi::guest_exits) pci_bar_changed: &'a mut bool,
}

impl MmioDispatchCtx<'_> {
    #[inline]
    pub(super) fn record_hit(&mut self, addr: u64) {
        if (LAPIC_BASE..LAPIC_END).contains(&addr) {
            self.mmio_counts.record_lapic((addr - LAPIC_BASE) as u32);
        } else if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE).contains(&addr) {
            self.mmio_counts.record_hpet(addr - HPET_MMIO_BASE);
        } else if self.nvme_bar != 0
            && (self.nvme_bar..self.nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&addr)
        {
            self.mmio_counts.nvme += 1;
        } else if self.e1000_bar != 0
            && (self.e1000_bar..self.e1000_bar + VIRTUAL_E1000_BAR0_SIZE).contains(&addr)
        {
            self.mmio_counts.e1000 += 1;
        } else if (IOAPIC_MMIO_BASE..IOAPIC_MMIO_BASE + IOAPIC_MMIO_SIZE).contains(&addr) {
            self.mmio_counts.ioapic += 1;
        } else if self.xhci_bar != 0
            && (self.xhci_bar..self.xhci_bar + VIRTUAL_XHCI_BAR0_SIZE).contains(&addr)
        {
            self.mmio_counts.xhci += 1;
        } else if (self.ecam_base..self.ecam_base + self.ecam_size).contains(&addr) {
            self.mmio_counts.ecam += 1;
        } else {
            self.mmio_counts.other += 1;
        }
    }
}
