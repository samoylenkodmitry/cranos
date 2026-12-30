use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::guest_apics::Apics;
use cranos_runtime::ioapic::VirtualIoapic;
use cranos_runtime::kernel_policy_sdk_arbiter_hotpath::{
    write_nvme_intx_trace_into, write_nvme_msi_trace_into, write_nvme_pci_write_trace_into,
};
use cranos_runtime::virtual_nvme::{NvmeBackend, NvmeGuestMem, VirtualNvme};
use cranos_runtime::virtual_pci::{NvmeIrqUpdate, VirtualPciBus};
use cranos_runtime::virtual_xhci::VirtualXhci;

use super::trace::{push_nvme_trace_with, trace_nvme_mmio_write};

pub(in crate::svm_uefi) struct NvmeIrqCtx<'a> {
    pub(in crate::svm_uefi) pci: &'a mut VirtualPciBus,
    pub(in crate::svm_uefi) nvme: &'a mut VirtualNvme,
    pub(in crate::svm_uefi) xhci: &'a mut VirtualXhci,
    pub(in crate::svm_uefi) ioapic: &'a mut VirtualIoapic,
    pub(in crate::svm_uefi) apics: &'a mut Apics,
    pub(in crate::svm_uefi) nvme_trace: &'a mut Vec<String>,
    pub(in crate::svm_uefi) exits: u64,
}

impl NvmeIrqCtx<'_> {
    pub(in crate::svm_uefi) fn apply_update_gsi(&mut self, gsi: u8, upd: NvmeIrqUpdate) {
        if let Some(deliv) = self.ioapic.set_irq(gsi, upd.ioapic_level) {
            self.apics.from_ioapic(deliv);
            if gsi == 11 {
                let exits = self.exits;
                let vec = deliv.vector;
                push_nvme_trace_with(self.nvme_trace, |out| {
                    write_nvme_intx_trace_into(out, exits, gsi, vec);
                });
            }
        }
        if let Some(msi) = upd.msi
            && self.apics.from_msi(msi)
            && gsi == 11
        {
            let exits = self.exits;
            push_nvme_trace_with(self.nvme_trace, |out| {
                write_nvme_msi_trace_into(
                    out,
                    exits,
                    msi.vector,
                    msi.dest_apic_id,
                    msi.dest_logical,
                );
            });
        }
    }

    pub(in crate::svm_uefi) fn apply_update(&mut self, upd: NvmeIrqUpdate) {
        self.apply_update_gsi(11, upd);
    }

    pub(in crate::svm_uefi) fn apply_xhci_update(&mut self, upd: NvmeIrqUpdate) {
        self.apply_update_gsi(10, upd);
    }

    pub(in crate::svm_uefi) fn write_nvme_dword<M: NvmeGuestMem, B: NvmeBackend>(
        &mut self,
        off: u64,
        val: u32,
        nvme_mem: &mut M,
        disk: &mut B,
    ) {
        let upd = self
            .pci
            .nvme_mmio_write32(self.nvme, off, val, nvme_mem, disk);
        trace_nvme_mmio_write(self.nvme_trace, self.exits, off, val, self.nvme);
        self.apply_update(upd);
    }

    pub(in crate::svm_uefi) fn go_on_nvme<M: NvmeGuestMem, B: NvmeBackend>(
        &mut self,
        nvme_mem: &mut M,
        disk: &mut B,
    ) {
        let upd = self.pci.nvme_go_on(self.nvme, nvme_mem, disk);
        self.apply_update(upd);
    }

    pub(in crate::svm_uefi) fn write_nvme_qword<M: NvmeGuestMem, B: NvmeBackend>(
        &mut self,
        off: u64,
        val: u64,
        nvme_mem: &mut M,
        disk: &mut B,
    ) {
        let [u0, u1] = self
            .pci
            .nvme_mmio_write64(self.nvme, off, val, nvme_mem, disk);
        trace_nvme_mmio_write(self.nvme_trace, self.exits, off, val as u32, self.nvme);
        self.apply_update(u0);
        trace_nvme_mmio_write(
            self.nvme_trace,
            self.exits,
            off + 4,
            (val >> 32) as u32,
            self.nvme,
        );
        self.apply_update(u1);
    }

    pub(in crate::svm_uefi) fn write_xhci_dword<M: NvmeGuestMem>(
        &mut self,
        off: u64,
        val: u32,
        xhci_mem: &mut M,
    ) {
        let upd = self.pci.xhci_mmio_write32(self.xhci, off, val, xhci_mem);
        self.apply_xhci_update(upd);
    }

    pub(in crate::svm_uefi) fn write_xhci_qword<M: NvmeGuestMem>(
        &mut self,
        off: u64,
        val: u64,
        xhci_mem: &mut M,
    ) {
        let upd = self.pci.xhci_mmio_write64(self.xhci, off, val, xhci_mem);
        self.apply_xhci_update(upd);
    }

    pub(in crate::svm_uefi) fn flush_xhci_reports<M: NvmeGuestMem>(&mut self, xhci_mem: &mut M) {
        let upd = self.pci.xhci_flush_reports(self.xhci, xhci_mem);
        self.apply_xhci_update(upd);
    }

    pub(in crate::svm_uefi) fn after_pci_write(
        &mut self,
        tag: &str,
        reg: u16,
        width: u8,
        val: u64,
    ) {
        let exits = self.exits;
        push_nvme_trace_with(self.nvme_trace, |out| {
            write_nvme_pci_write_trace_into(out, exits, tag, reg, width, val);
        });
        let upd = self.pci.recompute_nvme_irq(self.nvme.irq_asserted(), false);
        self.apply_update(upd);
    }

    pub(in crate::svm_uefi) fn after_xhci_pci_write(&mut self) {
        let upd = self.pci.recompute_xhci_irq(self.xhci.irq_asserted(), false);
        self.apply_xhci_update(upd);
    }

    pub(in crate::svm_uefi) fn after_cfc_write(&mut self, port: u16, width: u8, val: u32) {
        if !(0x0CFC..=0x0CFF).contains(&port) {
            return;
        }
        let cf8 = self.pci.read_cf8();
        if (cf8 & 0x8000_0000) == 0 || ((cf8 >> 16) & 0xFF) != 0 || ((cf8 >> 8) & 0x07) != 0 {
            return;
        }
        let dev = (cf8 >> 11) & 0x1F;
        if dev == 3 {
            let reg = ((cf8 & 0xFC) as u16) + (port - 0x0CFC);
            self.after_pci_write("cfc_nvme", reg, width, u64::from(val));
        } else if dev == 4 {
            self.after_xhci_pci_write();
        }
    }
}
