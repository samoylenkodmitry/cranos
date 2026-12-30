use cranos_runtime::guest_acpi::{ACPI_ECAM_BASE, ACPI_ECAM_SIZE};
use cranos_runtime::npt_plan::PAGE_4K;
use cranos_runtime::uefi_mmio::{UefiMmioBus, UefiMmioOp};

use super::super::super::vcpu::VtxVcpu;
use super::super::devices::VtxOvmfDevices;

pub(in crate::vtx::ovmf_platform) struct VtxOvmfMmioBus<'a> {
    pub(in crate::vtx::ovmf_platform) vcpu: &'a mut VtxVcpu,
    pub(in crate::vtx::ovmf_platform) dev: &'a mut VtxOvmfDevices,
    pub(in crate::vtx::ovmf_platform) cr0: u64,
    pub(in crate::vtx::ovmf_platform) cr3: u64,
    pub(in crate::vtx::ovmf_platform) cr4: u64,
    pub(in crate::vtx::ovmf_platform) efer: u64,
    pub(in crate::vtx::ovmf_platform) now_ns: u64,
    pub(in crate::vtx::ovmf_platform) now_tsc: u64,
    pub(in crate::vtx::ovmf_platform) pci_bar_changed: bool,
}

pub(super) struct MmioBars {
    pub(super) nvme_bar: u64,
    pub(super) xhci_bar: u64,
    pub(super) e1000_bar: u64,
    pub(super) bochs_mmio_bar: u64,
    pub(super) ecam_base: u64,
    pub(super) ecam_size: u64,
}

impl VtxOvmfMmioBus<'_> {
    fn snapshot_bars(&self) -> MmioBars {
        let (ecam_base, ecam_size) = self
            .dev
            .pci
            .pciexbar()
            .unwrap_or((ACPI_ECAM_BASE, ACPI_ECAM_SIZE));
        MmioBars {
            nvme_bar: self.dev.pci.nvme_bar(),
            xhci_bar: self.dev.pci.xhci_bar(),
            e1000_bar: self.dev.pci.e1000_bar(),
            bochs_mmio_bar: self.dev.pci.bochs_mmio_bar(),
            ecam_base,
            ecam_size,
        }
    }
}

impl UefiMmioBus for VtxOvmfMmioBus<'_> {
    fn mmio(&mut self, op: UefiMmioOp) -> Option<u64> {
        let bars = self.snapshot_bars();
        match op {
            UefiMmioOp::Read64(addr) => self.mmio_read64(&bars, addr),
            UefiMmioOp::Write64(addr, val64) => self.mmio_write64(&bars, addr, val64),
            UefiMmioOp::Read(addr, width) => self.mmio_read(&bars, addr, width),
            UefiMmioOp::Write(addr, width, val) => self.mmio_write(&bars, addr, width, val),
        }
    }

    fn translate_gva(&self, gva: u64) -> Option<u64> {
        self.vcpu
            .translate_any_mode_gva(self.cr0, self.cr3, self.cr4, self.efer, gva)
    }

    fn read_ram_linear(&mut self, gva: u64, dst: &mut [u8]) -> bool {
        let mut done = 0usize;
        while done < dst.len() {
            let cur = gva.wrapping_add(done as u64);
            let Some(gpa) = self.translate_gva(cur) else {
                return false;
            };
            let rem = (PAGE_4K as usize) - ((cur as usize) & ((PAGE_4K as usize) - 1));
            let take = (dst.len() - done).min(rem);
            if !self
                .vcpu
                .read_guest_gpa_slice(gpa, &mut dst[done..done + take])
            {
                return false;
            }
            done += take;
        }
        true
    }

    fn can_write_ram_linear(&self, gva: u64, len: usize) -> bool {
        let mut done = 0usize;
        while done < len {
            let cur = gva.wrapping_add(done as u64);
            let Some(gpa) = self.translate_gva(cur) else {
                return false;
            };
            if self.vcpu.ept_translate_gpa(gpa).is_none() {
                return false;
            }
            let rem = (PAGE_4K as usize) - ((cur as usize) & ((PAGE_4K as usize) - 1));
            done += (len - done).min(rem);
        }
        true
    }

    fn write_ram_linear(&mut self, gva: u64, src: &[u8]) -> bool {
        if !self.can_write_ram_linear(gva, src.len()) {
            return false;
        }
        let mut done = 0usize;
        while done < src.len() {
            let cur = gva.wrapping_add(done as u64);
            let Some(gpa) = self.translate_gva(cur) else {
                return false;
            };
            let rem = (PAGE_4K as usize) - ((cur as usize) & ((PAGE_4K as usize) - 1));
            let take = (src.len() - done).min(rem);
            if !self
                .vcpu
                .write_guest_gpa_slice(gpa, &src[done..done + take])
            {
                return false;
            }
            done += take;
        }
        true
    }
}
