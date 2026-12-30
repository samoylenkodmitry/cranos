use cranos_runtime::guest_acpi::{ACPI_ECAM_BASE, ACPI_ECAM_SIZE};
use cranos_runtime::uefi_mmio::{UefiMmioBus, UefiMmioOp};
use cranos_runtime::virtual_e1000::VIRTUAL_E1000_BAR0_SIZE;
use cranos_runtime::virtual_nvme::VIRTUAL_NVME_BAR0_SIZE;
use cranos_runtime::virtual_xhci::VIRTUAL_XHCI_BAR0_SIZE;
use cranos_runtime::win_platform::{HPET_MMIO_BASE, HPET_MMIO_SIZE};

use crate::vtx::ovmf_platform::VtxOvmfDevices;

use super::super::smp_mem::{FrameBackedGuestMem, OvmfSmpCoord};
use super::linear::LinearPaging;

#[derive(Clone, Copy)]
pub(super) struct BspMmioBars {
    pub(super) nvme_bar: u64,
    pub(super) xhci_bar: u64,
    pub(super) e1000_bar: u64,
    pub(super) bochs_mmio_bar: u64,
    pub(super) ecam_base: u64,
    pub(super) ecam_size: u64,
}

pub(in crate::vtx::ovmf_zygote) struct ParallelOvmfBspMmioBus<'a> {
    pub(in crate::vtx::ovmf_zygote) mem: FrameBackedGuestMem<'a>,
    pub(in crate::vtx::ovmf_zygote) dev: &'a mut VtxOvmfDevices,
    pub(in crate::vtx::ovmf_zygote) coord: &'a OvmfSmpCoord,
    pub(in crate::vtx::ovmf_zygote) cr0: u64,
    pub(in crate::vtx::ovmf_zygote) cr3: u64,
    pub(in crate::vtx::ovmf_zygote) cr4: u64,
    pub(in crate::vtx::ovmf_zygote) efer: u64,
    pub(in crate::vtx::ovmf_zygote) now_ns: u64,
    pub(in crate::vtx::ovmf_zygote) now_tsc: u64,
    pub(in crate::vtx::ovmf_zygote) pci_bar_changed: bool,
}

impl ParallelOvmfBspMmioBus<'_> {
    fn paging(&self) -> LinearPaging {
        LinearPaging {
            cr0: self.cr0,
            cr3: self.cr3,
            cr4: self.cr4,
            efer: self.efer,
        }
    }

    fn bars(&self) -> BspMmioBars {
        let (ecam_base, ecam_size) = self
            .dev
            .pci
            .pciexbar()
            .unwrap_or((ACPI_ECAM_BASE, ACPI_ECAM_SIZE));
        BspMmioBars {
            nvme_bar: self.dev.pci.nvme_bar(),
            xhci_bar: self.dev.pci.xhci_bar(),
            e1000_bar: self.dev.pci.e1000_bar(),
            bochs_mmio_bar: self.dev.pci.bochs_mmio_bar(),
            ecam_base,
            ecam_size,
        }
    }

    fn read64(&mut self, addr: u64, bars: BspMmioBars) -> u64 {
        if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE).contains(&addr) {
            self.dev
                .hpet
                .read64((addr - HPET_MMIO_BASE) & !7, self.now_ns)
        } else if bars.nvme_bar != 0
            && (bars.nvme_bar..bars.nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&addr)
        {
            let off = (addr - bars.nvme_bar) & !3;
            u64::from(self.dev.nvme.read32(off)) | (u64::from(self.dev.nvme.read32(off + 4)) << 32)
        } else if bars.xhci_bar != 0
            && (bars.xhci_bar..bars.xhci_bar + VIRTUAL_XHCI_BAR0_SIZE).contains(&addr)
        {
            let off = (addr - bars.xhci_bar) & !3;
            u64::from(self.dev.xhci.read32(off, self.now_ns))
                | (u64::from(self.dev.xhci.read32(off + 4, self.now_ns)) << 32)
        } else if bars.e1000_bar != 0
            && (bars.e1000_bar..bars.e1000_bar + VIRTUAL_E1000_BAR0_SIZE).contains(&addr)
        {
            let off = (addr - bars.e1000_bar) & !3;
            let v = u64::from(self.dev.e1000.read32(off))
                | (u64::from(self.dev.e1000.read32(off + 4)) << 32);
            self.dev.apply_e1000_irq();
            v
        } else if (bars.ecam_base..bars.ecam_base + bars.ecam_size).contains(&addr) {
            u64::from(self.dev.pci.read_ecam(addr - bars.ecam_base, 4))
                | (u64::from(self.dev.pci.read_ecam(addr + 4 - bars.ecam_base, 4)) << 32)
        } else {
            0
        }
    }

    fn write64(&mut self, addr: u64, val64: u64, bars: BspMmioBars) {
        if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE).contains(&addr) {
            self.dev
                .hpet
                .write64((addr - HPET_MMIO_BASE) & !7, val64, self.now_ns);
        } else if bars.nvme_bar != 0
            && (bars.nvme_bar..bars.nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&addr)
        {
            let off = (addr - bars.nvme_bar) & !3;
            let [u0, u1] = self.dev.pci.nvme_mmio_write64(
                &mut self.dev.nvme,
                off,
                val64,
                &mut self.mem,
                &mut self.dev.disk,
            );
            self.dev.apply_pci_irq_update(11, u0);
            self.dev.apply_pci_irq_update(11, u1);
        } else if bars.xhci_bar != 0
            && (bars.xhci_bar..bars.xhci_bar + VIRTUAL_XHCI_BAR0_SIZE).contains(&addr)
        {
            let off = (addr - bars.xhci_bar) & !7;
            let upd = self
                .dev
                .pci
                .xhci_mmio_write64(&mut self.dev.xhci, off, val64, &mut self.mem);
            self.dev.apply_pci_irq_update(10, upd);
        } else if bars.e1000_bar != 0
            && (bars.e1000_bar..bars.e1000_bar + VIRTUAL_E1000_BAR0_SIZE).contains(&addr)
        {
            let off = (addr - bars.e1000_bar) & !3;
            self.dev
                .e1000
                .write32(off, val64 as u32, &mut self.mem, |_| {});
            self.dev
                .e1000
                .write32(off + 4, (val64 >> 32) as u32, &mut self.mem, |_| {});
            self.dev.apply_e1000_irq();
        } else if (bars.ecam_base..bars.ecam_base + bars.ecam_size).contains(&addr) {
            let eoff = addr - bars.ecam_base;
            self.dev.pci.write_ecam(eoff, 4, val64 as u32);
            self.dev.pci.write_ecam(eoff + 4, 4, (val64 >> 32) as u32);
            self.pci_bar_changed = true;
        }
    }
}

impl UefiMmioBus for ParallelOvmfBspMmioBus<'_> {
    fn mmio(&mut self, op: UefiMmioOp) -> Option<u64> {
        let bars = self.bars();
        match op {
            UefiMmioOp::Read64(addr) => Some(self.read64(addr, bars)),
            UefiMmioOp::Write64(addr, val64) => {
                self.write64(addr, val64, bars);
                Some(0)
            }
            UefiMmioOp::Read(addr, width) => Some(u64::from(self.read32(addr, width, bars))),
            UefiMmioOp::Write(addr, width, val) => {
                self.write32(addr, width, val, bars);
                Some(0)
            }
        }
    }

    fn translate_gva(&self, gva: u64) -> Option<u64> {
        self.paging().translate(&self.mem, gva)
    }

    fn read_ram_linear(&mut self, gva: u64, dst: &mut [u8]) -> bool {
        self.paging().read_ram(&self.mem, gva, dst)
    }

    fn can_write_ram_linear(&self, gva: u64, len: usize) -> bool {
        self.paging().can_write_ram(&self.mem, gva, len)
    }

    fn write_ram_linear(&mut self, gva: u64, src: &[u8]) -> bool {
        let paging = self.paging();
        paging.write_ram(&mut self.mem, gva, src)
    }
}
