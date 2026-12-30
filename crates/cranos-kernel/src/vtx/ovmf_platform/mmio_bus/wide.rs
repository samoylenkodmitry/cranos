use cranos_runtime::virtual_e1000::VIRTUAL_E1000_BAR0_SIZE;
use cranos_runtime::virtual_nvme::VIRTUAL_NVME_BAR0_SIZE;
use cranos_runtime::virtual_xhci::VIRTUAL_XHCI_BAR0_SIZE;
use cranos_runtime::win_platform::{HPET_MMIO_BASE, HPET_MMIO_SIZE};

use super::super::uefi_vcpu::VtxVcpuNvmeMem;
use super::bus::{MmioBars, VtxOvmfMmioBus};

impl VtxOvmfMmioBus<'_> {
    pub(super) fn mmio_read64(&mut self, bars: &MmioBars, addr: u64) -> Option<u64> {
        if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE).contains(&addr) {
            Some(
                self.dev
                    .hpet
                    .read64((addr - HPET_MMIO_BASE) & !7, self.now_ns),
            )
        } else if bars.nvme_bar != 0
            && (bars.nvme_bar..bars.nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&addr)
        {
            let off = (addr - bars.nvme_bar) & !3;
            let lo = u64::from(self.dev.nvme.read32(off));
            let hi = u64::from(self.dev.nvme.read32(off + 4));
            Some((hi << 32) | lo)
        } else if bars.xhci_bar != 0
            && (bars.xhci_bar..bars.xhci_bar + VIRTUAL_XHCI_BAR0_SIZE).contains(&addr)
        {
            let off = (addr - bars.xhci_bar) & !3;
            let lo = u64::from(self.dev.xhci.read32(off, self.now_ns));
            let hi = u64::from(self.dev.xhci.read32(off + 4, self.now_ns));
            Some((hi << 32) | lo)
        } else if bars.e1000_bar != 0
            && (bars.e1000_bar..bars.e1000_bar + VIRTUAL_E1000_BAR0_SIZE).contains(&addr)
        {
            let off = (addr - bars.e1000_bar) & !3;
            let lo = u64::from(self.dev.e1000.read32(off));
            let hi = u64::from(self.dev.e1000.read32(off + 4));
            self.dev.apply_e1000_irq();
            Some((hi << 32) | lo)
        } else if (bars.ecam_base..bars.ecam_base + bars.ecam_size).contains(&addr) {
            let lo = u64::from(self.dev.pci.read_ecam(addr - bars.ecam_base, 4));
            let hi = u64::from(self.dev.pci.read_ecam(addr + 4 - bars.ecam_base, 4));
            Some((hi << 32) | lo)
        } else {
            Some(0)
        }
    }

    pub(super) fn mmio_write64(&mut self, bars: &MmioBars, addr: u64, val64: u64) -> Option<u64> {
        if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE).contains(&addr) {
            self.dev
                .hpet
                .write64((addr - HPET_MMIO_BASE) & !7, val64, self.now_ns);
        } else if bars.nvme_bar != 0
            && (bars.nvme_bar..bars.nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&addr)
        {
            let off = (addr - bars.nvme_bar) & !3;
            let [u0, u1] = {
                let mut mem_bridge = VtxVcpuNvmeMem {
                    vcpu: self.vcpu,
                    allow_cow: false,
                };
                self.dev.pci.nvme_mmio_write64(
                    &mut self.dev.nvme,
                    off,
                    val64,
                    &mut mem_bridge,
                    &mut self.dev.disk,
                )
            };
            self.dev.apply_pci_irq_update(11, u0);
            self.dev.apply_pci_irq_update(11, u1);
        } else if bars.xhci_bar != 0
            && (bars.xhci_bar..bars.xhci_bar + VIRTUAL_XHCI_BAR0_SIZE).contains(&addr)
        {
            let off = (addr - bars.xhci_bar) & !7;
            let upd = {
                let mut mem_bridge = VtxVcpuNvmeMem {
                    vcpu: self.vcpu,
                    allow_cow: false,
                };
                self.dev
                    .pci
                    .xhci_mmio_write64(&mut self.dev.xhci, off, val64, &mut mem_bridge)
            };
            self.dev.apply_pci_irq_update(10, upd);
        } else if bars.e1000_bar != 0
            && (bars.e1000_bar..bars.e1000_bar + VIRTUAL_E1000_BAR0_SIZE).contains(&addr)
        {
            let off = (addr - bars.e1000_bar) & !3;
            let mut mem_bridge = VtxVcpuNvmeMem {
                vcpu: self.vcpu,
                allow_cow: false,
            };
            self.dev
                .e1000
                .write32(off, val64 as u32, &mut mem_bridge, |_| {});
            self.dev
                .e1000
                .write32(off + 4, (val64 >> 32) as u32, &mut mem_bridge, |_| {});
            self.dev.apply_e1000_irq();
        } else if (bars.ecam_base..bars.ecam_base + bars.ecam_size).contains(&addr) {
            let eoff = addr - bars.ecam_base;
            self.dev.pci.write_ecam(eoff, 4, val64 as u32);
            self.dev.pci.write_ecam(eoff + 4, 4, (val64 >> 32) as u32);
            self.pci_bar_changed = true;
        }
        Some(0)
    }
}
