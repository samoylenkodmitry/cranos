use cranos_runtime::ioapic::{IOAPIC_MMIO_BASE, IOAPIC_MMIO_SIZE};
use cranos_runtime::pci_passthrough::AccessWidth;
use cranos_runtime::virtual_e1000::VIRTUAL_E1000_BAR0_SIZE;
use cranos_runtime::virtual_nvme::VIRTUAL_NVME_BAR0_SIZE;
use cranos_runtime::virtual_pci::BOCHS_MMIO_SIZE;
use cranos_runtime::virtual_xhci::VIRTUAL_XHCI_BAR0_SIZE;
use cranos_runtime::vtx_smp_huge::VTX_LAPIC_MMIO_BASE;
use cranos_runtime::win_platform::{HPET_MMIO_BASE, HPET_MMIO_SIZE};

use super::bus::{MmioBars, VtxOvmfMmioBus};

impl VtxOvmfMmioBus<'_> {
    pub(super) fn mmio_read(
        &mut self,
        bars: &MmioBars,
        addr: u64,
        width: AccessWidth,
    ) -> Option<u64> {
        let w_bytes = match width {
            AccessWidth::Byte => 1,
            AccessWidth::Word => 2,
            AccessWidth::Dword => 4,
        };
        let v32 = if (bars.ecam_base..bars.ecam_base + bars.ecam_size).contains(&addr) {
            self.dev.pci.read_ecam(addr - bars.ecam_base, w_bytes)
        } else if bars.nvme_bar != 0
            && (bars.nvme_bar..bars.nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&addr)
        {
            let off = (addr - bars.nvme_bar) & !3;
            let shift = ((addr & 3) * 8) as u32;
            self.dev.nvme.read32(off) >> shift
        } else if bars.xhci_bar != 0
            && (bars.xhci_bar..bars.xhci_bar + VIRTUAL_XHCI_BAR0_SIZE).contains(&addr)
        {
            let off = (addr - bars.xhci_bar) & !3;
            let shift = ((addr & 3) * 8) as u32;
            self.dev.xhci.read32(off, self.now_ns) >> shift
        } else if bars.e1000_bar != 0
            && (bars.e1000_bar..bars.e1000_bar + VIRTUAL_E1000_BAR0_SIZE).contains(&addr)
        {
            let off = (addr - bars.e1000_bar) & !3;
            let shift = ((addr & 3) * 8) as u32;
            let v = self.dev.e1000.read32(off) >> shift;
            self.dev.apply_e1000_irq();
            v
        } else if bars.bochs_mmio_bar != 0
            && (bars.bochs_mmio_bar..bars.bochs_mmio_bar + BOCHS_MMIO_SIZE).contains(&addr)
        {
            let off = addr - bars.bochs_mmio_bar;
            if (0x0500..0x0520).contains(&off) {
                let reg = ((off - 0x0500) / 2) as u16;
                self.dev.vbe.write_index(reg);
                u32::from(self.dev.vbe.read_data())
            } else {
                0
            }
        } else if (IOAPIC_MMIO_BASE..IOAPIC_MMIO_BASE + IOAPIC_MMIO_SIZE).contains(&addr) {
            self.dev.ioapic.read32(addr - IOAPIC_MMIO_BASE)
        } else if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE).contains(&addr) {
            let off = addr - HPET_MMIO_BASE;
            let val64 = self.dev.hpet.read64(off & !7, self.now_ns);
            if (off & 4) != 0 {
                (val64 >> 32) as u32
            } else {
                val64 as u32
            }
        } else if (VTX_LAPIC_MMIO_BASE..VTX_LAPIC_MMIO_BASE + 0x1000).contains(&addr) {
            let off = (addr - VTX_LAPIC_MMIO_BASE) as u32;
            self.dev.lapic.read32(off, self.now_tsc, &self.dev.irr)
        } else if (0x000A_0000..0x000C_0000).contains(&addr) {
            0
        } else {
            0xFFFF_FFFF
        };
        Some(u64::from(v32))
    }
}
