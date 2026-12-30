use cranos_runtime::ioapic::{IOAPIC_MMIO_BASE, IOAPIC_MMIO_SIZE};
use cranos_runtime::pci_passthrough::AccessWidth;
use cranos_runtime::virtual_e1000::VIRTUAL_E1000_BAR0_SIZE;
use cranos_runtime::virtual_nvme::VIRTUAL_NVME_BAR0_SIZE;
use cranos_runtime::virtual_pci::BOCHS_MMIO_SIZE;
use cranos_runtime::virtual_xhci::VIRTUAL_XHCI_BAR0_SIZE;
use cranos_runtime::vtx_smp_huge::VTX_LAPIC_MMIO_BASE;
use cranos_runtime::win_platform::{HPET_MMIO_BASE, HPET_MMIO_SIZE};

use super::super::smp_mem::route_icr_action_smp;
use super::bsp::{BspMmioBars, ParallelOvmfBspMmioBus};

impl ParallelOvmfBspMmioBus<'_> {
    pub(super) fn read32(&mut self, addr: u64, width: AccessWidth, bars: BspMmioBars) -> u32 {
        let w_bytes = match width {
            AccessWidth::Byte => 1,
            AccessWidth::Word => 2,
            AccessWidth::Dword => 4,
        };
        if (bars.ecam_base..bars.ecam_base + bars.ecam_size).contains(&addr) {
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
                self.dev.vbe.write_index(((off - 0x0500) / 2) as u16);
                u32::from(self.dev.vbe.read_data())
            } else {
                0
            }
        } else if (IOAPIC_MMIO_BASE..IOAPIC_MMIO_BASE + IOAPIC_MMIO_SIZE).contains(&addr) {
            self.dev.ioapic.read32(addr - IOAPIC_MMIO_BASE)
        } else if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE).contains(&addr) {
            let off = addr - HPET_MMIO_BASE;
            let v64 = self.dev.hpet.read64(off & !7, self.now_ns);
            if (off & 4) != 0 {
                (v64 >> 32) as u32
            } else {
                v64 as u32
            }
        } else if (VTX_LAPIC_MMIO_BASE..VTX_LAPIC_MMIO_BASE + 0x1000).contains(&addr) {
            let off = (addr - VTX_LAPIC_MMIO_BASE) as u32;
            self.dev.lapic.read32(off, self.now_tsc, &self.dev.irr)
        } else if (0x000A_0000..0x000C_0000).contains(&addr) {
            0
        } else {
            0xFFFF_FFFF
        }
    }

    pub(super) fn write32(&mut self, addr: u64, width: AccessWidth, val: u32, bars: BspMmioBars) {
        let w_bytes = match width {
            AccessWidth::Byte => 1,
            AccessWidth::Word => 2,
            AccessWidth::Dword => 4,
        };
        if (bars.ecam_base..bars.ecam_base + bars.ecam_size).contains(&addr) {
            self.dev.pci.write_ecam(addr - bars.ecam_base, w_bytes, val);
            self.pci_bar_changed = true;
        } else if bars.nvme_bar != 0
            && (bars.nvme_bar..bars.nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&addr)
        {
            let off = (addr - bars.nvme_bar) & !3;
            let upd = self.dev.pci.nvme_mmio_write32(
                &mut self.dev.nvme,
                off,
                val,
                &mut self.mem,
                &mut self.dev.disk,
            );
            self.dev.apply_pci_irq_update(11, upd);
        } else if bars.xhci_bar != 0
            && (bars.xhci_bar..bars.xhci_bar + VIRTUAL_XHCI_BAR0_SIZE).contains(&addr)
        {
            let off = (addr - bars.xhci_bar) & !3;
            let upd = self
                .dev
                .pci
                .xhci_mmio_write32(&mut self.dev.xhci, off, val, &mut self.mem);
            self.dev.apply_pci_irq_update(10, upd);
        } else if bars.e1000_bar != 0
            && (bars.e1000_bar..bars.e1000_bar + VIRTUAL_E1000_BAR0_SIZE).contains(&addr)
        {
            let off = (addr - bars.e1000_bar) & !3;
            let shift = ((addr & 3) * 8) as u32;
            let wval = match width {
                AccessWidth::Dword => val,
                AccessWidth::Byte | AccessWidth::Word => {
                    let mask = if width == AccessWidth::Byte {
                        0xFFu32 << shift
                    } else {
                        0xFFFFu32 << shift
                    };
                    (self.dev.e1000.read32(off) & !mask) | ((val << shift) & mask)
                }
            };
            self.dev.e1000.write32(off, wval, &mut self.mem, |_| {});
            self.dev.apply_e1000_irq();
        } else if bars.bochs_mmio_bar != 0
            && (bars.bochs_mmio_bar..bars.bochs_mmio_bar + BOCHS_MMIO_SIZE).contains(&addr)
        {
            let off = addr - bars.bochs_mmio_bar;
            if (0x0500..0x0520).contains(&off) {
                self.dev.vbe.write_index(((off - 0x0500) / 2) as u16);
                self.dev.vbe.write_data(val as u16);
            }
        } else if (IOAPIC_MMIO_BASE..IOAPIC_MMIO_BASE + IOAPIC_MMIO_SIZE).contains(&addr) {
            if let Some(deliv) = self.dev.ioapic.write32(addr - IOAPIC_MMIO_BASE, val) {
                self.dev.set_irr(deliv.vector);
            }
        } else if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE).contains(&addr) {
            self.dev
                .hpet
                .write32(addr - HPET_MMIO_BASE, val, self.now_ns);
        } else if (VTX_LAPIC_MMIO_BASE..VTX_LAPIC_MMIO_BASE + 0x1000).contains(&addr) {
            let off = (addr - VTX_LAPIC_MMIO_BASE) as u32;
            if off == 0xB0
                && let Some(vec) = self.dev.lapic.highest_isr()
                && let Some(deliv) = self.dev.ioapic.eoi(vec)
            {
                self.dev.set_irr(deliv.vector);
            }
            let act = self.dev.lapic.write32(off, val, self.now_tsc);
            route_icr_action_smp(0, act, self.coord, &self.dev.lapic, &mut self.dev.irr);
        }
    }
}
