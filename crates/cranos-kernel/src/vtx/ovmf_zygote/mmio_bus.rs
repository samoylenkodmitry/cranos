use cranos_runtime::guest_acpi::{ACPI_ECAM_BASE, ACPI_ECAM_SIZE};
use cranos_runtime::ioapic::{IOAPIC_MMIO_BASE, IOAPIC_MMIO_SIZE};
use cranos_runtime::npt_plan::PAGE_4K;
use cranos_runtime::pci_passthrough::AccessWidth;
use cranos_runtime::uefi_mmio::{UefiMmioBus, UefiMmioOp};
use cranos_runtime::virtual_e1000::VIRTUAL_E1000_BAR0_SIZE;
use cranos_runtime::virtual_nvme::VIRTUAL_NVME_BAR0_SIZE;
use cranos_runtime::virtual_pci::BOCHS_MMIO_SIZE;
use cranos_runtime::virtual_xhci::VIRTUAL_XHCI_BAR0_SIZE;
use cranos_runtime::vlapic::VirtualLapic;
use cranos_runtime::vtx_smp_huge::VTX_LAPIC_MMIO_BASE;
use cranos_runtime::win_platform::{HPET_MMIO_BASE, HPET_MMIO_SIZE};

use super::super::ovmf_platform::VtxOvmfDevices;

use super::smp_mem::{FrameBackedGuestMem, OvmfSmpCoord, route_icr_action_smp};

pub(super) struct ParallelOvmfBspMmioBus<'a> {
    pub(super) mem: FrameBackedGuestMem<'a>,
    pub(super) dev: &'a mut VtxOvmfDevices,
    pub(super) coord: &'a OvmfSmpCoord,
    pub(super) cr0: u64,
    pub(super) cr3: u64,
    pub(super) cr4: u64,
    pub(super) efer: u64,
    pub(super) now_ns: u64,
    pub(super) now_tsc: u64,
    pub(super) pci_bar_changed: bool,
}

impl UefiMmioBus for ParallelOvmfBspMmioBus<'_> {
    fn mmio(&mut self, op: UefiMmioOp) -> Option<u64> {
        let nvme_bar = self.dev.pci.nvme_bar();
        let xhci_bar = self.dev.pci.xhci_bar();
        let e1000_bar = self.dev.pci.e1000_bar();
        let bochs_mmio_bar = self.dev.pci.bochs_mmio_bar();
        let (ecam_base, ecam_size) = self
            .dev
            .pci
            .pciexbar()
            .unwrap_or((ACPI_ECAM_BASE, ACPI_ECAM_SIZE));
        match op {
            UefiMmioOp::Read64(addr) => {
                if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE).contains(&addr) {
                    Some(
                        self.dev
                            .hpet
                            .read64((addr - HPET_MMIO_BASE) & !7, self.now_ns),
                    )
                } else if nvme_bar != 0
                    && (nvme_bar..nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - nvme_bar) & !3;
                    Some(
                        u64::from(self.dev.nvme.read32(off))
                            | (u64::from(self.dev.nvme.read32(off + 4)) << 32),
                    )
                } else if xhci_bar != 0
                    && (xhci_bar..xhci_bar + VIRTUAL_XHCI_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - xhci_bar) & !3;
                    Some(
                        u64::from(self.dev.xhci.read32(off, self.now_ns))
                            | (u64::from(self.dev.xhci.read32(off + 4, self.now_ns)) << 32),
                    )
                } else if e1000_bar != 0
                    && (e1000_bar..e1000_bar + VIRTUAL_E1000_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - e1000_bar) & !3;
                    let v = u64::from(self.dev.e1000.read32(off))
                        | (u64::from(self.dev.e1000.read32(off + 4)) << 32);
                    self.dev.apply_e1000_irq();
                    Some(v)
                } else if (ecam_base..ecam_base + ecam_size).contains(&addr) {
                    Some(
                        u64::from(self.dev.pci.read_ecam(addr - ecam_base, 4))
                            | (u64::from(self.dev.pci.read_ecam(addr + 4 - ecam_base, 4)) << 32),
                    )
                } else {
                    Some(0)
                }
            }
            UefiMmioOp::Write64(addr, val64) => {
                if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE).contains(&addr) {
                    self.dev
                        .hpet
                        .write64((addr - HPET_MMIO_BASE) & !7, val64, self.now_ns);
                } else if nvme_bar != 0
                    && (nvme_bar..nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - nvme_bar) & !3;
                    let [u0, u1] = self.dev.pci.nvme_mmio_write64(
                        &mut self.dev.nvme,
                        off,
                        val64,
                        &mut self.mem,
                        &mut self.dev.disk,
                    );
                    self.dev.apply_pci_irq_update(11, u0);
                    self.dev.apply_pci_irq_update(11, u1);
                } else if xhci_bar != 0
                    && (xhci_bar..xhci_bar + VIRTUAL_XHCI_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - xhci_bar) & !7;
                    let upd = self.dev.pci.xhci_mmio_write64(
                        &mut self.dev.xhci,
                        off,
                        val64,
                        &mut self.mem,
                    );
                    self.dev.apply_pci_irq_update(10, upd);
                } else if e1000_bar != 0
                    && (e1000_bar..e1000_bar + VIRTUAL_E1000_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - e1000_bar) & !3;
                    self.dev
                        .e1000
                        .write32(off, val64 as u32, &mut self.mem, |_| {});
                    self.dev
                        .e1000
                        .write32(off + 4, (val64 >> 32) as u32, &mut self.mem, |_| {});
                    self.dev.apply_e1000_irq();
                } else if (ecam_base..ecam_base + ecam_size).contains(&addr) {
                    let eoff = addr - ecam_base;
                    self.dev.pci.write_ecam(eoff, 4, val64 as u32);
                    self.dev.pci.write_ecam(eoff + 4, 4, (val64 >> 32) as u32);
                    self.pci_bar_changed = true;
                }
                Some(0)
            }
            UefiMmioOp::Read(addr, width) => {
                let w_bytes = match width {
                    AccessWidth::Byte => 1,
                    AccessWidth::Word => 2,
                    AccessWidth::Dword => 4,
                };
                let v32 = if (ecam_base..ecam_base + ecam_size).contains(&addr) {
                    self.dev.pci.read_ecam(addr - ecam_base, w_bytes)
                } else if nvme_bar != 0
                    && (nvme_bar..nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - nvme_bar) & !3;
                    let shift = ((addr & 3) * 8) as u32;
                    self.dev.nvme.read32(off) >> shift
                } else if xhci_bar != 0
                    && (xhci_bar..xhci_bar + VIRTUAL_XHCI_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - xhci_bar) & !3;
                    let shift = ((addr & 3) * 8) as u32;
                    self.dev.xhci.read32(off, self.now_ns) >> shift
                } else if e1000_bar != 0
                    && (e1000_bar..e1000_bar + VIRTUAL_E1000_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - e1000_bar) & !3;
                    let shift = ((addr & 3) * 8) as u32;
                    let v = self.dev.e1000.read32(off) >> shift;
                    self.dev.apply_e1000_irq();
                    v
                } else if bochs_mmio_bar != 0
                    && (bochs_mmio_bar..bochs_mmio_bar + BOCHS_MMIO_SIZE).contains(&addr)
                {
                    let off = addr - bochs_mmio_bar;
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
                };
                Some(u64::from(v32))
            }
            UefiMmioOp::Write(addr, width, val) => {
                let w_bytes = match width {
                    AccessWidth::Byte => 1,
                    AccessWidth::Word => 2,
                    AccessWidth::Dword => 4,
                };
                if (ecam_base..ecam_base + ecam_size).contains(&addr) {
                    self.dev.pci.write_ecam(addr - ecam_base, w_bytes, val);
                    self.pci_bar_changed = true;
                } else if nvme_bar != 0
                    && (nvme_bar..nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - nvme_bar) & !3;
                    let upd = self.dev.pci.nvme_mmio_write32(
                        &mut self.dev.nvme,
                        off,
                        val,
                        &mut self.mem,
                        &mut self.dev.disk,
                    );
                    self.dev.apply_pci_irq_update(11, upd);
                } else if xhci_bar != 0
                    && (xhci_bar..xhci_bar + VIRTUAL_XHCI_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - xhci_bar) & !3;
                    let upd =
                        self.dev
                            .pci
                            .xhci_mmio_write32(&mut self.dev.xhci, off, val, &mut self.mem);
                    self.dev.apply_pci_irq_update(10, upd);
                } else if e1000_bar != 0
                    && (e1000_bar..e1000_bar + VIRTUAL_E1000_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - e1000_bar) & !3;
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
                } else if bochs_mmio_bar != 0
                    && (bochs_mmio_bar..bochs_mmio_bar + BOCHS_MMIO_SIZE).contains(&addr)
                {
                    let off = addr - bochs_mmio_bar;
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
                Some(0)
            }
        }
    }

    fn translate_gva(&self, gva: u64) -> Option<u64> {
        self.mem
            .translate_gva(self.cr0, self.cr3, self.cr4, self.efer, gva)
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
            if !self.mem.read_gpa(gpa, &mut dst[done..done + take]) {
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
            if self.mem.translate_gpa(gpa).is_none() {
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
            if !self.mem.write_gpa(gpa, &src[done..done + take]) {
                return false;
            }
            done += take;
        }
        true
    }
}

pub(super) struct ParallelOvmfApMmioBus<'a> {
    pub(super) mem: FrameBackedGuestMem<'a>,
    pub(super) lapic: &'a mut VirtualLapic,
    pub(super) irr: &'a mut [u64; 4],
    pub(super) coord: &'a OvmfSmpCoord,
    pub(super) cr0: u64,
    pub(super) cr3: u64,
    pub(super) cr4: u64,
    pub(super) efer: u64,
    pub(super) now_tsc: u64,
}

impl UefiMmioBus for ParallelOvmfApMmioBus<'_> {
    fn mmio(&mut self, op: UefiMmioOp) -> Option<u64> {
        match op {
            UefiMmioOp::Read(addr, _) => {
                if (VTX_LAPIC_MMIO_BASE..VTX_LAPIC_MMIO_BASE + 0x1000).contains(&addr) {
                    Some(u64::from(self.lapic.read32(
                        (addr - VTX_LAPIC_MMIO_BASE) as u32,
                        self.now_tsc,
                        self.irr,
                    )))
                } else {
                    Some(0xFFFF_FFFF)
                }
            }
            UefiMmioOp::Read64(_) => Some(0),
            UefiMmioOp::Write(addr, _, val) => {
                if (VTX_LAPIC_MMIO_BASE..VTX_LAPIC_MMIO_BASE + 0x1000).contains(&addr) {
                    let act =
                        self.lapic
                            .write32((addr - VTX_LAPIC_MMIO_BASE) as u32, val, self.now_tsc);
                    route_icr_action_smp(1, act, self.coord, self.lapic, self.irr);
                }
                Some(0)
            }
            UefiMmioOp::Write64(_, _) => Some(0),
        }
    }

    fn translate_gva(&self, gva: u64) -> Option<u64> {
        self.mem
            .translate_gva(self.cr0, self.cr3, self.cr4, self.efer, gva)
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
            if !self.mem.read_gpa(gpa, &mut dst[done..done + take]) {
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
            if self.mem.translate_gpa(gpa).is_none() {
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
            if !self.mem.write_gpa(gpa, &src[done..done + take]) {
                return false;
            }
            done += take;
        }
        true
    }
}
