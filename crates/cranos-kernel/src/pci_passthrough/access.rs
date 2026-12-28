use alloc::string::String;
use core::ops::Range;
use core::ptr::{read_volatile, write_volatile};

use cranos_runtime::pci_passthrough::{AccessWidth, PciAddress};

use crate::npt::NptTable;

use super::runtime::GpuPassthroughRuntime;
use super::types::{
    ActiveMsixTrap, BackendKind, NoopPciBackend, VIRTUAL_ECAM_BASE, VIRTUAL_ECAM_END,
};

impl GpuPassthroughRuntime {
    /// Returns whether a trapped `VMEXIT_NPF` address belongs to virtual ECAM or an MSI-X trap.
    pub fn handles_mmio(&self, gpa: u64) -> bool {
        (VIRTUAL_ECAM_BASE..VIRTUAL_ECAM_END).contains(&gpa) || self.find_trap(gpa).is_some()
    }

    /// Handles a guest PCI Type-1 I/O port read (`0xCF8` or `0xCFC..=0xCFF`).
    pub fn io_read(&self, port: u16, width: AccessWidth) -> Option<u32> {
        match port {
            0x0CF8 => Some(self.bus.read_cf8() & width.mask()),
            0x0CFC..=0x0CFF => Some(self.bus.read_cfc((port - 0x0CFC) as u8, width)),
            _ => None,
        }
    }

    /// Handles a guest PCI Type-1 I/O port write (`0xCF8` 32-bit or `0xCFC..=0xCFF`).
    ///
    /// Returns `true` when the port was claimed by PCI passthrough (`0x0CF9` 1-byte reset is left
    /// unclaimed so guest reboot handling in `svm.rs` continues to work).
    pub fn io_write(
        &mut self,
        port: u16,
        width: AccessWidth,
        val: u32,
        npt: &mut NptTable,
        flush_tlb: impl FnMut(),
    ) -> Result<bool, String> {
        match port {
            0x0CF8 if width == AccessWidth::Dword => {
                self.bus.write_cf8(val);
                Ok(true)
            }
            0x0CFC..=0x0CFF => {
                let off = (port - 0x0CFC) as u8;
                let reg_aligned = (self.bus.read_cf8() & 0xFC) as u8;
                let effect = match &mut self.backend {
                    BackendKind::BareMetal(b) => self.bus.write_cfc(off, width, val, b),
                    BackendKind::Synthetic => {
                        self.bus.write_cfc(off, width, val, &mut NoopPciBackend)
                    }
                };
                self.apply_config_effect(reg_aligned, effect, npt, flush_tlb)?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// Handles a trapped MMIO read (`VMEXIT_NPF`) in virtual ECAM or an active MSI-X trap page.
    pub fn mmio_read(&mut self, gpa: u64, width: AccessWidth) -> u32 {
        if (VIRTUAL_ECAM_BASE..VIRTUAL_ECAM_END).contains(&gpa) {
            let off = gpa - VIRTUAL_ECAM_BASE;
            let dev = ((off >> 15) & 0x1F) as u8;
            let func = ((off >> 12) & 0x07) as u8;
            let reg = (off & 0xFFF) as u16;
            let addr = PciAddress { bus: 0, dev, func };
            if reg < 256 {
                return self.bus.config_read(addr, reg as u8, width);
            }
            if self.backend.as_bare_metal()
                && let Some(meta) = self.funcs.iter().find(|f| f.guest_addr == addr)
                && let Some(ecam_phys) = meta.ecam_phys
            {
                let aligned = reg & 0xFFC;
                let shift = ((reg & 3) as u32) * 8;
                let dword =
                    unsafe { core::ptr::read_volatile((ecam_phys + aligned as u64) as *const u32) };
                return (dword >> shift) & width.mask();
            }
            return width.mask();
        }

        if let Some(trap) = self.find_trap(gpa).copied() {
            self.msix_trap_exits = self.msix_trap_exits.saturating_add(1);
            let bar_off = gpa - trap.guest_base;
            if let Some(v) =
                self.bus
                    .msix_table_read(trap.guest_addr, trap.bar_index, bar_off, width)
            {
                return v;
            }
            // Non-MSI-X register sharing the same 4 KiB page as the MSI-X table.
            let access_end = bar_off.saturating_add(width.bytes() as u64);
            if trap.host_shared_mapped
                && !ranges_overlap(
                    &(bar_off..access_end),
                    &(trap.table_start_in_bar..trap.table_end_in_bar),
                )
            {
                return unsafe { read_mmio_width(trap.host_base + bar_off, width) };
            }
        }
        width.mask()
    }

    /// Handles a trapped MMIO write (`VMEXIT_NPF`) in virtual ECAM or an active MSI-X trap page.
    pub fn mmio_write(
        &mut self,
        gpa: u64,
        width: AccessWidth,
        val: u32,
        npt: &mut NptTable,
        flush_tlb: impl FnMut(),
    ) -> Result<(), String> {
        if (VIRTUAL_ECAM_BASE..VIRTUAL_ECAM_END).contains(&gpa) {
            let off = gpa - VIRTUAL_ECAM_BASE;
            let dev = ((off >> 15) & 0x1F) as u8;
            let func = ((off >> 12) & 0x07) as u8;
            let reg = (off & 0xFFF) as u16;
            let addr = PciAddress { bus: 0, dev, func };
            if reg < 256 {
                let reg8 = reg as u8;
                let effect = match &mut self.backend {
                    BackendKind::BareMetal(b) => self.bus.config_write(addr, reg8, width, val, b),
                    BackendKind::Synthetic => {
                        self.bus
                            .config_write(addr, reg8, width, val, &mut NoopPciBackend)
                    }
                };
                self.apply_config_effect(reg8 & 0xFC, effect, npt, flush_tlb)?;
            }
            return Ok(());
        }

        if let Some(trap) = self.find_trap(gpa).copied() {
            self.msix_trap_exits = self.msix_trap_exits.saturating_add(1);
            let bar_off = gpa - trap.guest_base;
            if let Some(changed) =
                self.bus
                    .msix_table_write(trap.guest_addr, trap.bar_index, bar_off, width, val)
            {
                if changed {
                    self.sync_physical_interrupts();
                }
                return Ok(());
            }
            // Non-MSI-X register sharing the same 4 KiB page as the MSI-X table.
            let access_end = bar_off.saturating_add(width.bytes() as u64);
            if trap.writable
                && trap.host_shared_mapped
                && !ranges_overlap(
                    &(bar_off..access_end),
                    &(trap.table_start_in_bar..trap.table_end_in_bar),
                )
            {
                unsafe { write_mmio_width(trap.host_base + bar_off, width, val) };
            }
        }
        Ok(())
    }

    fn find_trap(&self, gpa: u64) -> Option<&ActiveMsixTrap> {
        self.active_traps
            .iter()
            .find(|t| gpa >= t.trap_start && gpa < t.trap_end)
    }
}

unsafe fn read_mmio_width(phys: u64, width: AccessWidth) -> u32 {
    unsafe {
        match width {
            AccessWidth::Byte => read_volatile(phys as *const u8) as u32,
            AccessWidth::Word => read_volatile(phys as *const u16) as u32,
            AccessWidth::Dword => read_volatile(phys as *const u32),
        }
    }
}

unsafe fn write_mmio_width(phys: u64, width: AccessWidth, val: u32) {
    unsafe {
        match width {
            AccessWidth::Byte => write_volatile(phys as *mut u8, val as u8),
            AccessWidth::Word => write_volatile(phys as *mut u16, val as u16),
            AccessWidth::Dword => write_volatile(phys as *mut u32, val),
        }
    }
}

fn ranges_overlap(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}
