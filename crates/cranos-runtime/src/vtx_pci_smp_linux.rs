//! Pure-safe Intel VT-x Phase 15 runtime:
//! - Virtual IOAPIC (`VtxVirtualIoapic`, `0xFEC0_0000`, 24 redirection pins, edge/level/mask/EOI).
//! - Virtual PCIe ECAM Bus (`VtxPciEcam`, `0xB000_0000`, Host Bridge `00:00.0`, BAR sizing,
//!   MSI `0x05` & MSI-X `0x11` capabilities, zero-allocation steady-state MMIO).
//! - Minimal ACPI 2.0 tables for Intel VT-x guests (`RSDP` at `0x000E_0000`, `XSDT`, `FADT`,
//!   `MADT` with LAPIC/IOAPIC/ISOs, `MCFG` with ECAM `0xB000_0000`, full checksum verifier).
//! - Modern VirtIO 1.2 `virtio-mmio` v2 Balloon (`VtxVirtioBalloon`, `DEVICE_ID = 5`, `0xD000_8000`,
//!   zero-allocation steady-state inflate/deflate with per-2 MiB chunk reclaim tracking & `CRNVTXB1`).
//! - Static 64-bit Ring-3 Linux 6.18.65 2-vCPU SMP probe `/init` (`build_vtx_pci_smp_initramfs`).

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::npt_plan::{PAGE_2M, PAGE_4K};
use crate::vtx_mmio::crc32_ieee;
use crate::vtx_smp::build_vtx_initramfs_with_init;
use crate::vtx_smp_huge::{VTX_LAPIC_MMIO_BASE, VtxSmpGuest};
use crate::vtx_virtio::{
    REG_CONFIG_BASE, REG_CONFIG_GENERATION, REG_DEVICE_FEATURES, REG_DEVICE_FEATURES_SEL,
    REG_DEVICE_ID, REG_DRIVER_FEATURES, REG_DRIVER_FEATURES_SEL, REG_INTERRUPT_ACK,
    REG_INTERRUPT_STATUS, REG_MAGIC_VALUE, REG_QUEUE_DESC_HIGH, REG_QUEUE_DESC_LOW,
    REG_QUEUE_DEVICE_HIGH, REG_QUEUE_DEVICE_LOW, REG_QUEUE_DRIVER_HIGH, REG_QUEUE_DRIVER_LOW,
    REG_QUEUE_NOTIFY, REG_QUEUE_NUM, REG_QUEUE_NUM_MAX, REG_QUEUE_READY, REG_QUEUE_SEL, REG_STATUS,
    REG_VENDOR_ID, REG_VERSION, VIRTIO_F_VERSION_1, VIRTIO_MMIO_MAGIC, VIRTIO_MMIO_VERSION_MODERN,
    VIRTIO_STATUS_DRIVER_OK, VIRTIO_VENDOR_ID_CRANOS, VIRTQ_DESC_F_INDIRECT, VIRTQ_DESC_F_NEXT,
    VIRTQ_DESC_F_WRITE, VTX_VIRTIO_MMIO_SIZE,
};

// ============================================================================
// Virtual IOAPIC (`VtxVirtualIoapic`, `0xFEC0_0000`, 24 Redirection Entries)
// ============================================================================

/// Architectural IOAPIC MMIO base GPA (`0xFEC0_0000`).
pub const VTX_IOAPIC_MMIO_BASE: u64 = 0xFEC0_0000;
/// Size of the IOAPIC MMIO window (`4 KiB`).
pub const VTX_IOAPIC_MMIO_SIZE: u64 = PAGE_4K;
/// Number of redirection pins exposed by [`VtxVirtualIoapic`].
pub const VTX_IOAPIC_PINS: usize = 24;

/// IOAPIC register select offset (`IOREGSEL`).
pub const IOAPIC_REG_IOREGSEL: u64 = 0x00;
/// IOAPIC register window offset (`IOWIN`).
pub const IOAPIC_REG_IOWIN: u64 = 0x10;
/// IOAPIC indirect index: Identification (`IOAPICID`).
pub const IOAPIC_IDX_ID: u32 = 0x00;
/// IOAPIC indirect index: Version (`IOAPICVER`: version `0x11`, max redir `23`).
pub const IOAPIC_IDX_VER: u32 = 0x01;
/// IOAPIC indirect index: Arbitration ID (`IOAPICARB`).
pub const IOAPIC_IDX_ARB: u32 = 0x02;
/// IOAPIC indirect index base for 64-bit redirection entries (`IOREDTBL0..23`).
pub const IOAPIC_IDX_REDTBL_BASE: u32 = 0x10;

/// Interrupt delivery command produced by [`VtxVirtualIoapic::set_irq_line`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IoapicIrqDelivery {
    pub pin: u8,
    pub dest_apic_id: u8,
    pub vector: u8,
    pub delivery_mode: u8,
    pub level_triggered: bool,
}

/// Pure-safe, zero-allocation Virtual IOAPIC (`0xFEC0_0000`, 24 redirection pins).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxVirtualIoapic {
    id: u32,
    ioregsel: u32,
    redtbl: [u64; VTX_IOAPIC_PINS],
    pin_level: u32,
    remote_irr: u32,
    deliveries: u64,
}

impl Default for VtxVirtualIoapic {
    fn default() -> Self {
        Self::new(0)
    }
}

impl VtxVirtualIoapic {
    /// Creates a reset IOAPIC with `id` and all 24 redirection entries masked.
    pub const fn new(id: u8) -> Self {
        Self {
            id: (id as u32) << 24,
            ioregsel: 0,
            redtbl: [1u64 << 16; VTX_IOAPIC_PINS],
            pin_level: 0,
            remote_irr: 0,
            deliveries: 0,
        }
    }

    /// Returns `true` when `gpa` falls inside the 4 KiB IOAPIC MMIO page (`0xFEC0_0000`).
    pub const fn contains_gpa(gpa: u64) -> bool {
        gpa >= VTX_IOAPIC_MMIO_BASE && gpa < VTX_IOAPIC_MMIO_BASE + VTX_IOAPIC_MMIO_SIZE
    }

    /// Returns total interrupts delivered by this IOAPIC.
    pub const fn deliveries(&self) -> u64 {
        self.deliveries
    }

    /// Returns the raw 64-bit redirection entry for `pin` (`0..24`).
    pub const fn redirection_entry(&self, pin: u8) -> Option<u64> {
        if (pin as usize) < VTX_IOAPIC_PINS {
            Some(self.redtbl[pin as usize])
        } else {
            None
        }
    }

    /// Reads `IOREGSEL` or `IOWIN` at `offset` (`0..0x1000`) with zero heap allocations.
    #[inline]
    pub fn mmio_read(&self, offset: u64) -> u32 {
        match offset {
            IOAPIC_REG_IOREGSEL => self.ioregsel,
            IOAPIC_REG_IOWIN => self.read_indirect(self.ioregsel),
            _ => 0,
        }
    }

    /// Writes `IOREGSEL` or `IOWIN` at `offset` (`0..0x1000`) with zero heap allocations.
    #[inline]
    pub fn mmio_write(&mut self, offset: u64, val: u32) {
        match offset {
            IOAPIC_REG_IOREGSEL => self.ioregsel = val & 0xFF,
            IOAPIC_REG_IOWIN => self.write_indirect(self.ioregsel, val),
            _ => {}
        }
    }

    fn read_indirect(&self, idx: u32) -> u32 {
        match idx {
            IOAPIC_IDX_ID => self.id,
            IOAPIC_IDX_VER => (((VTX_IOAPIC_PINS as u32) - 1) << 16) | 0x11,
            IOAPIC_IDX_ARB => self.id,
            i if (IOAPIC_IDX_REDTBL_BASE
                ..IOAPIC_IDX_REDTBL_BASE + (VTX_IOAPIC_PINS as u32) * 2)
                .contains(&i) =>
            {
                let pin = ((i - IOAPIC_IDX_REDTBL_BASE) >> 1) as usize;
                let entry = self.redtbl[pin];
                if (i & 1) == 0 {
                    let rirr = if ((self.remote_irr >> pin) & 1) != 0 {
                        1u32 << 14
                    } else {
                        0
                    };
                    ((entry as u32) & !(1 << 14)) | rirr
                } else {
                    (entry >> 32) as u32
                }
            }
            _ => 0,
        }
    }

    fn write_indirect(&mut self, idx: u32, val: u32) {
        match idx {
            IOAPIC_IDX_ID => self.id = val & 0x0F00_0000,
            i if (IOAPIC_IDX_REDTBL_BASE
                ..IOAPIC_IDX_REDTBL_BASE + (VTX_IOAPIC_PINS as u32) * 2)
                .contains(&i) =>
            {
                let pin = ((i - IOAPIC_IDX_REDTBL_BASE) >> 1) as usize;
                let cur = self.redtbl[pin];
                if (i & 1) == 0 {
                    // Bits 12 (delivery status) and 14 (remote IRR) are read-only hardware bits.
                    let ro_mask = (1u32 << 12) | (1u32 << 14);
                    let lo = (val & !ro_mask) | ((cur as u32) & ro_mask);
                    self.redtbl[pin] = (cur & 0xFFFF_FFFF_0000_0000) | u64::from(lo);
                    if (lo & (1 << 15)) == 0 {
                        // Switching to edge-triggered clears remote IRR.
                        self.remote_irr &= !(1u32 << pin);
                    }
                } else {
                    self.redtbl[pin] = (cur & 0x0000_0000_FFFF_FFFF) | (u64::from(val) << 32);
                }
            }
            _ => {}
        }
    }

    /// Drives external pin `pin` (`0..24`) high or low, returning a delivery record when
    /// unmasked and triggered (zero allocations).
    #[inline]
    pub fn set_irq_line(&mut self, pin: u8, high: bool) -> Option<IoapicIrqDelivery> {
        let idx = usize::from(pin);
        if idx >= VTX_IOAPIC_PINS {
            return None;
        }
        let bit = 1u32 << idx;
        let prev = (self.pin_level & bit) != 0;
        if high {
            self.pin_level |= bit;
        } else {
            self.pin_level &= !bit;
            return None;
        }
        let entry = self.redtbl[idx];
        let masked = (entry & (1 << 16)) != 0;
        if masked {
            return None;
        }
        let level_triggered = (entry & (1 << 15)) != 0;
        if level_triggered {
            if (self.remote_irr & bit) != 0 {
                return None;
            }
        } else if prev {
            // Edge-triggered requires a low -> high transition.
            return None;
        }
        let delivery_mode = ((entry >> 8) & 0x7) as u8;
        let vector = (entry & 0xFF) as u8;
        if delivery_mode != 4 && vector < 0x10 {
            return None;
        }
        if level_triggered {
            self.remote_irr |= bit;
        }
        self.deliveries = self.deliveries.saturating_add(1);
        Some(IoapicIrqDelivery {
            pin,
            dest_apic_id: ((entry >> 56) & 0xFF) as u8,
            vector,
            delivery_mode,
            level_triggered,
        })
    }

    /// Drives pin `pin` and routes any resulting delivery straight into `smp` (`VtxSmpGuest`)
    /// with zero heap allocations.
    #[inline]
    pub fn deliver_to_smp(&mut self, pin: u8, high: bool, smp: &mut VtxSmpGuest) -> bool {
        let Some(d) = self.set_irq_line(pin, high) else {
            return false;
        };
        let mut delivered = false;
        for apic in 0..(smp.vcpu_count() as u8) {
            if d.dest_apic_id != 0xFF && d.dest_apic_id != apic {
                continue;
            }
            if let Some(v) = smp.vcpu_mut(apic) {
                if d.delivery_mode == 4 {
                    v.pending_nmi = true;
                    v.nmis_received = v.nmis_received.saturating_add(1);
                } else {
                    v.lapic.latch_vector(d.vector);
                    v.ipis_received = v.ipis_received.saturating_add(1);
                }
                delivered = true;
            }
        }
        delivered
    }

    /// Clears `remote_irr` for level-triggered pins matching `vector` on LAPIC EOI.
    #[inline]
    pub fn eoi(&mut self, vector: u8) -> Option<IoapicIrqDelivery> {
        for pin in 0..VTX_IOAPIC_PINS {
            let bit = 1u32 << pin;
            if (self.remote_irr & bit) == 0 {
                continue;
            }
            let entry = self.redtbl[pin];
            if (entry & 0xFF) as u8 == vector {
                self.remote_irr &= !bit;
                if (self.pin_level & bit) != 0 && (entry & (1 << 16)) == 0 {
                    // Pin still asserted -> re-trigger level-sensitive interrupt.
                    self.remote_irr |= bit;
                    self.deliveries = self.deliveries.saturating_add(1);
                    return Some(IoapicIrqDelivery {
                        pin: pin as u8,
                        dest_apic_id: ((entry >> 56) & 0xFF) as u8,
                        vector,
                        delivery_mode: ((entry >> 8) & 0x7) as u8,
                        level_triggered: true,
                    });
                }
            }
        }
        None
    }
}

// ============================================================================
// Virtual PCIe ECAM Bus (`VtxPciEcam`, `0xB000_0000`, BAR Sizing, MSI & MSI-X)
// ============================================================================

/// Virtual PCIe Enhanced Configuration Access Mechanism (ECAM) MMIO base GPA (`0xB000_0000`).
pub const VTX_PCIE_ECAM_BASE: u64 = 0xB000_0000;
/// Size of the bus-0 PCIe ECAM window (`1 MiB` = 32 devices × 8 functions × 4 KiB).
pub const VTX_PCIE_ECAM_SIZE: u64 = 1024 * 1024;
/// Maximum functions stored inline in [`VtxPciEcam`] (zero steady-state allocations).
pub const MAX_VTX_PCI_FUNCTIONS: usize = 8;

/// PCI capability ID for Message Signaled Interrupts (`MSI = 0x05`).
pub const PCI_CAP_ID_MSI: u8 = 0x05;
/// PCI capability ID for Extended Message Signaled Interrupts (`MSI-X = 0x11`).
pub const PCI_CAP_ID_MSIX: u8 = 0x11;
/// PCI config offset of the MSI capability on virtual endpoints.
pub const VTX_PCI_MSI_CAP_OFF: usize = 0x50;
/// PCI config offset of the MSI-X capability on virtual endpoints.
pub const VTX_PCI_MSIX_CAP_OFF: usize = 0x70;

/// Decoded PCIe MSI delivery target extracted from a function's MSI capability registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciMsiTarget {
    pub dest_apic_id: u8,
    pub vector: u8,
    pub addr: u64,
    pub data: u16,
}

/// Decoded PCIe MSI-X capability control state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciMsixState {
    pub enabled: bool,
    pub function_masked: bool,
    pub table_entries: u16,
    pub table_bir: u8,
    pub table_offset: u32,
    pub pba_bir: u8,
    pub pba_offset: u32,
}

/// One virtual PCIe function with standard 256-byte PCI header + BAR sizing + MSI & MSI-X caps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxPciFunction {
    pub bus: u8,
    pub dev: u8,
    pub func: u8,
    pub vendor_id: u16,
    pub device_id: u16,
    pub command: u16,
    pub status: u16,
    pub class_rev: u32,
    pub header_type: u8,
    pub subsystem_vendor_id: u16,
    pub subsystem_id: u16,
    pub irq_line: u8,
    pub irq_pin: u8,
    pub bars: [u32; 6],
    pub bar_sizes: [u32; 6],
    pub bar_flags: [u32; 6],
    pub bar_sizing_mask: u8,
    pub has_msi: bool,
    pub msi_ctrl: u16,
    pub msi_addr_lo: u32,
    pub msi_addr_hi: u32,
    pub msi_data: u16,
    pub has_msix: bool,
    pub msix_ctrl: u16,
    pub msix_table_off: u32,
    pub msix_pba_off: u32,
}

impl VtxPciFunction {
    /// Creates the standard PCIe Host Bridge at `00:00.0` (`8086:29C0`, Q35 MCH).
    pub const fn host_bridge() -> Self {
        Self {
            bus: 0,
            dev: 0,
            func: 0,
            vendor_id: 0x8086,
            device_id: 0x29C0,
            command: 0x0006, // Memory Space + Bus Master
            status: 0x0000,
            class_rev: 0x0600_0000, // Host bridge
            header_type: 0x00,
            subsystem_vendor_id: 0x1AF4,
            subsystem_id: 0x1100,
            irq_line: 0,
            irq_pin: 0,
            bars: [0; 6],
            bar_sizes: [0; 6],
            bar_flags: [0; 6],
            bar_sizing_mask: 0,
            has_msi: false,
            msi_ctrl: 0,
            msi_addr_lo: 0,
            msi_addr_hi: 0,
            msi_data: 0,
            has_msix: false,
            msix_ctrl: 0,
            msix_table_off: 0,
            msix_pba_off: 0,
        }
    }

    /// Creates a modern VirtIO-PCI endpoint at `00:01.0` with 32-bit BAR0 (`64 KiB`), 64-bit BAR2
    /// (`4 KiB`), MSI (`0x05`) 64-bit capability, and MSI-X (`0x11`, 4 vectors) capability.
    pub const fn virtio_modern_endpoint(dev: u8, device_id: u16, bar0_base: u32) -> Self {
        Self {
            bus: 0,
            dev,
            func: 0,
            vendor_id: 0x1AF4,
            device_id,
            command: 0x0006,
            status: 0x0010, // Capabilities List present
            class_rev: 0x0100_0001,
            header_type: 0x00,
            subsystem_vendor_id: 0x1AF4,
            subsystem_id: 0x0040,
            irq_line: 11,
            irq_pin: 1,
            bars: [bar0_base & !0xF, 0, 0xC400_0004, 0, 0, 0],
            bar_sizes: [64 * 1024, 0, 4 * 1024, 0, 0, 0],
            bar_flags: [0x0, 0, 0x4, 0, 0, 0], // BAR2 = 64-bit MMIO
            bar_sizing_mask: 0,
            has_msi: true,
            msi_ctrl: 1 << 7, // 64-bit address capable
            msi_addr_lo: 0,
            msi_addr_hi: 0,
            msi_data: 0,
            has_msix: true,
            msix_ctrl: 3,                // N-1 = 3 -> 4 MSI-X table entries
            msix_table_off: 0x0000_2000, // BIR=0, offset=0x2000
            msix_pba_off: 0x0000_3000,   // BIR=0, offset=0x3000
        }
    }

    /// Returns the decoded MSI delivery target when MSI is enabled and targets xAPIC `0xFEE0_0000`.
    pub const fn msi_target(&self) -> Option<PciMsiTarget> {
        if !self.has_msi || (self.msi_ctrl & 1) == 0 {
            return None;
        }
        let addr = (self.msi_addr_lo as u64) | ((self.msi_addr_hi as u64) << 32);
        if (addr & 0xFFF0_0000) != VTX_LAPIC_MMIO_BASE {
            return None;
        }
        let dest_apic_id = ((addr >> 12) & 0xFF) as u8;
        let vector = (self.msi_data & 0xFF) as u8;
        if vector < 0x10 {
            return None;
        }
        Some(PciMsiTarget {
            dest_apic_id,
            vector,
            addr,
            data: self.msi_data,
        })
    }

    /// Returns the decoded MSI-X capability state when present.
    pub const fn msix_state(&self) -> Option<PciMsixState> {
        if !self.has_msix {
            return None;
        }
        Some(PciMsixState {
            enabled: (self.msix_ctrl & (1 << 15)) != 0,
            function_masked: (self.msix_ctrl & (1 << 14)) != 0,
            table_entries: (self.msix_ctrl & 0x07FF) + 1,
            table_bir: (self.msix_table_off & 0x7) as u8,
            table_offset: self.msix_table_off & !0x7,
            pba_bir: (self.msix_pba_off & 0x7) as u8,
            pba_offset: self.msix_pba_off & !0x7,
        })
    }

    fn read_dword(&self, reg: usize) -> u32 {
        match reg & !0x3 {
            0x00 => u32::from(self.vendor_id) | (u32::from(self.device_id) << 16),
            0x04 => {
                let cap_bit = if self.has_msi || self.has_msix {
                    0x0010u16
                } else {
                    0
                };
                u32::from(self.command) | (u32::from(self.status | cap_bit) << 16)
            }
            0x08 => self.class_rev,
            0x0C => u32::from(self.header_type) << 16,
            r @ 0x10..=0x24 => {
                let idx = (r - 0x10) / 4;
                if ((self.bar_sizing_mask >> idx) & 1) != 0 {
                    let sz = self.bar_sizes[idx];
                    if sz == 0 {
                        0
                    } else {
                        (!(sz - 1)) | (self.bar_flags[idx] & 0xF)
                    }
                } else if self.bar_sizes[idx] == 0 {
                    0
                } else {
                    (self.bars[idx] & !0xF) | (self.bar_flags[idx] & 0xF)
                }
            }
            0x2C => u32::from(self.subsystem_vendor_id) | (u32::from(self.subsystem_id) << 16),
            0x34 => {
                if self.has_msi {
                    VTX_PCI_MSI_CAP_OFF as u32
                } else if self.has_msix {
                    VTX_PCI_MSIX_CAP_OFF as u32
                } else {
                    0
                }
            }
            0x3C => u32::from(self.irq_line) | (u32::from(self.irq_pin) << 8),
            r if self.has_msi && r == VTX_PCI_MSI_CAP_OFF => {
                let next = if self.has_msix {
                    VTX_PCI_MSIX_CAP_OFF as u32
                } else {
                    0
                };
                u32::from(PCI_CAP_ID_MSI) | (next << 8) | (u32::from(self.msi_ctrl) << 16)
            }
            r if self.has_msi && r == VTX_PCI_MSI_CAP_OFF + 4 => self.msi_addr_lo,
            r if self.has_msi && r == VTX_PCI_MSI_CAP_OFF + 8 => self.msi_addr_hi,
            r if self.has_msi && r == VTX_PCI_MSI_CAP_OFF + 12 => u32::from(self.msi_data),
            r if self.has_msix && r == VTX_PCI_MSIX_CAP_OFF => {
                u32::from(PCI_CAP_ID_MSIX) | (u32::from(self.msix_ctrl) << 16)
            }
            r if self.has_msix && r == VTX_PCI_MSIX_CAP_OFF + 4 => self.msix_table_off,
            r if self.has_msix && r == VTX_PCI_MSIX_CAP_OFF + 8 => self.msix_pba_off,
            _ => 0,
        }
    }

    fn write_dword(&mut self, reg: usize, val: u32) {
        match reg & !0x3 {
            0x04 => self.command = (val & 0x0547) as u16,
            r @ 0x10..=0x24 => {
                let idx = (r - 0x10) / 4;
                let sz = self.bar_sizes[idx];
                if sz == 0 {
                    return;
                }
                if (val | 0xF) == 0xFFFF_FFFF {
                    self.bar_sizing_mask |= 1u8 << idx;
                } else {
                    self.bar_sizing_mask &= !(1u8 << idx);
                    self.bars[idx] = (val & !(sz - 1)) | (self.bar_flags[idx] & 0xF);
                }
            }
            0x3C => self.irq_line = (val & 0xFF) as u8,
            r if self.has_msi && r == VTX_PCI_MSI_CAP_OFF => {
                let ctrl = (val >> 16) as u16;
                // Keep 64-bit capable bit (bit 7), allow guest to toggle enable (bit 0).
                self.msi_ctrl = (self.msi_ctrl & !(1 << 0)) | (ctrl & 1) | (1 << 7);
            }
            r if self.has_msi && r == VTX_PCI_MSI_CAP_OFF + 4 => self.msi_addr_lo = val & !0x3,
            r if self.has_msi && r == VTX_PCI_MSI_CAP_OFF + 8 => self.msi_addr_hi = val,
            r if self.has_msi && r == VTX_PCI_MSI_CAP_OFF + 12 => self.msi_data = val as u16,
            r if self.has_msix && r == VTX_PCI_MSIX_CAP_OFF => {
                let ctrl = (val >> 16) as u16;
                // Preserve read-only table size [10:0]; allow guest to toggle enable [15] & mask [14].
                self.msix_ctrl = (self.msix_ctrl & 0x07FF) | (ctrl & 0xC000);
            }
            _ => {}
        }
    }
}

/// Pure-safe, zero-allocation Virtual PCIe ECAM configuration space (`0xB000_0000`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxPciEcam {
    base_gpa: u64,
    size_bytes: u64,
    funcs: [Option<VtxPciFunction>; MAX_VTX_PCI_FUNCTIONS],
    func_count: usize,
    accesses: u64,
}

impl Default for VtxPciEcam {
    fn default() -> Self {
        Self::new_default()
    }
}

impl VtxPciEcam {
    /// Creates the default PCIe ECAM window at `0xB000_0000` with Host Bridge `00:00.0` and
    /// modern VirtIO-PCI endpoint `00:01.0` (BAR0 `64 KiB`, BAR2 `4 KiB`, MSI + MSI-X).
    pub fn new_default() -> Self {
        let mut ecam = Self {
            base_gpa: VTX_PCIE_ECAM_BASE,
            size_bytes: VTX_PCIE_ECAM_SIZE,
            funcs: [const { None }; MAX_VTX_PCI_FUNCTIONS],
            func_count: 0,
            accesses: 0,
        };
        let _ = ecam.register_function(VtxPciFunction::host_bridge());
        let _ = ecam.register_function(VtxPciFunction::virtio_modern_endpoint(
            1,
            0x1042,
            0xC200_0000,
        ));
        ecam
    }

    /// Registers a PCIe function in this ECAM space (returns `false` if full or duplicate BDF).
    pub fn register_function(&mut self, func: VtxPciFunction) -> bool {
        if self.func_count >= MAX_VTX_PCI_FUNCTIONS {
            return false;
        }
        if self.find_func(func.bus, func.dev, func.func).is_some() {
            return false;
        }
        self.funcs[self.func_count] = Some(func);
        self.func_count += 1;
        true
    }

    /// Returns `true` when `gpa` falls inside this ECAM MMIO aperture.
    pub const fn contains_gpa(&self, gpa: u64) -> bool {
        gpa >= self.base_gpa && gpa < self.base_gpa.saturating_add(self.size_bytes)
    }

    /// Returns the ECAM MMIO base GPA.
    pub const fn base_gpa(&self) -> u64 {
        self.base_gpa
    }

    /// Returns total ECAM config accesses serviced.
    pub const fn accesses(&self) -> u64 {
        self.accesses
    }

    /// Computes the ECAM MMIO offset for `(bus, dev, func, reg)`.
    pub const fn ecam_offset(bus: u8, dev: u8, func: u8, reg: u16) -> u64 {
        ((bus as u64) << 20)
            | (((dev as u64) & 0x1F) << 15)
            | (((func as u64) & 0x7) << 12)
            | ((reg as u64) & 0xFFF)
    }

    /// Immutable lookup for PCIe function `(bus, dev, func)`.
    #[inline]
    pub fn find_func(&self, bus: u8, dev: u8, func: u8) -> Option<&VtxPciFunction> {
        self.funcs
            .iter()
            .take(self.func_count)
            .flatten()
            .find(|f| f.bus == bus && f.dev == dev && f.func == func)
    }

    #[inline]
    fn find_func_mut(&mut self, bus: u8, dev: u8, func: u8) -> Option<&mut VtxPciFunction> {
        self.funcs
            .iter_mut()
            .take(self.func_count)
            .flatten()
            .find(|f| f.bus == bus && f.dev == dev && f.func == func)
    }

    /// Performs a 1/2/4-byte PCIe ECAM read at `offset` with zero heap allocations.
    #[inline]
    pub fn mmio_read(&mut self, offset: u64, width: u8) -> u32 {
        self.accesses = self.accesses.saturating_add(1);
        let bus = ((offset >> 20) & 0xFF) as u8;
        let dev = ((offset >> 15) & 0x1F) as u8;
        let func = ((offset >> 12) & 0x7) as u8;
        let reg = (offset & 0xFFF) as usize;
        let dword = match self.find_func(bus, dev, func) {
            Some(f) => f.read_dword(reg),
            None => 0xFFFF_FFFF,
        };
        let shift = (reg & 3) * 8;
        let mask = match width {
            1 => 0xFF,
            2 => 0xFFFF,
            _ => 0xFFFF_FFFF,
        };
        (dword >> shift) & mask
    }

    /// Performs a 1/2/4-byte PCIe ECAM write at `offset` with zero heap allocations.
    #[inline]
    pub fn mmio_write(&mut self, offset: u64, width: u8, val: u32) {
        self.accesses = self.accesses.saturating_add(1);
        let bus = ((offset >> 20) & 0xFF) as u8;
        let dev = ((offset >> 15) & 0x1F) as u8;
        let func = ((offset >> 12) & 0x7) as u8;
        let reg = (offset & 0xFFF) as usize;
        let Some(f) = self.find_func_mut(bus, dev, func) else {
            return;
        };
        let aligned = reg & !3;
        let new_dword = if width >= 4 && (reg & 3) == 0 {
            val
        } else {
            let cur = f.read_dword(aligned);
            let shift = (reg & 3) * 8;
            let mask = match width {
                1 => 0xFFu32 << shift,
                2 => 0xFFFFu32 << shift,
                _ => 0xFFFF_FFFF,
            };
            (cur & !mask) | ((val << shift) & mask)
        };
        f.write_dword(aligned, new_dword);
    }
}

// ============================================================================
// Minimal Valid ACPI 2.0 Tables for Intel VT-x Guests (`0x000E_0000`)
// ============================================================================

/// Guest physical address of the ACPI 2.0 RSDP inside the BIOS/EBDA scan window (`0x000E_0000`).
pub const VTX_ACPI_RSDP_GPA: u64 = 0x000E_0000;
/// Guest physical address of the ACPI 2.0 XSDT (`0x000E_0040`).
pub const VTX_ACPI_XSDT_GPA: u64 = 0x000E_0040;
/// Guest physical address of the ACPI 5.0 FADT (`0x000E_0100`).
pub const VTX_ACPI_FADT_GPA: u64 = 0x000E_0100;
/// Guest physical address of the ACPI MADT (`APIC`) (`0x000E_0280`).
pub const VTX_ACPI_MADT_GPA: u64 = 0x000E_0280;
/// Guest physical address of the PCIe MCFG table (`0x000E_0400`).
pub const VTX_ACPI_MCFG_GPA: u64 = 0x000E_0400;

/// Complete, checksum-verified ACPI 2.0 table set ready to place in Intel VT-x guest RAM.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxAcpiTables {
    pub rsdp: [u8; 36],
    pub xsdt: Vec<u8>,
    pub fadt: Vec<u8>,
    pub madt: Vec<u8>,
    pub mcfg: Vec<u8>,
}

/// Verified metadata parsed back from guest RAM by [`verify_vtx_acpi_tables`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtxAcpiVerifiedInfo {
    pub vcpu_count: u8,
    pub lapic_addr: u32,
    pub ioapic_addr: u32,
    pub ecam_base: u64,
    pub fadt_hw_reduced: bool,
    pub iso_count: u8,
}

fn acpi_sum(bytes: &[u8]) -> u8 {
    bytes.iter().fold(0u8, |acc, &b| acc.wrapping_add(b))
}

fn acpi_finalize(buf: &mut [u8]) {
    let len = buf.len() as u32;
    buf[4..8].copy_from_slice(&len.to_le_bytes());
    buf[9] = 0;
    buf[9] = 0u8.wrapping_sub(acpi_sum(buf));
}

fn acpi_hdr(sig: &[u8; 4], rev: u8) -> Vec<u8> {
    let mut b = vec![0u8; 36];
    b[0..4].copy_from_slice(sig);
    b[8] = rev;
    b[10..16].copy_from_slice(b"CRANOS");
    b[16..24].copy_from_slice(b"CRANVTX ");
    b[24..28].copy_from_slice(&1u32.to_le_bytes());
    b[28..32].copy_from_slice(b"VTX ");
    b[32..36].copy_from_slice(&1u32.to_le_bytes());
    b
}

impl VtxAcpiTables {
    /// Builds minimal valid ACPI 2.0+ tables (`RSDP`, `XSDT`, `FADT`, `MADT`, `MCFG`) for
    /// `vcpu_count` (`1..=8`) processors, Local APIC `0xFEE0_0000`, IOAPIC `0xFEC0_0000`, and
    /// PCIe ECAM `ecam_base` (`0xB000_0000`, bus `0..=0`).
    pub fn build(vcpu_count: u8, ecam_base: u64) -> Option<Self> {
        if vcpu_count == 0 || vcpu_count > 8 {
            return None;
        }
        // 1. FADT (`FACP`, rev 5, 268 bytes, HW_REDUCED_ACPI bit 20 set).
        let mut fadt = acpi_hdr(b"FACP", 5);
        fadt.resize(268, 0);
        // Flags at offset 112: bit 20 = HW_REDUCED_ACPI.
        fadt[112..116].copy_from_slice(&(1u32 << 20).to_le_bytes());
        acpi_finalize(&mut fadt);

        // 2. MADT (`APIC`, rev 3): LAPIC 0xFEE0_0000 + N x Processor Local APIC + IOAPIC 0xFEC0_0000
        //    + Interrupt Source Overrides (IRQ 0 -> GSI 2, IRQ 4 -> GSI 4).
        let mut madt = acpi_hdr(b"APIC", 3);
        madt.extend_from_slice(&(VTX_LAPIC_MMIO_BASE as u32).to_le_bytes());
        madt.extend_from_slice(&1u32.to_le_bytes()); // PCAT_COMPAT (8259 PIC present)
        for cpu in 0..vcpu_count {
            // Type 0: Processor Local APIC (8 bytes): type=0, len=8, acpi_uid, apic_id, flags=1
            madt.extend_from_slice(&[0, 8, cpu, cpu, 1, 0, 0, 0]);
        }
        // Type 1: IOAPIC (12 bytes): type=1, len=12, ioapic_id=0, rsv=0, addr=0xFEC0_0000, gsi_base=0
        madt.extend_from_slice(&[1, 12, 0, 0]);
        madt.extend_from_slice(&(VTX_IOAPIC_MMIO_BASE as u32).to_le_bytes());
        madt.extend_from_slice(&0u32.to_le_bytes());
        // Type 2: Interrupt Source Override (10 bytes): IRQ 0 -> GSI 2 (edge, active high)
        madt.extend_from_slice(&[2, 10, 0, 0, 2, 0, 0, 0, 0, 0]);
        // Type 2: Interrupt Source Override (10 bytes): IRQ 4 -> GSI 4 (edge, active high)
        madt.extend_from_slice(&[2, 10, 0, 4, 4, 0, 0, 0, 0, 0]);
        acpi_finalize(&mut madt);

        // 3. MCFG (60 bytes): 36B header + 8B reserved + 16B ECAM allocation entry (bus 0..=0).
        let mut mcfg = acpi_hdr(b"MCFG", 1);
        mcfg.extend_from_slice(&[0u8; 8]); // Reserved
        mcfg.extend_from_slice(&ecam_base.to_le_bytes()); // Base address
        mcfg.extend_from_slice(&0u16.to_le_bytes()); // PCI segment group 0
        mcfg.push(0); // Start bus 0
        mcfg.push(0); // End bus 0
        mcfg.extend_from_slice(&[0u8; 4]); // Reserved
        acpi_finalize(&mut mcfg);

        // 4. XSDT (36B + 3 * 8B = 60 bytes): points to FADT, MADT, MCFG.
        let mut xsdt = acpi_hdr(b"XSDT", 1);
        xsdt.extend_from_slice(&VTX_ACPI_FADT_GPA.to_le_bytes());
        xsdt.extend_from_slice(&VTX_ACPI_MADT_GPA.to_le_bytes());
        xsdt.extend_from_slice(&VTX_ACPI_MCFG_GPA.to_le_bytes());
        acpi_finalize(&mut xsdt);

        // 5. RSDP v2 (36 bytes): exact v1 20-byte checksum + v2 36-byte extended checksum.
        let mut rsdp = [0u8; 36];
        rsdp[0..8].copy_from_slice(b"RSD PTR ");
        rsdp[9..15].copy_from_slice(b"CRANOS");
        rsdp[15] = 2; // ACPI 2.0+
        rsdp[16..20].copy_from_slice(&(VTX_ACPI_XSDT_GPA as u32).to_le_bytes());
        rsdp[8] = 0u8.wrapping_sub(acpi_sum(&rsdp[0..20]));
        rsdp[20..24].copy_from_slice(&36u32.to_le_bytes());
        rsdp[24..32].copy_from_slice(&VTX_ACPI_XSDT_GPA.to_le_bytes());
        rsdp[32] = 0u8.wrapping_sub(acpi_sum(&rsdp[0..36]));

        Some(Self {
            rsdp,
            xsdt,
            fadt,
            madt,
            mcfg,
        })
    }

    /// Writes all 5 ACPI tables into guest RAM via `write_gpa`.
    pub fn write_to_guest<W>(&self, mut write_gpa: W) -> bool
    where
        W: FnMut(u64, &[u8]) -> bool,
    {
        write_gpa(VTX_ACPI_RSDP_GPA, &self.rsdp)
            && write_gpa(VTX_ACPI_XSDT_GPA, &self.xsdt)
            && write_gpa(VTX_ACPI_FADT_GPA, &self.fadt)
            && write_gpa(VTX_ACPI_MADT_GPA, &self.madt)
            && write_gpa(VTX_ACPI_MCFG_GPA, &self.mcfg)
    }
}

/// Walks and verifies ACPI 2.0 `RSDP -> XSDT -> FADT/MADT/MCFG` directly from guest RAM.
pub fn verify_vtx_acpi_tables<R>(mut read_gpa: R) -> Option<VtxAcpiVerifiedInfo>
where
    R: FnMut(u64, &mut [u8]) -> bool,
{
    let mut rsdp = [0u8; 36];
    if !read_gpa(VTX_ACPI_RSDP_GPA, &mut rsdp)
        || &rsdp[0..8] != b"RSD PTR "
        || rsdp[15] < 2
        || acpi_sum(&rsdp[0..20]) != 0
        || acpi_sum(&rsdp[0..36]) != 0
    {
        return None;
    }
    let xsdt_gpa = u64::from_le_bytes(rsdp[24..32].try_into().ok()?);
    let mut xsdt_hdr = [0u8; 36];
    if !read_gpa(xsdt_gpa, &mut xsdt_hdr) || &xsdt_hdr[0..4] != b"XSDT" {
        return None;
    }
    let xsdt_len = u32::from_le_bytes(xsdt_hdr[4..8].try_into().ok()?) as usize;
    if !(36..=512).contains(&xsdt_len) || !(xsdt_len - 36).is_multiple_of(8) {
        return None;
    }
    let mut xsdt = vec![0u8; xsdt_len];
    if !read_gpa(xsdt_gpa, &mut xsdt) || acpi_sum(&xsdt) != 0 {
        return None;
    }

    let mut fadt_hw_reduced = false;
    let mut seen_fadt = false;
    let mut seen_madt = false;
    let mut seen_mcfg = false;
    let mut vcpu_count = 0u8;
    let mut lapic_addr = 0u32;
    let mut ioapic_addr = 0u32;
    let mut iso_count = 0u8;
    let mut ecam_base = 0u64;

    for &chunk in xsdt[36..].as_chunks::<8>().0 {
        let ptr = u64::from_le_bytes(chunk);
        let mut hdr = [0u8; 36];
        if !read_gpa(ptr, &mut hdr) {
            return None;
        }
        let len = u32::from_le_bytes(hdr[4..8].try_into().ok()?) as usize;
        if !(36..=4096).contains(&len) {
            return None;
        }
        let mut tbl = vec![0u8; len];
        if !read_gpa(ptr, &mut tbl) || acpi_sum(&tbl) != 0 {
            return None;
        }
        match &tbl[0..4] {
            b"FACP" => {
                if len < 116 {
                    return None;
                }
                let flags = u32::from_le_bytes(tbl[112..116].try_into().ok()?);
                fadt_hw_reduced = (flags & (1 << 20)) != 0;
                seen_fadt = true;
            }
            b"APIC" => {
                if len < 44 {
                    return None;
                }
                lapic_addr = u32::from_le_bytes(tbl[36..40].try_into().ok()?);
                let mut off = 44usize;
                while off + 2 <= len {
                    let etype = tbl[off];
                    let elen = usize::from(tbl[off + 1]);
                    if elen < 2 || off + elen > len {
                        return None;
                    }
                    match etype {
                        0 if elen >= 8 => vcpu_count = vcpu_count.saturating_add(1),
                        1 if elen >= 12 => {
                            ioapic_addr =
                                u32::from_le_bytes(tbl[off + 4..off + 8].try_into().ok()?);
                        }
                        2 if elen >= 10 => iso_count = iso_count.saturating_add(1),
                        _ => {}
                    }
                    off += elen;
                }
                seen_madt = true;
            }
            b"MCFG" => {
                if len < 60 {
                    return None;
                }
                ecam_base = u64::from_le_bytes(tbl[44..52].try_into().ok()?);
                seen_mcfg = true;
            }
            _ => {}
        }
    }

    if !seen_fadt || !seen_madt || !seen_mcfg {
        return None;
    }
    Some(VtxAcpiVerifiedInfo {
        vcpu_count,
        lapic_addr,
        ioapic_addr,
        ecam_base,
        fadt_hw_reduced,
        iso_count,
    })
}

// ============================================================================
// Modern VirtIO 1.2 `virtio-mmio` v2 Balloon (`VtxVirtioBalloon`, `DEVICE_ID = 5`)
// ============================================================================

/// VirtIO 1.2 Memory Balloon device ID (`VIRTIO_ID_BALLOON = 5`).
pub const VIRTIO_DEVICE_ID_BALLOON: u32 = 5;
/// Default `virtio-balloon` MMIO GPA (`0xD000_8000`).
pub const VTX_BALLOON_MMIO_GPA: u64 = 0xD000_8000;
/// Size of the `virtio-balloon` MMIO window (`4 KiB`).
pub const VTX_BALLOON_MMIO_SIZE: u64 = VTX_VIRTIO_MMIO_SIZE;
/// Default IOAPIC/PIC GSI line for [`VtxVirtioBalloon`].
pub const VTX_BALLOON_GSI: u8 = 3;

/// Balloon `inflateq` queue index (`Queue 0`).
pub const VTX_BALLOON_QUEUE_INFLATE: u32 = 0;
/// Balloon `deflateq` queue index (`Queue 1`).
pub const VTX_BALLOON_QUEUE_DEFLATE: u32 = 1;
/// Maximum virtqueue depth for [`VtxVirtioBalloon`].
pub const VTX_BALLOON_QUEUE_MAX: u32 = 64;
/// Maximum descriptors per virtqueue chain (cycle/DoS guard).
pub const VTX_BALLOON_MAX_CHAIN_DESCS: usize = 16;
/// Maximum 2 MiB chunks tracked inline (`128` = `256 MiB`, zero steady-state allocations).
pub const VTX_BALLOON_MAX_CHUNKS_2M: usize = 128;

/// VirtIO-Balloon feature bit: guest may deflate under OOM without waiting for host decrease.
pub const VTX_BALLOON_F_DEFLATE_ON_OOM: u64 = 1 << 2;

/// Snapshot header magic for [`VtxVirtioBalloonSnapshot`] (`CRNVTXB1`).
pub const VTX_BALLOON_SNAPSHOT_MAGIC: [u8; 8] = *b"CRNVTXB1";
/// Snapshot format version for [`VtxVirtioBalloonSnapshot`].
pub const VTX_BALLOON_SNAPSHOT_VERSION: u32 = 1;

/// Split-virtqueue state for one [`VtxVirtioBalloon`] queue.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxBalloonQueue {
    pub num: u32,
    pub ready: bool,
    pub desc_gpa: u64,
    pub driver_gpa: u64,
    pub device_gpa: u64,
    pub last_avail_idx: u16,
    pub used_idx: u16,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct BalloonChunkState {
    bits: [u64; 8], // 512 x 4 KiB pages per 2 MiB chunk
    inflated_count: u16,
    reclaimed_2m: bool,
}

/// Side effect returned by [`VtxVirtioBalloon::mmio_write`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxBalloonMmioEffect {
    pub notify_queue: Option<u32>,
    pub irq_level: bool,
}

/// Summary returned by [`VtxVirtioBalloon::process_inflate_queue`] and `process_deflate_queue`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxBalloonProcessResult {
    pub descriptors_processed: u32,
    pub pages_changed: u32,
    pub chunks_2m_changed: u32,
    pub rejected_pfns: u32,
    pub malformed_chains: u32,
    pub irq_level: bool,
}

/// Cumulative telemetry counters for [`VtxVirtioBalloon`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxBalloonStats {
    pub inflated_pages_total: u64,
    pub deflated_pages_total: u64,
    pub current_inflated_pages: u32,
    pub current_reclaimed_2m_chunks: u32,
    pub rejected_pfns: u64,
    pub malformed_chains: u64,
}

/// Pure-safe, zero-steady-state-allocation modern VirtIO 1.2 `virtio-mmio` v2 Balloon device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxVirtioBalloon {
    mmio_base: u64,
    gsi: u8,
    ram_bytes: u64,
    protected_low_bytes: u64,
    chunk_count: usize,
    device_features_sel: u32,
    driver_features_sel: u32,
    driver_features: u64,
    queue_sel: u32,
    queues: [VtxBalloonQueue; 2],
    interrupt_status: u32,
    status: u32,
    config_generation: u32,
    target_pages: u32,
    actual_pages: u32,
    chunks: [BalloonChunkState; VTX_BALLOON_MAX_CHUNKS_2M],
    stats: VtxBalloonStats,
}

impl VtxVirtioBalloon {
    /// Creates a new modern VirtIO 1.2 balloon device for `ram_bytes` guest RAM, pinning
    /// `[0, protected_low_bytes)` against reclamation.
    pub fn new(mmio_base: u64, gsi: u8, ram_bytes: u64, protected_low_bytes: u64) -> Self {
        let chunk_count = ((ram_bytes / PAGE_2M) as usize).min(VTX_BALLOON_MAX_CHUNKS_2M);
        Self {
            mmio_base,
            gsi,
            ram_bytes: (chunk_count as u64) * PAGE_2M,
            protected_low_bytes: protected_low_bytes.min((chunk_count as u64) * PAGE_2M),
            chunk_count,
            device_features_sel: 0,
            driver_features_sel: 0,
            driver_features: 0,
            queue_sel: 0,
            queues: [VtxBalloonQueue::default(); 2],
            interrupt_status: 0,
            status: 0,
            config_generation: 0,
            target_pages: 0,
            actual_pages: 0,
            chunks: [BalloonChunkState::default(); VTX_BALLOON_MAX_CHUNKS_2M],
            stats: VtxBalloonStats::default(),
        }
    }

    /// Returns the MMIO base GPA (`0xD000_8000`).
    pub const fn mmio_base(&self) -> u64 {
        self.mmio_base
    }

    /// Returns the interrupt GSI line.
    pub const fn gsi(&self) -> u8 {
        self.gsi
    }

    /// Returns `true` when `gpa` falls inside this device's 4 KiB MMIO window.
    pub const fn contains_gpa(&self, gpa: u64) -> bool {
        gpa >= self.mmio_base && gpa < self.mmio_base.saturating_add(VTX_BALLOON_MMIO_SIZE)
    }

    /// Returns `true` when the guest completed VirtIO driver initialization (`DRIVER_OK`).
    pub const fn driver_ok(&self) -> bool {
        (self.status & VIRTIO_STATUS_DRIVER_OK) != 0
    }

    /// Returns `true` when any virtqueue or config-change interrupt bit is asserted.
    pub const fn irq_level(&self) -> bool {
        (self.interrupt_status & 0x3) != 0
    }

    /// Updates host target `num_pages`, bumps `ConfigGeneration`, and raises config-change IRQ.
    pub fn set_target_pages(&mut self, pages: u32) {
        let max_pages = (self.ram_bytes.saturating_sub(self.protected_low_bytes) / PAGE_4K) as u32;
        self.target_pages = pages.min(max_pages);
        self.config_generation = self.config_generation.wrapping_add(1);
        self.interrupt_status |= 2;
    }

    /// Returns host target balloon pages (`num_pages`).
    pub const fn target_pages(&self) -> u32 {
        self.target_pages
    }

    /// Returns guest-reported actual balloon pages (`actual`).
    pub const fn actual_pages(&self) -> u32 {
        self.actual_pages
    }

    /// Returns cumulative balloon statistics.
    pub const fn stats(&self) -> VtxBalloonStats {
        self.stats
    }

    /// Returns `true` if `pfn` (`gpa / 4096`) is currently balloon-inflated.
    #[inline]
    pub fn is_pfn_inflated(&self, pfn: u32) -> bool {
        let gpa = u64::from(pfn) * PAGE_4K;
        if gpa >= self.ram_bytes {
            return false;
        }
        let chunk_idx = (gpa / PAGE_2M) as usize;
        let sub = ((gpa / PAGE_4K) & 0x1FF) as usize;
        ((self.chunks[chunk_idx].bits[sub >> 6] >> (sub & 63)) & 1) != 0
    }

    /// Returns `true` if all 512 × 4 KiB pages of 2 MiB chunk `chunk_idx` are currently reclaimed.
    #[inline]
    pub fn is_chunk_reclaimed(&self, chunk_idx: usize) -> bool {
        self.chunks
            .get(chunk_idx)
            .is_some_and(|c| chunk_idx < self.chunk_count && c.reclaimed_2m)
    }

    /// Resets VirtIO transport registers and queues (preserving ballooned page accounting).
    pub fn reset_transport(&mut self) {
        self.device_features_sel = 0;
        self.driver_features_sel = 0;
        self.driver_features = 0;
        self.queue_sel = 0;
        self.queues = [VtxBalloonQueue::default(); 2];
        self.interrupt_status = 0;
        self.status = 0;
    }

    /// Handles a guest MMIO read at `offset` (`0..0x1000`) with zero allocations.
    pub fn mmio_read(&self, offset: u64, width: u8) -> u32 {
        if offset >= REG_CONFIG_BASE {
            let mut cfg = [0u8; 8];
            cfg[0..4].copy_from_slice(&self.target_pages.to_le_bytes());
            cfg[4..8].copy_from_slice(&self.actual_pages.to_le_bytes());
            let base = (offset - REG_CONFIG_BASE) as usize;
            let n = usize::from(width.clamp(1, 4));
            let mut out = 0u32;
            for i in 0..n {
                out |= u32::from(cfg.get(base + i).copied().unwrap_or(0)) << (i * 8);
            }
            return out;
        }
        match offset {
            REG_MAGIC_VALUE => VIRTIO_MMIO_MAGIC,
            REG_VERSION => VIRTIO_MMIO_VERSION_MODERN,
            REG_DEVICE_ID => VIRTIO_DEVICE_ID_BALLOON,
            REG_VENDOR_ID => VIRTIO_VENDOR_ID_CRANOS,
            REG_DEVICE_FEATURES => {
                let feats = VIRTIO_F_VERSION_1 | VTX_BALLOON_F_DEFLATE_ON_OOM;
                match self.device_features_sel {
                    0 => feats as u32,
                    1 => (feats >> 32) as u32,
                    _ => 0,
                }
            }
            REG_QUEUE_NUM_MAX => {
                if (self.queue_sel as usize) < self.queues.len() {
                    VTX_BALLOON_QUEUE_MAX
                } else {
                    0
                }
            }
            REG_QUEUE_READY => self
                .queues
                .get(self.queue_sel as usize)
                .map_or(0, |q| u32::from(q.ready)),
            REG_INTERRUPT_STATUS => self.interrupt_status,
            REG_STATUS => self.status,
            REG_CONFIG_GENERATION => self.config_generation,
            _ => 0,
        }
    }

    /// Handles a guest MMIO write at `offset` (`0..0x1000`) with zero allocations.
    pub fn mmio_write(&mut self, offset: u64, _width: u8, val: u32) -> VtxBalloonMmioEffect {
        let mut notify_queue = None;
        if offset == REG_CONFIG_BASE + 4 {
            self.actual_pages = val;
            return VtxBalloonMmioEffect {
                notify_queue: None,
                irq_level: self.irq_level(),
            };
        }
        match offset {
            REG_DEVICE_FEATURES_SEL => self.device_features_sel = val,
            REG_DRIVER_FEATURES_SEL => self.driver_features_sel = val,
            REG_DRIVER_FEATURES => match self.driver_features_sel {
                0 => {
                    self.driver_features =
                        (self.driver_features & 0xFFFF_FFFF_0000_0000) | u64::from(val);
                }
                1 => {
                    self.driver_features =
                        (self.driver_features & 0x0000_0000_FFFF_FFFF) | (u64::from(val) << 32);
                }
                _ => {}
            },
            REG_QUEUE_SEL => self.queue_sel = val,
            REG_QUEUE_NUM => {
                if let Some(q) = self.queues.get_mut(self.queue_sel as usize) {
                    q.num = val.min(VTX_BALLOON_QUEUE_MAX);
                }
            }
            REG_QUEUE_READY => {
                if let Some(q) = self.queues.get_mut(self.queue_sel as usize) {
                    q.ready = (val & 1) != 0;
                    if !q.ready {
                        q.last_avail_idx = 0;
                        q.used_idx = 0;
                    }
                }
            }
            REG_QUEUE_NOTIFY => {
                if val <= VTX_BALLOON_QUEUE_DEFLATE {
                    notify_queue = Some(val);
                }
            }
            REG_INTERRUPT_ACK => self.interrupt_status &= !val,
            REG_STATUS => {
                if val == 0 {
                    self.reset_transport();
                } else {
                    self.status = val;
                }
            }
            REG_QUEUE_DESC_LOW => {
                if let Some(q) = self.queues.get_mut(self.queue_sel as usize) {
                    q.desc_gpa = (q.desc_gpa & 0xFFFF_FFFF_0000_0000) | u64::from(val);
                }
            }
            REG_QUEUE_DESC_HIGH => {
                if let Some(q) = self.queues.get_mut(self.queue_sel as usize) {
                    q.desc_gpa = (q.desc_gpa & 0x0000_0000_FFFF_FFFF) | (u64::from(val) << 32);
                }
            }
            REG_QUEUE_DRIVER_LOW => {
                if let Some(q) = self.queues.get_mut(self.queue_sel as usize) {
                    q.driver_gpa = (q.driver_gpa & 0xFFFF_FFFF_0000_0000) | u64::from(val);
                }
            }
            REG_QUEUE_DRIVER_HIGH => {
                if let Some(q) = self.queues.get_mut(self.queue_sel as usize) {
                    q.driver_gpa = (q.driver_gpa & 0x0000_0000_FFFF_FFFF) | (u64::from(val) << 32);
                }
            }
            REG_QUEUE_DEVICE_LOW => {
                if let Some(q) = self.queues.get_mut(self.queue_sel as usize) {
                    q.device_gpa = (q.device_gpa & 0xFFFF_FFFF_0000_0000) | u64::from(val);
                }
            }
            REG_QUEUE_DEVICE_HIGH => {
                if let Some(q) = self.queues.get_mut(self.queue_sel as usize) {
                    q.device_gpa = (q.device_gpa & 0x0000_0000_FFFF_FFFF) | (u64::from(val) << 32);
                }
            }
            _ => {}
        }
        VtxBalloonMmioEffect {
            notify_queue,
            irq_level: self.irq_level(),
        }
    }

    /// Processes available `inflateq` (`Queue 0`) PFN arrays with zero heap allocations.
    /// Calls `on_unmap_4k(gpa_4k)` for each newly inflated page and `on_reclaim_2m(chunk_idx)`
    /// once all 512 × 4 KiB pages in a 2 MiB chunk are inflated.
    pub fn process_inflate_queue<R, W, U, F>(
        &mut self,
        mut read_gpa: R,
        mut write_gpa: W,
        mut on_unmap_4k: U,
        mut on_reclaim_2m: F,
    ) -> VtxBalloonProcessResult
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
        U: FnMut(u64),
        F: FnMut(usize),
    {
        self.process_pfn_queue(
            VTX_BALLOON_QUEUE_INFLATE,
            true,
            &mut read_gpa,
            &mut write_gpa,
            &mut on_unmap_4k,
            &mut on_reclaim_2m,
        )
    }

    /// Processes available `deflateq` (`Queue 1`) PFN arrays with zero heap allocations.
    /// Calls `on_restore_2m(chunk_idx)` before remapping when a reclaimed 2 MiB chunk needs a
    /// fresh backing frame, and `on_remap_4k(gpa_4k)` for every deflated 4 KiB page.
    pub fn process_deflate_queue<R, W, M, A>(
        &mut self,
        mut read_gpa: R,
        mut write_gpa: W,
        mut on_remap_4k: M,
        mut on_restore_2m: A,
    ) -> VtxBalloonProcessResult
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
        M: FnMut(u64),
        A: FnMut(usize),
    {
        self.process_pfn_queue(
            VTX_BALLOON_QUEUE_DEFLATE,
            false,
            &mut read_gpa,
            &mut write_gpa,
            &mut on_remap_4k,
            &mut on_restore_2m,
        )
    }

    fn apply_pfn<P, C>(
        &mut self,
        pfn: u32,
        inflate: bool,
        on_page: &mut P,
        on_chunk_2m: &mut C,
        out: &mut VtxBalloonProcessResult,
    ) where
        P: FnMut(u64),
        C: FnMut(usize),
    {
        let gpa = u64::from(pfn) * PAGE_4K;
        if gpa < self.protected_low_bytes || gpa >= self.ram_bytes {
            self.stats.rejected_pfns = self.stats.rejected_pfns.saturating_add(1);
            out.rejected_pfns += 1;
            return;
        }
        let chunk_idx = (gpa / PAGE_2M) as usize;
        let sub = ((gpa / PAGE_4K) & 0x1FF) as usize;
        let word = sub >> 6;
        let mask = 1u64 << (sub & 63);
        let chunk = &mut self.chunks[chunk_idx];
        let currently_inflated = (chunk.bits[word] & mask) != 0;

        if inflate {
            if currently_inflated {
                self.stats.rejected_pfns = self.stats.rejected_pfns.saturating_add(1);
                out.rejected_pfns += 1;
                return;
            }
            chunk.bits[word] |= mask;
            chunk.inflated_count += 1;
            self.stats.inflated_pages_total = self.stats.inflated_pages_total.saturating_add(1);
            self.stats.current_inflated_pages = self.stats.current_inflated_pages.saturating_add(1);
            self.actual_pages = self.stats.current_inflated_pages;
            out.pages_changed += 1;
            on_page(gpa);
            if chunk.inflated_count == 512 && !chunk.reclaimed_2m {
                chunk.reclaimed_2m = true;
                self.stats.current_reclaimed_2m_chunks =
                    self.stats.current_reclaimed_2m_chunks.saturating_add(1);
                out.chunks_2m_changed += 1;
                on_chunk_2m(chunk_idx);
            }
        } else {
            if !currently_inflated {
                self.stats.rejected_pfns = self.stats.rejected_pfns.saturating_add(1);
                out.rejected_pfns += 1;
                return;
            }
            if chunk.reclaimed_2m {
                chunk.reclaimed_2m = false;
                self.stats.current_reclaimed_2m_chunks =
                    self.stats.current_reclaimed_2m_chunks.saturating_sub(1);
                out.chunks_2m_changed += 1;
                on_chunk_2m(chunk_idx);
            }
            chunk.bits[word] &= !mask;
            chunk.inflated_count -= 1;
            self.stats.deflated_pages_total = self.stats.deflated_pages_total.saturating_add(1);
            self.stats.current_inflated_pages = self.stats.current_inflated_pages.saturating_sub(1);
            self.actual_pages = self.stats.current_inflated_pages;
            out.pages_changed += 1;
            on_page(gpa);
        }
    }

    fn process_pfn_queue<R, W, P, C>(
        &mut self,
        queue_idx: u32,
        inflate: bool,
        read_gpa: &mut R,
        write_gpa: &mut W,
        on_page: &mut P,
        on_chunk_2m: &mut C,
    ) -> VtxBalloonProcessResult
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
        P: FnMut(u64),
        C: FnMut(usize),
    {
        let mut out = VtxBalloonProcessResult {
            irq_level: self.irq_level(),
            ..Default::default()
        };
        if !self.driver_ok() {
            return out;
        }
        let Some(&q) = self.queues.get(queue_idx as usize) else {
            return out;
        };
        if !q.ready
            || q.num == 0
            || q.num > VTX_BALLOON_QUEUE_MAX
            || !q.num.is_power_of_two()
            || q.desc_gpa == 0
            || q.driver_gpa == 0
            || q.device_gpa == 0
        {
            return out;
        }
        let mut avail_hdr = [0u8; 4];
        if !read_gpa(q.driver_gpa, &mut avail_hdr) {
            self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
            out.malformed_chains += 1;
            return out;
        }
        let avail_idx = u16::from_le_bytes([avail_hdr[2], avail_hdr[3]]);
        let mut last_avail = q.last_avail_idx;
        let mut used_idx = q.used_idx;
        let q_num = q.num as u16;
        let pending = avail_idx.wrapping_sub(last_avail).min(q_num);

        // Stack-only PFN staging buffer keeps steady-state inflate/deflate 100% zero-allocation!
        let mut pfn_buf = [0u8; 4096];

        for _ in 0..pending {
            let avail_slot = u64::from(last_avail % q_num);
            last_avail = last_avail.wrapping_add(1);
            let mut head_bytes = [0u8; 2];
            if !read_gpa(q.driver_gpa + 4 + avail_slot * 2, &mut head_bytes) {
                self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
                out.malformed_chains += 1;
                continue;
            }
            let head = u16::from_le_bytes(head_bytes);
            if head >= q_num {
                self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
                out.malformed_chains += 1;
                continue;
            }

            let mut cur = head;
            let mut visited = 0u64;
            let mut steps = 0usize;
            let mut chain_ok = true;
            // Collect descriptor ranges first so cyclic/malformed chains have zero partial effect!
            let mut ranges = [(0u64, 0u32); VTX_BALLOON_MAX_CHAIN_DESCS];
            let mut range_count = 0usize;

            loop {
                if steps >= VTX_BALLOON_MAX_CHAIN_DESCS || cur >= q_num {
                    chain_ok = false;
                    break;
                }
                let bit = 1u64 << cur;
                if (visited & bit) != 0 {
                    chain_ok = false;
                    break;
                }
                visited |= bit;
                steps += 1;

                let mut raw = [0u8; 16];
                if !read_gpa(q.desc_gpa + u64::from(cur) * 16, &mut raw) {
                    chain_ok = false;
                    break;
                }
                let addr = u64::from_le_bytes(raw[0..8].try_into().unwrap());
                let len = u32::from_le_bytes(raw[8..12].try_into().unwrap());
                let flags = u16::from_le_bytes(raw[12..14].try_into().unwrap());
                let next = u16::from_le_bytes(raw[14..16].try_into().unwrap());

                // Balloon inflate/deflate descriptors are device-readable arrays of LE u32 PFNs.
                if (flags & (VIRTQ_DESC_F_INDIRECT | VIRTQ_DESC_F_WRITE)) != 0
                    || addr == 0
                    || len == 0
                    || !len.is_multiple_of(4)
                    || len > 64 * 1024
                {
                    chain_ok = false;
                    break;
                }
                ranges[range_count] = (addr, len);
                range_count += 1;

                if (flags & VIRTQ_DESC_F_NEXT) == 0 {
                    break;
                }
                cur = next;
            }

            if !chain_ok || range_count == 0 {
                self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
                out.malformed_chains += 1;
                continue;
            }

            // Stream PFNs in 4 KiB stack chunks (1024 PFNs/chunk, zero heap allocations).
            let mut read_ok = true;
            for &(addr, len) in &ranges[..range_count] {
                let mut off = 0u32;
                while off < len {
                    let take = (len - off).min(pfn_buf.len() as u32) as usize;
                    if !read_gpa(addr + u64::from(off), &mut pfn_buf[..take]) {
                        read_ok = false;
                        break;
                    }
                    for &raw_pfn in pfn_buf[..take].as_chunks::<4>().0 {
                        let pfn = u32::from_le_bytes(raw_pfn);
                        self.apply_pfn(pfn, inflate, on_page, on_chunk_2m, &mut out);
                    }
                    off += take as u32;
                }
                if !read_ok {
                    break;
                }
            }
            if !read_ok {
                self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
                out.malformed_chains += 1;
                continue;
            }

            let used_slot = u64::from(used_idx % q_num);
            let mut used_elem = [0u8; 8];
            used_elem[0..4].copy_from_slice(&u32::from(head).to_le_bytes());
            if !write_gpa(q.device_gpa + 4 + used_slot * 8, &used_elem) {
                self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
                out.malformed_chains += 1;
                continue;
            }
            used_idx = used_idx.wrapping_add(1);
            if !write_gpa(q.device_gpa + 2, &used_idx.to_le_bytes()) {
                self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
                out.malformed_chains += 1;
                continue;
            }
            self.interrupt_status |= 1;
            out.descriptors_processed += 1;
        }

        self.queues[queue_idx as usize].last_avail_idx = last_avail;
        self.queues[queue_idx as usize].used_idx = used_idx;
        out.irq_level = self.irq_level();
        out
    }

    /// Captures a CRC32-authenticated [`VtxVirtioBalloonSnapshot`] (`CRNVTXB1`).
    pub fn capture_snapshot(&self) -> VtxVirtioBalloonSnapshot {
        let mut active_chunks = Vec::new();
        for (idx, c) in self
            .chunks
            .iter()
            .copied()
            .take(self.chunk_count)
            .enumerate()
        {
            if c.inflated_count > 0 || c.reclaimed_2m {
                active_chunks.push(VtxBalloonChunkSnapshot {
                    chunk_idx: idx as u16,
                    bits: c.bits,
                    inflated_count: c.inflated_count,
                    reclaimed_2m: c.reclaimed_2m,
                });
            }
        }
        VtxVirtioBalloonSnapshot {
            mmio_base: self.mmio_base,
            gsi: self.gsi,
            ram_bytes: self.ram_bytes,
            protected_low_bytes: self.protected_low_bytes,
            device_features_sel: self.device_features_sel,
            driver_features_sel: self.driver_features_sel,
            driver_features: self.driver_features,
            queue_sel: self.queue_sel,
            queues: self.queues,
            interrupt_status: self.interrupt_status,
            status: self.status,
            config_generation: self.config_generation,
            target_pages: self.target_pages,
            actual_pages: self.actual_pages,
            active_chunks,
            stats: self.stats,
        }
    }

    /// Restores full balloon state, queues, and inflated PFN bitmaps from `snap`.
    pub fn restore_snapshot(
        &mut self,
        snap: &VtxVirtioBalloonSnapshot,
    ) -> Result<(), VtxVirtioBalloonSnapshotError> {
        let chunk_count = (snap.ram_bytes / PAGE_2M) as usize;
        if chunk_count == 0 || chunk_count > VTX_BALLOON_MAX_CHUNKS_2M {
            return Err(VtxVirtioBalloonSnapshotError::InvalidPayload);
        }
        let mut chunks = [BalloonChunkState::default(); VTX_BALLOON_MAX_CHUNKS_2M];
        for c in &snap.active_chunks {
            let idx = usize::from(c.chunk_idx);
            if idx >= chunk_count || c.inflated_count > 512 {
                return Err(VtxVirtioBalloonSnapshotError::InvalidPayload);
            }
            chunks[idx] = BalloonChunkState {
                bits: c.bits,
                inflated_count: c.inflated_count,
                reclaimed_2m: c.reclaimed_2m,
            };
        }
        self.mmio_base = snap.mmio_base;
        self.gsi = snap.gsi;
        self.ram_bytes = snap.ram_bytes;
        self.protected_low_bytes = snap.protected_low_bytes;
        self.chunk_count = chunk_count;
        self.device_features_sel = snap.device_features_sel;
        self.driver_features_sel = snap.driver_features_sel;
        self.driver_features = snap.driver_features;
        self.queue_sel = snap.queue_sel;
        self.queues = snap.queues;
        self.interrupt_status = snap.interrupt_status;
        self.status = snap.status;
        self.config_generation = snap.config_generation;
        self.target_pages = snap.target_pages;
        self.actual_pages = snap.actual_pages;
        self.chunks = chunks;
        self.stats = snap.stats;
        Ok(())
    }
}

/// Errors decoding or restoring a [`VtxVirtioBalloonSnapshot`] (`CRNVTXB1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VtxVirtioBalloonSnapshotError {
    TooShort,
    BadMagic,
    UnsupportedVersion(u32),
    CrcMismatch { expected: u32, actual: u32 },
    InvalidPayload,
}

/// Serialized non-empty 2 MiB balloon chunk record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtxBalloonChunkSnapshot {
    pub chunk_idx: u16,
    pub bits: [u64; 8],
    pub inflated_count: u16,
    pub reclaimed_2m: bool,
}

/// CRC32-authenticated snapshot of a [`VtxVirtioBalloon`] device (`CRNVTXB1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxVirtioBalloonSnapshot {
    pub mmio_base: u64,
    pub gsi: u8,
    pub ram_bytes: u64,
    pub protected_low_bytes: u64,
    pub device_features_sel: u32,
    pub driver_features_sel: u32,
    pub driver_features: u64,
    pub queue_sel: u32,
    pub queues: [VtxBalloonQueue; 2],
    pub interrupt_status: u32,
    pub status: u32,
    pub config_generation: u32,
    pub target_pages: u32,
    pub actual_pages: u32,
    pub active_chunks: Vec<VtxBalloonChunkSnapshot>,
    pub stats: VtxBalloonStats,
}

fn take_b<'a>(s: &mut &'a [u8], n: usize) -> Result<&'a [u8], VtxVirtioBalloonSnapshotError> {
    if s.len() < n {
        return Err(VtxVirtioBalloonSnapshotError::TooShort);
    }
    let (h, rest) = s.split_at(n);
    *s = rest;
    Ok(h)
}
fn take_b_u8(s: &mut &[u8]) -> Result<u8, VtxVirtioBalloonSnapshotError> {
    Ok(take_b(s, 1)?[0])
}
fn take_b_bool(s: &mut &[u8]) -> Result<bool, VtxVirtioBalloonSnapshotError> {
    match take_b_u8(s)? {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(VtxVirtioBalloonSnapshotError::InvalidPayload),
    }
}
fn take_b_u16(s: &mut &[u8]) -> Result<u16, VtxVirtioBalloonSnapshotError> {
    Ok(u16::from_le_bytes(take_b(s, 2)?.try_into().unwrap()))
}
fn take_b_u32(s: &mut &[u8]) -> Result<u32, VtxVirtioBalloonSnapshotError> {
    Ok(u32::from_le_bytes(take_b(s, 4)?.try_into().unwrap()))
}
fn take_b_u64(s: &mut &[u8]) -> Result<u64, VtxVirtioBalloonSnapshotError> {
    Ok(u64::from_le_bytes(take_b(s, 8)?.try_into().unwrap()))
}

impl VtxVirtioBalloonSnapshot {
    /// Serializes this balloon snapshot into the CRC32-authenticated `CRNVTXB1` format.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(200 + self.active_chunks.len() * 72);
        out.extend_from_slice(&VTX_BALLOON_SNAPSHOT_MAGIC);
        out.extend_from_slice(&VTX_BALLOON_SNAPSHOT_VERSION.to_le_bytes());
        out.extend_from_slice(&self.mmio_base.to_le_bytes());
        out.push(self.gsi);
        out.extend_from_slice(&self.ram_bytes.to_le_bytes());
        out.extend_from_slice(&self.protected_low_bytes.to_le_bytes());
        out.extend_from_slice(&self.device_features_sel.to_le_bytes());
        out.extend_from_slice(&self.driver_features_sel.to_le_bytes());
        out.extend_from_slice(&self.driver_features.to_le_bytes());
        out.extend_from_slice(&self.queue_sel.to_le_bytes());
        for q in self.queues {
            out.extend_from_slice(&q.num.to_le_bytes());
            out.push(u8::from(q.ready));
            out.extend_from_slice(&q.desc_gpa.to_le_bytes());
            out.extend_from_slice(&q.driver_gpa.to_le_bytes());
            out.extend_from_slice(&q.device_gpa.to_le_bytes());
            out.extend_from_slice(&q.last_avail_idx.to_le_bytes());
            out.extend_from_slice(&q.used_idx.to_le_bytes());
        }
        out.extend_from_slice(&self.interrupt_status.to_le_bytes());
        out.extend_from_slice(&self.status.to_le_bytes());
        out.extend_from_slice(&self.config_generation.to_le_bytes());
        out.extend_from_slice(&self.target_pages.to_le_bytes());
        out.extend_from_slice(&self.actual_pages.to_le_bytes());
        out.extend_from_slice(&(self.active_chunks.len() as u16).to_le_bytes());
        for c in &self.active_chunks {
            out.extend_from_slice(&c.chunk_idx.to_le_bytes());
            for w in c.bits {
                out.extend_from_slice(&w.to_le_bytes());
            }
            out.extend_from_slice(&c.inflated_count.to_le_bytes());
            out.push(u8::from(c.reclaimed_2m));
        }
        out.extend_from_slice(&self.stats.inflated_pages_total.to_le_bytes());
        out.extend_from_slice(&self.stats.deflated_pages_total.to_le_bytes());
        out.extend_from_slice(&self.stats.current_inflated_pages.to_le_bytes());
        out.extend_from_slice(&self.stats.current_reclaimed_2m_chunks.to_le_bytes());
        out.extend_from_slice(&self.stats.rejected_pfns.to_le_bytes());
        out.extend_from_slice(&self.stats.malformed_chains.to_le_bytes());

        let crc = crc32_ieee(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    /// Decodes and verifies a CRC32-authenticated `CRNVTXB1` balloon snapshot.
    pub fn decode(bytes: &[u8]) -> Result<Self, VtxVirtioBalloonSnapshotError> {
        if bytes.len() < 16 {
            return Err(VtxVirtioBalloonSnapshotError::TooShort);
        }
        if bytes[0..8] != VTX_BALLOON_SNAPSHOT_MAGIC {
            return Err(VtxVirtioBalloonSnapshotError::BadMagic);
        }
        let crc_off = bytes.len() - 4;
        let expected = u32::from_le_bytes(bytes[crc_off..].try_into().unwrap());
        let actual = crc32_ieee(&bytes[..crc_off]);
        if expected != actual {
            return Err(VtxVirtioBalloonSnapshotError::CrcMismatch { expected, actual });
        }
        let mut s = &bytes[8..crc_off];
        let version = take_b_u32(&mut s)?;
        if version != VTX_BALLOON_SNAPSHOT_VERSION {
            return Err(VtxVirtioBalloonSnapshotError::UnsupportedVersion(version));
        }
        let mmio_base = take_b_u64(&mut s)?;
        let gsi = take_b_u8(&mut s)?;
        let ram_bytes = take_b_u64(&mut s)?;
        let protected_low_bytes = take_b_u64(&mut s)?;
        let device_features_sel = take_b_u32(&mut s)?;
        let driver_features_sel = take_b_u32(&mut s)?;
        let driver_features = take_b_u64(&mut s)?;
        let queue_sel = take_b_u32(&mut s)?;
        let mut queues = [VtxBalloonQueue::default(); 2];
        for q in &mut queues {
            q.num = take_b_u32(&mut s)?;
            q.ready = take_b_bool(&mut s)?;
            q.desc_gpa = take_b_u64(&mut s)?;
            q.driver_gpa = take_b_u64(&mut s)?;
            q.device_gpa = take_b_u64(&mut s)?;
            q.last_avail_idx = take_b_u16(&mut s)?;
            q.used_idx = take_b_u16(&mut s)?;
        }
        let interrupt_status = take_b_u32(&mut s)?;
        let status = take_b_u32(&mut s)?;
        let config_generation = take_b_u32(&mut s)?;
        let target_pages = take_b_u32(&mut s)?;
        let actual_pages = take_b_u32(&mut s)?;
        let count = usize::from(take_b_u16(&mut s)?);
        if count > VTX_BALLOON_MAX_CHUNKS_2M {
            return Err(VtxVirtioBalloonSnapshotError::InvalidPayload);
        }
        let mut active_chunks = Vec::with_capacity(count);
        for _ in 0..count {
            let chunk_idx = take_b_u16(&mut s)?;
            let mut bits = [0u64; 8];
            for w in &mut bits {
                *w = take_b_u64(&mut s)?;
            }
            let inflated_count = take_b_u16(&mut s)?;
            let reclaimed_2m = take_b_bool(&mut s)?;
            active_chunks.push(VtxBalloonChunkSnapshot {
                chunk_idx,
                bits,
                inflated_count,
                reclaimed_2m,
            });
        }
        let stats = VtxBalloonStats {
            inflated_pages_total: take_b_u64(&mut s)?,
            deflated_pages_total: take_b_u64(&mut s)?,
            current_inflated_pages: take_b_u32(&mut s)?,
            current_reclaimed_2m_chunks: take_b_u32(&mut s)?,
            rejected_pfns: take_b_u64(&mut s)?,
            malformed_chains: take_b_u64(&mut s)?,
        };
        if !s.is_empty() {
            return Err(VtxVirtioBalloonSnapshotError::InvalidPayload);
        }
        Ok(Self {
            mmio_base,
            gsi,
            ram_bytes,
            protected_low_bytes,
            device_features_sel,
            driver_features_sel,
            driver_features,
            queue_sel,
            queues,
            interrupt_status,
            status,
            config_generation,
            target_pages,
            actual_pages,
            active_chunks,
            stats,
        })
    }
}

// ============================================================================
// Ring-3 Linux 6.18.65 2-vCPU SMP Probe `/init` (`build_vtx_pci_smp_initramfs`)
// ============================================================================

/// Ring-3 probe `VMCALL`: report live 2-vCPU Linux SMP verification
/// (`rdi = online_buf_va`, `rsi = (cpu_back << 32) | (cpu1 << 16) | cpu0`, `rdx = online_len`).
pub const VTX_PSB_VMCALL_SMP_DONE: u64 = 0xC4A0_0700;
/// Virtual address of the Ring-3 RW scratch page (`0x0040_1000`).
pub const VTX_PSB_RW_BASE_VA: u64 = 0x0040_1000;
/// Banner printed by Ring-3 `/init` after migrating across BOTH CPU 0 and CPU 1 in Linux 6.18.65.
pub const VTX_PSB_BANNER: &str = "CRANOS_VTX_SMP_LINUX_2CPU_OK\n";

/// Builds the static 64-bit Ring-3 Linux `/init` ELF that:
/// 1. Mounts `sysfs` at `/sys` and reads `/sys/devices/system/cpu/online` into `0x0040_1000`,
/// 2. Pins itself to CPU 0 (`sched_setaffinity(0, 8, &1)`) and records `getcpu()` -> `cpu0`,
/// 3. Pins itself to CPU 1 (`sched_setaffinity(0, 8, &2)`) — causing Linux 6.18.65 to migrate
///    the process across physical Intel AP cores via LAPIC reschedule IPI — and records `getcpu()` -> `cpu1`,
/// 4. Migrates back to CPU 0 (`sched_setaffinity(0, 8, &1)`) and records `getcpu()` -> `cpu_back`,
/// 5. Flushes `CRANOS_VTX_SMP_LINUX_2CPU_OK\n` to `ttyS0` and issues `VTX_PSB_VMCALL_SMP_DONE`.
pub fn build_vtx_pci_smp_init_elf() -> Vec<u8> {
    const BASE_VADDR: u64 = 0x0040_0000;
    const ELF_HDR_LEN: usize = 64;
    const PHDR_LEN: usize = 56;
    const PHDR_COUNT: usize = 2;
    const CODE_OFF: usize = ELF_HDR_LEN + PHDR_LEN * PHDR_COUNT; // 0xB0

    let sys_dir = b"/sys\0";
    let sysfs_type = b"sysfs\0";
    let online_path = b"/sys/devices/system/cpu/online\0";
    let banner = VTX_PSB_BANNER.as_bytes();

    // Label IDs: 0=sys_dir, 1=sysfs_type, 2=online_path, 3=banner
    let mut c = Vec::with_capacity(512);
    let mut patches: Vec<(usize, usize, usize)> = Vec::new();
    let emit_lea_rdi = |c: &mut Vec<u8>, patches: &mut Vec<(usize, usize, usize)>, label: usize| {
        c.extend_from_slice(&[0x48, 0x8D, 0x3D, 0, 0, 0, 0]);
        patches.push((c.len() - 4, c.len(), label));
    };
    let emit_lea_rsi = |c: &mut Vec<u8>, patches: &mut Vec<(usize, usize, usize)>, label: usize| {
        c.extend_from_slice(&[0x48, 0x8D, 0x35, 0, 0, 0, 0]);
        patches.push((c.len() - 4, c.len(), label));
    };
    let emit_lea_rdx = |c: &mut Vec<u8>, patches: &mut Vec<(usize, usize, usize)>, label: usize| {
        c.extend_from_slice(&[0x48, 0x8D, 0x15, 0, 0, 0, 0]);
        patches.push((c.len() - 4, c.len(), label));
    };

    // rbx = VTX_PSB_RW_BASE_VA (0x0040_1000)
    // [+0x000..+0x010]: /sys/devices/system/cpu/online contents
    // [+0x100]: 8-byte cpu_set_t mask
    // [+0x110]: u32 getcpu() output
    c.push(0xBB);
    c.extend_from_slice(&(VTX_PSB_RW_BASE_VA as u32).to_le_bytes());

    // 1. mkdir("/sys", 0755) -> syscall 83
    c.extend_from_slice(&[0xB8, 83, 0, 0, 0]);
    emit_lea_rdi(&mut c, &mut patches, 0);
    c.extend_from_slice(&[0xBE, 0xED, 0x01, 0x00, 0x00]); // 0755 = 0x1ED
    c.extend_from_slice(&[0x0F, 0x05]);

    // 2. mount("sysfs", "/sys", "sysfs", 0, NULL) -> syscall 165
    c.extend_from_slice(&[0xB8, 165, 0, 0, 0]);
    emit_lea_rdi(&mut c, &mut patches, 1);
    emit_lea_rsi(&mut c, &mut patches, 0);
    emit_lea_rdx(&mut c, &mut patches, 1);
    c.extend_from_slice(&[0x45, 0x31, 0xD2]); // xor r10d, r10d
    c.extend_from_slice(&[0x45, 0x31, 0xC0]); // xor r8d, r8d
    c.extend_from_slice(&[0x0F, 0x05]);

    // 3. openat(AT_FDCWD=-100, "/sys/devices/system/cpu/online", O_RDONLY=0, 0) -> syscall 257
    c.extend_from_slice(&[0xB8, 0x01, 0x01, 0x00, 0x00]); // 257
    c.extend_from_slice(&[0x48, 0xC7, 0xC7, 0x9C, 0xFF, 0xFF, 0xFF]); // mov rdi, -100
    emit_lea_rsi(&mut c, &mut patches, 2);
    c.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx
    c.extend_from_slice(&[0x45, 0x31, 0xD2]); // xor r10d, r10d
    c.extend_from_slice(&[0x0F, 0x05]);
    c.extend_from_slice(&[0x49, 0x89, 0xC7]); // mov r15, rax (fd)

    // read(fd, rbx, 16) -> syscall 0, save length in rbp
    c.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax (0)
    c.extend_from_slice(&[0x4C, 0x89, 0xFF]); // mov rdi, r15
    c.extend_from_slice(&[0x48, 0x89, 0xDE]); // mov rsi, rbx
    c.extend_from_slice(&[0xBA, 16, 0, 0, 0]);
    c.extend_from_slice(&[0x0F, 0x05]);
    c.extend_from_slice(&[0x48, 0x89, 0xC5]); // mov rbp, rax (online_len)

    // close(fd) -> syscall 3
    c.extend_from_slice(&[0xB8, 3, 0, 0, 0]);
    c.extend_from_slice(&[0x4C, 0x89, 0xFF]);
    c.extend_from_slice(&[0x0F, 0x05]);

    // Helper: set affinity to `mask` (u32), call getcpu() -> eax = cpu_id.
    let emit_pin_and_getcpu = |c: &mut Vec<u8>, mask: u32| {
        // [rbx + 0x100] = mask (u64)
        c.extend_from_slice(&[0x48, 0xC7, 0x83, 0x00, 0x01, 0x00, 0x00]);
        c.extend_from_slice(&mask.to_le_bytes());
        // sched_setaffinity(0, 8, rbx + 0x100) -> syscall 203
        c.extend_from_slice(&[0xB8, 203, 0, 0, 0]);
        c.extend_from_slice(&[0x31, 0xFF]); // xor edi, edi
        c.extend_from_slice(&[0xBE, 8, 0, 0, 0]); // mov esi, 8
        c.extend_from_slice(&[0x48, 0x8D, 0x93, 0x00, 0x01, 0x00, 0x00]); // lea rdx, [rbx+0x100]
        c.extend_from_slice(&[0x0F, 0x05]);
        // [rbx + 0x110] = 0xFFFF_FFFF sentinel
        c.extend_from_slice(&[0xC7, 0x83, 0x10, 0x01, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF]);
        // getcpu(rbx + 0x110, 0, 0) -> syscall 309
        c.extend_from_slice(&[0xB8, 0x35, 0x01, 0x00, 0x00]); // 309
        c.extend_from_slice(&[0x48, 0x8D, 0xBB, 0x10, 0x01, 0x00, 0x00]); // lea rdi, [rbx+0x110]
        c.extend_from_slice(&[0x31, 0xF6]); // xor esi, esi
        c.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx
        c.extend_from_slice(&[0x0F, 0x05]);
        // mov eax, [rbx + 0x110]
        c.extend_from_slice(&[0x8B, 0x83, 0x10, 0x01, 0x00, 0x00]);
    };

    // 4. Pin CPU 0 -> r12, pin CPU 1 -> r13, pin back CPU 0 -> r14!
    emit_pin_and_getcpu(&mut c, 0x1);
    c.extend_from_slice(&[0x41, 0x89, 0xC4]); // mov r12d, eax (cpu0)

    emit_pin_and_getcpu(&mut c, 0x2);
    c.extend_from_slice(&[0x41, 0x89, 0xC5]); // mov r13d, eax (cpu1)

    emit_pin_and_getcpu(&mut c, 0x1);
    c.extend_from_slice(&[0x41, 0x89, 0xC6]); // mov r14d, eax (cpu_back)

    // 5. write(1, banner, len) + ioctl(1, TCSBRK, 1)
    c.extend_from_slice(&[0xB8, 1, 0, 0, 0]);
    c.extend_from_slice(&[0xBF, 1, 0, 0, 0]);
    emit_lea_rsi(&mut c, &mut patches, 3);
    c.push(0xBA);
    c.extend_from_slice(&(banner.len() as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x05]);

    c.extend_from_slice(&[0xB8, 16, 0, 0, 0]);
    c.extend_from_slice(&[0xBF, 1, 0, 0, 0]);
    c.extend_from_slice(&[0xBE, 0x09, 0x54, 0x00, 0x00]);
    c.extend_from_slice(&[0xBA, 1, 0, 0, 0]);
    c.extend_from_slice(&[0x0F, 0x05]);

    // 6. Pack rsi = (r14 << 32) | (r13 << 16) | r12, rdi = rbx, rdx = rbp -> VMCALL(SMP_DONE)!
    c.extend_from_slice(&[0x4C, 0x89, 0xF6]); // mov rsi, r14
    c.extend_from_slice(&[0x48, 0xC1, 0xE6, 16]); // shl rsi, 16
    c.extend_from_slice(&[0x4C, 0x09, 0xEE]); // or rsi, r13
    c.extend_from_slice(&[0x48, 0xC1, 0xE6, 16]); // shl rsi, 16
    c.extend_from_slice(&[0x4C, 0x09, 0xE6]); // or rsi, r12
    c.extend_from_slice(&[0x48, 0x89, 0xDF]); // mov rdi, rbx
    c.extend_from_slice(&[0x48, 0x89, 0xEA]); // mov rdx, rbp
    c.push(0xB8);
    c.extend_from_slice(&(VTX_PSB_VMCALL_SMP_DONE as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]); // vmcall
    c.extend_from_slice(&[0xEB, 0xFE]);

    let mut label_offs = [0usize; 4];
    let blobs: [&[u8]; 4] = [sys_dir, sysfs_type, online_path, banner];
    for (idx, blob) in blobs.iter().enumerate() {
        label_offs[idx] = c.len();
        c.extend_from_slice(blob);
    }
    for (disp_off, next_ip, label) in patches {
        let rel = ((label_offs[label] as isize) - (next_ip as isize)) as i32;
        c[disp_off..disp_off + 4].copy_from_slice(&rel.to_le_bytes());
    }

    let total_len = (CODE_OFF + c.len()) as u64;
    let mut elf = Vec::with_capacity(total_len as usize);

    // ELF64 header
    elf.extend_from_slice(&[0x7F, b'E', b'L', b'F', 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    elf.extend_from_slice(&2u16.to_le_bytes());
    elf.extend_from_slice(&62u16.to_le_bytes());
    elf.extend_from_slice(&1u32.to_le_bytes());
    elf.extend_from_slice(&(BASE_VADDR + CODE_OFF as u64).to_le_bytes());
    elf.extend_from_slice(&(ELF_HDR_LEN as u64).to_le_bytes());
    elf.extend_from_slice(&0u64.to_le_bytes());
    elf.extend_from_slice(&0u32.to_le_bytes());
    elf.extend_from_slice(&(ELF_HDR_LEN as u16).to_le_bytes());
    elf.extend_from_slice(&(PHDR_LEN as u16).to_le_bytes());
    elf.extend_from_slice(&(PHDR_COUNT as u16).to_le_bytes());
    elf.extend_from_slice(&0u16.to_le_bytes());
    elf.extend_from_slice(&0u16.to_le_bytes());
    elf.extend_from_slice(&0u16.to_le_bytes());

    // PT_LOAD 0: RX code + string literals
    elf.extend_from_slice(&1u32.to_le_bytes());
    elf.extend_from_slice(&5u32.to_le_bytes());
    elf.extend_from_slice(&0u64.to_le_bytes());
    elf.extend_from_slice(&BASE_VADDR.to_le_bytes());
    elf.extend_from_slice(&BASE_VADDR.to_le_bytes());
    elf.extend_from_slice(&total_len.to_le_bytes());
    elf.extend_from_slice(&total_len.to_le_bytes());
    elf.extend_from_slice(&PAGE_4K.to_le_bytes());

    // PT_LOAD 1: RW scratch page at 0x0040_1000
    elf.extend_from_slice(&1u32.to_le_bytes());
    elf.extend_from_slice(&6u32.to_le_bytes());
    elf.extend_from_slice(&0u64.to_le_bytes());
    elf.extend_from_slice(&VTX_PSB_RW_BASE_VA.to_le_bytes());
    elf.extend_from_slice(&VTX_PSB_RW_BASE_VA.to_le_bytes());
    elf.extend_from_slice(&0u64.to_le_bytes());
    elf.extend_from_slice(&PAGE_4K.to_le_bytes());
    elf.extend_from_slice(&PAGE_4K.to_le_bytes());

    elf.extend_from_slice(&c);
    elf
}

/// Builds the SVR4 `070701` newc CPIO initramfs carrying the 2-vCPU Linux SMP probe `/init`.
pub fn build_vtx_pci_smp_initramfs() -> Vec<u8> {
    let init_elf = build_vtx_pci_smp_init_elf();
    build_vtx_initramfs_with_init(&init_elf)
}

/// Pure host-testable summary verifying ALL Phase 15 2-vCPU Linux SMP, ACPI, IOAPIC, PCIe ECAM,
/// and VirtIO-Balloon dynamic RAM reclaim invariants.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxPciSmpBalloonSummary {
    pub vcpu0_host_apic: u32,
    pub vcpu1_host_apic: u32,
    pub both_in_vmx_simultaneously: bool,
    pub online_cpus_text: String,
    pub observed_cpu0: u16,
    pub observed_cpu1: u16,
    pub observed_cpu_back: u16,
    pub smp_banner_seen: bool,
    pub acpi_verified: bool,
    pub ioapic_verified: bool,
    pub pcie_ecam_verified: bool,
    pub balloon_mmio_probed: bool,
    pub balloon_snapshot_crc_ok: bool,
    pub reclaimed_pages: u32,
    pub reclaimed_2m_chunks: u32,
    pub lazy_unmap_splits: usize,
    pub arena_bytes_before_inflate: usize,
    pub arena_bytes_after_inflate: usize,
    pub arena_bytes_after_deflate: usize,
    pub deflate_writeback_ok: bool,
    pub arena_bytes_after: usize,
}

impl VtxPciSmpBalloonSummary {
    /// Evaluates every Phase 15 invariant (2-vCPU Linux SMP migration, ACPI/IOAPIC/PCIe ECAM,
    /// >= 16 MiB real physical arena reclaim on balloon inflate, clean deflate, zero leaks).
    pub fn all_passed(&self) -> bool {
        let min_reclaim_bytes = 16 * 1024 * 1024;
        self.vcpu0_host_apic != self.vcpu1_host_apic
            && self.both_in_vmx_simultaneously
            && self.online_cpus_text.trim() == "0-1"
            && self.observed_cpu0 == 0
            && self.observed_cpu1 == 1
            && self.observed_cpu_back == 0
            && self.smp_banner_seen
            && self.acpi_verified
            && self.ioapic_verified
            && self.pcie_ecam_verified
            && self.balloon_mmio_probed
            && self.balloon_snapshot_crc_ok
            && self.reclaimed_pages >= 4096
            && self.reclaimed_2m_chunks >= 8
            && self.lazy_unmap_splits >= 1
            && self.arena_bytes_before_inflate > self.arena_bytes_after_inflate
            && self
                .arena_bytes_before_inflate
                .saturating_sub(self.arena_bytes_after_inflate)
                >= min_reclaim_bytes
            && self.arena_bytes_after_deflate == self.arena_bytes_before_inflate
            && self.deflate_writeback_ok
            && self.arena_bytes_after == 0
    }
}
