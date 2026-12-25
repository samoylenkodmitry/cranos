//! Pure-safe Intel VT-x virtual device bus bridging guest PIO and EPT MMIO exits to
//! CranOS's existing [`VirtualLapic`], [`VirtualIoapic`], [`pit::Timer`], and [`VirtualPciBus`]
//! state machines, feeding timer and PCI interrupts into [`VtxIrqInjector`].
//!
//! Zero `unsafe` code (`#![forbid(unsafe_code)]`, `#![no_std]` + `alloc`), with CRC32-verified
//! binary snapshot/restore (`CRNVTXD1`) and a verified 64-bit multi-device guest probe image.

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::ioapic::{IOAPIC_MMIO_BASE, IOAPIC_MMIO_SIZE, IoapicDelivery, VirtualIoapic};
use crate::npt_plan::{PAGE_2M, PAGE_4K};
use crate::pit::Timer as PitTimer;
use crate::virtual_nvme::VIRTUAL_NVME_BAR0_SIZE;
use crate::virtual_pci::{MsiDelivery, NvmeIrqUpdate, VirtualPciBus};
use crate::vlapic::{IcrAction, VirtualLapic, VlapicState, pci_msi_ipi_dest};
use crate::vtx_ept::{
    DEFAULT_GUEST_PAT, EFER_LMA, EFER_LME, VmcsGuestState, VmcsValidationError, VmxCapabilities,
};
use crate::vtx_mmio::{VtxIrqInjector, crc32_ieee};
use crate::win_snapshot::bin::{BinReader, BinWriter};

// ============================================================================
// Architectural Device Bus & Snapshot Constants
// ============================================================================

/// Standard xAPIC Local APIC MMIO base GPA.
pub const LAPIC_MMIO_BASE: u64 = 0xFEE0_0000;
/// Standard xAPIC Local APIC MMIO window length (4 KiB).
pub const LAPIC_MMIO_SIZE: u64 = 0x1000;
/// Re-exported I/O APIC MMIO base GPA (`0xFEC0_0000`).
pub const VTX_IOAPIC_MMIO_BASE: u64 = IOAPIC_MMIO_BASE;
/// Re-exported I/O APIC MMIO window length (4 KiB).
pub const VTX_IOAPIC_MMIO_SIZE: u64 = IOAPIC_MMIO_SIZE;
/// Default Linux VirtIO-MMIO quiet probe window base GPA.
pub const VTX_VIRTIO_MMIO_BASE: u64 = 0xD000_0000;
/// Default Linux VirtIO-MMIO quiet probe window length (64 KiB).
pub const VTX_VIRTIO_MMIO_SIZE: u64 = 0x1_0000;
/// Maximum serial bytes retained by [`VtxDeviceBus`].
pub const VTX_DEVICE_MAX_SERIAL_BYTES: usize = 65_536;
/// Maximum extra registered custom MMIO BAR windows.
pub const VTX_MAX_EXTRA_MMIO_BARS: usize = 8;

/// Magic header for serialized [`VtxDeviceBusSnapshot`] payloads (`CRNVTXD1`).
pub const VTX_DEVICE_BUS_MAGIC: [u8; 8] = *b"CRNVTXD1";
/// Binary schema version for [`VtxDeviceBusSnapshot`].
pub const VTX_DEVICE_BUS_VERSION: u32 = 1;

/// PCI `0xCF8` config address for `00:03.0` reg `0x00` (CranOS virtual PCI device VID/DID).
pub const VTX_PCI_PROBE_CF8_ID: u32 = 0x8000_1800;
/// PCI `0xCF8` config address for `00:03.0` reg `0x10` (64-bit BAR0 low dword).
pub const VTX_PCI_PROBE_CF8_BAR0: u32 = 0x8000_1810;
/// Expected Vendor/Device dword of `00:03.0` (`Vendor=0x1B36`, `Device=0x0010`).
pub const VTX_PCI_PROBE_VENDOR_DEVICE: u32 = 0x0010_1B36;
/// Default BAR0 GPA of `00:03.0` (`0xC200_0000`).
pub const VTX_PCI_PROBE_BAR0_DEFAULT: u64 = 0xC200_0000;
/// BAR0 window length of `00:03.0` (16 KiB).
pub const VTX_PCI_PROBE_BAR0_SIZE: u64 = VIRTUAL_NVME_BAR0_SIZE;
/// IOAPIC GSI wired to `00:03.0` legacy PCI `INTA#`.
pub const VTX_PCI_PROBE_GSI: u8 = 11;

/// Register offset `+0x00` on registered PCI BAR0: 32-bit R/W scratch register.
pub const VTX_PCI_BAR_REG_SCRATCH: u64 = 0x00;
/// Register offset `+0x04` on registered PCI BAR0: 32-bit RO `scratch ^ xor_mask`.
pub const VTX_PCI_BAR_REG_SCRATCH_XOR: u64 = 0x04;
/// Register offset `+0x08` on registered PCI BAR0: bit 0 asserts/deasserts PCI IRQ.
pub const VTX_PCI_BAR_REG_IRQ_CTRL: u64 = 0x08;
/// Register offset `+0x0C` on registered PCI BAR0: bit 0 asserted, bits `[31:1]` raise count.
pub const VTX_PCI_BAR_REG_IRQ_STATUS: u64 = 0x0C;
/// Default XOR transform mask applied by [`VTX_PCI_BAR_REG_SCRATCH_XOR`].
pub const VTX_PCI_BAR_XOR_MASK: u32 = 0x5A5A_A5A5;

// ============================================================================
// Registered PCI / Synthetic MMIO BAR State & Bus Telemetry
// ============================================================================

/// Register state for a deterministic read/write + IRQ-raising virtual PCI MMIO BAR window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtxPciBarRegs {
    pub scratch: u32,
    pub xor_mask: u32,
    pub irq_asserted: bool,
    pub irq_raise_count: u32,
}

impl Default for VtxPciBarRegs {
    fn default() -> Self {
        Self {
            scratch: 0,
            xor_mask: VTX_PCI_BAR_XOR_MASK,
            irq_asserted: false,
            irq_raise_count: 0,
        }
    }
}

impl VtxPciBarRegs {
    /// Reads one 32-bit BAR register at `offset`.
    pub const fn read32(&self, offset: u64) -> u32 {
        match offset {
            VTX_PCI_BAR_REG_SCRATCH => self.scratch,
            VTX_PCI_BAR_REG_SCRATCH_XOR => self.scratch ^ self.xor_mask,
            VTX_PCI_BAR_REG_IRQ_CTRL => self.irq_asserted as u32,
            VTX_PCI_BAR_REG_IRQ_STATUS => (self.irq_raise_count << 1) | (self.irq_asserted as u32),
            _ => 0,
        }
    }
}

/// Additional registered MMIO BAR window wired to an IOAPIC GSI line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtxExtraMmioBar {
    pub base_gpa: u64,
    pub size: u64,
    pub gsi: u8,
    pub regs: VtxPciBarRegs,
}

/// Errors returned while registering an extra MMIO BAR window on [`VtxDeviceBus`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VtxBarRegisterError {
    ZeroOrMisalignedWindow,
    AddressOverflow,
    TooManyBars,
    OverlapsExistingWindow,
}

/// Cumulative I/O, MMIO, timer, and interrupt delivery telemetry for [`VtxDeviceBus`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxDeviceBusStats {
    pub pio_reads: u64,
    pub pio_writes: u64,
    pub mmio_reads: u64,
    pub mmio_writes: u64,
    pub pci_cfg_reads: u64,
    pub pci_cfg_writes: u64,
    pub pci_bar_reads: u64,
    pub pci_bar_writes: u64,
    pub lapic_reads: u64,
    pub lapic_writes: u64,
    pub ioapic_reads: u64,
    pub ioapic_writes: u64,
    pub lapic_timer_ticks: u64,
    pub pit_ticks: u64,
    pub lapic_eois: u64,
    pub irqs_dispatched: u64,
}

/// Errors returned while decoding or restoring a [`VtxDeviceBusSnapshot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VtxDeviceSnapshotError {
    TooShort,
    InvalidMagic,
    UnsupportedVersion(u32),
    LengthMismatch,
    ChecksumMismatch { expected: u32, actual: u32 },
    InvalidSubDeviceState(&'static str),
    TooManyExtraBars(usize),
}

// ============================================================================
// Pure-Safe Virtual Device Bus (`VtxDeviceBus`)
// ============================================================================

/// Extended 8259A PIC vector/IRR/ISR and 16550A FIFO/THRI state preserved across Linux zygote
/// checkpoint/restore alongside [`VtxDeviceBusSnapshot`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxPicUartExtState {
    pub master_icw_total: u8,
    pub slave_icw_total: u8,
    pub master_vec_base: u8,
    pub slave_vec_base: u8,
    pub pic_irr: u16,
    pub pic_isr: u16,
    pub uart_fifo_enabled: bool,
    pub uart_thr_irq_pending: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PicStubState {
    master_imr: u8,
    slave_imr: u8,
    master_icw_rem: u8,
    slave_icw_rem: u8,
    master_icw_total: u8,
    slave_icw_total: u8,
    master_vec_base: u8,
    slave_vec_base: u8,
    irr: u16,
    isr: u16,
}

impl Default for PicStubState {
    fn default() -> Self {
        Self {
            master_imr: 0xFF,
            slave_imr: 0xFF,
            master_icw_rem: 0,
            slave_icw_rem: 0,
            master_icw_total: 0,
            slave_icw_total: 0,
            master_vec_base: 0x08,
            slave_vec_base: 0x70,
            irr: 0,
            isr: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Com1UartState {
    lcr: u8,
    ier: u8,
    mcr: u8,
    scr: u8,
    dll: u8,
    dlm: u8,
    fifo_enabled: bool,
    thr_irq_pending: bool,
}

/// Pure-safe Intel VT-x virtual device bus wrapping CranOS's [`VirtualLapic`],
/// [`VirtualIoapic`], [`pit::Timer`], and [`VirtualPciBus`] plus legacy PIC/CMOS/COM1 ports.
pub struct VtxDeviceBus {
    tsc_hz: u64,
    clock_ns: u64,
    lapic: VirtualLapic,
    lapic_irr: [u64; 4],
    pending_nmi: bool,
    last_icr_action: Option<IcrAction>,
    ioapic: VirtualIoapic,
    pit: PitTimer,
    pci: VirtualPciBus,
    pci_bar0: VtxPciBarRegs,
    extra_bars: Vec<VtxExtraMmioBar>,
    pic: PicStubState,
    cmos_index: u8,
    cmos_ram: [u8; 128],
    port61_toggle: u8,
    port61_ctrl: u8,
    uart: Com1UartState,
    serial_tx: Vec<u8>,
    reset_requested: bool,
    stats: VtxDeviceBusStats,
}

impl VtxDeviceBus {
    /// Creates a reset [`VtxDeviceBus`] for APIC ID `0` clocked at `tsc_hz` (clamped to `>= 1 MHz`).
    pub fn new(tsc_hz: u64) -> Self {
        Self::new_with_apic_id(0, tsc_hz)
    }

    /// Creates a reset [`VtxDeviceBus`] for a specific vCPU `apic_id` clocked at `tsc_hz`.
    pub fn new_with_apic_id(apic_id: u8, tsc_hz: u64) -> Self {
        let hz = tsc_hz.max(1_000_000);
        Self {
            tsc_hz: hz,
            clock_ns: 0,
            lapic: VirtualLapic::new(apic_id, hz),
            lapic_irr: [0; 4],
            pending_nmi: false,
            last_icr_action: None,
            ioapic: VirtualIoapic::new(0),
            pit: PitTimer::new(hz),
            pci: VirtualPciBus::new(),
            pci_bar0: VtxPciBarRegs::default(),
            extra_bars: Vec::new(),
            pic: PicStubState::default(),
            cmos_index: 0,
            cmos_ram: [0; 128],
            port61_toggle: 0,
            port61_ctrl: 0,
            uart: Com1UartState::default(),
            serial_tx: Vec::new(),
            reset_requested: false,
            stats: VtxDeviceBusStats::default(),
        }
    }

    /// Resets all virtual devices, queues, BAR registers, serial buffer, and counters cleanly.
    pub fn reset(&mut self) {
        let hz = self.tsc_hz;
        let apic_id = self.lapic.apic_id();
        self.clock_ns = 0;
        self.lapic = VirtualLapic::new(apic_id, hz);
        self.lapic_irr = [0; 4];
        self.pending_nmi = false;
        self.last_icr_action = None;
        self.ioapic = VirtualIoapic::new(0);
        self.pit = PitTimer::new(hz);
        self.pci = VirtualPciBus::new();
        self.pci_bar0 = VtxPciBarRegs::default();
        self.extra_bars.clear();
        self.pic = PicStubState::default();
        self.cmos_index = 0;
        self.cmos_ram = [0; 128];
        self.port61_toggle = 0;
        self.port61_ctrl = 0;
        self.uart = Com1UartState::default();
        self.serial_tx.clear();
        self.reset_requested = false;
        self.stats = VtxDeviceBusStats::default();
    }

    /// Registers an additional synthetic/virtio MMIO BAR window mapped to IOAPIC `gsi`.
    pub fn register_mmio_bar(
        &mut self,
        base_gpa: u64,
        size: u64,
        gsi: u8,
        xor_mask: u32,
    ) -> Result<(), VtxBarRegisterError> {
        if size == 0 || !base_gpa.is_multiple_of(PAGE_4K) || !size.is_multiple_of(PAGE_4K) {
            return Err(VtxBarRegisterError::ZeroOrMisalignedWindow);
        }
        let end = base_gpa
            .checked_add(size)
            .ok_or(VtxBarRegisterError::AddressOverflow)?;
        if self.extra_bars.len() >= VTX_MAX_EXTRA_MMIO_BARS {
            return Err(VtxBarRegisterError::TooManyBars);
        }
        if ranges_overlap(
            base_gpa,
            end,
            LAPIC_MMIO_BASE,
            LAPIC_MMIO_BASE + LAPIC_MMIO_SIZE,
        ) || ranges_overlap(
            base_gpa,
            end,
            IOAPIC_MMIO_BASE,
            IOAPIC_MMIO_BASE + IOAPIC_MMIO_SIZE,
        ) {
            return Err(VtxBarRegisterError::OverlapsExistingWindow);
        }
        let nvme_bar = self.pci.nvme_bar();
        if nvme_bar != 0
            && ranges_overlap(base_gpa, end, nvme_bar, nvme_bar + VIRTUAL_NVME_BAR0_SIZE)
        {
            return Err(VtxBarRegisterError::OverlapsExistingWindow);
        }
        for bar in &self.extra_bars {
            if ranges_overlap(base_gpa, end, bar.base_gpa, bar.base_gpa + bar.size) {
                return Err(VtxBarRegisterError::OverlapsExistingWindow);
            }
        }
        self.extra_bars.push(VtxExtraMmioBar {
            base_gpa,
            size,
            gsi,
            regs: VtxPciBarRegs {
                xor_mask,
                ..VtxPciBarRegs::default()
            },
        });
        Ok(())
    }

    /// Current simulated monotonic clock in nanoseconds.
    pub const fn clock_ns(&self) -> u64 {
        self.clock_ns
    }

    /// Configured virtual TSC frequency in Hz.
    pub const fn tsc_hz(&self) -> u64 {
        self.tsc_hz
    }

    /// Current simulated host TSC value derived from [`Self::clock_ns`] and [`Self::tsc_hz`].
    pub fn now_tsc(&self) -> u64 {
        ((self.clock_ns as u128).saturating_mul(self.tsc_hz as u128) / 1_000_000_000u128) as u64
    }

    /// Read-only view of the virtual Local APIC.
    pub const fn lapic(&self) -> &VirtualLapic {
        &self.lapic
    }

    /// Read-only view of the virtual I/O APIC.
    pub const fn ioapic(&self) -> &VirtualIoapic {
        &self.ioapic
    }

    /// Read-only view of the virtual PCI Bus-0 config space.
    pub const fn pci(&self) -> &VirtualPciBus {
        &self.pci
    }

    /// Read-only view of the `00:03.0` BAR0 register block.
    pub const fn pci_bar0_regs(&self) -> &VtxPciBarRegs {
        &self.pci_bar0
    }

    /// Read-only view of the pending 256-bit LAPIC IRR bitmap.
    pub const fn lapic_irr(&self) -> &[u64; 4] {
        &self.lapic_irr
    }

    /// Captured COM1 serial output bytes written while DLAB=0.
    pub fn serial_bytes(&self) -> &[u8] {
        &self.serial_tx
    }

    /// Returns `true` if the guest requested a platform reset via port `0x64` or `0xCF9`.
    pub const fn reset_requested(&self) -> bool {
        self.reset_requested
    }

    /// Cumulative PIO/MMIO/timer/IRQ counters.
    pub const fn stats(&self) -> VtxDeviceBusStats {
        self.stats
    }

    /// Returns `true` if `gpa` falls inside an MMIO window owned by this bus.
    pub fn handles_mmio(&self, gpa: u64) -> bool {
        if (LAPIC_MMIO_BASE..LAPIC_MMIO_BASE + LAPIC_MMIO_SIZE).contains(&gpa)
            || (IOAPIC_MMIO_BASE..IOAPIC_MMIO_BASE + IOAPIC_MMIO_SIZE).contains(&gpa)
            || (VTX_VIRTIO_MMIO_BASE..VTX_VIRTIO_MMIO_BASE + VTX_VIRTIO_MMIO_SIZE).contains(&gpa)
        {
            return true;
        }
        let nvme_bar = self.pci.nvme_bar();
        if nvme_bar != 0 && (nvme_bar..nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&gpa) {
            return true;
        }
        if self
            .extra_bars
            .iter()
            .any(|b| (b.base_gpa..b.base_gpa + b.size).contains(&gpa))
        {
            return true;
        }
        if let Some((base, size)) = self.pci.pciexbar()
            && (base..base + size).contains(&gpa)
        {
            return true;
        }
        let bochs_bar = self.pci.bochs_mmio_bar();
        if bochs_bar != 0 && (bochs_bar..bochs_bar + 0x1000).contains(&gpa) {
            return true;
        }
        let xhci_bar = self.pci.xhci_bar();
        if xhci_bar != 0 && (xhci_bar..xhci_bar + 0x4000).contains(&gpa) {
            return true;
        }
        let e1000_bar = self.pci.e1000_bar();
        e1000_bar != 0 && (e1000_bar..e1000_bar + 0x2_0000).contains(&gpa)
    }

    /// Reads `width` bytes (`1`, `2`, or `4`) from guest I/O port `port`.
    pub fn pio_in(&mut self, port: u16, width: u8) -> u32 {
        self.stats.pio_reads = self.stats.pio_reads.saturating_add(1);
        let now = self.now_tsc();
        match port {
            0x0CF8 => {
                self.stats.pci_cfg_reads = self.stats.pci_cfg_reads.saturating_add(1);
                self.pci.read_cf8()
            }
            0x0CFC..=0x0CFF => {
                self.stats.pci_cfg_reads = self.stats.pci_cfg_reads.saturating_add(1);
                self.pci.read_cfc(port - 0x0CFC, width.clamp(1, 4))
            }
            0x0040 => {
                if self.pit.configured() {
                    u32::from(self.pit.read(now))
                } else {
                    ((now >> 4) & 0xFF) as u32
                }
            }
            0x0041..=0x0042 => ((now >> 4) & 0xFF) as u32,
            0x0043 => 0xFF,
            0x0061 => {
                self.port61_toggle ^= 0x30;
                u32::from((self.port61_ctrl & 0x0F) | self.port61_toggle)
            }
            0x0020 | 0x00A0 => 0x00,
            0x0021 => u32::from(self.pic.master_imr),
            0x00A1 => u32::from(self.pic.slave_imr),
            0x0064 => 0x00,
            0x0070 => 0xFF,
            0x0071 => u32::from(self.read_cmos(self.cmos_index)),
            0x03F8..=0x03FF => u32::from(self.read_com1(port - 0x03F8)),
            _ => match width {
                1 => 0xFF,
                2 => 0xFFFF,
                _ => 0xFFFF_FFFF,
            },
        }
    }

    /// Writes `val` (`width` bytes: `1`, `2`, or `4`) to guest I/O port `port`.
    pub fn pio_out(&mut self, port: u16, width: u8, val: u32) {
        self.stats.pio_writes = self.stats.pio_writes.saturating_add(1);
        let now = self.now_tsc();
        match port {
            0x0CF8 => {
                self.stats.pci_cfg_writes = self.stats.pci_cfg_writes.saturating_add(1);
                self.pci.write_cf8(val);
            }
            0x0CF9 => {
                if width == 1 && (val & 0x06) != 0 {
                    self.reset_requested = true;
                }
            }
            0x0CFC..=0x0CFF => {
                self.stats.pci_cfg_writes = self.stats.pci_cfg_writes.saturating_add(1);
                self.pci.write_cfc(port - 0x0CFC, width.clamp(1, 4), val);
            }
            0x0040 => self.pit.write((val & 0xFF) as u8, now),
            0x0043 => self.pit.control((val & 0xFF) as u8, now),
            0x0061 => self.port61_ctrl = (val & 0x0F) as u8,
            0x0064 => {
                if (val & 0xFF) == 0xFE {
                    self.reset_requested = true;
                }
            }
            0x0020 => self.write_pic_cmd(true, (val & 0xFF) as u8),
            0x0021 => self.write_pic_data(true, (val & 0xFF) as u8),
            0x00A0 => self.write_pic_cmd(false, (val & 0xFF) as u8),
            0x00A1 => self.write_pic_data(false, (val & 0xFF) as u8),
            0x0070 => self.cmos_index = (val as u8) & 0x7F,
            0x0071 => {
                let idx = usize::from(self.cmos_index & 0x7F);
                if idx >= 0x0E {
                    self.cmos_ram[idx] = (val & 0xFF) as u8;
                }
            }
            0x03F8..=0x03FF => self.write_com1(port - 0x03F8, (val & 0xFF) as u8),
            _ => {}
        }
    }

    /// Reads an MMIO register at `gpa` (`width` in `1..=8`), returning `None` if unmapped.
    pub fn mmio_read(&mut self, gpa: u64, width: u8) -> Option<u64> {
        let now = self.now_tsc();
        if (LAPIC_MMIO_BASE..LAPIC_MMIO_BASE + LAPIC_MMIO_SIZE).contains(&gpa) {
            self.stats.mmio_reads = self.stats.mmio_reads.saturating_add(1);
            self.stats.lapic_reads = self.stats.lapic_reads.saturating_add(1);
            let off = (gpa - LAPIC_MMIO_BASE) as u32;
            return Some(u64::from(self.lapic.read32(off, now, &self.lapic_irr)));
        }
        if (IOAPIC_MMIO_BASE..IOAPIC_MMIO_BASE + IOAPIC_MMIO_SIZE).contains(&gpa) {
            self.stats.mmio_reads = self.stats.mmio_reads.saturating_add(1);
            self.stats.ioapic_reads = self.stats.ioapic_reads.saturating_add(1);
            let off = gpa - IOAPIC_MMIO_BASE;
            return Some(u64::from(self.ioapic.read32(off)));
        }
        let nvme_bar = self.pci.nvme_bar();
        if nvme_bar != 0 && (nvme_bar..nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&gpa) {
            self.stats.mmio_reads = self.stats.mmio_reads.saturating_add(1);
            self.stats.pci_bar_reads = self.stats.pci_bar_reads.saturating_add(1);
            let off = gpa - nvme_bar;
            return Some(u64::from(self.pci_bar0.read32(off)));
        }
        for bar in &self.extra_bars {
            if (bar.base_gpa..bar.base_gpa + bar.size).contains(&gpa) {
                self.stats.mmio_reads = self.stats.mmio_reads.saturating_add(1);
                self.stats.pci_bar_reads = self.stats.pci_bar_reads.saturating_add(1);
                let off = gpa - bar.base_gpa;
                return Some(u64::from(bar.regs.read32(off)));
            }
        }
        if let Some((base, size)) = self.pci.pciexbar()
            && (base..base + size).contains(&gpa)
        {
            self.stats.mmio_reads = self.stats.mmio_reads.saturating_add(1);
            self.stats.pci_cfg_reads = self.stats.pci_cfg_reads.saturating_add(1);
            return Some(u64::from(self.pci.read_ecam(gpa - base, width.clamp(1, 4))));
        }
        if self.handles_mmio(gpa) {
            self.stats.mmio_reads = self.stats.mmio_reads.saturating_add(1);
            return Some(0);
        }
        None
    }

    /// Writes `val` to an MMIO register at `gpa` (`width` in `1..=8`), returning `false` if unmapped.
    pub fn mmio_write(&mut self, gpa: u64, width: u8, val: u64) -> bool {
        let now = self.now_tsc();
        if (LAPIC_MMIO_BASE..LAPIC_MMIO_BASE + LAPIC_MMIO_SIZE).contains(&gpa) {
            self.stats.mmio_writes = self.stats.mmio_writes.saturating_add(1);
            self.stats.lapic_writes = self.stats.lapic_writes.saturating_add(1);
            let off = (gpa - LAPIC_MMIO_BASE) as u32;
            if off == 0x0B0 {
                let eoi_vec = self.lapic.highest_isr();
                let _ = self.lapic.write32(off, val as u32, now);
                if let Some(vec) = eoi_vec {
                    self.stats.lapic_eois = self.stats.lapic_eois.saturating_add(1);
                    if let Some(retrig) = self.ioapic.eoi(vec) {
                        self.deliver_ioapic(retrig);
                    }
                }
            } else {
                let action = self.lapic.write32(off, val as u32, now);
                self.apply_icr_action(action);
            }
            return true;
        }
        if (IOAPIC_MMIO_BASE..IOAPIC_MMIO_BASE + IOAPIC_MMIO_SIZE).contains(&gpa) {
            self.stats.mmio_writes = self.stats.mmio_writes.saturating_add(1);
            self.stats.ioapic_writes = self.stats.ioapic_writes.saturating_add(1);
            let off = gpa - IOAPIC_MMIO_BASE;
            if let Some(delivery) = self.ioapic.write32(off, val as u32) {
                self.deliver_ioapic(delivery);
            }
            return true;
        }
        let nvme_bar = self.pci.nvme_bar();
        if nvme_bar != 0 && (nvme_bar..nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&gpa) {
            self.stats.mmio_writes = self.stats.mmio_writes.saturating_add(1);
            self.stats.pci_bar_writes = self.stats.pci_bar_writes.saturating_add(1);
            let off = gpa - nvme_bar;
            match off {
                VTX_PCI_BAR_REG_SCRATCH => self.pci_bar0.scratch = val as u32,
                VTX_PCI_BAR_REG_IRQ_CTRL => {
                    let assert_irq = (val & 1) != 0;
                    let new_event = assert_irq && !self.pci_bar0.irq_asserted;
                    self.pci_bar0.irq_asserted = assert_irq;
                    if new_event {
                        self.pci_bar0.irq_raise_count =
                            self.pci_bar0.irq_raise_count.saturating_add(1);
                    }
                    let upd = self.pci.recompute_nvme_irq(assert_irq, new_event);
                    self.apply_pci_irq_update(VTX_PCI_PROBE_GSI, upd);
                }
                _ => {}
            }
            return true;
        }
        for idx in 0..self.extra_bars.len() {
            let base = self.extra_bars[idx].base_gpa;
            let size = self.extra_bars[idx].size;
            if (base..base + size).contains(&gpa) {
                self.stats.mmio_writes = self.stats.mmio_writes.saturating_add(1);
                self.stats.pci_bar_writes = self.stats.pci_bar_writes.saturating_add(1);
                let off = gpa - base;
                match off {
                    VTX_PCI_BAR_REG_SCRATCH => self.extra_bars[idx].regs.scratch = val as u32,
                    VTX_PCI_BAR_REG_IRQ_CTRL => {
                        let assert_irq = (val & 1) != 0;
                        let new_event = assert_irq && !self.extra_bars[idx].regs.irq_asserted;
                        self.extra_bars[idx].regs.irq_asserted = assert_irq;
                        if new_event {
                            self.extra_bars[idx].regs.irq_raise_count =
                                self.extra_bars[idx].regs.irq_raise_count.saturating_add(1);
                        }
                        let gsi = self.extra_bars[idx].gsi;
                        if let Some(d) = self.ioapic.set_irq(gsi, assert_irq) {
                            self.deliver_ioapic(d);
                        }
                    }
                    _ => {}
                }
                return true;
            }
        }
        if let Some((base, size)) = self.pci.pciexbar()
            && (base..base + size).contains(&gpa)
        {
            self.stats.mmio_writes = self.stats.mmio_writes.saturating_add(1);
            self.stats.pci_cfg_writes = self.stats.pci_cfg_writes.saturating_add(1);
            self.pci
                .write_ecam(gpa - base, width.clamp(1, 4), val as u32);
            return true;
        }
        if self.handles_mmio(gpa) {
            self.stats.mmio_writes = self.stats.mmio_writes.saturating_add(1);
            return true;
        }
        false
    }

    /// Advances the virtual bus clock by `elapsed_ns`, polls LAPIC and PIT timers, and pushes
    /// deliverable pending interrupts into `injector` while honoring LAPIC `TPR` and `ISR` priority.
    ///
    /// Returns the number of interrupts enqueued into `injector` on this poll.
    pub fn poll_interrupts(&mut self, elapsed_ns: u64, injector: &mut VtxIrqInjector) -> usize {
        self.clock_ns = self.clock_ns.saturating_add(elapsed_ns);
        let now = self.now_tsc();

        if let Some(vec) = self.lapic.poll_timer(now) {
            self.latch_lapic_vector(vec);
            self.stats.lapic_timer_ticks = self.stats.lapic_timer_ticks.saturating_add(1);
        }

        if self.pit.configured() && self.pit.due(now) {
            if self.lapic.software_enabled() {
                // Standard ACPI Interrupt Source Override maps ISA IRQ 0 -> IOAPIC GSI 2;
                // fall back to GSI 0 if a guest programmed identity mapping instead.
                let delivery = self
                    .ioapic
                    .pulse_irq(2)
                    .or_else(|| self.ioapic.pulse_irq(0));
                if let Some(d) = delivery {
                    self.deliver_ioapic(d);
                }
            } else {
                self.pic.irr |= 1u16 << 0;
            }
            self.pit.delivered(now);
            self.stats.pit_ticks = self.stats.pit_ticks.saturating_add(1);
        }

        let mut enqueued = 0usize;
        if self.pending_nmi {
            injector.enqueue_nmi();
            self.pending_nmi = false;
            self.stats.irqs_dispatched = self.stats.irqs_dispatched.saturating_add(1);
            enqueued += 1;
        }

        // Only move one highest-priority deliverable vector into `VtxIrqInjector` at a time so
        // LAPIC `ISR` priority and pending `IRR` ordering remain exact across `IF=0` deferral.
        if injector.raw_pending_irqs() == [0; 4] {
            if let Some(vec) = self.lapic.select_deliverable(&self.lapic_irr) {
                self.clear_lapic_vector(vec);
                self.lapic.mark_in_service(vec);
                if injector.enqueue_external_irq(vec).is_ok() {
                    self.stats.irqs_dispatched = self.stats.irqs_dispatched.saturating_add(1);
                    enqueued += 1;
                }
            } else if !self.lapic.software_enabled()
                && let Some(vec) = self.pop_pic_deliverable_vector()
                && injector.enqueue_external_irq(vec).is_ok()
            {
                self.stats.irqs_dispatched = self.stats.irqs_dispatched.saturating_add(1);
                enqueued += 1;
            }
        }
        enqueued
    }

    /// Returns `true` when any unmasked LAPIC or PIT timer is currently armed.
    pub fn has_armed_timer(&self) -> bool {
        self.lapic.next_timer_deadline().is_some() || self.pit.runs()
    }

    /// Drives an external virtual device's IOAPIC GSI line (`0..24`), latching any resulting
    /// unmasked delivery into the virtual Local APIC IRR (or legacy 8259A PIC when LAPIC is
    /// software-disabled for `noapic nolapic` Linux boots).
    pub fn set_ioapic_irq(&mut self, gsi: u8, high: bool) {
        if let Some(delivery) = self.ioapic.set_irq(gsi, high) {
            self.deliver_ioapic(delivery);
        }
        if !self.lapic.software_enabled() && gsi < 16 {
            let bit = 1u16 << gsi;
            if high {
                self.pic.irr |= bit;
            } else {
                self.pic.irr &= !bit;
            }
        }
    }

    /// Takes the most recent non-`None` [`IcrAction`] produced by a guest LAPIC ICR write.
    pub fn take_last_icr_action(&mut self) -> Option<IcrAction> {
        self.last_icr_action.take()
    }

    /// Latches an external interrupt vector directly into this vCPU's LAPIC IRR.
    pub fn inject_lapic_vector(&mut self, vector: u8) {
        self.latch_lapic_vector(vector);
    }

    /// Marks `vector` as in-service in this vCPU's virtual LAPIC `ISR` when an external SMP
    /// coordinator injects an IPI directly via [`VtxIrqInjector`].
    pub fn note_injected_vector(&mut self, vector: u8) {
        self.lapic.mark_in_service(vector);
    }

    /// Captures the extended legacy 8259A PIC and 16550A FIFO/THRI state for Linux zygote resume.
    pub fn pic_uart_extended_state(&self) -> VtxPicUartExtState {
        VtxPicUartExtState {
            master_icw_total: self.pic.master_icw_total,
            slave_icw_total: self.pic.slave_icw_total,
            master_vec_base: self.pic.master_vec_base,
            slave_vec_base: self.pic.slave_vec_base,
            pic_irr: self.pic.irr,
            pic_isr: self.pic.isr,
            uart_fifo_enabled: self.uart.fifo_enabled,
            uart_thr_irq_pending: self.uart.thr_irq_pending,
        }
    }

    /// Restores the extended legacy 8259A PIC and 16550A FIFO/THRI state after `restore_snapshot`.
    pub fn restore_pic_uart_extended_state(&mut self, ext: VtxPicUartExtState) {
        self.pic.master_icw_total = ext.master_icw_total;
        self.pic.slave_icw_total = ext.slave_icw_total;
        self.pic.master_vec_base = ext.master_vec_base;
        self.pic.slave_vec_base = ext.slave_vec_base;
        self.pic.irr = ext.pic_irr;
        self.pic.isr = ext.pic_isr;
        self.uart.fifo_enabled = ext.uart_fifo_enabled;
        self.uart.thr_irq_pending = ext.uart_thr_irq_pending;
    }

    /// Captures a serializable [`VtxDeviceBusSnapshot`] of all virtual devices on this bus.
    pub fn capture_snapshot(&self) -> VtxDeviceBusSnapshot {
        let now = self.now_tsc();
        let (pit_access, pit_periodic, pit_period) = self.pit.snapshot_state();
        VtxDeviceBusSnapshot {
            tsc_hz: self.tsc_hz,
            clock_ns: self.clock_ns,
            lapic_state: self.lapic.snapshot_state(now),
            lapic_irr: self.lapic_irr,
            pending_nmi: self.pending_nmi,
            ioapic_blob: self.ioapic.encode_snapshot(),
            pit_access,
            pit_periodic,
            pit_period,
            pci_blob: self.pci.encode_snapshot(),
            pci_bar0: self.pci_bar0,
            extra_bars: self.extra_bars.clone(),
            pic_master_imr: self.pic.master_imr,
            pic_slave_imr: self.pic.slave_imr,
            pic_master_icw_rem: self.pic.master_icw_rem,
            pic_slave_icw_rem: self.pic.slave_icw_rem,
            cmos_index: self.cmos_index,
            port61_toggle: self.port61_toggle,
            port61_ctrl: self.port61_ctrl,
            uart_lcr: self.uart.lcr,
            uart_ier: self.uart.ier,
            uart_mcr: self.uart.mcr,
            uart_scr: self.uart.scr,
            uart_dll: self.uart.dll,
            uart_dlm: self.uart.dlm,
            stats: self.stats,
        }
    }

    /// Restores this device bus state from a validated [`VtxDeviceBusSnapshot`].
    pub fn restore_snapshot(
        &mut self,
        snap: &VtxDeviceBusSnapshot,
    ) -> Result<(), VtxDeviceSnapshotError> {
        if snap.extra_bars.len() > VTX_MAX_EXTRA_MMIO_BARS {
            return Err(VtxDeviceSnapshotError::TooManyExtraBars(
                snap.extra_bars.len(),
            ));
        }
        let ioapic = VirtualIoapic::decode_snapshot(&snap.ioapic_blob)
            .map_err(VtxDeviceSnapshotError::InvalidSubDeviceState)?;
        let pci = VirtualPciBus::decode_snapshot(&snap.pci_blob)
            .map_err(VtxDeviceSnapshotError::InvalidSubDeviceState)?;

        let hz = snap.tsc_hz.max(1_000_000);
        self.tsc_hz = hz;
        self.clock_ns = snap.clock_ns;
        let now = self.now_tsc();

        self.lapic = VirtualLapic::new(0, hz);
        self.lapic.restore_state(&snap.lapic_state, now);
        self.lapic_irr = snap.lapic_irr;
        self.pending_nmi = snap.pending_nmi;
        self.ioapic = ioapic;
        self.pit = PitTimer::new(hz);
        self.pit
            .restore_state(snap.pit_access, snap.pit_periodic, snap.pit_period, now);
        self.pci = pci;
        self.pci_bar0 = snap.pci_bar0;
        self.extra_bars = snap.extra_bars.clone();
        self.pic = PicStubState {
            master_imr: snap.pic_master_imr,
            slave_imr: snap.pic_slave_imr,
            master_icw_rem: snap.pic_master_icw_rem,
            slave_icw_rem: snap.pic_slave_icw_rem,
            ..PicStubState::default()
        };
        self.cmos_index = snap.cmos_index & 0x7F;
        self.port61_toggle = snap.port61_toggle;
        self.port61_ctrl = snap.port61_ctrl;
        self.uart = Com1UartState {
            lcr: snap.uart_lcr,
            ier: snap.uart_ier,
            mcr: snap.uart_mcr,
            scr: snap.uart_scr,
            dll: snap.uart_dll,
            dlm: snap.uart_dlm,
            fifo_enabled: false,
            thr_irq_pending: false,
        };
        self.reset_requested = false;
        self.stats = snap.stats;
        Ok(())
    }

    fn latch_lapic_vector(&mut self, vector: u8) {
        if vector < 0x10 {
            return;
        }
        let word = usize::from(vector >> 6);
        let bit = u32::from(vector & 63);
        self.lapic_irr[word] |= 1u64 << bit;
    }

    fn clear_lapic_vector(&mut self, vector: u8) {
        let word = usize::from(vector >> 6);
        let bit = u32::from(vector & 63);
        self.lapic_irr[word] &= !(1u64 << bit);
    }

    fn deliver_ioapic(&mut self, delivery: IoapicDelivery) {
        let dest = pci_msi_ipi_dest(
            delivery.dest_id,
            delivery.dest_logical,
            self.lapic.is_x2apic(),
        );
        if !self.lapic.matches_dest(dest, self.lapic.apic_id()) {
            return;
        }
        match delivery.delivery_mode {
            0 | 1 => self.latch_lapic_vector(delivery.vector),
            4 => self.pending_nmi = true,
            _ => {}
        }
    }

    fn deliver_msi(&mut self, msi: MsiDelivery) {
        let dest = pci_msi_ipi_dest(msi.dest_apic_id, msi.dest_logical, self.lapic.is_x2apic());
        if !self.lapic.matches_dest(dest, self.lapic.apic_id()) {
            return;
        }
        if msi.delivery_mode <= 1 {
            self.latch_lapic_vector(msi.vector);
        }
    }

    fn apply_pci_irq_update(&mut self, gsi: u8, upd: NvmeIrqUpdate) {
        if let Some(d) = self.ioapic.set_irq(gsi, upd.ioapic_level) {
            self.deliver_ioapic(d);
        }
        if let Some(msi) = upd.msi {
            self.deliver_msi(msi);
        }
    }

    fn apply_icr_action(&mut self, action: IcrAction) {
        if action != IcrAction::None {
            self.last_icr_action = Some(action);
        }
        match action {
            IcrAction::Fixed { dest, vector } => {
                if self.lapic.matches_dest(dest, self.lapic.apic_id()) {
                    self.latch_lapic_vector(vector);
                }
            }
            IcrAction::Nmi { dest } => {
                if self.lapic.matches_dest(dest, self.lapic.apic_id()) {
                    self.pending_nmi = true;
                }
            }
            IcrAction::None | IcrAction::Init { .. } | IcrAction::Sipi { .. } => {}
        }
    }

    fn write_pic_cmd(&mut self, master: bool, val: u8) {
        if (val & 0x10) != 0 {
            let icw_count = if (val & 0x01) != 0 { 3 } else { 2 };
            if master {
                self.pic.master_icw_rem = icw_count;
                self.pic.master_icw_total = icw_count;
                self.pic.isr &= 0xFF00;
            } else {
                self.pic.slave_icw_rem = icw_count;
                self.pic.slave_icw_total = icw_count;
                self.pic.isr &= 0x00FF;
            }
        } else if val == 0x20 {
            // Non-specific EOI: clear highest-priority (lowest-numbered) ISR bit on this PIC.
            let mask = if master { 0x00FFu16 } else { 0xFF00u16 };
            let active = self.pic.isr & mask;
            if active != 0 {
                let irq = active.trailing_zeros();
                self.pic.isr &= !(1u16 << irq);
            }
        } else if (val & 0xE0) == 0x60 {
            // Specific EOI for IRQ `val & 7`.
            let irq = u32::from(val & 7) + if master { 0 } else { 8 };
            self.pic.isr &= !(1u16 << irq);
        }
    }

    fn write_pic_data(&mut self, master: bool, val: u8) {
        let (rem, total, vec_base) = if master {
            (
                &mut self.pic.master_icw_rem,
                self.pic.master_icw_total,
                &mut self.pic.master_vec_base,
            )
        } else {
            (
                &mut self.pic.slave_icw_rem,
                self.pic.slave_icw_total,
                &mut self.pic.slave_vec_base,
            )
        };
        if *rem > 0 {
            if *rem == total {
                // ICW2 sets the base interrupt vector for this 8259A controller.
                *vec_base = val & 0xF8;
            }
            *rem -= 1;
            return;
        }
        if master {
            self.pic.master_imr = val;
        } else {
            self.pic.slave_imr = val;
        }
    }

    fn pop_pic_deliverable_vector(&mut self) -> Option<u8> {
        let mask = u16::from(self.pic.master_imr) | (u16::from(self.pic.slave_imr) << 8);
        let unmasked = self.pic.irr & !mask & !self.pic.isr;
        if unmasked == 0 {
            return None;
        }
        let irq = unmasked.trailing_zeros() as u8;
        let bit = 1u16 << irq;
        self.pic.irr &= !bit;
        self.pic.isr |= bit;
        let vec = if irq < 8 {
            self.pic.master_vec_base.wrapping_add(irq)
        } else {
            self.pic.slave_vec_base.wrapping_add(irq - 8)
        };
        (vec >= 0x10).then_some(vec)
    }

    fn read_cmos(&self, idx: u8) -> u8 {
        match idx & 0x7F {
            0x00 => to_bcd(((self.clock_ns / 1_000_000_000) % 60) as u8),
            0x02 => to_bcd(((self.clock_ns / 60_000_000_000) % 60) as u8),
            0x04 => 0x12,
            0x06 => 0x05,
            0x07 => 0x01,
            0x08 => 0x01,
            0x09 => 0x26,
            0x0A => 0x26, // 32.768 kHz divider, UIP = 0
            0x0B => 0x02, // 24-hour BCD mode
            0x0C => 0x00,
            0x0D => 0x80, // VRT = 1 (battery valid)
            0x32 => 0x20, // Century 20
            other => self.cmos_ram[usize::from(other)],
        }
    }

    fn update_com1_irq(&mut self) {
        let high = (self.uart.ier & 0x02) != 0
            && self.uart.thr_irq_pending
            && (self.uart.mcr & 0x08) != 0
            && (self.uart.mcr & 0x10) == 0;
        self.set_ioapic_irq(4, high);
    }

    fn read_com1(&mut self, off: u16) -> u8 {
        let dlab = (self.uart.lcr & 0x80) != 0;
        match off {
            0 => {
                if dlab {
                    self.uart.dll
                } else {
                    0x00
                }
            }
            1 => {
                if dlab {
                    self.uart.dlm
                } else {
                    self.uart.ier
                }
            }
            2 => {
                let fifo_bits = if self.uart.fifo_enabled { 0xC0 } else { 0x00 };
                if (self.uart.ier & 0x02) != 0 && self.uart.thr_irq_pending {
                    self.uart.thr_irq_pending = false;
                    self.update_com1_irq();
                    fifo_bits | 0x02 // THRI pending
                } else {
                    fifo_bits | 0x01 // No interrupt pending
                }
            }
            3 => self.uart.lcr,
            4 => self.uart.mcr,
            5 => 0x60, // LSR: THR empty + transmitter empty
            6 => 0xB0, // MSR: DCD + DSR + CTS
            7 => self.uart.scr,
            _ => 0xFF,
        }
    }

    fn write_com1(&mut self, off: u16, val: u8) {
        let dlab = (self.uart.lcr & 0x80) != 0;
        match off {
            0 => {
                if dlab {
                    self.uart.dll = val;
                } else {
                    if self.serial_tx.len() < VTX_DEVICE_MAX_SERIAL_BYTES {
                        self.serial_tx.push(val);
                    }
                    self.uart.thr_irq_pending = true;
                    self.update_com1_irq();
                }
            }
            1 => {
                if dlab {
                    self.uart.dlm = val;
                } else {
                    let was_thri = (self.uart.ier & 0x02) != 0;
                    self.uart.ier = val;
                    if (val & 0x02) != 0 && !was_thri {
                        self.uart.thr_irq_pending = true;
                    } else if (val & 0x02) == 0 {
                        self.uart.thr_irq_pending = false;
                    }
                    self.update_com1_irq();
                }
            }
            2 => self.uart.fifo_enabled = (val & 0x01) != 0,
            3 => self.uart.lcr = val,
            4 => {
                self.uart.mcr = val;
                self.update_com1_irq();
            }
            7 => self.uart.scr = val,
            _ => {}
        }
    }
}

const fn ranges_overlap(a_start: u64, a_end: u64, b_start: u64, b_end: u64) -> bool {
    a_start < b_end && b_start < a_end
}

const fn to_bcd(v: u8) -> u8 {
    let clamped = if v > 99 { 99 } else { v };
    ((clamped / 10) << 4) | (clamped % 10)
}

// ============================================================================
// CRC32-Verified Device Bus Snapshot (`CRNVTXD1`)
// ============================================================================

/// Serializable CRC32-protected snapshot of a [`VtxDeviceBus`] (`CRNVTXD1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxDeviceBusSnapshot {
    pub tsc_hz: u64,
    pub clock_ns: u64,
    pub lapic_state: VlapicState,
    pub lapic_irr: [u64; 4],
    pub pending_nmi: bool,
    pub ioapic_blob: Vec<u8>,
    pub pit_access: u8,
    pub pit_periodic: bool,
    pub pit_period: u64,
    pub pci_blob: Vec<u8>,
    pub pci_bar0: VtxPciBarRegs,
    pub extra_bars: Vec<VtxExtraMmioBar>,
    pub pic_master_imr: u8,
    pub pic_slave_imr: u8,
    pub pic_master_icw_rem: u8,
    pub pic_slave_icw_rem: u8,
    pub cmos_index: u8,
    pub port61_toggle: u8,
    pub port61_ctrl: u8,
    pub uart_lcr: u8,
    pub uart_ier: u8,
    pub uart_mcr: u8,
    pub uart_scr: u8,
    pub uart_dll: u8,
    pub uart_dlm: u8,
    pub stats: VtxDeviceBusStats,
}

impl VtxDeviceBusSnapshot {
    /// Serializes this snapshot into the `CRNVTXD1` binary format with trailing IEEE CRC32.
    pub fn encode(&self) -> Vec<u8> {
        let mut w = BinWriter::with_capacity(
            512 + self.ioapic_blob.len() + self.pci_blob.len() + self.extra_bars.len() * 40,
        );
        w.put_u64(self.tsc_hz);
        w.put_u64(self.clock_ns);

        w.put_bool(self.lapic_state.x2apic);
        w.put_u32(self.lapic_state.tpr);
        w.put_u32(self.lapic_state.ldr);
        w.put_u32(self.lapic_state.dfr);
        w.put_u32(self.lapic_state.svr);
        w.put_u32(self.lapic_state.icr_lo);
        w.put_u32(self.lapic_state.icr_hi);
        for &lvt in &self.lapic_state.lvt {
            w.put_u32(lvt);
        }
        w.put_u32(self.lapic_state.timer_init);
        w.put_u32(self.lapic_state.timer_dcr);
        w.put_u64(self.lapic_state.timer_remaining_tsc);
        w.put_u64(self.lapic_state.timer_period_tsc);
        for &word in &self.lapic_state.isr {
            w.put_u64(word);
        }
        for &word in &self.lapic_irr {
            w.put_u64(word);
        }
        w.put_bool(self.pending_nmi);

        w.put_bytes(&self.ioapic_blob);
        w.put_u8(self.pit_access);
        w.put_bool(self.pit_periodic);
        w.put_u64(self.pit_period);
        w.put_bytes(&self.pci_blob);

        w.put_u32(self.pci_bar0.scratch);
        w.put_u32(self.pci_bar0.xor_mask);
        w.put_bool(self.pci_bar0.irq_asserted);
        w.put_u32(self.pci_bar0.irq_raise_count);

        w.put_u32(self.extra_bars.len() as u32);
        for bar in &self.extra_bars {
            w.put_u64(bar.base_gpa);
            w.put_u64(bar.size);
            w.put_u8(bar.gsi);
            w.put_u32(bar.regs.scratch);
            w.put_u32(bar.regs.xor_mask);
            w.put_bool(bar.regs.irq_asserted);
            w.put_u32(bar.regs.irq_raise_count);
        }

        w.put_u8(self.pic_master_imr);
        w.put_u8(self.pic_slave_imr);
        w.put_u8(self.pic_master_icw_rem);
        w.put_u8(self.pic_slave_icw_rem);
        w.put_u8(self.cmos_index);
        w.put_u8(self.port61_toggle);
        w.put_u8(self.port61_ctrl);
        w.put_u8(self.uart_lcr);
        w.put_u8(self.uart_ier);
        w.put_u8(self.uart_mcr);
        w.put_u8(self.uart_scr);
        w.put_u8(self.uart_dll);
        w.put_u8(self.uart_dlm);

        for v in [
            self.stats.pio_reads,
            self.stats.pio_writes,
            self.stats.mmio_reads,
            self.stats.mmio_writes,
            self.stats.pci_cfg_reads,
            self.stats.pci_cfg_writes,
            self.stats.pci_bar_reads,
            self.stats.pci_bar_writes,
            self.stats.lapic_reads,
            self.stats.lapic_writes,
            self.stats.ioapic_reads,
            self.stats.ioapic_writes,
            self.stats.lapic_timer_ticks,
            self.stats.pit_ticks,
            self.stats.lapic_eois,
            self.stats.irqs_dispatched,
        ] {
            w.put_u64(v);
        }

        let payload = w.into_vec();
        let mut out = Vec::with_capacity(16 + payload.len() + 4);
        out.extend_from_slice(&VTX_DEVICE_BUS_MAGIC);
        out.extend_from_slice(&VTX_DEVICE_BUS_VERSION.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&payload);
        let crc = crc32_ieee(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    /// Decodes and CRC32-verifies a `CRNVTXD1` snapshot payload.
    pub fn decode(bytes: &[u8]) -> Result<Self, VtxDeviceSnapshotError> {
        if bytes.len() < 20 {
            return Err(VtxDeviceSnapshotError::TooShort);
        }
        if bytes[0..8] != VTX_DEVICE_BUS_MAGIC {
            return Err(VtxDeviceSnapshotError::InvalidMagic);
        }
        let version = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if version != VTX_DEVICE_BUS_VERSION {
            return Err(VtxDeviceSnapshotError::UnsupportedVersion(version));
        }
        let payload_len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        if bytes.len() != 16 + payload_len + 4 {
            return Err(VtxDeviceSnapshotError::LengthMismatch);
        }
        let crc_off = 16 + payload_len;
        let expected_crc = u32::from_le_bytes([
            bytes[crc_off],
            bytes[crc_off + 1],
            bytes[crc_off + 2],
            bytes[crc_off + 3],
        ]);
        let actual_crc = crc32_ieee(&bytes[..crc_off]);
        if actual_crc != expected_crc {
            return Err(VtxDeviceSnapshotError::ChecksumMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        let mut r = BinReader::new(&bytes[16..crc_off]);
        let take_err = VtxDeviceSnapshotError::InvalidSubDeviceState;
        let tsc_hz = r.take_u64().map_err(take_err)?;
        let clock_ns = r.take_u64().map_err(take_err)?;

        let x2apic = r.take_bool().map_err(take_err)?;
        let tpr = r.take_u32().map_err(take_err)?;
        let ldr = r.take_u32().map_err(take_err)?;
        let dfr = r.take_u32().map_err(take_err)?;
        let svr = r.take_u32().map_err(take_err)?;
        let icr_lo = r.take_u32().map_err(take_err)?;
        let icr_hi = r.take_u32().map_err(take_err)?;
        let mut lvt = [0u32; 6];
        for slot in &mut lvt {
            *slot = r.take_u32().map_err(take_err)?;
        }
        let timer_init = r.take_u32().map_err(take_err)?;
        let timer_dcr = r.take_u32().map_err(take_err)?;
        let timer_remaining_tsc = r.take_u64().map_err(take_err)?;
        let timer_period_tsc = r.take_u64().map_err(take_err)?;
        let mut isr = [0u64; 4];
        for slot in &mut isr {
            *slot = r.take_u64().map_err(take_err)?;
        }
        let mut lapic_irr = [0u64; 4];
        for slot in &mut lapic_irr {
            *slot = r.take_u64().map_err(take_err)?;
        }
        let pending_nmi = r.take_bool().map_err(take_err)?;

        let ioapic_blob = r.take_bytes(4096).map_err(take_err)?;
        let _ = VirtualIoapic::decode_snapshot(&ioapic_blob).map_err(take_err)?;
        let pit_access = r.take_u8().map_err(take_err)?;
        let pit_periodic = r.take_bool().map_err(take_err)?;
        let pit_period = r.take_u64().map_err(take_err)?;
        let pci_blob = r.take_bytes(16_384).map_err(take_err)?;
        let _ = VirtualPciBus::decode_snapshot(&pci_blob).map_err(take_err)?;

        let pci_bar0 = VtxPciBarRegs {
            scratch: r.take_u32().map_err(take_err)?,
            xor_mask: r.take_u32().map_err(take_err)?,
            irq_asserted: r.take_bool().map_err(take_err)?,
            irq_raise_count: r.take_u32().map_err(take_err)?,
        };

        let extra_count = r.take_u32().map_err(take_err)? as usize;
        if extra_count > VTX_MAX_EXTRA_MMIO_BARS {
            return Err(VtxDeviceSnapshotError::TooManyExtraBars(extra_count));
        }
        let mut extra_bars = Vec::with_capacity(extra_count);
        for _ in 0..extra_count {
            let base_gpa = r.take_u64().map_err(take_err)?;
            let size = r.take_u64().map_err(take_err)?;
            let gsi = r.take_u8().map_err(take_err)?;
            let scratch = r.take_u32().map_err(take_err)?;
            let xor_mask = r.take_u32().map_err(take_err)?;
            let irq_asserted = r.take_bool().map_err(take_err)?;
            let irq_raise_count = r.take_u32().map_err(take_err)?;
            extra_bars.push(VtxExtraMmioBar {
                base_gpa,
                size,
                gsi,
                regs: VtxPciBarRegs {
                    scratch,
                    xor_mask,
                    irq_asserted,
                    irq_raise_count,
                },
            });
        }

        let pic_master_imr = r.take_u8().map_err(take_err)?;
        let pic_slave_imr = r.take_u8().map_err(take_err)?;
        let pic_master_icw_rem = r.take_u8().map_err(take_err)?;
        let pic_slave_icw_rem = r.take_u8().map_err(take_err)?;
        let cmos_index = r.take_u8().map_err(take_err)?;
        let port61_toggle = r.take_u8().map_err(take_err)?;
        let port61_ctrl = r.take_u8().map_err(take_err)?;
        let uart_lcr = r.take_u8().map_err(take_err)?;
        let uart_ier = r.take_u8().map_err(take_err)?;
        let uart_mcr = r.take_u8().map_err(take_err)?;
        let uart_scr = r.take_u8().map_err(take_err)?;
        let uart_dll = r.take_u8().map_err(take_err)?;
        let uart_dlm = r.take_u8().map_err(take_err)?;

        let stats = VtxDeviceBusStats {
            pio_reads: r.take_u64().map_err(take_err)?,
            pio_writes: r.take_u64().map_err(take_err)?,
            mmio_reads: r.take_u64().map_err(take_err)?,
            mmio_writes: r.take_u64().map_err(take_err)?,
            pci_cfg_reads: r.take_u64().map_err(take_err)?,
            pci_cfg_writes: r.take_u64().map_err(take_err)?,
            pci_bar_reads: r.take_u64().map_err(take_err)?,
            pci_bar_writes: r.take_u64().map_err(take_err)?,
            lapic_reads: r.take_u64().map_err(take_err)?,
            lapic_writes: r.take_u64().map_err(take_err)?,
            ioapic_reads: r.take_u64().map_err(take_err)?,
            ioapic_writes: r.take_u64().map_err(take_err)?,
            lapic_timer_ticks: r.take_u64().map_err(take_err)?,
            pit_ticks: r.take_u64().map_err(take_err)?,
            lapic_eois: r.take_u64().map_err(take_err)?,
            irqs_dispatched: r.take_u64().map_err(take_err)?,
        };
        r.finish().map_err(take_err)?;

        Ok(Self {
            tsc_hz,
            clock_ns,
            lapic_state: VlapicState {
                x2apic,
                tpr,
                ldr,
                dfr,
                svr,
                icr_lo,
                icr_hi,
                lvt,
                timer_init,
                timer_dcr,
                timer_remaining_tsc,
                timer_period_tsc,
                isr,
            },
            lapic_irr,
            pending_nmi,
            ioapic_blob,
            pit_access,
            pit_periodic,
            pit_period,
            pci_blob,
            pci_bar0,
            extra_bars,
            pic_master_imr,
            pic_slave_imr,
            pic_master_icw_rem,
            pic_slave_icw_rem,
            cmos_index,
            port61_toggle,
            port61_ctrl,
            uart_lcr,
            uart_ier,
            uart_mcr,
            uart_scr,
            uart_dll,
            uart_dlm,
            stats,
        })
    }
}

// ============================================================================
// Verified 64-Bit Multi-Device Probe Guest Image (`POST /vm/vtx_device_probe`)
// ============================================================================

/// Size of guest RAM used by `POST /vm/vtx_device_probe` (2 MiB).
pub const VTX_DEV_RAM_BYTES: usize = PAGE_2M as usize;
/// Guest PML4 GPA inside device probe RAM.
pub const VTX_DEV_PML4_GPA: u64 = 0x0000_1000;
/// Guest PDPT GPA inside device probe RAM.
pub const VTX_DEV_PDPT_GPA: u64 = 0x0000_2000;
/// Base GPA of 4 guest PD pages mapping `[0, 4 GiB)` via 2 MiB identity pages.
pub const VTX_DEV_PD_BASE_GPA: u64 = 0x0000_3000;
/// Guest 64-bit GDT GPA.
pub const VTX_DEV_GDT_GPA: u64 = 0x0000_8000;
/// Guest 64-bit Busy TSS GPA.
pub const VTX_DEV_TSS_GPA: u64 = 0x0000_9000;
/// Guest 64-bit IDT GPA (256 × 16-byte descriptors).
pub const VTX_DEV_IDT_GPA: u64 = 0x0000_A000;
/// Guest results scratch page GPA:
/// `[+0x00]=pci_irq_count`, `[+0x08]=lapic_timer_irq_count`, `[+0x10]=pit_irq_count`,
/// `[+0x18]=discovered_vendor_device`, `[+0x20]=discovered_bar0`, `[+0x28]=bar0_xor_readback`.
pub const VTX_DEV_SCRATCH_GPA: u64 = 0x0000_B000;
/// Entry point GPA for the multi-device guest micro-program.
pub const VTX_DEV_CODE_GPA: u64 = 0x0001_0000;
/// Guest 64-bit ISR GPA for PCI BAR0 IRQ (`0x51`).
pub const VTX_DEV_ISR_PCI_GPA: u64 = 0x0001_0200;
/// Guest 64-bit ISR GPA for LAPIC timer IRQ (`0x52`).
pub const VTX_DEV_ISR_TIMER_GPA: u64 = 0x0001_0240;
/// Guest 64-bit ISR GPA for PIT channel 0 IRQ (`0x53`).
pub const VTX_DEV_ISR_PIT_GPA: u64 = 0x0001_0280;
/// Initial guest stack top GPA.
pub const VTX_DEV_STACK_TOP_GPA: u64 = 0x0002_0000;

/// IDT vector programmed on IOAPIC GSI 11 for virtual PCI `00:03.0` `INTA#`.
pub const VTX_DEV_PCI_IRQ_VECTOR: u8 = 0x51;
/// IDT vector programmed on LAPIC LVT Timer (`0xFEE0_0320`).
pub const VTX_DEV_LAPIC_TIMER_VECTOR: u8 = 0x52;
/// IDT vector programmed on IOAPIC GSI 2 for PIT channel 0 (`IRQ 0`).
pub const VTX_DEV_PIT_IRQ_VECTOR: u8 = 0x53;
/// 32-bit pattern written by the guest to PCI BAR0 `+0x00`.
pub const VTX_DEV_BAR0_WRITE_VAL: u32 = 0x1357_2468;
/// Expected 32-bit readback from PCI BAR0 `+0x04` (`0x1357_2468 ^ 0x5A5A_A5A5`).
pub const VTX_DEV_BAR0_EXPECTED_XOR: u32 = VTX_DEV_BAR0_WRITE_VAL ^ VTX_PCI_BAR_XOR_MASK;
/// `VMCALL` number reporting `(rdi=pci_irqs, rsi=timer_irqs, rdx=pit_irqs)` before halt.
pub const VTX_DEV_VMCALL_REPORT: u64 = 40;

/// Verified 64-bit guest ISR at `VTX_DEV_ISR_PCI_GPA` for vector `0x51`:
/// deasserts PCI BAR0 IRQ (`[0xC200_0008] = 0`), increments `[0xB000]`, acknowledges LAPIC EOI
/// (`[0xFEE0_00B0] = 0`), and returns via `iretq`.
pub const VTX_DEV_ISR_PCI_CODE: &[u8] = &[
    0x50, // push rax
    0xB8, 0x08, 0x00, 0x00, 0xC2, // mov eax, 0xC2000008
    0xC7, 0x00, 0x00, 0x00, 0x00, 0x00, // mov dword ptr [rax], 0 (deassert PCI IRQ)
    0x48, 0xFF, 0x04, 0x25, 0x00, 0xB0, 0x00, 0x00, // inc qword ptr [0x0000B000]
    0xB8, 0xB0, 0x00, 0xE0, 0xFE, // mov eax, 0xFEE000B0
    0xC7, 0x00, 0x00, 0x00, 0x00, 0x00, // mov dword ptr [rax], 0 (LAPIC EOI)
    0x58, // pop rax
    0x48, 0xCF, // iretq
];

/// Verified 64-bit guest ISR at `VTX_DEV_ISR_TIMER_GPA` for vector `0x52`:
/// increments `[0xB008]`, acknowledges LAPIC EOI (`[0xFEE0_00B0] = 0`), and returns via `iretq`.
pub const VTX_DEV_ISR_TIMER_CODE: &[u8] = &[
    0x50, // push rax
    0x48, 0xFF, 0x04, 0x25, 0x08, 0xB0, 0x00, 0x00, // inc qword ptr [0x0000B008]
    0xB8, 0xB0, 0x00, 0xE0, 0xFE, // mov eax, 0xFEE000B0
    0xC7, 0x00, 0x00, 0x00, 0x00, 0x00, // mov dword ptr [rax], 0 (LAPIC EOI)
    0x58, // pop rax
    0x48, 0xCF, // iretq
];

/// Verified 64-bit guest ISR at `VTX_DEV_ISR_PIT_GPA` for vector `0x53`:
/// increments `[0xB010]`, acknowledges LAPIC EOI (`[0xFEE0_00B0] = 0`), and returns via `iretq`.
pub const VTX_DEV_ISR_PIT_CODE: &[u8] = &[
    0x50, // push rax
    0x48, 0xFF, 0x04, 0x25, 0x10, 0xB0, 0x00, 0x00, // inc qword ptr [0x0000B010]
    0xB8, 0xB0, 0x00, 0xE0, 0xFE, // mov eax, 0xFEE000B0
    0xC7, 0x00, 0x00, 0x00, 0x00, 0x00, // mov dword ptr [rax], 0 (LAPIC EOI)
    0x58, // pop rax
    0x48, 0xCF, // iretq
];

/// Verified 64-bit guest micro-program exercising PCI config scan (`0xCF8`/`0xCFC`), BAR0 MMIO
/// read/write, IOAPIC + LAPIC programming, PCI BAR0 IRQ (`0x51`), LAPIC timer IRQ (`0x52`),
/// PIT channel 0 IRQ (`0x53`), LAPIC EOI, and clean `cli; vmcall(40); hlt` completion.
pub const VTX_DEV_GUEST_CODE: &[u8] = &[
    // 1. PCI scan 00:03.0 reg 0x00 (VID/DID -> [0xB018]) and reg 0x10 (BAR0 -> rbx, [0xB020]).
    0xBA, 0xF8, 0x0C, 0x00, 0x00, // mov edx, 0x0CF8
    0xB8, 0x00, 0x18, 0x00, 0x80, // mov eax, 0x80001800
    0xEF, // out dx, eax
    0xBA, 0xFC, 0x0C, 0x00, 0x00, // mov edx, 0x0CFC
    0xED, // in eax, dx
    0x48, 0x89, 0x04, 0x25, 0x18, 0xB0, 0x00, 0x00, // mov qword ptr [0xB018], rax
    0xBA, 0xF8, 0x0C, 0x00, 0x00, // mov edx, 0x0CF8
    0xB8, 0x10, 0x18, 0x00, 0x80, // mov eax, 0x80001810
    0xEF, // out dx, eax
    0xBA, 0xFC, 0x0C, 0x00, 0x00, // mov edx, 0x0CFC
    0xED, // in eax, dx
    0x83, 0xE0, 0xF0, // and eax, -16
    0x48, 0x89, 0xC3, // mov rbx, rax
    0x48, 0x89, 0x1C, 0x25, 0x20, 0xB0, 0x00, 0x00, // mov qword ptr [0xB020], rbx
    // 2. PCI BAR0 MMIO write 0x13572468 and XOR readback -> [0xB028].
    0xB8, 0x68, 0x24, 0x57, 0x13, // mov eax, 0x13572468
    0x89, 0x03, // mov dword ptr [rbx], eax
    0x8B, 0x4B, 0x04, // mov ecx, dword ptr [rbx + 4]
    0x48, 0x89, 0x0C, 0x25, 0x28, 0xB0, 0x00, 0x00, // mov qword ptr [0xB028], rcx
    // 3. Enable LAPIC SVR = 0x1FF at [0xFEE0_00F0].
    0xBD, 0x00, 0x00, 0xE0, 0xFE, // mov ebp, 0xFEE00000
    0xB8, 0xFF, 0x01, 0x00, 0x00, // mov eax, 0x1FF
    0x89, 0x85, 0xF0, 0x00, 0x00, 0x00, // mov dword ptr [rbp + 0xF0], eax
    // 4. Program IOAPIC at 0xFEC0_0000: GSI 11 -> 0x51 (level), GSI 2 -> 0x53 (edge).
    0xBE, 0x00, 0x00, 0xC0, 0xFE, // mov esi, 0xFEC00000
    0xC7, 0x06, 0x27, 0x00, 0x00, 0x00, // mov dword ptr [rsi], 0x27
    0xC7, 0x46, 0x10, 0x00, 0x00, 0x00, 0x00, // mov dword ptr [rsi + 0x10], 0
    0xC7, 0x06, 0x26, 0x00, 0x00, 0x00, // mov dword ptr [rsi], 0x26
    0xC7, 0x46, 0x10, 0x51, 0x80, 0x00, 0x00, // mov dword ptr [rsi + 0x10], 0x00008051
    0xC7, 0x06, 0x15, 0x00, 0x00, 0x00, // mov dword ptr [rsi], 0x15
    0xC7, 0x46, 0x10, 0x00, 0x00, 0x00, 0x00, // mov dword ptr [rsi + 0x10], 0
    0xC7, 0x06, 0x14, 0x00, 0x00, 0x00, // mov dword ptr [rsi], 0x14
    0xC7, 0x46, 0x10, 0x53, 0x00, 0x00, 0x00, // mov dword ptr [rsi + 0x10], 0x00000053
    // 5. Raise PCI BAR0 IRQ (`0x51`), enable IRQs, wait via HLT, then CLI.
    0xC7, 0x43, 0x08, 0x01, 0x00, 0x00, 0x00, // mov dword ptr [rbx + 8], 1
    0xFB, // sti
    0xF4, // hlt
    0xFA, // cli
    // 6. Arm LAPIC one-shot timer (div 16, vector 0x52, count 2000 => ~320 us), wait via HLT.
    0xC7, 0x85, 0xE0, 0x03, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, // [rbp+0x3E0] = 3
    0xC7, 0x85, 0x20, 0x03, 0x00, 0x00, 0x52, 0x00, 0x00, 0x00, // [rbp+0x320] = 0x52
    0xC7, 0x85, 0x80, 0x03, 0x00, 0x00, 0xD0, 0x07, 0x00, 0x00, // [rbp+0x380] = 2000
    0xFB, // sti
    0xF4, // hlt
    0xFA, // cli
    // 7. Arm PIT ch0 mode 0 one-shot (count 384 => ~322 us -> IOAPIC GSI 2 -> 0x53), wait via HLT.
    0xB0, 0x30, // mov al, 0x30
    0xE6, 0x43, // out 0x43, al
    0xB0, 0x80, // mov al, 0x80
    0xE6, 0x40, // out 0x40, al
    0xB0, 0x01, // mov al, 0x01
    0xE6, 0x40, // out 0x40, al
    0xFB, // sti
    0xF4, // hlt
    0xFA, // cli
    // 8. Report counters via VMCALL(40) and halt permanently with IF=0.
    0x48, 0x8B, 0x3C, 0x25, 0x00, 0xB0, 0x00, 0x00, // mov rdi, [0xB000]
    0x48, 0x8B, 0x34, 0x25, 0x08, 0xB0, 0x00, 0x00, // mov rsi, [0xB008]
    0x48, 0x8B, 0x14, 0x25, 0x10, 0xB0, 0x00, 0x00, // mov rdx, [0xB010]
    0xB8, 0x28, 0x00, 0x00, 0x00, // mov eax, 40 (REPORT)
    0x0F, 0x01, 0xC1, // vmcall
    0xF4, // hlt (IF=0 -> done)
    0xEB, 0xFD, // jmp short -3
];

fn install_idt_gate64(buf: &mut [u8], vector: u8, isr_gpa: u64) {
    let gate_off = (VTX_DEV_IDT_GPA as usize) + usize::from(vector) * 16;
    buf[gate_off..gate_off + 2].copy_from_slice(&((isr_gpa & 0xFFFF) as u16).to_le_bytes());
    buf[gate_off + 2..gate_off + 4].copy_from_slice(&0x0008u16.to_le_bytes()); // CS = 0x08
    buf[gate_off + 4] = 0; // IST = 0
    buf[gate_off + 5] = 0x8E; // Present, DPL=0, 64-bit Interrupt Gate
    buf[gate_off + 6..gate_off + 8]
        .copy_from_slice(&(((isr_gpa >> 16) & 0xFFFF) as u16).to_le_bytes());
    buf[gate_off + 8..gate_off + 12].copy_from_slice(&((isr_gpa >> 32) as u32).to_le_bytes());
}

/// Populates a 2 MiB guest RAM buffer with 4-level identity page tables (`0..4 GiB` covering
/// PCI BAR0 `0xC200_0000`, IOAPIC `0xFEC0_0000`, and LAPIC `0xFEE0_0000`), 64-bit GDT + Busy TSS,
/// 64-bit IDT gates (`0x51`, `0x52`, `0x53`), three guest ISRs, and [`VTX_DEV_GUEST_CODE`].
pub fn populate_vtx_device_probe_ram(buf: &mut [u8]) -> Result<(), VtxDeviceSnapshotError> {
    if buf.len() < VTX_DEV_RAM_BYTES {
        return Err(VtxDeviceSnapshotError::TooShort);
    }
    buf[..VTX_DEV_RAM_BYTES].fill(0);

    let write_u64 = |mem: &mut [u8], off: u64, val: u64| {
        let idx = off as usize;
        mem[idx..idx + 8].copy_from_slice(&val.to_le_bytes());
    };
    let write_u16 = |mem: &mut [u8], off: u64, val: u16| {
        let idx = off as usize;
        mem[idx..idx + 2].copy_from_slice(&val.to_le_bytes());
    };

    // 4-level guest page tables identity-mapping [0, 4 GiB) via 2 MiB pages.
    write_u64(buf, VTX_DEV_PML4_GPA, VTX_DEV_PDPT_GPA | 0x3);
    for gib in 0u64..4 {
        let pd_gpa = VTX_DEV_PD_BASE_GPA + gib * PAGE_4K;
        write_u64(buf, VTX_DEV_PDPT_GPA + gib * 8, pd_gpa | 0x3);
        for pde_idx in 0u64..512 {
            let phys = (gib << 30) | (pde_idx << 21);
            write_u64(buf, pd_gpa + pde_idx * 8, phys | 0x83);
        }
    }

    // 64-bit guest GDT: Null (0x00), Code64 (0x08), Data64 (0x10), Busy TSS64 (0x18..0x20).
    let tss_limit = 0x67u64;
    let tss_low = (tss_limit & 0xFFFF)
        | ((VTX_DEV_TSS_GPA & 0x00FF_FFFF) << 16)
        | (0x8Bu64 << 40)
        | (((tss_limit >> 16) & 0xF) << 48)
        | (((VTX_DEV_TSS_GPA >> 24) & 0xFF) << 56);
    let tss_high = VTX_DEV_TSS_GPA >> 32;
    write_u64(buf, VTX_DEV_GDT_GPA, 0);
    write_u64(buf, VTX_DEV_GDT_GPA + 8, 0x00AF_9B00_0000_FFFF);
    write_u64(buf, VTX_DEV_GDT_GPA + 16, 0x00CF_9300_0000_FFFF);
    write_u64(buf, VTX_DEV_GDT_GPA + 24, tss_low);
    write_u64(buf, VTX_DEV_GDT_GPA + 32, tss_high);
    write_u16(buf, VTX_DEV_TSS_GPA + 102, 0x0068);

    // 64-bit guest IDT gates for PCI (`0x51`), LAPIC timer (`0x52`), and PIT (`0x53`).
    install_idt_gate64(buf, VTX_DEV_PCI_IRQ_VECTOR, VTX_DEV_ISR_PCI_GPA);
    install_idt_gate64(buf, VTX_DEV_LAPIC_TIMER_VECTOR, VTX_DEV_ISR_TIMER_GPA);
    install_idt_gate64(buf, VTX_DEV_PIT_IRQ_VECTOR, VTX_DEV_ISR_PIT_GPA);

    // Copy main probe code and all three ISRs.
    let copy_at = |mem: &mut [u8], gpa: u64, src: &[u8]| {
        let off = gpa as usize;
        mem[off..off + src.len()].copy_from_slice(src);
    };
    copy_at(buf, VTX_DEV_CODE_GPA, VTX_DEV_GUEST_CODE);
    copy_at(buf, VTX_DEV_ISR_PCI_GPA, VTX_DEV_ISR_PCI_CODE);
    copy_at(buf, VTX_DEV_ISR_TIMER_GPA, VTX_DEV_ISR_TIMER_CODE);
    copy_at(buf, VTX_DEV_ISR_PIT_GPA, VTX_DEV_ISR_PIT_CODE);
    Ok(())
}

/// Builds the initial validated 64-bit [`VmcsGuestState`] for `POST /vm/vtx_device_probe`
/// with guest IDTR installed at [`VTX_DEV_IDT_GPA`].
pub fn device_probe_guest_state(
    caps: &VmxCapabilities,
) -> Result<VmcsGuestState, VmcsValidationError> {
    let mut state = VmcsGuestState::identity_long_mode_64(
        caps,
        VTX_DEV_PML4_GPA,
        VTX_DEV_GDT_GPA,
        VTX_DEV_TSS_GPA,
        VTX_DEV_CODE_GPA,
        VTX_DEV_STACK_TOP_GPA,
    )?;
    state.idtr_base = VTX_DEV_IDT_GPA;
    state.idtr_limit = 0x0FFF;
    state.ia32_pat = DEFAULT_GUEST_PAT;
    state.ia32_efer = EFER_LME | EFER_LMA;
    state.validate(caps)?;
    Ok(state)
}
