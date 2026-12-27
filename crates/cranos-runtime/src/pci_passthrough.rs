#![forbid(unsafe_code)]
//! Hardware-independent PCIe passthrough config space, BAR remapping, and MSI/MSI-X
//! virtualization for the on-demand GPU-service micro-VM.
//!
//! Presents a virtual Bus 0 host bridge at `00:00.0` and maps physical GPU slot functions
//! (for example `07:00.0..3`) onto a virtual multi-function slot (for example `00:01.0..3`):
//! - Supports PCI Type-1 I/O ports (`0xCF8` / `0xCFC..=0xCFF`) and direct ECAM MMIO accesses.
//! - Virtualizes 32-bit, 64-bit, I/O, and Expansion ROM BAR sizing (`0xFFFF_FFFF` probes) and
//!   guest physical address relocation without mutating physical host BAR registers.
//! - Computes collision-checked [`BarMapping`] descriptors (with MSI-X table trap windows) for
//!   hypervisor NPT mapping.
//! - Enforces the AMD-Vi isolation invariant: physical `PCI_COMMAND.BUS_MASTER` is never enabled
//!   unless `iommu_isolated == true`, and physical legacy `INTx` remains disabled.
//! - Virtualizes PCI MSI (`0x05`) and MSI-X (`0x11` + BAR-backed MSI-X table) so the hypervisor
//!   can route physical GPU interrupts directly to guest LAPIC vectors via `VMCB_EVENTINJ`.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

use crate::iommu_domain::{
    PCI_CMD_BUS_MASTER, PCI_CMD_INTX_DISABLE, PCI_CMD_IO_SPACE, PCI_CMD_MEM_SPACE,
};

/// Virtual PCI host bridge vendor/device (`00:00.0`) exposed to Linux `pci=conf1`.
pub const HOST_BRIDGE_VENDOR_ID: u16 = 0x1022;
pub const HOST_BRIDGE_DEVICE_ID: u16 = 0x1480;

/// Reserved CranOS `virtio-mmio` guest physical aperture.
pub const RESERVED_VIRTIO_MMIO: Range<u64> = 0xD000_0000..0xD010_0000;
/// Reserved x86 I/O APIC, FCH PM, LAPIC, and legacy BIOS ROM window.
pub const RESERVED_X86_APIC_ROM: Range<u64> = 0xFEC0_0000..0x1_0000_0000;

/// PCI capability IDs handled by the passthrough layer.
pub const PCI_CAP_ID_MSI: u8 = 0x05;
pub const PCI_CAP_ID_PCIE: u8 = 0x10;
pub const PCI_CAP_ID_MSIX: u8 = 0x11;
const PCIE_CAN_RESET: u32 = 1 << 28;
const PCIE_START_RESET: u32 = 1 << 15;

const MAX_MSIX_ENTRIES: usize = 2048;
const WRITABLE_GUEST_CMD_MASK: u16 =
    PCI_CMD_IO_SPACE | PCI_CMD_MEM_SPACE | PCI_CMD_BUS_MASTER | PCI_CMD_INTX_DISABLE;
const LAPIC_MSI_ADDR_MASK: u64 = 0xFFFF_FFFF_FFF0_0000;
const LAPIC_MSI_ADDR_BASE: u64 = 0x0000_0000_FEE0_0000;

/// PCI Bus/Device/Function address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciAddress {
    pub bus: u8,
    pub dev: u8,
    pub func: u8,
}

impl PciAddress {
    /// Creates a validated PCI address (`dev < 32`, `func < 8`).
    pub const fn new(bus: u8, dev: u8, func: u8) -> Option<Self> {
        if dev < 32 && func < 8 {
            Some(Self { bus, dev, func })
        } else {
            None
        }
    }
}

/// Access width for PCI config and MSI-X table reads/writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccessWidth {
    Byte,
    Word,
    Dword,
}

impl AccessWidth {
    /// Width in bytes (`1`, `2`, or `4`).
    pub const fn bytes(self) -> usize {
        match self {
            Self::Byte => 1,
            Self::Word => 2,
            Self::Dword => 4,
        }
    }

    /// Bit mask for this access width.
    pub const fn mask(self) -> u32 {
        match self {
            Self::Byte => 0xFF,
            Self::Word => 0xFFFF,
            Self::Dword => 0xFFFF_FFFF,
        }
    }
}

/// PCI BAR address-space type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BarKind {
    Io,
    Mem32 { prefetchable: bool },
    Mem64 { prefetchable: bool },
}

impl BarKind {
    const fn is_64bit(self) -> bool {
        matches!(self, Self::Mem64 { .. })
    }

    const fn is_mem(self) -> bool {
        !matches!(self, Self::Io)
    }

    const fn is_prefetchable(self) -> bool {
        matches!(
            self,
            Self::Mem32 { prefetchable: true } | Self::Mem64 { prefetchable: true }
        )
    }

    const fn low_flags(self) -> u32 {
        match self {
            Self::Io => 0x1,
            Self::Mem32 { prefetchable } => {
                if prefetchable {
                    0x8
                } else {
                    0x0
                }
            }
            Self::Mem64 { prefetchable } => {
                if prefetchable {
                    0xC
                } else {
                    0x4
                }
            }
        }
    }
}

/// Physical PCI BAR metadata discovered from host hardware.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BarSpec {
    pub index: u8,
    pub kind: BarKind,
    pub host_base: u64,
    pub size: u64,
}

/// Physical PCI MSI capability (`0x05`) metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MsiCapSpec {
    pub cap_offset: u8,
    pub is_64bit: bool,
    pub per_vector_masking: bool,
    pub max_vectors_log2: u8,
}

/// Physical PCI MSI-X capability (`0x11`) metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MsixCapSpec {
    pub cap_offset: u8,
    pub table_size: u16,
    pub table_bar: u8,
    pub table_offset: u32,
    pub pba_bar: u8,
    pub pba_offset: u32,
}

/// Complete specification of one host PCI function exposed to a guest VM.
#[derive(Clone, Debug)]
pub struct PassthroughFuncSpec {
    pub guest_dev: u8,
    pub guest_func: u8,
    pub host_addr: PciAddress,
    pub vendor_id: u16,
    pub device_id: u16,
    pub revision_id: u8,
    pub prog_if: u8,
    pub subclass: u8,
    pub class_code: u8,
    pub subsys_vendor_id: u16,
    pub subsys_id: u16,
    pub interrupt_pin: u8,
    pub bars: Vec<BarSpec>,
    pub rom: Option<(u64, u64)>,
    pub msi: Option<MsiCapSpec>,
    pub msix: Option<MsixCapSpec>,
    pub config_snapshot: [u8; 256],
}

/// Active guest-to-host NPT MMIO mapping for a passthrough PCI BAR or Expansion ROM.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BarMapping {
    pub guest_addr: PciAddress,
    pub bar_index: Option<u8>,
    pub guest_base: u64,
    pub host_base: u64,
    pub size: u64,
    pub prefetchable: bool,
    pub is_rom: bool,
    /// Optional 4 KiB-aligned guest physical sub-range to trap for MSI-X table writes.
    pub msix_trap_range: Option<Range<u64>>,
}

/// Decoded x86 LAPIC interrupt route programmed by the guest via MSI or MSI-X.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MsiRoute {
    pub enabled: bool,
    pub address: u64,
    pub data: u32,
    pub vector: u8,
    pub dest_apic_id: u8,
    pub masked: bool,
}

/// Side effects signaled to the hypervisor after a guest PCI config write.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ConfigWriteEffect {
    pub bar_mappings_changed: bool,
    pub msi_changed: bool,
    pub bus_master_denied: bool,
}

/// Minimal host PCI config-space backend used by [`PciPassthroughBus`].
///
/// BARs, capability lists, and MSI/MSI-X registers are virtualized in software; only safe
/// filtered `PCI_COMMAND` updates reach physical hardware.
pub trait HostConfigBackend {
    /// Writes a filtered 16-bit `PCI_COMMAND` value to physical host function `addr`.
    fn write_pci_command(&mut self, addr: PciAddress, cmd: u16);

    /// Resets the function when this guest may do it. Returns true after a reset.
    fn reset_function(&mut self, _addr: PciAddress) -> bool {
        false
    }
}

#[derive(Clone, Copy, Debug)]
struct VirtualBar {
    spec: BarSpec,
    guest_base: u64,
    probing_lo: bool,
    probing_hi: bool,
}

#[derive(Clone, Copy, Debug)]
struct VirtualRom {
    host_base: u64,
    size: u64,
    guest_base: u32,
    enabled: bool,
    probing: bool,
}

#[derive(Clone, Copy, Debug)]
struct VirtualMsi {
    spec: MsiCapSpec,
    enable: bool,
    multi_msg_enable: u8,
    addr_lo: u32,
    addr_hi: u32,
    data: u16,
    mask_bits: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MsixEntry {
    addr_lo: u32,
    addr_hi: u32,
    data: u32,
    vector_ctrl: u32,
}

impl Default for MsixEntry {
    fn default() -> Self {
        Self {
            addr_lo: 0,
            addr_hi: 0,
            data: 0,
            vector_ctrl: 1, // PCIe spec: vectors start masked
        }
    }
}

#[derive(Clone, Debug)]
struct VirtualMsix {
    spec: MsixCapSpec,
    enable: bool,
    function_mask: bool,
    entries: Vec<MsixEntry>,
}

struct PassthroughFunc {
    guest_addr: PciAddress,
    host_addr: PciAddress,
    vendor_id: u16,
    device_id: u16,
    revision_id: u8,
    prog_if: u8,
    subclass: u8,
    class_code: u8,
    subsys_vendor_id: u16,
    subsys_id: u16,
    interrupt_pin: u8,
    interrupt_line: u8,
    multi_function: bool,
    guest_cmd: u16,
    bars: [Option<VirtualBar>; 6],
    upper_bar_owner: [Option<u8>; 6],
    rom: Option<VirtualRom>,
    msi: Option<VirtualMsi>,
    msix: Option<VirtualMsix>,
    pcie_dev_ctrl_reg: Option<u8>,
    config_snapshot: [u8; 256],
}

fn push_u64_dec(out: &mut String, mut n: u64) {
    let mut buf = [0u8; 20];
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

fn push_hex_prefixed_u64(out: &mut String, mut n: u64) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push_str("0x");
    let mut buf = [0u8; 16];
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = HEX[(n & 0x0F) as usize];
        n >>= 4;
        if n == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

fn push_hex_u8_2(out: &mut String, v: u8) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let buf = [HEX[(v >> 4) as usize], HEX[(v & 0x0F) as usize]];
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

fn push_hex_u16_4(out: &mut String, v: u16) {
    push_hex_u8_2(out, (v >> 8) as u8);
    push_hex_u8_2(out, v as u8);
}

fn find_pcie_dev_ctrl_reg(config_snapshot: &[u8; 256]) -> Option<u8> {
    let mut at = config_snapshot[0x34] & 0xFC;
    for _ in 0..48 {
        if at < 0x40 {
            return None;
        }
        let id = config_snapshot[at as usize];
        let next = config_snapshot[at as usize + 1];
        if id == PCI_CAP_ID_PCIE {
            if at <= 0xF4 {
                let off = (at + 4) as usize;
                let cap_word = u32::from_le_bytes([
                    config_snapshot[off],
                    config_snapshot[off + 1],
                    config_snapshot[off + 2],
                    config_snapshot[off + 3],
                ]);
                return ((cap_word & PCIE_CAN_RESET) != 0).then_some(at + 8);
            }
            return None;
        }
        at = next & 0xFC;
    }
    None
}

struct ValidatedFuncSpec {
    bars: [Option<VirtualBar>; 6],
    upper_bar_owner: [Option<u8>; 6],
    rom: Option<VirtualRom>,
    msi: Option<VirtualMsi>,
    msix: Option<MsixCapSpec>,
}

fn validate_func_spec_core(
    spec: &PassthroughFuncSpec,
    err_out: &mut String,
) -> Result<ValidatedFuncSpec, ()> {
    err_out.clear();
    if spec.guest_dev == 0 || spec.guest_dev >= 32 || spec.guest_func >= 8 {
        err_out.push_str("invalid guest PCI slot 00:");
        push_hex_u8_2(err_out, spec.guest_dev);
        err_out.push('.');
        push_u64_dec(err_out, u64::from(spec.guest_func));
        err_out.push_str(" (slot 0 is reserved for host bridge)");
        return Err(());
    }

    let mut bars: [Option<VirtualBar>; 6] = [None; 6];
    let mut upper_bar_owner: [Option<u8>; 6] = [None; 6];
    for &bar in &spec.bars {
        let idx = bar.index as usize;
        if idx >= 6 {
            err_out.push_str("invalid BAR index ");
            push_u64_dec(err_out, u64::from(bar.index));
            return Err(());
        }
        if bar.size == 0 || !bar.size.is_power_of_two() {
            err_out.push_str("BAR");
            push_u64_dec(err_out, u64::from(bar.index));
            err_out.push_str(" size ");
            push_hex_prefixed_u64(err_out, bar.size);
            err_out.push_str(" must be a power of two");
            return Err(());
        }
        let min_size = if matches!(bar.kind, BarKind::Io) {
            4
        } else {
            16
        };
        if bar.size < min_size {
            err_out.push_str("BAR");
            push_u64_dec(err_out, u64::from(bar.index));
            err_out.push_str(" size ");
            push_hex_prefixed_u64(err_out, bar.size);
            err_out.push_str(" below minimum ");
            push_u64_dec(err_out, min_size);
            return Err(());
        }
        if (bar.host_base & (bar.size - 1)) != 0 {
            err_out.push_str("BAR");
            push_u64_dec(err_out, u64::from(bar.index));
            err_out.push_str(" host base ");
            push_hex_prefixed_u64(err_out, bar.host_base);
            err_out.push_str(" not aligned to size ");
            push_hex_prefixed_u64(err_out, bar.size);
            return Err(());
        }
        if bars[idx].is_some() || upper_bar_owner[idx].is_some() {
            err_out.push_str("BAR");
            push_u64_dec(err_out, u64::from(bar.index));
            err_out.push_str(" overlaps an already registered BAR");
            return Err(());
        }
        if bar.kind.is_64bit() {
            if idx == 5 {
                err_out.push_str("64-bit BAR cannot occupy slot 5");
                return Err(());
            }
            if bars[idx + 1].is_some() || upper_bar_owner[idx + 1].is_some() {
                err_out.push_str("64-bit BAR");
                push_u64_dec(err_out, u64::from(bar.index));
                err_out.push_str(" upper dword overlaps BAR");
                push_u64_dec(err_out, (idx + 1) as u64);
                return Err(());
            }
            upper_bar_owner[idx + 1] = Some(bar.index);
        }
        bars[idx] = Some(VirtualBar {
            spec: bar,
            guest_base: bar.host_base,
            probing_lo: false,
            probing_hi: false,
        });
    }

    let rom = match spec.rom {
        Some((host_base, size)) => {
            if size < 2048 || !size.is_power_of_two() || (host_base & (size - 1)) != 0 {
                err_out.push_str("invalid Expansion ROM base=");
                push_hex_prefixed_u64(err_out, host_base);
                err_out.push_str(" size=");
                push_hex_prefixed_u64(err_out, size);
                return Err(());
            }
            if host_base > u32::MAX as u64 {
                err_out.push_str("Expansion ROM base ");
                push_hex_prefixed_u64(err_out, host_base);
                err_out.push_str(" exceeds 32-bit PCI ROM");
                return Err(());
            }
            Some(VirtualRom {
                host_base,
                size,
                guest_base: host_base as u32,
                enabled: false,
                probing: false,
            })
        }
        None => None,
    };

    let msi = match spec.msi {
        Some(cap) => {
            if cap.cap_offset < 0x40 || (cap.cap_offset & 3) != 0 {
                err_out.push_str("invalid MSI capability offset ");
                push_hex_prefixed_u64(err_out, u64::from(cap.cap_offset));
                return Err(());
            }
            let end = (cap.cap_offset as usize)
                + match (cap.is_64bit, cap.per_vector_masking) {
                    (true, true) => 24,
                    (true, false) => 16,
                    (false, true) => 20,
                    (false, false) => 12,
                };
            if end > 256 {
                err_out.push_str("MSI capability @");
                push_hex_prefixed_u64(err_out, u64::from(cap.cap_offset));
                err_out.push_str(" exceeds 256-byte config space");
                return Err(());
            }
            Some(VirtualMsi {
                spec: cap,
                enable: false,
                multi_msg_enable: 0,
                addr_lo: 0,
                addr_hi: 0,
                data: 0,
                mask_bits: 0,
            })
        }
        None => None,
    };

    let msix = match spec.msix {
        Some(cap) => {
            if cap.cap_offset < 0x40
                || (cap.cap_offset & 3) != 0
                || (cap.cap_offset as usize) + 12 > 256
            {
                err_out.push_str("invalid MSI-X capability offset ");
                push_hex_prefixed_u64(err_out, u64::from(cap.cap_offset));
                return Err(());
            }
            if cap.table_size == 0 || cap.table_size as usize > MAX_MSIX_ENTRIES {
                err_out.push_str("invalid MSI-X table size ");
                push_u64_dec(err_out, u64::from(cap.table_size));
                return Err(());
            }
            if cap.table_bar >= 6 || bars[cap.table_bar as usize].is_none() {
                err_out.push_str("MSI-X table BAR ");
                push_u64_dec(err_out, u64::from(cap.table_bar));
                err_out.push_str(" is not present");
                return Err(());
            }
            let bar_sz = bars[cap.table_bar as usize].unwrap().spec.size;
            let table_bytes = (cap.table_size as u64) * 16;
            if (cap.table_offset as u64)
                .checked_add(table_bytes)
                .is_none_or(|end| end > bar_sz)
            {
                err_out.push_str("MSI-X table extends past its backing BAR");
                return Err(());
            }
            Some(cap)
        }
        None => None,
    };

    Ok(ValidatedFuncSpec {
        bars,
        upper_bar_owner,
        rom,
        msi,
        msix,
    })
}

/// Validates a single [`PassthroughFuncSpec`] with zero heap allocations on reuse.
///
/// Returns `true` when valid (with `err_out` cleared) or `false` after writing the diagnostic
/// message into `err_out`.
pub fn validate_func_spec_into(spec: &PassthroughFuncSpec, err_out: &mut String) -> bool {
    validate_func_spec_core(spec, err_out).is_ok()
}

/// Validates a slice of [`PassthroughFuncSpec`] entries (including duplicate guest BDF detection)
/// with zero heap allocations on reuse.
///
/// Returns `true` when all entries are valid or `false` after writing the diagnostic message
/// into `err_out`.
pub fn validate_bus_specs_into(specs: &[PassthroughFuncSpec], err_out: &mut String) -> bool {
    err_out.clear();
    let mut seen = [false; 256];
    for spec in specs {
        if validate_func_spec_core(spec, err_out).is_err() {
            return false;
        }
        let coord = ((spec.guest_dev as usize) << 3) | (spec.guest_func as usize);
        if seen[coord] {
            err_out.push_str("duplicate guest PCI function 00:");
            push_hex_u8_2(err_out, spec.guest_dev);
            err_out.push('.');
            push_u64_dec(err_out, u64::from(spec.guest_func));
            return false;
        }
        seen[coord] = true;
    }
    true
}

impl PassthroughFunc {
    fn from_spec(spec: PassthroughFuncSpec) -> Result<Self, String> {
        let mut err = String::new();
        let validated = match validate_func_spec_core(&spec, &mut err) {
            Ok(v) => v,
            Err(()) => return Err(err),
        };
        let msix = validated.msix.map(|cap| VirtualMsix {
            spec: cap,
            enable: false,
            function_mask: false,
            entries: vec![MsixEntry::default(); cap.table_size as usize],
        });
        let pcie_dev_ctrl_reg = find_pcie_dev_ctrl_reg(&spec.config_snapshot);

        Ok(Self {
            guest_addr: PciAddress {
                bus: 0,
                dev: spec.guest_dev,
                func: spec.guest_func,
            },
            host_addr: spec.host_addr,
            vendor_id: spec.vendor_id,
            device_id: spec.device_id,
            revision_id: spec.revision_id,
            prog_if: spec.prog_if,
            subclass: spec.subclass,
            class_code: spec.class_code,
            subsys_vendor_id: spec.subsys_vendor_id,
            subsys_id: spec.subsys_id,
            interrupt_pin: spec.interrupt_pin,
            // Assign an unused legacy PIC IRQ line (11) when the device advertises an INTx pin
            // so `acpi=off` Linux drivers (such as NVIDIA `nv_pci_probe` on MSI-only GPUs) see
            // a non-zero `pci_dev->irq` before enabling MSI/MSI-X.
            interrupt_line: if spec.interrupt_pin != 0 { 11 } else { 0xFF },
            multi_function: false,
            guest_cmd: PCI_CMD_INTX_DISABLE,
            bars: validated.bars,
            upper_bar_owner: validated.upper_bar_owner,
            rom: validated.rom,
            msi: validated.msi,
            msix,
            pcie_dev_ctrl_reg,
            config_snapshot: spec.config_snapshot,
        })
    }

    fn cap_ptr(&self) -> u8 {
        self.config_snapshot[0x34] & 0xFC
    }

    fn read_dword(&self, reg: u8) -> u32 {
        let reg = reg & 0xFC;
        if let Some(val) = self.read_msi_dword(reg) {
            return val;
        }
        if let Some(val) = self.read_msix_dword(reg) {
            return val;
        }
        match reg {
            0x00 => (self.vendor_id as u32) | ((self.device_id as u32) << 16),
            0x04 => {
                let mut status =
                    u16::from_le_bytes([self.config_snapshot[0x06], self.config_snapshot[0x07]]);
                if self.cap_ptr() >= 0x40 {
                    status |= 1 << 4;
                } else {
                    status &= !(1 << 4);
                }
                (self.guest_cmd as u32) | ((status as u32) << 16)
            }
            0x08 => {
                (self.revision_id as u32)
                    | ((self.prog_if as u32) << 8)
                    | ((self.subclass as u32) << 16)
                    | ((self.class_code as u32) << 24)
            }
            0x0C => {
                let hdr_type = if self.multi_function {
                    0x80u32
                } else {
                    0x00u32
                };
                (self.config_snapshot[0x0C] as u32) | (hdr_type << 16)
            }
            0x10..=0x24 => self.read_bar_dword(((reg - 0x10) / 4) as usize),
            0x28 => 0,
            0x2C => (self.subsys_vendor_id as u32) | ((self.subsys_id as u32) << 16),
            0x30 => self.read_rom_dword(),
            0x34 => self.cap_ptr() as u32,
            0x38 => 0,
            0x3C => (self.interrupt_line as u32) | ((self.interrupt_pin as u32) << 8),
            _ => u32::from_le_bytes([
                self.config_snapshot[reg as usize],
                self.config_snapshot[reg as usize + 1],
                self.config_snapshot[reg as usize + 2],
                self.config_snapshot[reg as usize + 3],
            ]),
        }
    }

    fn read_bar_dword(&self, slot: usize) -> u32 {
        if let Some(bar) = self.bars[slot] {
            let flags = bar.spec.kind.low_flags();
            if bar.probing_lo {
                let mask = !(bar.spec.size - 1) as u32;
                let addr_bits = if matches!(bar.spec.kind, BarKind::Io) {
                    mask & !0x3
                } else {
                    mask & !0xF
                };
                addr_bits | flags
            } else {
                let lo = bar.guest_base as u32;
                let addr_bits = if matches!(bar.spec.kind, BarKind::Io) {
                    lo & !0x3
                } else {
                    lo & !0xF
                };
                addr_bits | flags
            }
        } else if let Some(owner) = self.upper_bar_owner[slot] {
            let bar = self.bars[owner as usize].unwrap();
            if bar.probing_hi {
                (!(bar.spec.size - 1) >> 32) as u32
            } else {
                (bar.guest_base >> 32) as u32
            }
        } else {
            0
        }
    }

    fn write_bar_dword(&mut self, slot: usize, val: u32) -> bool {
        if let Some(bar) = self.bars[slot].as_mut() {
            let addr_mask = if matches!(bar.spec.kind, BarKind::Io) {
                !0x3u32
            } else {
                !0xFu32
            };
            if (val & addr_mask) == addr_mask {
                bar.probing_lo = true;
                return false;
            }
            bar.probing_lo = false;
            let align_mask_lo = (!(bar.spec.size - 1)) as u32;
            let new_lo = (val & addr_mask & align_mask_lo) as u64;
            let new_base = if bar.spec.kind.is_64bit() {
                (bar.guest_base & 0xFFFF_FFFF_0000_0000) | new_lo
            } else {
                new_lo
            };
            let changed = new_base != bar.guest_base;
            bar.guest_base = new_base;
            return changed;
        }
        if let Some(owner) = self.upper_bar_owner[slot] {
            let bar = self.bars[owner as usize].as_mut().unwrap();
            if val == u32::MAX {
                bar.probing_hi = true;
                return false;
            }
            bar.probing_hi = false;
            let align_mask_hi = ((!(bar.spec.size - 1)) >> 32) as u32;
            let new_hi = ((val & align_mask_hi) as u64) << 32;
            let new_base = (bar.guest_base & 0x0000_0000_FFFF_FFFF) | new_hi;
            let changed = new_base != bar.guest_base;
            bar.guest_base = new_base;
            return changed;
        }
        false
    }

    fn read_rom_dword(&self) -> u32 {
        let Some(rom) = self.rom else {
            return 0;
        };
        if rom.probing {
            ((!(rom.size - 1)) as u32 & !0x7FF) | u32::from(rom.enabled)
        } else {
            (rom.guest_base & !0x7FF) | u32::from(rom.enabled)
        }
    }

    fn write_rom_dword(&mut self, val: u32) -> bool {
        let Some(rom) = self.rom.as_mut() else {
            return false;
        };
        if (val & !0x7FF) == !0x7FF {
            rom.probing = true;
            rom.enabled = (val & 1) != 0;
            return false;
        }
        rom.probing = false;
        let align_mask = (!(rom.size - 1)) as u32 & !0x7FF;
        let new_base = val & align_mask;
        let new_enabled = (val & 1) != 0;
        let changed = new_base != rom.guest_base || new_enabled != rom.enabled;
        rom.guest_base = new_base;
        rom.enabled = new_enabled;
        changed
    }

    fn read_msi_dword(&self, reg: u8) -> Option<u32> {
        let msi = self.msi?;
        let base = msi.spec.cap_offset;
        if reg < base {
            return None;
        }
        let off = reg - base;
        let cap_next = self.config_snapshot[base as usize + 1];
        match off {
            0x00 => {
                let mut ctrl = u16::from(msi.enable);
                ctrl |= ((msi.spec.max_vectors_log2 & 0x7) as u16) << 1;
                ctrl |= ((msi.multi_msg_enable & 0x7) as u16) << 4;
                if msi.spec.is_64bit {
                    ctrl |= 1 << 7;
                }
                if msi.spec.per_vector_masking {
                    ctrl |= 1 << 8;
                }
                Some((PCI_CAP_ID_MSI as u32) | ((cap_next as u32) << 8) | ((ctrl as u32) << 16))
            }
            0x04 => Some(msi.addr_lo & !0x3),
            0x08 if msi.spec.is_64bit => Some(msi.addr_hi),
            0x08 => Some(msi.data as u32),
            0x0C if msi.spec.is_64bit => Some(msi.data as u32),
            0x0C if msi.spec.per_vector_masking => Some(msi.mask_bits),
            0x10 if msi.spec.is_64bit && msi.spec.per_vector_masking => Some(msi.mask_bits),
            0x10 if !msi.spec.is_64bit && msi.spec.per_vector_masking => Some(0),
            0x14 if msi.spec.is_64bit && msi.spec.per_vector_masking => Some(0),
            _ => None,
        }
    }

    fn write_msi_dword(&mut self, reg: u8, val: u32) -> Option<bool> {
        let msi = self.msi.as_mut()?;
        let base = msi.spec.cap_offset;
        if reg < base {
            return None;
        }
        let off = reg - base;
        match off {
            0x00 => {
                let ctrl = (val >> 16) as u16;
                msi.enable = (ctrl & 1) != 0;
                msi.multi_msg_enable = (((ctrl >> 4) & 0x7) as u8).min(msi.spec.max_vectors_log2);
                Some(true)
            }
            0x04 => {
                msi.addr_lo = val & !0x3;
                Some(true)
            }
            0x08 if msi.spec.is_64bit => {
                msi.addr_hi = val;
                Some(true)
            }
            0x08 => {
                msi.data = val as u16;
                Some(true)
            }
            0x0C if msi.spec.is_64bit => {
                msi.data = val as u16;
                Some(true)
            }
            0x0C if msi.spec.per_vector_masking => {
                msi.mask_bits = val;
                Some(true)
            }
            0x10 if msi.spec.is_64bit && msi.spec.per_vector_masking => {
                msi.mask_bits = val;
                Some(true)
            }
            0x10 if !msi.spec.is_64bit && msi.spec.per_vector_masking => Some(false),
            0x14 if msi.spec.is_64bit && msi.spec.per_vector_masking => Some(false),
            _ => None,
        }
    }

    fn read_msix_dword(&self, reg: u8) -> Option<u32> {
        let msix = self.msix.as_ref()?;
        let base = msix.spec.cap_offset;
        if reg < base {
            return None;
        }
        let off = reg - base;
        let cap_next = self.config_snapshot[base as usize + 1];
        match off {
            0x00 => {
                let mut ctrl = (msix.spec.table_size - 1) & 0x07FF;
                if msix.function_mask {
                    ctrl |= 1 << 14;
                }
                if msix.enable {
                    ctrl |= 1 << 15;
                }
                Some((PCI_CAP_ID_MSIX as u32) | ((cap_next as u32) << 8) | ((ctrl as u32) << 16))
            }
            0x04 => Some((msix.spec.table_offset & !0x7) | ((msix.spec.table_bar & 0x7) as u32)),
            0x08 => Some((msix.spec.pba_offset & !0x7) | ((msix.spec.pba_bar & 0x7) as u32)),
            _ => None,
        }
    }

    fn write_msix_dword(&mut self, reg: u8, val: u32) -> Option<bool> {
        let msix = self.msix.as_mut()?;
        let base = msix.spec.cap_offset;
        if reg < base {
            return None;
        }
        let off = reg - base;
        match off {
            0x00 => {
                let ctrl = (val >> 16) as u16;
                msix.function_mask = (ctrl & (1 << 14)) != 0;
                msix.enable = (ctrl & (1 << 15)) != 0;
                Some(true)
            }
            0x04 | 0x08 => Some(false),
            _ => None,
        }
    }

    fn write_dword(
        &mut self,
        reg: u8,
        val: u32,
        iommu_isolated: bool,
        backend: &mut impl HostConfigBackend,
    ) -> ConfigWriteEffect {
        let reg = reg & 0xFC;
        if let Some(msi_changed) = self.write_msi_dword(reg, val) {
            return ConfigWriteEffect {
                msi_changed,
                ..Default::default()
            };
        }
        if let Some(msi_changed) = self.write_msix_dword(reg, val) {
            return ConfigWriteEffect {
                msi_changed,
                ..Default::default()
            };
        }
        let mut eff = ConfigWriteEffect::default();
        match reg {
            0x04 => {
                let requested = (val as u16) & WRITABLE_GUEST_CMD_MASK;
                let wants_bm = (requested & PCI_CMD_BUS_MASTER) != 0;
                let effective = if wants_bm && !iommu_isolated {
                    eff.bus_master_denied = true;
                    requested & !PCI_CMD_BUS_MASTER
                } else {
                    requested
                };
                if ((self.guest_cmd ^ effective) & PCI_CMD_MEM_SPACE) != 0 {
                    eff.bar_mappings_changed = true;
                }
                self.guest_cmd = effective;
                // Keep physical legacy INTx disabled so host Ring 0 never sees unhandled INTx storms.
                backend.write_pci_command(self.host_addr, effective | PCI_CMD_INTX_DISABLE);
            }
            0x10..=0x24 => {
                let slot = ((reg - 0x10) / 4) as usize;
                eff.bar_mappings_changed = self.write_bar_dword(slot, val);
            }
            0x30 => {
                eff.bar_mappings_changed = self.write_rom_dword(val);
            }
            0x3C => {
                self.interrupt_line = (val & 0xFF) as u8;
            }
            // The reset clears the physical MSI registers. The guest finds the rest as before.
            _ if (val & PCIE_START_RESET) != 0
                && iommu_isolated
                && Some(reg) == self.pcie_dev_ctrl_reg =>
            {
                eff.msi_changed = backend.reset_function(self.host_addr);
            }
            _ => {}
        }
        eff
    }

    fn msi_route(&self) -> Option<MsiRoute> {
        let msi = self.msi?;
        let address = if msi.spec.is_64bit {
            ((msi.addr_hi as u64) << 32) | (msi.addr_lo as u64)
        } else {
            msi.addr_lo as u64
        };
        let masked = msi.spec.per_vector_masking && (msi.mask_bits & 1) != 0;
        Some(decode_lapic_msi(
            msi.enable,
            address,
            msi.data as u32,
            masked,
        ))
    }

    fn msix_route(&self, index: usize) -> Option<MsiRoute> {
        let msix = self.msix.as_ref()?;
        let entry = *msix.entries.get(index)?;
        let address = ((entry.addr_hi as u64) << 32) | (entry.addr_lo as u64);
        let masked = msix.function_mask || (entry.vector_ctrl & 1) != 0;
        Some(decode_lapic_msi(msix.enable, address, entry.data, masked))
    }

    fn msix_table_read(&self, bar_index: u8, bar_offset: u64, width: AccessWidth) -> Option<u32> {
        let msix = self.msix.as_ref()?;
        if msix.spec.table_bar != bar_index {
            return None;
        }
        let rel = bar_offset.checked_sub(msix.spec.table_offset as u64)?;
        let entry_idx = (rel / 16) as usize;
        let entry = msix.entries.get(entry_idx)?;
        let field_off = (rel % 16) as u32;
        let dword = match field_off & !3 {
            0x0 => entry.addr_lo,
            0x4 => entry.addr_hi,
            0x8 => entry.data,
            0xC => entry.vector_ctrl,
            _ => return None,
        };
        let shift = (field_off & 3) * 8;
        Some((dword >> shift) & width.mask())
    }

    fn msix_table_write(
        &mut self,
        bar_index: u8,
        bar_offset: u64,
        width: AccessWidth,
        val: u32,
    ) -> Option<bool> {
        let msix = self.msix.as_mut()?;
        if msix.spec.table_bar != bar_index {
            return None;
        }
        let rel = bar_offset.checked_sub(msix.spec.table_offset as u64)?;
        let entry_idx = (rel / 16) as usize;
        let entry = msix.entries.get_mut(entry_idx)?;
        let field_off = (rel % 16) as u32;
        let shift = (field_off & 3) * 8;
        let mask = width.mask().checked_shl(shift).unwrap_or(0);
        let target = match field_off & !3 {
            0x0 => &mut entry.addr_lo,
            0x4 => &mut entry.addr_hi,
            0x8 => &mut entry.data,
            0xC => &mut entry.vector_ctrl,
            _ => return None,
        };
        let next = (*target & !mask) | ((val & width.mask()) << shift);
        let next = if (field_off & !3) == 0xC {
            next & 1
        } else {
            next
        };
        let changed = *target != next;
        *target = next;
        Some(changed)
    }

    fn msix_trap_range_for_bar(
        &self,
        bar_index: u8,
        guest_base: u64,
    ) -> Result<Option<Range<u64>>, ()> {
        let Some(msix) = self.msix.as_ref() else {
            return Ok(None);
        };
        if msix.spec.table_bar != bar_index {
            return Ok(None);
        }
        let raw_start = guest_base
            .checked_add(msix.spec.table_offset as u64)
            .ok_or(())?;
        let raw_end = raw_start
            .checked_add((msix.spec.table_size as u64) * 16)
            .ok_or(())?;
        let start = raw_start & !0xFFF;
        let end = raw_end.checked_add(0xFFF).ok_or(())? & !0xFFF;
        if end <= start {
            return Err(());
        }
        Ok(Some(start..end))
    }
}

fn decode_lapic_msi(enabled: bool, address: u64, data: u32, masked: bool) -> MsiRoute {
    let valid_lapic = (address & LAPIC_MSI_ADDR_MASK) == LAPIC_MSI_ADDR_BASE;
    let dest_apic_id = if valid_lapic {
        ((address >> 12) & 0xFF) as u8
    } else {
        0
    };
    let vector = (data & 0xFF) as u8;
    MsiRoute {
        enabled: enabled && valid_lapic && vector >= 0x10,
        address,
        data,
        vector,
        dest_apic_id,
        masked,
    }
}

fn ranges_overlap(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

fn read_host_bridge_dword(reg: u8) -> u32 {
    match reg & 0xFC {
        0x00 => (HOST_BRIDGE_VENDOR_ID as u32) | ((HOST_BRIDGE_DEVICE_ID as u32) << 16),
        0x04 => 0x0000_0000,
        0x08 => 0x0600_0000, // Host bridge class 06:00:00
        0x0C => 0x0000_0000, // Header type 0, single function
        _ => 0,
    }
}

/// Virtual PCI Bus 0 combining a minimal host bridge (`00:00.0`) with passthrough GPU functions.
pub struct PciPassthroughBus {
    cf8: u32,
    iommu_isolated: bool,
    funcs: Vec<PassthroughFunc>,
    slot_index: [u8; 256],
}

impl PciPassthroughBus {
    /// Creates a new passthrough bus for `specs` with explicit AMD-Vi isolation status.
    pub fn new(specs: Vec<PassthroughFuncSpec>, iommu_isolated: bool) -> Result<Self, String> {
        let mut funcs = Vec::with_capacity(specs.len());
        let mut slot_index = [u8::MAX; 256];
        for spec in specs {
            let func = PassthroughFunc::from_spec(spec)?;
            let coord = ((func.guest_addr.dev as usize) << 3) | (func.guest_addr.func as usize);
            if slot_index[coord] != u8::MAX {
                let mut err = String::with_capacity(40);
                err.push_str("duplicate guest PCI function 00:");
                push_hex_u8_2(&mut err, func.guest_addr.dev);
                err.push('.');
                push_u64_dec(&mut err, u64::from(func.guest_addr.func));
                return Err(err);
            }
            slot_index[coord] = funcs.len() as u8;
            funcs.push(func);
        }

        // Automatically mark function 0 multi-function when sibling functions share its slot.
        for func in &mut funcs {
            if func.guest_addr.func == 0 {
                let base = (func.guest_addr.dev as usize) << 3;
                func.multi_function = (1..8).any(|f| slot_index[base | f] != u8::MAX);
            }
        }

        Ok(Self {
            cf8: 0,
            iommu_isolated,
            funcs,
            slot_index,
        })
    }

    #[inline]
    fn func_ref(&self, addr: PciAddress) -> Option<&PassthroughFunc> {
        if addr.bus != 0 || addr.dev >= 32 || addr.func >= 8 {
            return None;
        }
        let idx = self.slot_index[((addr.dev as usize) << 3) | (addr.func as usize)];
        self.funcs.get(idx as usize)
    }

    #[inline]
    fn func_mut(&mut self, addr: PciAddress) -> Option<&mut PassthroughFunc> {
        if addr.bus != 0 || addr.dev >= 32 || addr.func >= 8 {
            return None;
        }
        let idx = self.slot_index[((addr.dev as usize) << 3) | (addr.func as usize)];
        self.funcs.get_mut(idx as usize)
    }

    /// Updates whether the backing AMD-Vi isolation domain is currently verified active.
    ///
    /// When revoking isolation (`isolated == false`), immediately clears `PCI_COMMAND.BUS_MASTER`
    /// on every passthrough function in software and on physical hardware so no existing DMA grant
    /// can survive revocation.
    pub fn set_iommu_isolated(&mut self, isolated: bool, backend: &mut impl HostConfigBackend) {
        self.iommu_isolated = isolated;
        if !isolated {
            for func in &mut self.funcs {
                func.guest_cmd &= !PCI_CMD_BUS_MASTER;
                backend.write_pci_command(func.host_addr, func.guest_cmd | PCI_CMD_INTX_DISABLE);
            }
        }
    }

    /// Writes the PCI Type-1 config address port (`0xCF8`).
    pub fn write_cf8(&mut self, val: u32) {
        self.cf8 = val & 0x80FF_FFFC;
    }

    /// Reads the PCI Type-1 config address port (`0xCF8`).
    pub const fn read_cf8(&self) -> u32 {
        self.cf8
    }

    fn decode_cf8(&self) -> Option<(PciAddress, u8)> {
        if (self.cf8 & 0x8000_0000) == 0 {
            return None;
        }
        let bus = ((self.cf8 >> 16) & 0xFF) as u8;
        let dev = ((self.cf8 >> 11) & 0x1F) as u8;
        let func = ((self.cf8 >> 8) & 0x07) as u8;
        let reg = (self.cf8 & 0xFC) as u8;
        Some((PciAddress { bus, dev, func }, reg))
    }

    /// Reads PCI Type-1 config data (`0xCFC + offset_in_dword`).
    pub fn read_cfc(&self, offset_in_dword: u8, width: AccessWidth) -> u32 {
        let Some((addr, reg_base)) = self.decode_cf8() else {
            return width.mask();
        };
        self.config_read(addr, reg_base.wrapping_add(offset_in_dword & 3), width)
    }

    /// Writes PCI Type-1 config data (`0xCFC + offset_in_dword`).
    pub fn write_cfc(
        &mut self,
        offset_in_dword: u8,
        width: AccessWidth,
        val: u32,
        backend: &mut impl HostConfigBackend,
    ) -> ConfigWriteEffect {
        let Some((addr, reg_base)) = self.decode_cf8() else {
            return ConfigWriteEffect::default();
        };
        self.config_write(
            addr,
            reg_base.wrapping_add(offset_in_dword & 3),
            width,
            val,
            backend,
        )
    }

    /// Reads PCI config register `reg` of `addr` (supports both Type-1 and ECAM callers).
    pub fn config_read(&self, addr: PciAddress, reg: u8, width: AccessWidth) -> u32 {
        let aligned = reg & 0xFC;
        let shift = ((reg & 3) as u32) * 8;
        let dword = if addr
            == (PciAddress {
                bus: 0,
                dev: 0,
                func: 0,
            }) {
            read_host_bridge_dword(aligned)
        } else if let Some(func) = self.func_ref(addr) {
            func.read_dword(aligned)
        } else {
            u32::MAX
        };
        (dword >> shift) & width.mask()
    }

    /// Writes PCI config register `reg` of `addr` (supports both Type-1 and ECAM callers).
    pub fn config_write(
        &mut self,
        addr: PciAddress,
        reg: u8,
        width: AccessWidth,
        val: u32,
        backend: &mut impl HostConfigBackend,
    ) -> ConfigWriteEffect {
        let isolated = self.iommu_isolated;
        let Some(func) = self.func_mut(addr) else {
            return ConfigWriteEffect::default();
        };
        let aligned = reg & 0xFC;
        let shift = ((reg & 3) as u32) * 8;
        let next_dword = if width == AccessWidth::Dword && shift == 0 {
            val
        } else {
            let cur = func.read_dword(aligned);
            let mask = width.mask().checked_shl(shift).unwrap_or(0);
            (cur & !mask) | ((val & width.mask()) << shift)
        };
        func.write_dword(aligned, next_dword, isolated, backend)
    }

    /// Returns the decoded MSI route for guest function `addr`, if it exposes MSI (`0x05`).
    pub fn msi_route(&self, addr: PciAddress) -> Option<MsiRoute> {
        self.func_ref(addr)?.msi_route()
    }

    /// Returns the decoded MSI-X route for `entry_idx` of guest function `addr`.
    pub fn msix_route(&self, addr: PciAddress, entry_idx: usize) -> Option<MsiRoute> {
        self.func_ref(addr)?.msix_route(entry_idx)
    }

    /// Handles a trapped guest MMIO read inside a BAR's virtualized MSI-X table window.
    pub fn msix_table_read(
        &self,
        addr: PciAddress,
        bar_index: u8,
        bar_offset: u64,
        width: AccessWidth,
    ) -> Option<u32> {
        self.func_ref(addr)?
            .msix_table_read(bar_index, bar_offset, width)
    }

    /// Handles a trapped guest MMIO write inside a BAR's virtualized MSI-X table window.
    pub fn msix_table_write(
        &mut self,
        addr: PciAddress,
        bar_index: u8,
        bar_offset: u64,
        width: AccessWidth,
        val: u32,
    ) -> Option<bool> {
        self.func_mut(addr)?
            .msix_table_write(bar_index, bar_offset, width, val)
    }

    fn collect_active_mmio_mappings(
        &self,
        guest_ram_bytes: u64,
        out: &mut Vec<BarMapping>,
        mut claim: impl FnMut(Range<u64>) -> bool,
    ) {
        let ram_layout = crate::guest_memory::GuestRamLayout::new(guest_ram_bytes as usize);
        out.clear();

        for func in &self.funcs {
            if (func.guest_cmd & PCI_CMD_MEM_SPACE) == 0 {
                continue;
            }
            for bar in func.bars.iter().flatten() {
                if !bar.spec.kind.is_mem()
                    || bar.probing_lo
                    || bar.probing_hi
                    || bar.guest_base == 0
                {
                    continue;
                }
                let Some(end) = bar.guest_base.checked_add(bar.spec.size) else {
                    continue;
                };
                let span = bar.guest_base..end;
                if ram_layout.overlaps_guest_ram(&span)
                    || ranges_overlap(&span, &RESERVED_VIRTIO_MMIO)
                    || ranges_overlap(&span, &RESERVED_X86_APIC_ROM)
                {
                    continue;
                }
                let Ok(msix_trap_range) =
                    func.msix_trap_range_for_bar(bar.spec.index, bar.guest_base)
                else {
                    // Never map a BAR if computing its required MSI-X trap range overflows.
                    continue;
                };
                if !claim(span) {
                    continue;
                }
                out.push(BarMapping {
                    guest_addr: func.guest_addr,
                    bar_index: Some(bar.spec.index),
                    guest_base: bar.guest_base,
                    host_base: bar.spec.host_base,
                    size: bar.spec.size,
                    prefetchable: bar.spec.kind.is_prefetchable(),
                    is_rom: false,
                    msix_trap_range,
                });
            }
            if let Some(rom) = func.rom
                && rom.enabled
                && !rom.probing
                && rom.guest_base != 0
                && let Some(end) = (rom.guest_base as u64).checked_add(rom.size)
            {
                let span = (rom.guest_base as u64)..end;
                if !ram_layout.overlaps_guest_ram(&span)
                    && !ranges_overlap(&span, &RESERVED_VIRTIO_MMIO)
                    && !ranges_overlap(&span, &RESERVED_X86_APIC_ROM)
                    && claim(span)
                {
                    out.push(BarMapping {
                        guest_addr: func.guest_addr,
                        bar_index: None,
                        guest_base: rom.guest_base as u64,
                        host_base: rom.host_base,
                        size: rom.size,
                        prefetchable: false,
                        is_rom: true,
                        msix_trap_range: None,
                    });
                }
            }
        }
    }

    /// Populates `out` with all currently active, collision-free MMIO NPT mappings using `claimed_scratch`
    /// kept sorted for O(log N) overlap checks (0 heap allocations when caller buffers are reused).
    pub fn active_mmio_mappings_into(
        &self,
        guest_ram_bytes: u64,
        out: &mut Vec<BarMapping>,
        claimed_scratch: &mut Vec<Range<u64>>,
    ) {
        claimed_scratch.clear();
        self.collect_active_mmio_mappings(guest_ram_bytes, out, |span| {
            let pos = claimed_scratch.partition_point(|c| c.start < span.end);
            if pos > 0 && claimed_scratch[pos - 1].end > span.start {
                return false;
            }
            let ipos = claimed_scratch.partition_point(|c| c.start < span.start);
            claimed_scratch.insert(ipos, span);
            true
        });
    }

    /// Computes all currently active, collision-free MMIO NPT mappings into `out` using an inline
    /// stack array for overlap tracking (`0` heap allocations for up to 32 active BARs/ROMs once
    /// `out` has capacity).
    pub fn active_mmio_mappings_inline(&self, guest_ram_bytes: u64, out: &mut Vec<BarMapping>) {
        const STACK_CLAIMED: usize = 32;
        let mut stack = [(0u64, 0u64); STACK_CLAIMED];
        let mut stack_len = 0usize;
        let mut overflow: Vec<(u64, u64)> = Vec::new();
        self.collect_active_mmio_mappings(guest_ram_bytes, out, |span| {
            let pair = (span.start, span.end);
            if !overflow.is_empty() {
                let pos = overflow.partition_point(|&(s, _)| s < pair.1);
                if pos > 0 && overflow[pos - 1].1 > pair.0 {
                    return false;
                }
                let ipos = overflow.partition_point(|&(s, _)| s < pair.0);
                overflow.insert(ipos, pair);
                return true;
            }
            let slice = &stack[..stack_len];
            let pos = slice.partition_point(|&(s, _)| s < pair.1);
            if pos > 0 && slice[pos - 1].1 > pair.0 {
                return false;
            }
            let ipos = slice.partition_point(|&(s, _)| s < pair.0);
            if stack_len < STACK_CLAIMED {
                stack.copy_within(ipos..stack_len, ipos + 1);
                stack[ipos] = pair;
                stack_len += 1;
            } else {
                overflow.reserve(STACK_CLAIMED * 2);
                overflow.extend_from_slice(&stack[..ipos]);
                overflow.push(pair);
                overflow.extend_from_slice(&stack[ipos..]);
            }
            true
        });
    }

    /// Computes all currently active, collision-free MMIO NPT mappings for memory BARs and ROMs.
    ///
    /// Excludes any BAR while it is being size-probed, while `PCI_COMMAND.MEM_SPACE` is clear,
    /// or if its guest physical range collides with guest RAM, reserved CranOS apertures, or
    /// another active BAR.
    pub fn active_mmio_mappings(&self, guest_ram_bytes: u64) -> Vec<BarMapping> {
        let mut mappings = Vec::with_capacity(self.funcs.len() * 4);
        self.active_mmio_mappings_inline(guest_ram_bytes, &mut mappings);
        mappings
    }

    /// Appends compact PCI passthrough bus diagnostic JSON directly into `out`, preserving any
    /// existing prefix in `out` with zero heap allocations.
    pub fn append_status_json_into(&self, out: &mut String) {
        out.push_str("{\"iommu_isolated\":");
        out.push_str(if self.iommu_isolated { "true" } else { "false" });
        out.push_str(",\"function_count\":");
        push_u64_dec(out, self.funcs.len() as u64);
        out.push_str(",\"functions\":[");
        for (idx, func) in self.funcs.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str("{\"guest_bdf\":\"");
            push_hex_u8_2(out, func.guest_addr.bus);
            out.push(':');
            push_hex_u8_2(out, func.guest_addr.dev);
            out.push('.');
            push_u64_dec(out, u64::from(func.guest_addr.func));
            out.push_str("\",\"host_bdf\":\"");
            push_hex_u8_2(out, func.host_addr.bus);
            out.push(':');
            push_hex_u8_2(out, func.host_addr.dev);
            out.push('.');
            push_u64_dec(out, u64::from(func.host_addr.func));
            out.push_str("\",\"vendor_id\":\"0x");
            push_hex_u16_4(out, func.vendor_id);
            out.push_str("\",\"device_id\":\"0x");
            push_hex_u16_4(out, func.device_id);
            out.push_str("\",\"mem_space\":");
            out.push_str(if (func.guest_cmd & PCI_CMD_MEM_SPACE) != 0 {
                "true"
            } else {
                "false"
            });
            out.push_str(",\"bus_master\":");
            out.push_str(if (func.guest_cmd & PCI_CMD_BUS_MASTER) != 0 {
                "true"
            } else {
                "false"
            });
            out.push_str(",\"msi_enabled\":");
            out.push_str(if func.msi.is_some_and(|m| m.enable) {
                "true"
            } else {
                "false"
            });
            out.push_str(",\"msix_enabled\":");
            out.push_str(if func.msix.as_ref().is_some_and(|m| m.enable) {
                "true"
            } else {
                "false"
            });
            out.push_str(",\"flr_supported\":");
            out.push_str(if func.pcie_dev_ctrl_reg.is_some() {
                "true"
            } else {
                "false"
            });
            out.push('}');
        }
        out.push_str("]}");
    }

    /// Writes compact PCI passthrough bus diagnostic JSON directly into `out`, clearing `out`
    /// first and reusing its buffer capacity.
    pub fn write_status_json_into(&self, out: &mut String) {
        out.clear();
        self.append_status_json_into(out);
    }

    /// Serializes compact PCI passthrough bus diagnostic JSON.
    pub fn to_status_json(&self) -> String {
        let mut out = String::with_capacity(96 + self.funcs.len() * 192);
        self.append_status_json_into(&mut out);
        out
    }
}
