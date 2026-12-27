//! Capability-based native Ring-3 driver SDK contract, grant table, simulated fault-injectable
//! peripheral, and lifecycle/receipt registry (Track F Stage 4, extends #2).
//!
//! Drivers run as isolated Ring-3 `HeadlessProcess` workers and never receive raw physical
//! addresses, arbitrary I/O ports, or ambient kernel authority. Every device access passes through
//! a revocable kernel-issued [`GrantHandle`] validated against declared [`DriverCapability`] bounds.
//! Any PCI DMA capability strictly requires active IOMMU isolation.

#![forbid(unsafe_code)]

use alloc::{collections::BTreeMap, string::String, vec::Vec};

use crate::block_volume::crc32_ieee;
use crate::kernel_svm_smp_uefi_hotpath::{push_u64_dec, write_json_quoted_str_into};
use crate::tool_json_hotpath::write_hex32_lower_into;
use crate::worker::{EACCES, EINVAL, ENOENT, ENOSPC};

#[inline]
fn push_bool(out: &mut String, v: bool) {
    out.push_str(if v { "true" } else { "false" });
}

fn push_policy_error_debug_into(out: &mut String, err: &DriverPolicyError) {
    match *err {
        DriverPolicyError::InvalidName => out.push_str("InvalidName"),
        DriverPolicyError::UnsupportedAbi(abi) => {
            out.push_str("UnsupportedAbi(");
            push_u64_dec(out, abi);
            out.push(')');
        }
        DriverPolicyError::MissingHash => out.push_str("MissingHash"),
        DriverPolicyError::InvalidRollbackRevision => out.push_str("InvalidRollbackRevision"),
        DriverPolicyError::NoCapabilities => out.push_str("NoCapabilities"),
        DriverPolicyError::TooManyCapabilities => out.push_str("TooManyCapabilities"),
        DriverPolicyError::DuplicateCapability => out.push_str("DuplicateCapability"),
        DriverPolicyError::CapabilityDeviceMismatch => out.push_str("CapabilityDeviceMismatch"),
        DriverPolicyError::InvalidRegisterBounds => out.push_str("InvalidRegisterBounds"),
        DriverPolicyError::IommuRequiredForDma => out.push_str("IommuRequiredForDma"),
        DriverPolicyError::DmaBudgetExceeded => out.push_str("DmaBudgetExceeded"),
        DriverPolicyError::DmaBudgetMismatch => out.push_str("DmaBudgetMismatch"),
    }
}

fn manifest_rejected_err(err: &DriverPolicyError) -> String {
    let mut out = String::with_capacity(56);
    out.push_str("manifest policy rejected: ");
    push_policy_error_debug_into(&mut out, err);
    out
}

fn join_3(a: &str, b: &str, c: &str) -> String {
    let mut out = String::with_capacity(a.len() + b.len() + c.len());
    out.push_str(a);
    out.push_str(b);
    out.push_str(c);
    out
}

fn err_driver_not_installed(name: &str) -> String {
    join_3("driver '", name, "' is not installed")
}

/// Driver ABI version ("CRDR" v1.1).
pub const DRIVER_ABI_VERSION: u64 = 0x4352_4452_0001_0001;
/// Maximum DMA grant budget allowed for one isolated driver.
pub const MAX_DRIVER_DMA_BYTES: usize = 16 << 20;
/// Maximum concurrent capability grants per driver instance.
pub const MAX_DRIVER_GRANTS: usize = 16;
/// Maximum queued mediated HID reports per device queue.
pub const MAX_HID_QUEUE: usize = 64;
/// Fixed wire size of a serialized [`HidReport`] returned by `DRV_OP_HID_POLL`.
pub const HID_REPORT_WIRE_LEN: usize = 22;
/// Fixed wire size of a serialized [`GrantInfoEntry`] returned by `DRV_OP_INFO`.
pub const GRANT_INFO_WIRE_LEN: usize = 24;

/// `DRV_OP_INFO` capability kind discriminators.
pub const GRANT_KIND_SIM: u8 = 1;
pub const GRANT_KIND_USB_HID: u8 = 2;
pub const GRANT_KIND_PCI_DMA: u8 = 3;
pub const GRANT_KIND_IRQ: u8 = 4;
pub const GRANT_KIND_USB_INTERFACE: u8 = 5;
pub const GRANT_KIND_PCI_MMIO: u8 = 6;
pub const GRANT_KIND_PCI_IRQ: u8 = 7;

/// `GrantInfoEntry::flags` bitmask for [`DriverCapability::UsbInterface`].
pub const USB_FLAG_ALLOW_CONTROL: u8 = 1 << 0;
pub const USB_FLAG_ALLOW_BULK: u8 = 1 << 1;

/// `GrantInfoEntry::flags` bitmask for [`DriverCapability::PciMmio`].
pub const PCI_MMIO_FLAG_ALLOW_WRITE: u8 = 1 << 0;
/// Maximum BAR MMIO span exposed to one isolated PCI driver.
pub const MAX_DRIVER_MMIO_BYTES: usize = 16 << 20;
/// Fixed wire sizes and bounds for mediated PCI MMIO and IOMMU-isolated DMA operations.
pub const PCI_MMIO_REQ_WIRE_LEN: usize = 16;
pub const PCI_DMA_INFO_WIRE_LEN: usize = 24;
pub const PCI_DMA_BUF_HDR_LEN: usize = 8;
pub const MAX_PCI_DMA_COPY_LEN: usize = 4096;

/// Wire sizes and bounds for mediated generic USB interface operations (`DRV_OP_USB_*`).
pub const USB_MAX_CONTROL_LEN: usize = 1024;
pub const USB_MAX_BULK_LEN: usize = 4096;
pub const USB_CONTROL_HDR_LEN: usize = 16;
pub const USB_BULK_HDR_LEN: usize = 8;
pub const USB_IFACE_DESC_HDR_LEN: usize = 12;
pub const USB_EP_DESC_WIRE_LEN: usize = 6;
pub const USB_MAX_IFACE_EPS: usize = 8;
pub const USB_MAX_SYSCALL_TIMEOUT_MS: u32 = 25;

/// Persistent two-bank driver registry store paths and limits on the EFI System Partition.
///
/// Each bank uses a distinct 8.3 stem so `fat32::write_file_safe` on the inactive target bank can
/// never overwrite or back up over the active known-good generation.
pub const DRIVER_STORE_BANKS: [&str; 2] = ["/esp/CRANDRV0.DAT", "/esp/CRANDRV1.DAT"];
pub const DRIVER_STORE_MAGIC_V2: &[u8; 8] = b"CRNDRV02";
pub const DRIVER_STORE_MAGIC: &[u8; 8] = b"CRNDRV03";
pub const MAX_DRIVER_STORE_BYTES: usize = 256 * 1024;
pub const MAX_INSTALLED_DRIVERS: usize = 32;
pub const MAX_DRIVER_RECEIPTS: usize = 128;
pub const MAX_RECEIPT_ACTION_BYTES: usize = 64;
pub const MAX_RECEIPT_DETAIL_BYTES: usize = 512;
pub const MAX_RECEIPT_HISTORY_BYTES: usize = 64 * 1024;

fn utf8_prefix_len(s: &str, max_bytes: usize) -> usize {
    if s.len() <= max_bytes {
        return s.len();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    end
}

fn truncate_utf8_in_place(s: &mut String, max_bytes: usize) {
    let end = utf8_prefix_len(s, max_bytes);
    s.truncate(end);
}

/// Maximum number of standard PCI Base Address Registers per function (`BAR0..BAR5`).
pub const MAX_PCI_BARS: usize = 6;
/// Fixed wire size of a split virtqueue descriptor (`struct virtq_desc`, 16 bytes).
pub const VIRTQ_DESC_WIRE_LEN: usize = 16;
/// Fixed wire size of a split virtqueue used-ring element (`struct virtq_used_elem`, 8 bytes).
pub const VIRTQ_USED_ELEM_WIRE_LEN: usize = 8;
/// Fixed wire size of an Intel 82576 (`igb`) legacy TX / advanced 1-buffer RX descriptor.
pub const IGB_DESC_WIRE_LEN: usize = 16;

/// Encodes `bytes` as lowercase ASCII hex directly into caller scratch `out` without allocating.
/// Returns `Some(bytes.len() * 2)` on success or `None` if `out` is too small.
#[inline]
pub fn hex_encode_into(bytes: &[u8], out: &mut [u8]) -> Option<usize> {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let needed = bytes.len().checked_mul(2)?;
    let dst = out.get_mut(..needed)?;
    for (i, &b) in bytes.iter().enumerate() {
        dst[i * 2] = HEX[usize::from(b >> 4)];
        dst[i * 2 + 1] = HEX[usize::from(b & 0x0F)];
    }
    Some(needed)
}

const HEX_DECODE_LUT: [u8; 256] = {
    let mut t = [0xFFu8; 256];
    let mut b = b'0';
    while b <= b'9' {
        t[b as usize] = b - b'0';
        b += 1;
    }
    b = b'a';
    while b <= b'f' {
        t[b as usize] = b - b'a' + 10;
        b += 1;
    }
    b = b'A';
    while b <= b'F' {
        t[b as usize] = b - b'A' + 10;
        b += 1;
    }
    t
};

/// Decodes an even-length ASCII hex string directly into caller scratch `out` without allocating.
/// Returns `Some(written)` on success or `None` on odd length, non-hex byte, or overflow of `out`.
#[inline]
pub fn hex_decode_into(hex: &str, out: &mut [u8]) -> Option<usize> {
    let raw = hex.as_bytes();
    if !raw.len().is_multiple_of(2) {
        return None;
    }
    let byte_len = raw.len() / 2;
    let dst = out.get_mut(..byte_len)?;
    let (pairs, _) = raw.as_chunks::<2>();
    for (slot, &[hi, lo]) in dst.iter_mut().zip(pairs.iter()) {
        let h = HEX_DECODE_LUT[usize::from(hi)];
        let l = HEX_DECODE_LUT[usize::from(lo)];
        if (h | l) == 0xFF {
            return None;
        }
        *slot = (h << 4) | l;
    }
    Some(byte_len)
}

/// Truncates `s` to at most `max_bytes` bytes without splitting a multibyte UTF-8 scalar.
pub fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> String {
    let end = utf8_prefix_len(s, max_bytes);
    String::from(&s[..end])
}

/// Returns a strict FAT32 8.3 ASCII byte buffer (`<8HEX>.DRV`) derived from `elf_sha256` with
/// zero heap allocations.
pub fn driver_elf_filename_buf(elf_sha256: &[u8; 32]) -> [u8; 12] {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut buf = [0u8; 12];
    for (i, &byte) in elf_sha256[..4].iter().enumerate() {
        buf[i * 2] = HEX[usize::from(byte >> 4)];
        buf[i * 2 + 1] = HEX[usize::from(byte & 0x0F)];
    }
    buf[8..12].copy_from_slice(b".DRV");
    buf
}

/// Returns a strict FAT32 8.3 filename (`<8HEX>.DRV`) derived from `elf_sha256`.
/// Callers always verify the full 256-bit digest after reading the file back.
pub fn driver_elf_filename(elf_sha256: &[u8; 32]) -> String {
    let buf = driver_elf_filename_buf(elf_sha256);
    // All bytes are ASCII hex digits plus ".DRV".
    String::from(core::str::from_utf8(&buf).unwrap_or("00000000.DRV"))
}

/// Fixed 24-byte wire descriptor of one active capability grant returned by `DRV_OP_INFO`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GrantInfoEntry {
    pub handle: GrantHandle,
    pub kind: u8,
    pub flags: u8,
    pub param0: u16,
    pub param1: u16,
    pub param2: u64,
}

impl GrantInfoEntry {
    pub fn from_capability(handle: GrantHandle, cap: DriverCapability) -> Self {
        match cap {
            DriverCapability::SimDevice {
                device_id,
                max_regs,
                allow_write,
            } => Self {
                handle,
                kind: GRANT_KIND_SIM,
                flags: u8::from(allow_write),
                param0: max_regs,
                param1: 0,
                param2: u64::from(device_id),
            },
            DriverCapability::UsbHid {
                vendor_id,
                product_id,
                interface,
            } => Self {
                handle,
                kind: GRANT_KIND_USB_HID,
                flags: interface,
                param0: vendor_id,
                param1: product_id,
                param2: 0,
            },
            DriverCapability::PciDma {
                bus,
                dev,
                func,
                max_dma_bytes,
                iommu_required,
            } => Self {
                handle,
                kind: GRANT_KIND_PCI_DMA,
                flags: u8::from(iommu_required),
                param0: ((u16::from(bus)) << 8)
                    | (u16::from(dev & 0x1f) << 3)
                    | u16::from(func & 7),
                param1: 0,
                param2: max_dma_bytes as u64,
            },
            DriverCapability::IrqNotify { device_id } => Self {
                handle,
                kind: GRANT_KIND_IRQ,
                flags: 0,
                param0: 0,
                param1: 0,
                param2: u64::from(device_id),
            },
            DriverCapability::UsbInterface {
                vendor_id,
                product_id,
                interface,
                allow_control,
                allow_bulk,
            } => Self {
                handle,
                kind: GRANT_KIND_USB_INTERFACE,
                flags: (if allow_control {
                    USB_FLAG_ALLOW_CONTROL
                } else {
                    0
                }) | (if allow_bulk { USB_FLAG_ALLOW_BULK } else { 0 }),
                param0: vendor_id,
                param1: product_id,
                param2: u64::from(interface),
            },
            DriverCapability::PciMmio {
                bus,
                dev,
                func,
                bar_index,
                max_bytes,
                allow_write,
            } => Self {
                handle,
                kind: GRANT_KIND_PCI_MMIO,
                flags: if allow_write {
                    PCI_MMIO_FLAG_ALLOW_WRITE
                } else {
                    0
                },
                param0: ((u16::from(bus)) << 8)
                    | (u16::from(dev & 0x1f) << 3)
                    | u16::from(func & 7),
                param1: u16::from(bar_index),
                param2: max_bytes as u64,
            },
            DriverCapability::PciIrq { bus, dev, func } => Self {
                handle,
                kind: GRANT_KIND_PCI_IRQ,
                flags: 0,
                param0: ((u16::from(bus)) << 8)
                    | (u16::from(dev & 0x1f) << 3)
                    | u16::from(func & 7),
                param1: 0,
                param2: 0,
            },
        }
    }

    #[inline]
    pub fn encode(self) -> [u8; GRANT_INFO_WIRE_LEN] {
        let mut out = [0u8; GRANT_INFO_WIRE_LEN];
        out[0..8].copy_from_slice(&self.handle.0.to_le_bytes());
        out[8] = self.kind;
        out[9] = self.flags;
        out[10..12].copy_from_slice(&self.param0.to_le_bytes());
        out[12..14].copy_from_slice(&self.param1.to_le_bytes());
        out[16..24].copy_from_slice(&self.param2.to_le_bytes());
        out
    }

    #[inline]
    pub fn decode(raw: &[u8]) -> Option<Self> {
        let raw = raw.first_chunk::<GRANT_INFO_WIRE_LEN>()?;
        Some(Self {
            handle: GrantHandle(u64::from_le_bytes([
                raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
            ])),
            kind: raw[8],
            flags: raw[9],
            param0: u16::from_le_bytes([raw[10], raw[11]]),
            param1: u16::from_le_bytes([raw[12], raw[13]]),
            param2: u64::from_le_bytes([
                raw[16], raw[17], raw[18], raw[19], raw[20], raw[21], raw[22], raw[23],
            ]),
        })
    }
}

/// `INT 0x81` `SYS_DRV_OP` sub-operations (`rsi`).
pub const DRV_OP_INFO: u64 = 1;
pub const DRV_OP_REG_READ: u64 = 2;
pub const DRV_OP_REG_WRITE: u64 = 3;
pub const DRV_OP_IRQ_POLL: u64 = 4;
pub const DRV_OP_DMA_REQUEST: u64 = 5;
pub const DRV_OP_HID_POLL: u64 = 6;
pub const DRV_OP_USB_DESC: u64 = 7;
pub const DRV_OP_USB_CONTROL: u64 = 8;
pub const DRV_OP_USB_BULK_OUT: u64 = 9;
pub const DRV_OP_USB_BULK_IN: u64 = 10;
pub const DRV_OP_USB_RESET_EP: u64 = 11;
pub const DRV_OP_PCI_MMIO_READ: u64 = 12;
pub const DRV_OP_PCI_MMIO_WRITE: u64 = 13;
pub const DRV_OP_PCI_DMA_INFO: u64 = 14;
pub const DRV_OP_PCI_DMA_WRITE: u64 = 15;
pub const DRV_OP_PCI_DMA_READ: u64 = 16;
pub const DRV_OP_SVC_POLL_REQ: u64 = 17;
pub const DRV_OP_SVC_REPLY: u64 = 18;
pub const DRV_OP_PCI_CFG_READ: u64 = 19;

/// Simulated fault-injectable peripheral register map.
pub const SIM_VENDOR_ID: u32 = 0x4352_5349; // "CRSI"
pub const SIM_REG_COUNT: u16 = 16;
pub const SIM_REG_VENDOR: u16 = 0;
pub const SIM_REG_STATUS: u16 = 1;
pub const SIM_REG_CTRL: u16 = 2;
pub const SIM_REG_CMD: u16 = 3;
pub const SIM_REG_DATA0: u16 = 4;

pub const SIM_STATUS_READY: u32 = 1 << 0;
pub const SIM_STATUS_IRQ_PENDING: u32 = 1 << 1;
pub const SIM_STATUS_FAULTED: u32 = 1 << 2;
pub const SIM_STATUS_BUSY: u32 = 1 << 3;

pub const SIM_CTRL_RESET: u32 = 1;
pub const SIM_CTRL_ARM_IRQ: u32 = 2;
pub const SIM_CMD_XOR_MASK: u32 = 0xA5A5_5A5A;

/// Opaque kernel-issued capability handle carrying a slot index and non-zero generation tag.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GrantHandle(pub u64);

impl GrantHandle {
    pub const fn new(slot: u16, generation: u32) -> Self {
        Self(((generation as u64) << 16) | (slot as u64))
    }

    pub const fn slot(self) -> usize {
        (self.0 & 0xffff) as usize
    }

    pub const fn generation(self) -> u32 {
        (self.0 >> 16) as u32
    }
}

/// Hardware target matched by a native driver manifest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceMatch {
    Sim {
        device_id: u32,
    },
    UsbHid {
        vendor_id: u16,
        product_id: u16,
        interface: u8,
    },
    UsbInterface {
        vendor_id: u16,
        product_id: u16,
        interface: u8,
    },
    Pci {
        vendor_id: u16,
        device_id: u16,
    },
}

/// Explicit capability requested by a driver manifest and enforced by the kernel grant table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DriverCapability {
    SimDevice {
        device_id: u32,
        max_regs: u16,
        allow_write: bool,
    },
    UsbHid {
        vendor_id: u16,
        product_id: u16,
        interface: u8,
    },
    UsbInterface {
        vendor_id: u16,
        product_id: u16,
        interface: u8,
        allow_control: bool,
        allow_bulk: bool,
    },
    PciDma {
        bus: u8,
        dev: u8,
        func: u8,
        max_dma_bytes: usize,
        iommu_required: bool,
    },
    PciMmio {
        bus: u8,
        dev: u8,
        func: u8,
        bar_index: u8,
        max_bytes: usize,
        allow_write: bool,
    },
    PciIrq {
        bus: u8,
        dev: u8,
        func: u8,
    },
    IrqNotify {
        device_id: u32,
    },
}

/// Policy validation errors for [`DriverManifest::validate`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DriverPolicyError {
    InvalidName,
    UnsupportedAbi(u64),
    MissingHash,
    InvalidRollbackRevision,
    NoCapabilities,
    TooManyCapabilities,
    DuplicateCapability,
    CapabilityDeviceMismatch,
    InvalidRegisterBounds,
    IommuRequiredForDma,
    DmaBudgetExceeded,
    DmaBudgetMismatch,
}

/// Launch lifecycle mode declared by an installed Ring-3 driver manifest.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DriverLaunchMode {
    /// Runs once on boot as a lazy identity-verified hardware probe and exits.
    #[default]
    OneShot,
    /// Runs persistently as a supervised Ring-3 driver service daemon serving live IPC requests.
    Service,
}

impl DriverLaunchMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OneShot => "one_shot",
            Self::Service => "service",
        }
    }

    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "one_shot" => Some(Self::OneShot),
            "service" => Some(Self::Service),
            _ => None,
        }
    }
}

/// Declarative driver package metadata required before trial or installation.
///
/// `source_sha256` is `Some(digest)` when source provenance is pinned, and `None` when trialing or
/// installing an external/prebuilt binary whose source tree digest is unknown.
#[derive(Debug, PartialEq, Eq)]
pub struct DriverManifest {
    pub name: String,
    pub abi_version: u64,
    pub revision: u32,
    pub rollback_revision: Option<u32>,
    pub source_sha256: Option<[u8; 32]>,
    pub elf_sha256: [u8; 32],
    pub device: DeviceMatch,
    pub capabilities: Vec<DriverCapability>,
    pub dma_budget_bytes: usize,
    pub launch_mode: DriverLaunchMode,
}

impl Clone for DriverManifest {
    fn clone(&self) -> Self {
        Self {
            name: self.name.clone(),
            abi_version: self.abi_version,
            revision: self.revision,
            rollback_revision: self.rollback_revision,
            source_sha256: self.source_sha256,
            elf_sha256: self.elf_sha256,
            device: self.device,
            capabilities: self.capabilities.clone(),
            dma_budget_bytes: self.dma_budget_bytes,
            launch_mode: self.launch_mode,
        }
    }

    fn clone_from(&mut self, source: &Self) {
        self.name.clone_from(&source.name);
        self.abi_version = source.abi_version;
        self.revision = source.revision;
        self.rollback_revision = source.rollback_revision;
        self.source_sha256 = source.source_sha256;
        self.elf_sha256 = source.elf_sha256;
        self.device = source.device;
        self.capabilities.clone_from(&source.capabilities);
        self.dma_budget_bytes = source.dma_budget_bytes;
        self.launch_mode = source.launch_mode;
    }
}

impl DriverManifest {
    /// Validates structural manifest invariants independent of live IOMMU hardware state.
    pub fn validate_structural(&self) -> Result<(), DriverPolicyError> {
        validate_manifest_structural_parts(&ManifestParts {
            name: &self.name,
            abi_version: self.abi_version,
            revision: self.revision,
            rollback_revision: self.rollback_revision,
            source_sha256: self.source_sha256,
            elf_sha256: self.elf_sha256,
            device: self.device,
            capabilities: &self.capabilities,
            dma_budget_bytes: self.dma_budget_bytes,
        })
    }

    /// Validates manifest invariants and enforces mandatory IOMMU isolation before any PCI DMA or
    /// PCI MSI grant (MSI requires `PCI_CMD_BUS_MASTER` and must never enable without IOMMU).
    pub fn validate(&self, iommu_available: bool) -> Result<(), DriverPolicyError> {
        self.validate_structural()?;
        let requires_iommu = self.dma_budget_bytes > 0
            || self.capabilities.iter().any(|c| {
                matches!(
                    c,
                    DriverCapability::PciDma { .. } | DriverCapability::PciIrq { .. }
                )
            });
        if requires_iommu && !iommu_available {
            return Err(DriverPolicyError::IommuRequiredForDma);
        }
        Ok(())
    }
}

/// Fault injection mode for deterministic testing of [`SimDevice`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SimFaultMode {
    #[default]
    None,
    BusyTimeout,
    CorruptStatus,
    Disconnected,
}

/// Deterministic simulated peripheral used to validate Ring-3 driver isolation and recovery.
#[derive(Clone, Debug)]
pub struct SimDevice {
    pub device_id: u32,
    regs: [u32; SIM_REG_COUNT as usize],
    irq_armed: bool,
    irq_pending: bool,
    fault_mode: SimFaultMode,
    pub resets: u64,
    pub reads: u64,
    pub writes: u64,
}

impl SimDevice {
    pub fn new(device_id: u32) -> Self {
        let mut dev = Self {
            device_id,
            regs: [0; SIM_REG_COUNT as usize],
            irq_armed: false,
            irq_pending: false,
            fault_mode: SimFaultMode::None,
            resets: 0,
            reads: 0,
            writes: 0,
        };
        dev.init_regs();
        dev
    }

    fn init_regs(&mut self) {
        self.regs.fill(0);
        self.regs[SIM_REG_VENDOR as usize] = SIM_VENDOR_ID;
        self.regs[SIM_REG_STATUS as usize] = SIM_STATUS_READY;
        self.irq_armed = false;
        self.irq_pending = false;
    }

    pub fn inject_fault(&mut self, mode: SimFaultMode) {
        self.fault_mode = mode;
        match mode {
            SimFaultMode::None => {
                self.regs[SIM_REG_STATUS as usize] = SIM_STATUS_READY;
            }
            SimFaultMode::BusyTimeout => {
                self.regs[SIM_REG_STATUS as usize] = SIM_STATUS_BUSY;
            }
            SimFaultMode::CorruptStatus => {
                self.regs[SIM_REG_STATUS as usize] = SIM_STATUS_FAULTED | 0xDEAD_0000;
            }
            SimFaultMode::Disconnected => {
                self.regs[SIM_REG_STATUS as usize] = 0;
            }
        }
    }

    pub fn fault_mode(&self) -> SimFaultMode {
        self.fault_mode
    }

    /// Resets the device back to clean operational state (called by kernel during fault recovery).
    pub fn reset(&mut self) {
        self.fault_mode = SimFaultMode::None;
        self.init_regs();
        self.resets += 1;
    }

    pub fn read_reg(&mut self, reg: u16) -> Result<u32, i64> {
        if reg >= SIM_REG_COUNT {
            return Err(EINVAL);
        }
        if self.fault_mode == SimFaultMode::Disconnected {
            return Err(ENOENT);
        }
        self.reads += 1;
        if reg == SIM_REG_STATUS {
            let mut st = self.regs[SIM_REG_STATUS as usize];
            if self.irq_pending {
                st |= SIM_STATUS_IRQ_PENDING;
            }
            return Ok(st);
        }
        Ok(self.regs[reg as usize])
    }

    pub fn write_reg(&mut self, reg: u16, value: u32) -> Result<(), i64> {
        if reg >= SIM_REG_COUNT || reg == SIM_REG_VENDOR || reg == SIM_REG_STATUS {
            return Err(EACCES);
        }
        if self.fault_mode == SimFaultMode::Disconnected {
            return Err(ENOENT);
        }
        self.writes += 1;
        match reg {
            SIM_REG_CTRL => {
                if (value & SIM_CTRL_RESET) != 0 {
                    self.init_regs();
                    self.resets += 1;
                }
                if (value & SIM_CTRL_ARM_IRQ) != 0 {
                    self.irq_armed = true;
                }
                self.regs[SIM_REG_CTRL as usize] = value;
            }
            SIM_REG_CMD => {
                self.regs[SIM_REG_CMD as usize] = value;
                if self.fault_mode == SimFaultMode::None {
                    self.regs[SIM_REG_DATA0 as usize] = value ^ SIM_CMD_XOR_MASK;
                    if self.irq_armed {
                        self.irq_pending = true;
                    }
                }
            }
            _ => {
                self.regs[reg as usize] = value;
            }
        }
        Ok(())
    }

    pub fn poll_irq(&mut self) -> bool {
        let was = self.irq_pending;
        self.irq_pending = false;
        was
    }
}

/// Fixed-size inline mediated USB HID input report delivered from kernel xHCI without exposing
/// raw controller MMIO or DMA rings to Ring-3 drivers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HidReport {
    pub vendor_id: u16,
    pub product_id: u16,
    pub interface: u8,
    pub len: u8,
    pub bytes: [u8; 16],
}

impl HidReport {
    const EMPTY: Self = Self {
        vendor_id: 0,
        product_id: 0,
        interface: 0,
        len: 0,
        bytes: [0u8; 16],
    };

    #[inline]
    pub fn new(vendor_id: u16, product_id: u16, interface: u8, payload: &[u8]) -> Self {
        let mut bytes = [0u8; 16];
        let n = payload.len().min(bytes.len());
        bytes[..n].copy_from_slice(&payload[..n]);
        Self {
            vendor_id,
            product_id,
            interface,
            len: n as u8,
            bytes,
        }
    }

    /// Serializes into a compact 22-byte little-endian wire packet for `DRV_OP_HID_POLL`.
    #[inline]
    pub fn encode(&self) -> [u8; HID_REPORT_WIRE_LEN] {
        let mut out = [0u8; HID_REPORT_WIRE_LEN];
        out[0..2].copy_from_slice(&self.vendor_id.to_le_bytes());
        out[2..4].copy_from_slice(&self.product_id.to_le_bytes());
        out[4] = self.interface;
        out[5] = self.len;
        out[6..22].copy_from_slice(&self.bytes);
        out
    }

    /// Decodes a 22-byte little-endian wire packet produced by [`Self::encode`].
    #[inline]
    pub fn decode(raw: &[u8]) -> Option<Self> {
        let raw = raw.first_chunk::<HID_REPORT_WIRE_LEN>()?;
        let len = raw[5];
        if usize::from(len) > 16 {
            return None;
        }
        let mut bytes = [0u8; 16];
        bytes.copy_from_slice(&raw[6..22]);
        Some(Self {
            vendor_id: u16::from_le_bytes([raw[0], raw[1]]),
            product_id: u16::from_le_bytes([raw[2], raw[3]]),
            interface: raw[4],
            len,
            bytes,
        })
    }
}

#[inline]
const fn hid_report_matches(r: &HidReport, vendor_id: u16, product_id: u16, interface: u8) -> bool {
    (vendor_id == 0 || r.vendor_id == vendor_id)
        && (product_id == 0 || r.product_id == product_id)
        && r.interface == interface
}

/// Bounded inline ring of mediated USB HID reports buffered by the kernel xHCI driver.
#[derive(Clone, Debug)]
pub struct HidQueue {
    reports: [HidReport; MAX_HID_QUEUE],
    head: usize,
    len: usize,
    pub dropped: u64,
}

impl Default for HidQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl HidQueue {
    pub const fn new() -> Self {
        Self {
            reports: [HidReport::EMPTY; MAX_HID_QUEUE],
            head: 0,
            len: 0,
            dropped: 0,
        }
    }

    #[inline]
    pub fn push(&mut self, report: HidReport) {
        if self.len >= MAX_HID_QUEUE {
            self.head = (self.head + 1) & (MAX_HID_QUEUE - 1);
            self.len -= 1;
            self.dropped += 1;
        }
        let tail = (self.head + self.len) & (MAX_HID_QUEUE - 1);
        self.reports[tail] = report;
        self.len += 1;
    }

    /// Peeks the oldest report matching the granted `(vendor_id, product_id, interface)` without
    /// removing it from the queue.
    #[inline]
    pub fn peek_matching(
        &self,
        vendor_id: u16,
        product_id: u16,
        interface: u8,
    ) -> Option<HidReport> {
        for i in 0..self.len {
            let r = &self.reports[(self.head + i) & (MAX_HID_QUEUE - 1)];
            if hid_report_matches(r, vendor_id, product_id, interface) {
                return Some(*r);
            }
        }
        None
    }

    /// Pops the oldest report matching the granted `(vendor_id, product_id, interface)`.
    /// `0` in `vendor_id` or `product_id` acts as a wildcard only when explicitly granted.
    #[inline]
    pub fn pop_matching(
        &mut self,
        vendor_id: u16,
        product_id: u16,
        interface: u8,
    ) -> Option<HidReport> {
        let mut found = None;
        for i in 0..self.len {
            let idx = (self.head + i) & (MAX_HID_QUEUE - 1);
            if hid_report_matches(&self.reports[idx], vendor_id, product_id, interface) {
                found = Some(i);
                break;
            }
        }
        let pos = found?;
        let out = self.reports[(self.head + pos) & (MAX_HID_QUEUE - 1)];
        if pos == 0 {
            self.head = (self.head + 1) & (MAX_HID_QUEUE - 1);
        } else {
            for j in pos..(self.len - 1) {
                let dst = (self.head + j) & (MAX_HID_QUEUE - 1);
                let src = (self.head + j + 1) & (MAX_HID_QUEUE - 1);
                self.reports[dst] = self.reports[src];
            }
        }
        self.len -= 1;
        Some(out)
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Endpoint descriptor summary returned inside [`UsbInterfaceDesc`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UsbEndpointDesc {
    pub ep_addr: u8,
    pub attrs: u8,
    pub mps: u16,
    pub burst: u8,
    pub interval: u8,
}

impl UsbEndpointDesc {
    pub const fn is_bulk(self) -> bool {
        (self.attrs & 0x03) == 2
    }

    pub const fn is_in(self) -> bool {
        (self.ep_addr & 0x80) != 0
    }

    #[inline]
    pub fn encode(self) -> [u8; USB_EP_DESC_WIRE_LEN] {
        let mut out = [0u8; USB_EP_DESC_WIRE_LEN];
        out[0] = self.ep_addr;
        out[1] = self.attrs;
        out[2..4].copy_from_slice(&self.mps.to_le_bytes());
        out[4] = self.burst;
        out[5] = self.interval;
        out
    }

    #[inline]
    pub fn decode(raw: &[u8]) -> Option<Self> {
        let raw = raw.first_chunk::<USB_EP_DESC_WIRE_LEN>()?;
        Some(Self {
            ep_addr: raw[0],
            attrs: raw[1],
            mps: u16::from_le_bytes([raw[2], raw[3]]),
            burst: raw[4],
            interval: raw[5],
        })
    }
}

/// Mediated USB interface descriptor returned by `DRV_OP_USB_DESC` so Ring-3 drivers discover
/// endpoints dynamically without hardcoded addresses or direct xHCI access.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UsbInterfaceDesc {
    pub vendor_id: u16,
    pub product_id: u16,
    pub interface: u8,
    pub class: u8,
    pub subclass: u8,
    pub protocol: u8,
    pub speed: u8,
    pub device_interface_count: u8,
    pub endpoints: Vec<UsbEndpointDesc>,
}

impl UsbInterfaceDesc {
    /// Encodes the interface descriptor directly into caller scratch slice `out` without allocating.
    #[inline]
    pub fn encode_into(&self, out: &mut [u8]) -> Option<usize> {
        let ep_count = self.endpoints.len().min(USB_MAX_IFACE_EPS);
        let needed = USB_IFACE_DESC_HDR_LEN + ep_count * USB_EP_DESC_WIRE_LEN;
        let dst = out.get_mut(..needed)?;
        dst[0..2].copy_from_slice(&self.vendor_id.to_le_bytes());
        dst[2..4].copy_from_slice(&self.product_id.to_le_bytes());
        dst[4] = self.interface;
        dst[5] = self.class;
        dst[6] = self.subclass;
        dst[7] = self.protocol;
        dst[8] = self.speed;
        dst[9] = self.device_interface_count;
        dst[10] = ep_count as u8;
        dst[11] = 0;
        let (chunks, _) = dst[USB_IFACE_DESC_HDR_LEN..].as_chunks_mut::<USB_EP_DESC_WIRE_LEN>();
        for (ep, chunk) in self.endpoints[..ep_count].iter().zip(chunks.iter_mut()) {
            *chunk = ep.encode();
        }
        Some(needed)
    }

    pub fn encode(&self) -> Vec<u8> {
        let ep_count = self.endpoints.len().min(USB_MAX_IFACE_EPS);
        let total = USB_IFACE_DESC_HDR_LEN + ep_count * USB_EP_DESC_WIRE_LEN;
        let mut out = alloc::vec![0u8; total];
        let _ = self.encode_into(&mut out);
        out
    }

    /// Decodes `raw` USB interface descriptor bytes directly into `self`, reusing
    /// `self.endpoints` capacity with zero heap allocations in steady state.
    #[inline]
    pub fn decode_into(&mut self, raw: &[u8]) -> Option<()> {
        if raw.len() < USB_IFACE_DESC_HDR_LEN || raw[11] != 0 {
            return None;
        }
        let ep_count = usize::from(raw[10]);
        if ep_count > USB_MAX_IFACE_EPS {
            return None;
        }
        let expected_len = USB_IFACE_DESC_HDR_LEN + ep_count * USB_EP_DESC_WIRE_LEN;
        if raw.len() != expected_len {
            return None;
        }
        self.endpoints.clear();
        if self.endpoints.capacity() < ep_count {
            self.endpoints.reserve(ep_count - self.endpoints.capacity());
        }
        for chunk in raw[USB_IFACE_DESC_HDR_LEN..]
            .as_chunks::<USB_EP_DESC_WIRE_LEN>()
            .0
        {
            self.endpoints.push(UsbEndpointDesc::decode(chunk)?);
        }
        self.vendor_id = u16::from_le_bytes([raw[0], raw[1]]);
        self.product_id = u16::from_le_bytes([raw[2], raw[3]]);
        self.interface = raw[4];
        self.class = raw[5];
        self.subclass = raw[6];
        self.protocol = raw[7];
        self.speed = raw[8];
        self.device_interface_count = raw[9];
        Some(())
    }

    #[inline]
    pub fn decode(raw: &[u8]) -> Option<Self> {
        let mut out = Self {
            vendor_id: 0,
            product_id: 0,
            interface: 0,
            class: 0,
            subclass: 0,
            protocol: 0,
            speed: 0,
            device_interface_count: 0,
            endpoints: Vec::new(),
        };
        out.decode_into(raw)?;
        Some(out)
    }
}

/// 16-byte wire header for `DRV_OP_USB_CONTROL`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UsbControlReqHeader {
    pub setup: [u8; 8],
    pub timeout_ms: u32,
}

impl UsbControlReqHeader {
    pub const fn new(
        bm_request_type: u8,
        b_request: u8,
        w_value: u16,
        w_index: u16,
        w_length: u16,
        timeout_ms: u32,
    ) -> Self {
        let val = w_value.to_le_bytes();
        let idx = w_index.to_le_bytes();
        let len = w_length.to_le_bytes();
        Self {
            setup: [
                bm_request_type,
                b_request,
                val[0],
                val[1],
                idx[0],
                idx[1],
                len[0],
                len[1],
            ],
            timeout_ms,
        }
    }

    pub const fn dir_in(self) -> bool {
        (self.setup[0] & 0x80) != 0
    }

    pub const fn w_length(self) -> u16 {
        u16::from_le_bytes([self.setup[6], self.setup[7]])
    }

    #[inline]
    pub fn encode(self) -> [u8; USB_CONTROL_HDR_LEN] {
        let mut out = [0u8; USB_CONTROL_HDR_LEN];
        out[0..8].copy_from_slice(&self.setup);
        out[8..12].copy_from_slice(&self.timeout_ms.to_le_bytes());
        out
    }

    #[inline]
    pub fn decode(raw: &[u8]) -> Option<Self> {
        let raw = raw.first_chunk::<USB_CONTROL_HDR_LEN>()?;
        if raw[12..16] != [0, 0, 0, 0] {
            return None;
        }
        let mut setup = [0u8; 8];
        setup.copy_from_slice(&raw[0..8]);
        let timeout_ms = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
        Some(Self { setup, timeout_ms })
    }
}

/// 8-byte wire header for `DRV_OP_USB_BULK_OUT` and `DRV_OP_USB_BULK_IN`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UsbBulkReqHeader {
    pub ep_addr: u8,
    pub timeout_ms: u32,
}

impl UsbBulkReqHeader {
    #[inline]
    pub fn encode(self) -> [u8; USB_BULK_HDR_LEN] {
        let mut out = [0u8; USB_BULK_HDR_LEN];
        out[0] = self.ep_addr;
        out[4..8].copy_from_slice(&self.timeout_ms.to_le_bytes());
        out
    }

    #[inline]
    pub fn decode(raw: &[u8]) -> Option<Self> {
        let raw = raw.first_chunk::<USB_BULK_HDR_LEN>()?;
        if raw[1..4] != [0, 0, 0] {
            return None;
        }
        let timeout_ms = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
        Some(Self {
            ep_addr: raw[0],
            timeout_ms,
        })
    }
}

/// Validated USB control setup packet cleared by [`validate_usb_control_setup`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValidatedUsbControl {
    pub dir_in: bool,
    pub w_length: usize,
    pub setup_u64: u64,
}

/// Validates a Ring-3 USB EP0 `SETUP` packet against the driver's granted interface scope.
///
/// Always denies state-mutating standard requests (`SET_ADDRESS`, `SET_CONFIGURATION`,
/// `SET_FEATURE`, `CLEAR_FEATURE`, `SET_INTERFACE`, `SET_DESCRIPTOR`), cross-interface or
/// cross-endpoint requests, reserved request types, and device-scoped vendor requests on
/// multi-interface devices.
pub fn validate_usb_control_setup(
    setup: [u8; 8],
    granted_iface: u8,
    iface_endpoints: &[u8],
    device_iface_count: u8,
) -> Result<ValidatedUsbControl, i64> {
    let bm_req = setup[0];
    let b_req = setup[1];
    let w_idx = u16::from_le_bytes([setup[4], setup[5]]);
    let w_len = usize::from(u16::from_le_bytes([setup[6], setup[7]]));
    if w_len > USB_MAX_CONTROL_LEN {
        return Err(EINVAL);
    }
    let dir_in = (bm_req & 0x80) != 0;
    let req_type = (bm_req >> 5) & 0x03;
    let recipient = bm_req & 0x1F;
    let allowed = match (req_type, recipient) {
        // Standard Device: read-only GET_DESCRIPTOR only.
        (0, 0) => dir_in && b_req == 6,
        // Standard Interface: read-only GET_STATUS / GET_DESCRIPTOR / GET_INTERFACE for granted iface.
        (0, 1) => dir_in && matches!(b_req, 0 | 6 | 10) && w_idx == u16::from(granted_iface),
        // Standard Endpoint: read-only GET_STATUS for an endpoint owned by the granted iface.
        (0, 2) => {
            dir_in
                && b_req == 0
                && (w_idx >> 8) == 0
                && iface_endpoints.contains(&((w_idx & 0xFF) as u8))
        }
        // Class / Vendor Interface: low byte of wIndex must target the granted interface.
        (1 | 2, 1) => (w_idx & 0xFF) as u8 == granted_iface,
        // Class / Vendor Endpoint: low byte of wIndex must target an owned endpoint.
        (1 | 2, 2) => iface_endpoints.contains(&((w_idx & 0xFF) as u8)),
        // Vendor Device (e.g. FTDI SIO_RESET / SIO_SET_BAUD_RATE): allowed ONLY on exclusive
        // single-interface unclaimed devices so no sibling interface can be affected.
        (2, 0) => device_iface_count == 1,
        _ => false,
    };
    if !allowed {
        return Err(EACCES);
    }
    Ok(ValidatedUsbControl {
        dir_in,
        w_length: w_len,
        setup_u64: u64::from_le_bytes(setup),
    })
}

/// 16-byte wire request/response for `DRV_OP_PCI_MMIO_READ` and `DRV_OP_PCI_MMIO_WRITE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciMmioReq {
    pub offset: u32,
    pub width: u8,
    pub value: u64,
}

impl PciMmioReq {
    pub const fn valid_width(width: u8) -> bool {
        matches!(width, 1 | 2 | 4 | 8)
    }

    pub const fn valid_bounds(self, max_bytes: usize) -> bool {
        if !Self::valid_width(self.width) {
            return false;
        }
        let off = self.offset as usize;
        let w = self.width as usize;
        if !off.is_multiple_of(w) {
            return false;
        }
        match off.checked_add(w) {
            Some(end) => end <= max_bytes,
            None => false,
        }
    }

    #[inline]
    pub fn encode(self) -> [u8; PCI_MMIO_REQ_WIRE_LEN] {
        let mut out = [0u8; PCI_MMIO_REQ_WIRE_LEN];
        out[0..4].copy_from_slice(&self.offset.to_le_bytes());
        out[4] = self.width;
        out[8..16].copy_from_slice(&self.value.to_le_bytes());
        out
    }

    #[inline]
    pub fn decode(raw: &[u8]) -> Option<Self> {
        let raw = raw.first_chunk::<PCI_MMIO_REQ_WIRE_LEN>()?;
        if raw[5..8] != [0, 0, 0] {
            return None;
        }
        Some(Self {
            offset: u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
            width: raw[4],
            value: u64::from_le_bytes([
                raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
            ]),
        })
    }
}

/// 24-byte IOMMU DMA aperture descriptor returned by `DRV_OP_PCI_DMA_INFO`.
/// Exposes ONLY the device-visible IOVA base and mapped size; never leaks host physical addresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciDmaInfo {
    pub iova_base: u64,
    pub mapped_bytes: u64,
    pub bdf_devid: u16,
    pub flags: u16,
}

impl PciDmaInfo {
    #[inline]
    pub fn encode(self) -> [u8; PCI_DMA_INFO_WIRE_LEN] {
        let mut out = [0u8; PCI_DMA_INFO_WIRE_LEN];
        out[0..8].copy_from_slice(&self.iova_base.to_le_bytes());
        out[8..16].copy_from_slice(&self.mapped_bytes.to_le_bytes());
        out[16..18].copy_from_slice(&self.bdf_devid.to_le_bytes());
        out[18..20].copy_from_slice(&self.flags.to_le_bytes());
        out
    }

    #[inline]
    pub fn decode(raw: &[u8]) -> Option<Self> {
        let raw = raw.first_chunk::<PCI_DMA_INFO_WIRE_LEN>()?;
        if raw[20..24] != [0, 0, 0, 0] {
            return None;
        }
        Some(Self {
            iova_base: u64::from_le_bytes([
                raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
            ]),
            mapped_bytes: u64::from_le_bytes([
                raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
            ]),
            bdf_devid: u16::from_le_bytes([raw[16], raw[17]]),
            flags: u16::from_le_bytes([raw[18], raw[19]]),
        })
    }
}

/// 8-byte wire header for `DRV_OP_PCI_DMA_WRITE` and `DRV_OP_PCI_DMA_READ`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciDmaBufHeader {
    pub offset: u32,
    pub len: u32,
}

impl PciDmaBufHeader {
    #[inline]
    pub fn encode(self) -> [u8; PCI_DMA_BUF_HDR_LEN] {
        let mut out = [0u8; PCI_DMA_BUF_HDR_LEN];
        out[0..4].copy_from_slice(&self.offset.to_le_bytes());
        out[4..8].copy_from_slice(&self.len.to_le_bytes());
        out
    }

    #[inline]
    pub fn decode(raw: &[u8]) -> Option<Self> {
        let raw = raw.first_chunk::<PCI_DMA_BUF_HDR_LEN>()?;
        Some(Self {
            offset: u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
            len: u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
        })
    }

    /// Encodes a `DRV_OP_PCI_DMA_WRITE` request frame (header + payload) directly into caller
    /// scratch `out` without allocating.
    #[inline]
    pub fn encode_write_frame_into(offset: u32, payload: &[u8], out: &mut [u8]) -> Option<usize> {
        if payload.is_empty() || payload.len() > MAX_PCI_DMA_COPY_LEN {
            return None;
        }
        let total = PCI_DMA_BUF_HDR_LEN.checked_add(payload.len())?;
        let dst = out.get_mut(..total)?;
        let hdr = Self {
            offset,
            len: payload.len() as u32,
        };
        dst[..PCI_DMA_BUF_HDR_LEN].copy_from_slice(&hdr.encode());
        dst[PCI_DMA_BUF_HDR_LEN..].copy_from_slice(payload);
        Some(total)
    }

    /// Validates a `DRV_OP_PCI_DMA_WRITE` or `DRV_OP_PCI_DMA_READ` request length and wire header,
    /// returning `(dma_offset, payload_len)` or `None` if malformed or out of copy bounds.
    #[inline]
    pub fn validate_copy_request(req_len: usize, hdr_raw: &[u8]) -> Option<(usize, usize)> {
        if req_len <= PCI_DMA_BUF_HDR_LEN || req_len > PCI_DMA_BUF_HDR_LEN + MAX_PCI_DMA_COPY_LEN {
            return None;
        }
        let hdr = Self::decode(hdr_raw)?;
        let payload_len = req_len - PCI_DMA_BUF_HDR_LEN;
        if usize::try_from(hdr.len) != Ok(payload_len) {
            return None;
        }
        Some((hdr.offset as usize, payload_len))
    }
}

/// One kernel-mapped PCI BAR slot stored inline inside [`PciBarTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MappedPciBarEntry {
    /// PCI BAR index (`0..6`).
    pub bar_index: u8,
    /// Kernel-owned physical base address of the mapped BAR aperture.
    pub phys_base: u64,
    /// Effective accessible byte length (`min(bar_size, granted_max_bytes)`).
    pub effective_len: usize,
    /// Whether Ring-3 MMIO writes are permitted on this BAR.
    pub allow_write: bool,
}

/// Fixed 6-slot inline PCI BAR lookup table providing O(1) MMIO dispatch with zero heap
/// allocations per driver binding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PciBarTable {
    slots: [Option<MappedPciBarEntry>; MAX_PCI_BARS],
}

impl PciBarTable {
    /// Creates an empty inline BAR table.
    pub const fn new() -> Self {
        Self {
            slots: [None; MAX_PCI_BARS],
        }
    }

    /// Inserts a validated BAR mapping at its direct slot index (`0..6`).
    /// Returns `false` if `entry.bar_index >= 6` or the slot is already populated.
    #[inline]
    pub fn insert(&mut self, entry: MappedPciBarEntry) -> bool {
        let idx = usize::from(entry.bar_index);
        if idx >= MAX_PCI_BARS || self.slots[idx].is_some() {
            return false;
        }
        self.slots[idx] = Some(entry);
        true
    }

    /// O(1) lookup of BAR `bar_index`.
    #[inline]
    pub const fn get(&self, bar_index: u8) -> Option<MappedPciBarEntry> {
        let idx = bar_index as usize;
        if idx >= MAX_PCI_BARS {
            return None;
        }
        self.slots[idx]
    }

    /// Validates an MMIO read or write against BAR `bar_index`, returning the checked physical
    /// address (`phys_base + offset`) or `Err(EACCES)` on any missing, read-only, misaligned,
    /// or out-of-bounds access.
    #[inline]
    pub fn validate_mmio(
        &self,
        bar_index: u8,
        req: PciMmioReq,
        is_write: bool,
    ) -> Result<u64, i64> {
        let Some(bar) = self.get(bar_index) else {
            return Err(EACCES);
        };
        if (is_write && !bar.allow_write) || !req.valid_bounds(bar.effective_len) {
            return Err(EACCES);
        }
        bar.phys_base
            .checked_add(u64::from(req.offset))
            .ok_or(EACCES)
    }

    /// Returns the number of populated BAR slots.
    #[inline]
    pub fn len(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    /// Returns `true` when no BARs are mapped.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Discovered Modern VirtIO 1.0 PCI capability offsets within a single granted BAR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VirtioPciLayout {
    /// Byte offset of `virtio_pci_common_cfg` inside the granted BAR.
    pub common_off: u32,
    /// Byte offset of `virtio_pci_notify_cap` doorbell area inside the granted BAR.
    pub notify_off: u32,
    /// Byte length of the doorbell area declared by `virtio_pci_notify_cap`.
    pub notify_len: u32,
    /// Queue doorbell stride multiplier (`notify_off_multiplier`).
    pub notify_mul: u32,
    /// Byte offset of device-specific configuration inside the granted BAR.
    pub device_off: u32,
}

/// Failure modes returned by [`VirtioPciLayout::discover`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VirtioPciCapError<E> {
    /// Underlying PCI config read callback failed.
    CfgRead(E),
    /// Vendor/device ID did not match `0x1AF4:expected_device_id`.
    UnexpectedPciId { vendor: u16, device: u16 },
    /// PCI Status Register Capabilities List bit (`bit 4`, word bit 20) is clear.
    MissingCapabilitiesList,
    /// Capability pointer was misaligned, out of `0x40..=0xF0`, or formed a cycle.
    MalformedCapList,
    /// One or more required Modern VirtIO 1.0 capabilities (`common`, `notify`, `isr`, `device`)
    /// were missing or out of bounds of the granted BAR.
    IncompleteCapabilities,
}

impl VirtioPciLayout {
    /// Walks a device's PCI configuration space capability list using `cfg_read32` and extracts
    /// validated Modern VirtIO 1.0 capability offsets strictly bounded within `granted_bar` and
    /// `granted_len`. Uses a `u64` visited bitmask for O(1) cycle detection with zero allocations.
    pub fn discover<E>(
        granted_bar: u8,
        granted_len: u64,
        expected_device_id: u16,
        min_device_cfg_len: u32,
        mut cfg_read32: impl FnMut(u32) -> Result<u32, E>,
    ) -> Result<Self, VirtioPciCapError<E>> {
        const PCI_CAP_ID_VNDR: u8 = 0x09;
        const VIRTIO_PCI_CAP_COMMON_CFG: u8 = 1;
        const VIRTIO_PCI_CAP_NOTIFY_CFG: u8 = 2;
        const VIRTIO_PCI_CAP_ISR_CFG: u8 = 3;
        const VIRTIO_PCI_CAP_DEVICE_CFG: u8 = 4;

        let id = cfg_read32(0x00).map_err(VirtioPciCapError::CfgRead)?;
        let vendor = (id & 0xFFFF) as u16;
        let device = ((id >> 16) & 0xFFFF) as u16;
        if vendor != 0x1AF4 || device != expected_device_id {
            return Err(VirtioPciCapError::UnexpectedPciId { vendor, device });
        }
        let cmd_st = cfg_read32(0x04).map_err(VirtioPciCapError::CfgRead)?;
        if (cmd_st & (1 << 20)) == 0 {
            return Err(VirtioPciCapError::MissingCapabilitiesList);
        }
        let mut ptr = cfg_read32(0x34).map_err(VirtioPciCapError::CfgRead)? & 0xFC;
        let mut visited_mask: u64 = 0;

        let mut common_off = None;
        let mut notify_cfg = None;
        let mut isr_seen = false;
        let mut device_off = None;

        for _ in 0..48 {
            if ptr == 0 {
                break;
            }
            if !(0x40..=0xF0).contains(&ptr) || (ptr & 3) != 0 {
                return Err(VirtioPciCapError::MalformedCapList);
            }
            let bit = 1u64 << (ptr >> 2);
            if (visited_mask & bit) != 0 {
                return Err(VirtioPciCapError::MalformedCapList);
            }
            visited_mask |= bit;

            let w0 = cfg_read32(ptr).map_err(VirtioPciCapError::CfgRead)?;
            let cap_id = (w0 & 0xFF) as u8;
            let next = (w0 >> 8) & 0xFC;
            let cap_len = ((w0 >> 16) & 0xFF) as u8;
            let cfg_type = ((w0 >> 24) & 0xFF) as u8;

            if cap_id == PCI_CAP_ID_VNDR && cap_len >= 16 && ptr + 16 <= 256 {
                let bar = (cfg_read32(ptr + 4).map_err(VirtioPciCapError::CfgRead)? & 0xFF) as u8;
                let off = cfg_read32(ptr + 8).map_err(VirtioPciCapError::CfgRead)?;
                let len = cfg_read32(ptr + 12).map_err(VirtioPciCapError::CfgRead)?;
                if bar == granted_bar
                    && u64::from(off)
                        .checked_add(u64::from(len))
                        .is_some_and(|end| end <= granted_len)
                {
                    match cfg_type {
                        VIRTIO_PCI_CAP_COMMON_CFG if len >= 56 => common_off = Some(off),
                        VIRTIO_PCI_CAP_NOTIFY_CFG
                            if cap_len >= 20 && ptr + 20 <= 256 && len >= 2 =>
                        {
                            let mul = cfg_read32(ptr + 16).map_err(VirtioPciCapError::CfgRead)?;
                            notify_cfg = Some((off, len, mul));
                        }
                        VIRTIO_PCI_CAP_ISR_CFG if len >= 1 => isr_seen = true,
                        VIRTIO_PCI_CAP_DEVICE_CFG if len >= min_device_cfg_len => {
                            device_off = Some(off);
                        }
                        _ => {}
                    }
                }
            }
            ptr = next;
        }

        let (Some(common_off), Some((notify_off, notify_len, notify_mul)), true, Some(device_off)) =
            (common_off, notify_cfg, isr_seen, device_off)
        else {
            return Err(VirtioPciCapError::IncompleteCapabilities);
        };
        Ok(Self {
            common_off,
            notify_off,
            notify_len,
            notify_mul,
            device_off,
        })
    }

    /// Computes and bounds-checks the 16-bit doorbell BAR offset for `queue_notify_off` against
    /// both `self.notify_len` and `granted_bar_len`, returning `None` on overflow or out-of-bounds.
    #[inline]
    pub const fn doorbell_offset(self, queue_notify_off: u16, granted_bar_len: u64) -> Option<u32> {
        let Some(notify_rel) = (queue_notify_off as u32).checked_mul(self.notify_mul) else {
            return None;
        };
        match notify_rel.checked_add(2) {
            Some(end) if end <= self.notify_len => {}
            _ => return None,
        }
        let Some(doorbell_off) = self.notify_off.checked_add(notify_rel) else {
            return None;
        };
        match (doorbell_off as u64).checked_add(2) {
            Some(end) if end <= granted_bar_len => Some(doorbell_off),
            _ => None,
        }
    }
}

/// Split virtqueue descriptor (`struct virtq_desc`) wire encoder/decoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VirtioDesc {
    /// Device-visible IOMMU IOVA of the buffer.
    pub addr: u64,
    /// Buffer byte length.
    pub len: u32,
    /// `VIRTQ_DESC_F_*` flags.
    pub flags: u16,
    /// Chained descriptor index when `VIRTQ_DESC_F_NEXT` is set.
    pub next: u16,
}

impl VirtioDesc {
    /// Encodes a split virtqueue descriptor into its 16-byte little-endian wire layout.
    #[inline]
    pub fn encode(addr: u64, len: u32, flags: u16, next: u16) -> [u8; VIRTQ_DESC_WIRE_LEN] {
        let mut d = [0u8; VIRTQ_DESC_WIRE_LEN];
        d[0..8].copy_from_slice(&addr.to_le_bytes());
        d[8..12].copy_from_slice(&len.to_le_bytes());
        d[12..14].copy_from_slice(&flags.to_le_bytes());
        d[14..16].copy_from_slice(&next.to_le_bytes());
        d
    }

    /// Decodes a 16-byte little-endian split virtqueue descriptor.
    #[inline]
    pub fn decode(raw: &[u8]) -> Option<Self> {
        let raw = raw.first_chunk::<VIRTQ_DESC_WIRE_LEN>()?;
        Some(Self {
            addr: u64::from_le_bytes([
                raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
            ]),
            len: u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
            flags: u16::from_le_bytes([raw[12], raw[13]]),
            next: u16::from_le_bytes([raw[14], raw[15]]),
        })
    }
}

/// Split virtqueue used-ring completion element (`struct virtq_used_elem`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VirtioUsedElem {
    /// Head descriptor index completed by the device.
    pub id: u32,
    /// Total bytes written into writable descriptors of the chain.
    pub len: u32,
}

impl VirtioUsedElem {
    /// Decodes an 8-byte little-endian used-ring element.
    #[inline]
    pub fn decode(raw: &[u8]) -> Option<Self> {
        let raw = raw.first_chunk::<VIRTQ_USED_ELEM_WIRE_LEN>()?;
        Some(Self {
            id: u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
            len: u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
        })
    }

    /// Validates that a completion refers to `expected_head` and wrote within `[min_len, max_len]`.
    #[inline]
    pub const fn matches_single_head(self, expected_head: u16, min_len: u32, max_len: u32) -> bool {
        self.id == (expected_head as u32) && self.len >= min_len && self.len <= max_len
    }
}

/// Intel 82576 (`igb`) legacy 16-byte TX descriptor wire codec.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IgbTxDesc {
    /// Device-visible IOMMU IOVA of the transmit frame buffer.
    pub buf_iova: u64,
    /// Ethernet frame byte length.
    pub length: u16,
    /// TX command flags (`EOP | IFCS | RS`).
    pub cmd: u8,
    /// Hardware writeback status byte (`DESC_STAT_DD`).
    pub status: u8,
}

impl IgbTxDesc {
    /// Descriptor Done status bit in byte 12 of a legacy TX descriptor.
    pub const STAT_DD: u8 = 0x01;

    /// Encodes a 16-byte legacy TX descriptor ready for DMA write.
    #[inline]
    pub fn encode(buf_iova: u64, length: u16, cmd: u8) -> [u8; IGB_DESC_WIRE_LEN] {
        let mut desc = [0u8; IGB_DESC_WIRE_LEN];
        desc[0..8].copy_from_slice(&buf_iova.to_le_bytes());
        desc[8..10].copy_from_slice(&length.to_le_bytes());
        desc[11] = cmd;
        desc
    }

    /// Returns `true` when byte 12 of `raw` carries the hardware `DD` completion bit.
    #[inline]
    pub fn is_done(raw: &[u8]) -> bool {
        raw.first_chunk::<IGB_DESC_WIRE_LEN>()
            .is_some_and(|d| (d[12] & Self::STAT_DD) != 0)
    }
}

/// Classification of an Intel 82576 (`igb`) Advanced 1-buffer RX descriptor writeback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IgbRxVerdict {
    /// Hardware has not yet written back `DD=1` for this slot.
    NotReady,
    /// Descriptor completed without `EOP=1`; caller must drain continuation fragments.
    Fragmented,
    /// Descriptor carried a hardware error bit or an out-of-range Ethernet frame length.
    ErrorOrBadLen,
    /// Valid single-descriptor Ethernet frame of `len` bytes ready in the slot's DMA buffer.
    Ready(usize),
}

/// Intel 82576 (`igb`) Advanced 1-buffer RX descriptor writeback decoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IgbRxDesc {
    /// Extended status/error dword (`bytes 8..12`).
    pub status_err: u32,
    /// Received packet length in bytes (`bytes 12..14`).
    pub frame_len: u16,
}

impl IgbRxDesc {
    /// Descriptor Done bit (`status_err` bit 0).
    pub const STAT_DD: u32 = 1 << 0;
    /// End-of-Packet bit (`status_err` bit 1).
    pub const STAT_EOP: u32 = 1 << 1;
    /// Upper 12-bit hardware error bitmask (`bits 31:20`).
    pub const ERR_MASK: u32 = 0xFFF0_0000;

    /// Decodes a 16-byte Advanced 1-buffer RX descriptor writeback.
    #[inline]
    pub fn decode(raw: &[u8]) -> Option<Self> {
        let raw = raw.first_chunk::<IGB_DESC_WIRE_LEN>()?;
        Some(Self {
            status_err: u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
            frame_len: u16::from_le_bytes([raw[12], raw[13]]),
        })
    }

    /// Classifies the RX writeback against `[min_len, max_len]` Ethernet frame bounds.
    #[inline]
    pub const fn classify(self, min_len: usize, max_len: usize) -> IgbRxVerdict {
        if (self.status_err & Self::STAT_DD) == 0 {
            return IgbRxVerdict::NotReady;
        }
        if (self.status_err & Self::STAT_EOP) == 0 {
            return IgbRxVerdict::Fragmented;
        }
        let len = self.frame_len as usize;
        if (self.status_err & Self::ERR_MASK) != 0 || len < min_len || len > max_len {
            return IgbRxVerdict::ErrorOrBadLen;
        }
        IgbRxVerdict::Ready(len)
    }
}

/// Summary of PCI hardware resources declared by a manifest's active grants.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PciGrantSpec {
    pub bus: u8,
    pub dev: u8,
    pub func: u8,
    pub mmio_bars: Vec<(u8, usize, bool)>,
    pub dma_bytes: Option<usize>,
    pub irq: bool,
}

/// Authorized target for `DRV_OP_IRQ_POLL`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IrqGrantTarget {
    Sim(u32),
    Pci { bus: u8, dev: u8, func: u8 },
}

#[derive(Clone, Copy, Debug)]
struct GrantEntry {
    generation: u32,
    cap: DriverCapability,
    usb_instance: Option<u64>,
    revoked: bool,
}

/// Kernel-owned capability table scoped to one isolated driver process.
#[derive(Clone, Debug)]
pub struct GrantTable {
    slots: [Option<GrantEntry>; MAX_DRIVER_GRANTS],
    active_mask: u16,
    next_gen: u32,
    pub unauthorized_attempts: u64,
    pub granted_ops: u64,
    pub total_revoked: u64,
}

impl Default for GrantTable {
    fn default() -> Self {
        Self {
            slots: [None; MAX_DRIVER_GRANTS],
            active_mask: 0,
            next_gen: 1,
            unauthorized_attempts: 0,
            granted_ops: 0,
            total_revoked: 0,
        }
    }
}

impl GrantTable {
    /// Validates `manifest` against `iommu_available` and populates a fresh grant table with every
    /// declared capability.
    pub fn from_manifest(
        manifest: &DriverManifest,
        iommu_available: bool,
    ) -> Result<Self, DriverPolicyError> {
        manifest.validate(iommu_available)?;
        let mut table = Self::default();
        for &cap in &manifest.capabilities {
            table
                .grant(cap)
                .map_err(|_| DriverPolicyError::TooManyCapabilities)?;
        }
        Ok(table)
    }

    /// Validates `manifest`, resolves each declared `UsbInterface` capability to a unique live
    /// hardware `instance_id` via `resolve_usb`, and populates a fresh grant table. Fails closed
    /// on ambiguous duplicate USB devices without minting partial grants.
    pub fn from_manifest_with_usb_resolver(
        manifest: &DriverManifest,
        iommu_available: bool,
        mut resolve_usb: impl FnMut(u16, u16, u8) -> Result<Option<u64>, String>,
    ) -> Result<Self, String> {
        manifest
            .validate(iommu_available)
            .map_err(|e| manifest_rejected_err(&e))?;
        let mut table = Self::default();
        for &cap in &manifest.capabilities {
            let instance_id = match cap {
                DriverCapability::UsbInterface {
                    vendor_id,
                    product_id,
                    interface,
                    ..
                } => resolve_usb(vendor_id, product_id, interface)?,
                _ => None,
            };
            table
                .grant_with_instance(cap, instance_id)
                .map_err(|_| String::from("too many capabilities"))?;
        }
        Ok(table)
    }

    /// Appends every distinct pinned live USB `(instance_id, interface)` owned by this grant
    /// table into `out`, reusing `out`'s buffer capacity.
    pub fn pinned_usb_interfaces_into(&self, out: &mut Vec<(u64, u8)>) {
        out.clear();
        let mut mask = self.active_mask;
        while mask != 0 {
            let slot = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(entry) = self.slots[slot]
                && !entry.revoked
                && let DriverCapability::UsbInterface { interface, .. } = entry.cap
                && let Some(id) = entry.usb_instance
                && !out.contains(&(id, interface))
            {
                out.push((id, interface));
            }
        }
    }

    /// Returns every distinct pinned live USB `(instance_id, interface)` owned by this grant table.
    pub fn pinned_usb_interfaces(&self) -> Vec<(u64, u8)> {
        let mut out = Vec::new();
        self.pinned_usb_interfaces_into(&mut out);
        out
    }

    pub fn record_unauthorized(&mut self) {
        self.unauthorized_attempts += 1;
    }

    pub fn record_granted(&mut self) {
        self.granted_ops += 1;
    }

    /// Encodes all active (non-revoked) capability grants directly into caller scratch `out` without
    /// allocating, returning the total byte length written or `None` if `out` is too small.
    #[inline]
    pub fn encode_active_grants_into(&self, out: &mut [u8]) -> Option<usize> {
        let count = self.active_count();
        let needed = count * GRANT_INFO_WIRE_LEN;
        let dst = out.get_mut(..needed)?;
        let mut mask = self.active_mask;
        let mut off = 0usize;
        while mask != 0 {
            let slot = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(entry) = self.slots[slot]
                && !entry.revoked
            {
                let handle = GrantHandle::new(slot as u16, entry.generation);
                dst[off..off + GRANT_INFO_WIRE_LEN]
                    .copy_from_slice(&GrantInfoEntry::from_capability(handle, entry.cap).encode());
                off += GRANT_INFO_WIRE_LEN;
            }
        }
        Some(off)
    }

    /// Encodes all active (non-revoked) capability grants into packed [`GrantInfoEntry`] records
    /// returned by `DRV_OP_INFO`.
    pub fn encode_active_grants(&self) -> Vec<u8> {
        let needed = self.active_count() * GRANT_INFO_WIRE_LEN;
        let mut out = alloc::vec![0u8; needed];
        let written = self.encode_active_grants_into(&mut out).unwrap_or(0);
        out.truncate(written);
        out
    }

    #[inline]
    pub fn grant(&mut self, cap: DriverCapability) -> Result<GrantHandle, i64> {
        self.grant_with_instance(cap, None)
    }

    #[inline]
    pub fn grant_with_instance(
        &mut self,
        cap: DriverCapability,
        usb_instance: Option<u64>,
    ) -> Result<GrantHandle, i64> {
        let free_mask = !self.active_mask;
        if free_mask == 0 {
            return Err(ENOSPC);
        }
        let slot = free_mask.trailing_zeros() as usize;
        let generation = self.next_gen;
        self.next_gen = self.next_gen.wrapping_add(1).max(1);
        self.slots[slot] = Some(GrantEntry {
            generation,
            cap,
            usb_instance,
            revoked: false,
        });
        self.active_mask |= 1u16 << slot;
        Ok(GrantHandle::new(slot as u16, generation))
    }

    #[inline]
    pub const fn active_count(&self) -> usize {
        self.active_mask.count_ones() as usize
    }

    #[inline]
    fn lookup_entry(&mut self, handle: GrantHandle) -> Result<GrantEntry, i64> {
        let slot = handle.slot();
        let generation = handle.generation();
        if generation == 0 || slot >= MAX_DRIVER_GRANTS {
            self.unauthorized_attempts += 1;
            return Err(EACCES);
        }
        match self.slots[slot] {
            Some(entry) if !entry.revoked && entry.generation == generation => Ok(entry),
            _ => {
                self.unauthorized_attempts += 1;
                Err(EACCES)
            }
        }
    }

    #[inline]
    fn lookup(&mut self, handle: GrantHandle) -> Result<DriverCapability, i64> {
        Ok(self.lookup_entry(handle)?.cap)
    }

    #[inline]
    pub fn revoke(&mut self, handle: GrantHandle) -> bool {
        let slot = handle.slot();
        let generation = handle.generation();
        if slot < MAX_DRIVER_GRANTS
            && let Some(entry) = self.slots[slot].as_mut()
            && !entry.revoked
            && entry.generation == generation
        {
            entry.revoked = true;
            self.active_mask &= !(1u16 << slot);
            self.total_revoked += 1;
            return true;
        }
        false
    }

    #[inline]
    pub fn revoke_all(&mut self) -> usize {
        let mut mask = self.active_mask;
        if mask == 0 {
            return 0;
        }
        let mut count = 0usize;
        while mask != 0 {
            let slot = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(entry) = self.slots[slot].as_mut()
                && !entry.revoked
            {
                entry.revoked = true;
                self.total_revoked += 1;
                count += 1;
            }
        }
        self.active_mask = 0;
        count
    }

    #[inline]
    pub fn authorize_sim_read(&mut self, handle: GrantHandle, reg: u16) -> Result<u32, i64> {
        match self.lookup(handle)? {
            DriverCapability::SimDevice {
                device_id,
                max_regs,
                ..
            } if reg < max_regs => {
                self.granted_ops += 1;
                Ok(device_id)
            }
            _ => {
                self.unauthorized_attempts += 1;
                Err(EACCES)
            }
        }
    }

    #[inline]
    pub fn authorize_sim_write(&mut self, handle: GrantHandle, reg: u16) -> Result<u32, i64> {
        match self.lookup(handle)? {
            DriverCapability::SimDevice {
                device_id,
                max_regs,
                allow_write: true,
            } if reg < max_regs => {
                self.granted_ops += 1;
                Ok(device_id)
            }
            _ => {
                self.unauthorized_attempts += 1;
                Err(EACCES)
            }
        }
    }

    #[inline]
    pub fn authorize_irq_poll(&mut self, handle: GrantHandle) -> Result<u32, i64> {
        match self.lookup(handle)? {
            DriverCapability::IrqNotify { device_id }
            | DriverCapability::SimDevice { device_id, .. } => {
                self.granted_ops += 1;
                Ok(device_id)
            }
            _ => {
                self.unauthorized_attempts += 1;
                Err(EACCES)
            }
        }
    }

    /// Authorizes `DRV_OP_IRQ_POLL` for either a simulated interrupt grant (`IrqNotify`/`SimDevice`)
    /// or a real PCI MSI interrupt grant (`PciIrq`), rejecting MMIO/DMA/USB/revoked handles.
    #[inline]
    pub fn authorize_irq_target(&mut self, handle: GrantHandle) -> Result<IrqGrantTarget, i64> {
        match self.lookup(handle)? {
            DriverCapability::IrqNotify { device_id }
            | DriverCapability::SimDevice { device_id, .. } => {
                self.granted_ops += 1;
                Ok(IrqGrantTarget::Sim(device_id))
            }
            DriverCapability::PciIrq { bus, dev, func } => {
                self.granted_ops += 1;
                Ok(IrqGrantTarget::Pci { bus, dev, func })
            }
            _ => {
                self.unauthorized_attempts += 1;
                Err(EACCES)
            }
        }
    }

    #[inline]
    pub fn authorize_hid_poll(&mut self, handle: GrantHandle) -> Result<(u16, u16, u8), i64> {
        match self.lookup(handle)? {
            DriverCapability::UsbHid {
                vendor_id,
                product_id,
                interface,
            } => {
                self.granted_ops += 1;
                Ok((vendor_id, product_id, interface))
            }
            _ => {
                self.unauthorized_attempts += 1;
                Err(EACCES)
            }
        }
    }

    #[inline]
    pub fn check_usb_desc(
        &mut self,
        handle: GrantHandle,
    ) -> Result<(Option<u64>, u16, u16, u8), i64> {
        let entry = self.lookup_entry(handle)?;
        match entry.cap {
            DriverCapability::UsbInterface {
                vendor_id,
                product_id,
                interface,
                ..
            } => Ok((entry.usb_instance, vendor_id, product_id, interface)),
            _ => {
                self.unauthorized_attempts += 1;
                Err(EACCES)
            }
        }
    }

    #[inline]
    pub fn check_usb_control(
        &mut self,
        handle: GrantHandle,
    ) -> Result<(Option<u64>, u16, u16, u8), i64> {
        let entry = self.lookup_entry(handle)?;
        match entry.cap {
            DriverCapability::UsbInterface {
                vendor_id,
                product_id,
                interface,
                allow_control: true,
                ..
            } => Ok((entry.usb_instance, vendor_id, product_id, interface)),
            _ => {
                self.unauthorized_attempts += 1;
                Err(EACCES)
            }
        }
    }

    #[inline]
    pub fn check_usb_bulk(
        &mut self,
        handle: GrantHandle,
    ) -> Result<(Option<u64>, u16, u16, u8), i64> {
        let entry = self.lookup_entry(handle)?;
        match entry.cap {
            DriverCapability::UsbInterface {
                vendor_id,
                product_id,
                interface,
                allow_bulk: true,
                ..
            } => Ok((entry.usb_instance, vendor_id, product_id, interface)),
            _ => {
                self.unauthorized_attempts += 1;
                Err(EACCES)
            }
        }
    }

    /// Populates `mmio_bars_out` and returns `(bus, dev, func, dma_bytes, irq)` with zero
    /// allocations once `mmio_bars_out` has capacity.
    pub fn pci_grant_spec_into(
        &self,
        mmio_bars_out: &mut Vec<(u8, usize, bool)>,
    ) -> Option<(u8, u8, u8, Option<usize>, bool)> {
        mmio_bars_out.clear();
        let mut bdf: Option<(u8, u8, u8)> = None;
        let mut dma_bytes = None;
        let mut irq = false;
        let mut mask = self.active_mask;
        while mask != 0 {
            let slot = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let Some(entry) = self.slots[slot] else {
                continue;
            };
            if entry.revoked {
                continue;
            }
            match entry.cap {
                DriverCapability::PciMmio {
                    bus,
                    dev,
                    func,
                    bar_index,
                    max_bytes,
                    allow_write,
                } => {
                    bdf = Some((bus, dev, func));
                    mmio_bars_out.push((bar_index, max_bytes, allow_write));
                }
                DriverCapability::PciDma {
                    bus,
                    dev,
                    func,
                    max_dma_bytes,
                    ..
                } => {
                    bdf = Some((bus, dev, func));
                    dma_bytes = Some(max_dma_bytes);
                }
                DriverCapability::PciIrq { bus, dev, func } => {
                    bdf = Some((bus, dev, func));
                    irq = true;
                }
                _ => {}
            }
        }
        let (bus, dev, func) = bdf?;
        Some((bus, dev, func, dma_bytes, irq))
    }

    /// Returns the unique PCI `(bus, dev, func)` resource specification declared by this table.
    pub fn pci_grant_spec(&self) -> Option<PciGrantSpec> {
        let mut mmio_bars = Vec::new();
        let (bus, dev, func, dma_bytes, irq) = self.pci_grant_spec_into(&mut mmio_bars)?;
        Some(PciGrantSpec {
            bus,
            dev,
            func,
            mmio_bars,
            dma_bytes,
            irq,
        })
    }

    /// DMA access requires BOTH a matching `PciDma` grant with `iommu_required == true` AND an
    /// active hardware IOMMU isolation domain (`iommu_isolated == true`).
    #[inline]
    pub fn authorize_dma(
        &mut self,
        handle: GrantHandle,
        bytes: usize,
        iommu_isolated: bool,
    ) -> Result<(), i64> {
        if !iommu_isolated || bytes == 0 {
            self.unauthorized_attempts += 1;
            return Err(EACCES);
        }
        match self.lookup(handle)? {
            DriverCapability::PciDma {
                max_dma_bytes,
                iommu_required: true,
                ..
            } if bytes <= max_dma_bytes => {
                self.granted_ops += 1;
                Ok(())
            }
            _ => {
                self.unauthorized_attempts += 1;
                Err(EACCES)
            }
        }
    }

    /// Authorizes `DRV_OP_DMA_REQUEST` ONLY when the active per-driver IOMMU domain is bound to
    /// the exact `(bus, dev, func)` of this grant.
    #[inline]
    pub fn authorize_dma_for_bdf(
        &mut self,
        handle: GrantHandle,
        bytes: usize,
        active_bdf: Option<(u8, u8, u8)>,
    ) -> Result<(u8, u8, u8), i64> {
        if bytes == 0 {
            self.unauthorized_attempts += 1;
            return Err(EACCES);
        }
        match self.lookup(handle)? {
            DriverCapability::PciDma {
                bus,
                dev,
                func,
                max_dma_bytes,
                iommu_required: true,
            } if active_bdf == Some((bus, dev, func)) && bytes <= max_dma_bytes => {
                self.granted_ops += 1;
                Ok((bus, dev, func))
            }
            _ => {
                self.unauthorized_attempts += 1;
                Err(EACCES)
            }
        }
    }

    /// Validates a 32-bit PCI configuration-space read offset, rejecting misaligned/out-of-range
    /// offsets with `EINVAL` and forbidding BAR0..BAR5 / Cardbus CIS / Expansion ROM HPA registers
    /// (`0x10..=0x28`, `0x30`) with `EACCES`.
    #[inline]
    pub const fn validate_pci_cfg_offset(offset: u32) -> Result<(), i64> {
        if offset > 0xFC || (offset & 3) != 0 {
            return Err(EINVAL);
        }
        if matches!(offset, 0x10..=0x28 | 0x30) {
            return Err(EACCES);
        }
        Ok(())
    }

    #[inline]
    pub fn check_pci_cfg_read(
        &mut self,
        handle: GrantHandle,
        offset: u32,
    ) -> Result<(u8, u8, u8), i64> {
        if let Err(err) = Self::validate_pci_cfg_offset(offset) {
            if err == EACCES {
                self.unauthorized_attempts += 1;
            }
            return Err(err);
        }
        match self.lookup(handle)? {
            DriverCapability::PciMmio { bus, dev, func, .. } => Ok((bus, dev, func)),
            _ => {
                self.unauthorized_attempts += 1;
                Err(EACCES)
            }
        }
    }

    #[inline]
    pub fn check_pci_mmio_read(
        &mut self,
        handle: GrantHandle,
        req: PciMmioReq,
    ) -> Result<(u8, u8, u8, u8), i64> {
        match self.lookup(handle)? {
            DriverCapability::PciMmio {
                bus,
                dev,
                func,
                bar_index,
                max_bytes,
                ..
            } if req.valid_bounds(max_bytes) => Ok((bus, dev, func, bar_index)),
            _ => {
                self.unauthorized_attempts += 1;
                Err(EACCES)
            }
        }
    }

    #[inline]
    pub fn check_pci_mmio_write(
        &mut self,
        handle: GrantHandle,
        req: PciMmioReq,
    ) -> Result<(u8, u8, u8, u8), i64> {
        match self.lookup(handle)? {
            DriverCapability::PciMmio {
                bus,
                dev,
                func,
                bar_index,
                max_bytes,
                allow_write: true,
            } if req.valid_bounds(max_bytes) => Ok((bus, dev, func, bar_index)),
            _ => {
                self.unauthorized_attempts += 1;
                Err(EACCES)
            }
        }
    }

    #[inline]
    pub fn check_pci_dma_info(
        &mut self,
        handle: GrantHandle,
        active_bdf: Option<(u8, u8, u8)>,
    ) -> Result<(u8, u8, u8, usize), i64> {
        match self.lookup(handle)? {
            DriverCapability::PciDma {
                bus,
                dev,
                func,
                max_dma_bytes,
                iommu_required: true,
            } if active_bdf == Some((bus, dev, func)) => Ok((bus, dev, func, max_dma_bytes)),
            _ => {
                self.unauthorized_attempts += 1;
                Err(EACCES)
            }
        }
    }

    #[inline]
    pub fn check_pci_dma_copy(
        &mut self,
        handle: GrantHandle,
        offset: usize,
        len: usize,
        active_bdf: Option<(u8, u8, u8)>,
    ) -> Result<(u8, u8, u8), i64> {
        if len == 0 || len > MAX_PCI_DMA_COPY_LEN {
            self.unauthorized_attempts += 1;
            return Err(EACCES);
        }
        match self.lookup(handle)? {
            DriverCapability::PciDma {
                bus,
                dev,
                func,
                max_dma_bytes,
                iommu_required: true,
            } if active_bdf == Some((bus, dev, func))
                && offset
                    .checked_add(len)
                    .is_some_and(|end| end <= max_dma_bytes) =>
            {
                Ok((bus, dev, func))
            }
            _ => {
                self.unauthorized_attempts += 1;
                Err(EACCES)
            }
        }
    }
}

/// Durable kernel-issued receipt for every driver lifecycle event.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DriverReceipt {
    pub action: String,
    pub driver: String,
    pub revision: u32,
    pub elf_sha256: [u8; 32],
    pub ok: bool,
    pub fault_vector: Option<u64>,
    pub detail: String,
}

#[derive(Clone, Debug)]
struct InstalledDriver {
    current: DriverManifest,
    previous: Option<DriverManifest>,
}

/// Persistent driver registry supporting trial validation, promotion to installed, and rollback.
#[derive(Clone, Debug, Default)]
pub struct DriverRegistry {
    generation: u64,
    installed: BTreeMap<String, InstalledDriver>,
    trial_passed: BTreeMap<String, DriverManifest>,
    receipts: Vec<DriverReceipt>,
    receipts_encoded_bytes: usize,
}

fn receipt_encoded_len(r: &DriverReceipt) -> usize {
    2 + r.action.len()
        + 2
        + r.driver.len()
        + 4
        + 32
        + 1
        + if r.fault_vector.is_some() { 9 } else { 1 }
        + 2
        + r.detail.len()
}

struct BorrowedDriverReceipt<'a> {
    action: &'a str,
    driver: &'a str,
    revision: u32,
    elf_sha256: [u8; 32],
    ok: bool,
    fault_vector: Option<u64>,
    detail: &'a str,
}

struct ManifestParts<'a> {
    name: &'a str,
    abi_version: u64,
    revision: u32,
    rollback_revision: Option<u32>,
    source_sha256: Option<[u8; 32]>,
    elf_sha256: [u8; 32],
    device: DeviceMatch,
    capabilities: &'a [DriverCapability],
    dma_budget_bytes: usize,
}

impl DriverRegistry {
    pub const fn new() -> Self {
        Self {
            generation: 0,
            installed: BTreeMap::new(),
            trial_passed: BTreeMap::new(),
            receipts: Vec::new(),
            receipts_encoded_bytes: 0,
        }
    }

    pub const fn generation(&self) -> u64 {
        self.generation
    }

    pub fn set_generation(&mut self, generation: u64) {
        self.generation = generation;
    }

    fn push_receipt_borrowed(&mut self, rec: BorrowedDriverReceipt<'_>) {
        let action_s = &rec.action[..utf8_prefix_len(rec.action, MAX_RECEIPT_ACTION_BYTES)];
        let detail_s = &rec.detail[..utf8_prefix_len(rec.detail, MAX_RECEIPT_DETAIL_BYTES)];
        let added_bytes = 2
            + action_s.len()
            + 2
            + rec.driver.len()
            + 4
            + 32
            + 1
            + if rec.fault_vector.is_some() { 9 } else { 1 }
            + 2
            + detail_s.len();
        if self.receipts.len() >= MAX_DRIVER_RECEIPTS {
            let overflow = self.receipts.len() - MAX_DRIVER_RECEIPTS;
            for _ in 0..overflow {
                let removed = self.receipts.remove(0);
                self.receipts_encoded_bytes = self
                    .receipts_encoded_bytes
                    .saturating_sub(receipt_encoded_len(&removed));
            }
            self.receipts.rotate_left(1);
            let slot = self.receipts.last_mut().unwrap();
            self.receipts_encoded_bytes = self
                .receipts_encoded_bytes
                .saturating_sub(receipt_encoded_len(slot));
            slot.action.clear();
            slot.action.push_str(action_s);
            slot.driver.clear();
            slot.driver.push_str(rec.driver);
            slot.revision = rec.revision;
            slot.elf_sha256 = rec.elf_sha256;
            slot.ok = rec.ok;
            slot.fault_vector = rec.fault_vector;
            slot.detail.clear();
            slot.detail.push_str(detail_s);
            self.receipts_encoded_bytes = self.receipts_encoded_bytes.saturating_add(added_bytes);
        } else {
            self.receipts.push(DriverReceipt {
                action: String::from(action_s),
                driver: String::from(rec.driver),
                revision: rec.revision,
                elf_sha256: rec.elf_sha256,
                ok: rec.ok,
                fault_vector: rec.fault_vector,
                detail: String::from(detail_s),
            });
            self.receipts_encoded_bytes = self.receipts_encoded_bytes.saturating_add(added_bytes);
        }
        while self.receipts.len() > 1 && self.receipts_encoded_bytes > MAX_RECEIPT_HISTORY_BYTES {
            let removed = self.receipts.remove(0);
            self.receipts_encoded_bytes = self
                .receipts_encoded_bytes
                .saturating_sub(receipt_encoded_len(&removed));
        }
    }

    fn push_receipt(&mut self, mut receipt: DriverReceipt) {
        if self.receipts.len() >= MAX_DRIVER_RECEIPTS {
            self.push_receipt_borrowed(BorrowedDriverReceipt {
                action: &receipt.action,
                driver: &receipt.driver,
                revision: receipt.revision,
                elf_sha256: receipt.elf_sha256,
                ok: receipt.ok,
                fault_vector: receipt.fault_vector,
                detail: &receipt.detail,
            });
            return;
        }
        truncate_utf8_in_place(&mut receipt.action, MAX_RECEIPT_ACTION_BYTES);
        truncate_utf8_in_place(&mut receipt.detail, MAX_RECEIPT_DETAIL_BYTES);
        let added_bytes = receipt_encoded_len(&receipt);
        self.receipts.push(receipt);
        self.receipts_encoded_bytes = self.receipts_encoded_bytes.saturating_add(added_bytes);
        while self.receipts.len() > MAX_DRIVER_RECEIPTS
            || (self.receipts.len() > 1 && self.receipts_encoded_bytes > MAX_RECEIPT_HISTORY_BYTES)
        {
            let removed = self.receipts.remove(0);
            self.receipts_encoded_bytes = self
                .receipts_encoded_bytes
                .saturating_sub(receipt_encoded_len(&removed));
        }
    }

    pub fn clear_trial(&mut self, name: &str) {
        self.trial_passed.remove(name);
    }

    /// Records a trial result using a borrowed detail slice, achieving zero heap allocations once
    /// the trial slot and receipt ring are warmed.
    pub fn record_trial_str(
        &mut self,
        manifest: &DriverManifest,
        iommu_available: bool,
        passed: bool,
        fault_vector: Option<u64>,
        detail: &str,
    ) -> Result<(), DriverPolicyError> {
        manifest.validate(iommu_available)?;
        if passed && fault_vector.is_none() {
            if let Some(slot) = self.trial_passed.get_mut(&manifest.name) {
                slot.clone_from(manifest);
            } else {
                self.trial_passed
                    .insert(manifest.name.clone(), manifest.clone());
            }
        } else {
            self.trial_passed.remove(&manifest.name);
        }
        self.push_receipt_borrowed(BorrowedDriverReceipt {
            action: "trial",
            driver: &manifest.name,
            revision: manifest.revision,
            elf_sha256: manifest.elf_sha256,
            ok: passed && fault_vector.is_none(),
            fault_vector,
            detail,
        });
        Ok(())
    }

    pub fn record_trial(
        &mut self,
        manifest: &DriverManifest,
        iommu_available: bool,
        passed: bool,
        fault_vector: Option<u64>,
        detail: String,
    ) -> Result<(), DriverPolicyError> {
        if self.receipts.len() >= MAX_DRIVER_RECEIPTS {
            return self.record_trial_str(manifest, iommu_available, passed, fault_vector, &detail);
        }
        manifest.validate(iommu_available)?;
        if passed && fault_vector.is_none() {
            if let Some(slot) = self.trial_passed.get_mut(&manifest.name) {
                slot.clone_from(manifest);
            } else {
                self.trial_passed
                    .insert(manifest.name.clone(), manifest.clone());
            }
        } else {
            self.trial_passed.remove(&manifest.name);
        }
        self.push_receipt(DriverReceipt {
            action: String::from("trial"),
            driver: manifest.name.clone(),
            revision: manifest.revision,
            elf_sha256: manifest.elf_sha256,
            ok: passed && fault_vector.is_none(),
            fault_vector,
            detail,
        });
        Ok(())
    }

    /// Zero-allocation steady-state variant of [`Self::record_runtime_receipt`] borrowing `detail`.
    pub fn record_runtime_receipt_str(
        &mut self,
        action: &str,
        manifest: &DriverManifest,
        ok: bool,
        fault_vector: Option<u64>,
        detail: &str,
    ) {
        self.push_receipt_borrowed(BorrowedDriverReceipt {
            action,
            driver: &manifest.name,
            revision: manifest.revision,
            elf_sha256: manifest.elf_sha256,
            ok,
            fault_vector,
            detail,
        });
    }

    /// Records a kernel-observed lifecycle or recovery receipt (e.g., `boot_restore`, `fault_recovery`).
    pub fn record_runtime_receipt(
        &mut self,
        action: &str,
        manifest: &DriverManifest,
        ok: bool,
        fault_vector: Option<u64>,
        detail: String,
    ) {
        if self.receipts.len() >= MAX_DRIVER_RECEIPTS {
            self.record_runtime_receipt_str(action, manifest, ok, fault_vector, &detail);
            return;
        }
        self.push_receipt(DriverReceipt {
            action: String::from(action),
            driver: manifest.name.clone(),
            revision: manifest.revision,
            elf_sha256: manifest.elf_sha256,
            ok,
            fault_vector,
            detail,
        });
    }

    /// Promotes a driver to installed ONLY if an independent trial receipt passed for the exact
    /// tested [`DriverManifest`].
    pub fn install(
        &mut self,
        manifest: DriverManifest,
        iommu_available: bool,
    ) -> Result<(), String> {
        manifest
            .validate(iommu_available)
            .map_err(|e| manifest_rejected_err(&e))?;
        let installed_state = self.installed.get(&manifest.name).map(|existing| {
            existing.current.revision == manifest.revision
                && existing.current.elf_sha256 == manifest.elf_sha256
        });
        if installed_state.is_none() && self.installed.len() >= MAX_INSTALLED_DRIVERS {
            return Err(String::from("installed driver registry full"));
        }
        let Some(tested) = self.trial_passed.get(&manifest.name) else {
            return Err(join_3(
                "driver '",
                &manifest.name,
                "' has no passing trial receipt",
            ));
        };
        if tested != &manifest {
            return Err(join_3(
                "trial receipt mismatch for '",
                &manifest.name,
                "' (manifest differs from verified trial)",
            ));
        }
        if installed_state == Some(true) {
            let mut msg = String::with_capacity(48 + manifest.name.len());
            msg.push_str("driver '");
            msg.push_str(&manifest.name);
            msg.push_str("' revision ");
            push_u64_dec(&mut msg, u64::from(manifest.revision));
            msg.push_str(" is already installed");
            return Err(msg);
        }
        let rev = manifest.revision;
        let elf_sha256 = manifest.elf_sha256;
        let name_copy = if self.receipts.len() < MAX_DRIVER_RECEIPTS {
            Some(manifest.name.clone())
        } else {
            None
        };
        let mut name_stack = [0u8; 64];
        let name_len = manifest.name.len().min(name_stack.len());
        name_stack[..name_len].copy_from_slice(&manifest.name.as_bytes()[..name_len]);
        self.trial_passed.remove(&manifest.name);
        if let Some(slot) = self.installed.get_mut(&manifest.name) {
            let old = core::mem::replace(&mut slot.current, manifest);
            slot.previous = Some(old);
        } else {
            self.installed.insert(
                manifest.name.clone(),
                InstalledDriver {
                    current: manifest,
                    previous: None,
                },
            );
        }
        if let Some(driver) = name_copy {
            self.push_receipt(DriverReceipt {
                action: String::from("install"),
                driver,
                revision: rev,
                elf_sha256,
                ok: true,
                fault_vector: None,
                detail: String::from("promoted after verified trial"),
            });
        } else {
            let driver_str = core::str::from_utf8(&name_stack[..name_len]).unwrap_or("");
            self.push_receipt_borrowed(BorrowedDriverReceipt {
                action: "install",
                driver: driver_str,
                revision: rev,
                elf_sha256,
                ok: true,
                fault_vector: None,
                detail: "promoted after verified trial",
            });
        }
        Ok(())
    }

    pub fn rollback(&mut self, name: &str) -> Result<u32, String> {
        let Some(entry) = self.installed.get_mut(name) else {
            return Err(err_driver_not_installed(name));
        };
        let Some(prev) = entry.previous.take() else {
            return Err(join_3("driver '", name, "' has no rollback revision"));
        };
        let rev = prev.revision;
        let hash = prev.elf_sha256;
        entry.current = prev;
        let mut detail_buf = [0u8; 32];
        let prefix = b"restored revision ";
        detail_buf[..prefix.len()].copy_from_slice(prefix);
        let mut dlen = prefix.len();
        let mut num_buf = [0u8; 10];
        let mut n = rev;
        let mut npos = num_buf.len();
        if n == 0 {
            npos -= 1;
            num_buf[npos] = b'0';
        } else {
            while n > 0 {
                npos -= 1;
                num_buf[npos] = b'0' + (n % 10) as u8;
                n /= 10;
            }
        }
        let num_len = num_buf.len() - npos;
        detail_buf[dlen..dlen + num_len].copy_from_slice(&num_buf[npos..]);
        dlen += num_len;
        let detail_str = core::str::from_utf8(&detail_buf[..dlen]).unwrap_or("");
        self.push_receipt_borrowed(BorrowedDriverReceipt {
            action: "rollback",
            driver: name,
            revision: rev,
            elf_sha256: hash,
            ok: true,
            fault_vector: None,
            detail: detail_str,
        });
        Ok(rev)
    }

    pub fn uninstall(&mut self, name: &str) -> Result<DriverManifest, String> {
        let Some(removed) = self.installed.remove(name) else {
            return Err(err_driver_not_installed(name));
        };
        self.trial_passed.remove(name);
        self.push_receipt_borrowed(BorrowedDriverReceipt {
            action: "uninstall",
            driver: name,
            revision: removed.current.revision,
            elf_sha256: removed.current.elf_sha256,
            ok: true,
            fault_vector: None,
            detail: "removed installed driver",
        });
        Ok(removed.current)
    }

    /// Appends `{"ok":true,"receipts":[...]}` JSON for all retained receipts into `out` without
    /// clearing existing content.
    pub fn append_receipts_json_into(&self, out: &mut String) {
        out.push_str("{\"ok\":true,\"receipts\":[");
        for (i, r) in self.receipts.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"action\":");
            write_json_quoted_str_into(out, &r.action);
            out.push_str(",\"driver\":");
            write_json_quoted_str_into(out, &r.driver);
            out.push_str(",\"revision\":");
            push_u64_dec(out, u64::from(r.revision));
            out.push_str(",\"elf_sha256\":\"");
            write_hex32_lower_into(out, &r.elf_sha256);
            out.push_str("\",\"ok\":");
            push_bool(out, r.ok);
            out.push_str(",\"fault_vector\":");
            match r.fault_vector {
                Some(v) => push_u64_dec(out, v),
                None => out.push_str("null"),
            }
            out.push_str(",\"detail\":");
            write_json_quoted_str_into(out, &r.detail);
            out.push('}');
        }
        out.push_str("]}");
    }

    /// Clears `out` and writes compact receipt list JSON with zero heap allocations once `out` has
    /// capacity.
    pub fn write_receipts_json_into(&self, out: &mut String) {
        out.clear();
        self.append_receipts_json_into(out);
    }

    /// Formats all retained receipts as compact JSON.
    pub fn to_receipts_json(&self) -> String {
        let mut out = String::with_capacity(32 + self.receipts.len() * 192);
        self.append_receipts_json_into(&mut out);
        out
    }

    /// Appends registry summary JSON (generation, installed count/names, trial count, receipts)
    /// into `out` without clearing existing content.
    pub fn append_status_json_into(&self, out: &mut String) {
        out.push_str("{\"generation\":");
        push_u64_dec(out, self.generation);
        out.push_str(",\"installed_count\":");
        push_u64_dec(out, self.installed.len() as u64);
        out.push_str(",\"trial_count\":");
        push_u64_dec(out, self.trial_passed.len() as u64);
        out.push_str(",\"receipt_count\":");
        push_u64_dec(out, self.receipts.len() as u64);
        out.push_str(",\"installed\":[");
        for (i, entry) in self.installed.values().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"name\":");
            write_json_quoted_str_into(out, &entry.current.name);
            out.push_str(",\"revision\":");
            push_u64_dec(out, u64::from(entry.current.revision));
            out.push_str(",\"has_rollback\":");
            push_bool(out, entry.previous.is_some());
            out.push_str(",\"launch_mode\":\"");
            out.push_str(entry.current.launch_mode.as_str());
            out.push_str("\"}");
        }
        out.push_str("]}");
    }

    /// Clears `out` and writes compact registry summary JSON with zero heap allocations once `out`
    /// has capacity.
    pub fn write_status_json_into(&self, out: &mut String) {
        out.clear();
        self.append_status_json_into(out);
    }

    /// Formats registry summary JSON.
    pub fn to_status_json(&self) -> String {
        let mut out = String::with_capacity(128 + self.installed.len() * 80);
        self.append_status_json_into(&mut out);
        out
    }

    pub fn installed(&self, name: &str) -> Option<&DriverManifest> {
        self.installed.get(name).map(|e| &e.current)
    }

    /// Iterates every installed driver and its optional rollback revision without allocating.
    pub fn iter_installed(
        &self,
    ) -> impl Iterator<Item = (&DriverManifest, Option<&DriverManifest>)> {
        self.installed
            .values()
            .map(|e| (&e.current, e.previous.as_ref()))
    }

    pub fn installed_entries(&self) -> Vec<(&DriverManifest, Option<&DriverManifest>)> {
        let mut out = Vec::with_capacity(self.installed.len());
        for entry in self.iter_installed() {
            out.push(entry);
        }
        out
    }

    pub fn receipts(&self) -> &[DriverReceipt] {
        &self.receipts
    }

    fn encoded_payload_len(&self) -> Result<usize, &'static str> {
        let mut len = 8usize + 4 + 4;
        for entry in self.installed.values() {
            len = len
                .checked_add(manifest_encoded_len(&entry.current)?)
                .and_then(|n| n.checked_add(1))
                .ok_or("driver registry exceeds 256 KiB store limit")?;
            if let Some(prev) = &entry.previous {
                len = len
                    .checked_add(manifest_encoded_len(prev)?)
                    .ok_or("driver registry exceeds 256 KiB store limit")?;
            }
        }
        for r in &self.receipts {
            if u16::try_from(r.action.len()).is_err()
                || u16::try_from(r.driver.len()).is_err()
                || u16::try_from(r.detail.len()).is_err()
            {
                return Err("driver store string too long");
            }
        }
        len = len
            .checked_add(self.receipts_encoded_bytes)
            .ok_or("driver registry exceeds 256 KiB store limit")?;
        if 12 + len > MAX_DRIVER_STORE_BYTES {
            return Err("driver registry exceeds 256 KiB store limit");
        }
        Ok(len)
    }

    /// Serializes installed drivers (with rollback revision), generation number, and bounded
    /// durable receipts directly into caller scratch `out` without allocating.
    pub fn encode_into(&self, out: &mut [u8]) -> Result<usize, &'static str> {
        let payload_len = self.encoded_payload_len()?;
        let total_len = 12 + payload_len;
        let dst = out
            .get_mut(..total_len)
            .ok_or("driver store output buffer too small")?;
        let mut cur = SliceSink::new(&mut dst[12..total_len]);
        self.write_payload_to(&mut cur)?;
        let crc = crc32_ieee(&dst[12..total_len]);
        dst[0..8].copy_from_slice(DRIVER_STORE_MAGIC);
        dst[8..12].copy_from_slice(&crc.to_le_bytes());
        Ok(total_len)
    }

    /// Serializes the registry directly into reusable `out` vector without intermediate
    /// allocations once `out` has capacity.
    pub fn encode_vec_into(&self, out: &mut Vec<u8>) -> Result<(), &'static str> {
        let payload_len = self.encoded_payload_len()?;
        let total = 12 + payload_len;
        out.clear();
        if out.capacity() < total {
            out.reserve(total);
        }
        out.extend_from_slice(DRIVER_STORE_MAGIC);
        out.extend_from_slice(&[0u8; 4]);
        let mut sink = VecSink(out);
        self.write_payload_to(&mut sink)?;
        let crc = crc32_ieee(&out[12..]);
        out[8..12].copy_from_slice(&crc.to_le_bytes());
        Ok(())
    }

    /// Serializes installed drivers (with rollback revision), generation number, and bounded
    /// durable receipts into a versioned CRC32-protected binary blob with a single exact allocation.
    /// Unpromoted trial authorizations are intentionally NOT persisted across reboots.
    pub fn encode(&self) -> Result<Vec<u8>, &'static str> {
        let mut out = Vec::new();
        self.encode_vec_into(&mut out)?;
        Ok(out)
    }

    /// Verifies header magic, wire bounds, and whole-payload CRC32 with strictly zero heap
    /// allocations, returning the persisted store generation number.
    pub fn verify_store_blob(raw: &[u8]) -> Result<u64, &'static str> {
        if raw.len() < 20 || raw.len() > MAX_DRIVER_STORE_BYTES {
            return Err("invalid driver store size");
        }
        let m = &raw[0..8];
        if m != DRIVER_STORE_MAGIC && m != DRIVER_STORE_MAGIC_V2 {
            return Err("driver store magic mismatch");
        }
        let expected_crc = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
        let payload = &raw[12..];
        if crc32_ieee(payload) != expected_crc {
            return Err("driver store CRC32 mismatch");
        }
        Ok(u64::from_le_bytes([
            payload[0], payload[1], payload[2], payload[3], payload[4], payload[5], payload[6],
            payload[7],
        ]))
    }

    fn write_payload_to<S: StoreSink>(&self, sink: &mut S) -> Result<(), &'static str> {
        sink.write_u64(self.generation)?;
        sink.write_u32(self.installed.len() as u32)?;
        for entry in self.installed.values() {
            encode_manifest_to(sink, &entry.current)?;
            match &entry.previous {
                Some(prev) => {
                    sink.write_u8(1)?;
                    encode_manifest_to(sink, prev)?;
                }
                None => sink.write_u8(0)?,
            }
        }
        sink.write_u32(self.receipts.len() as u32)?;
        for r in &self.receipts {
            sink.write_str(&r.action)?;
            sink.write_str(&r.driver)?;
            sink.write_u32(r.revision)?;
            sink.write_bytes(&r.elf_sha256)?;
            sink.write_u8(u8::from(r.ok))?;
            match r.fault_vector {
                Some(v) => {
                    sink.write_u8(1)?;
                    sink.write_u64(v)?;
                }
                None => sink.write_u8(0)?,
            }
            sink.write_str(&r.detail)?;
        }
        Ok(())
    }

    /// Performs complete structural, CRC32, manifest, duplicate-name, and receipt validation
    /// matching [`Self::decode`] with strictly zero heap allocations, returning the store
    /// generation number.
    pub fn verify_store_blob_full(raw: &[u8]) -> Result<u64, &'static str> {
        if raw.len() < 12 || raw.len() > MAX_DRIVER_STORE_BYTES {
            return Err("invalid driver store size");
        }
        let has_launch_mode = match &raw[0..8] {
            m if m == DRIVER_STORE_MAGIC => true,
            m if m == DRIVER_STORE_MAGIC_V2 => false,
            _ => return Err("driver store magic mismatch"),
        };
        let expected_crc = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
        let payload = &raw[12..];
        if crc32_ieee(payload) != expected_crc {
            return Err("driver store CRC32 mismatch");
        }
        let mut pos = 0usize;
        let generation = read_u64(payload, &mut pos)?;
        let installed_count = read_u32(payload, &mut pos)? as usize;
        if installed_count > MAX_INSTALLED_DRIVERS {
            return Err("too many installed drivers in store");
        }
        let mut seen_names = [""; MAX_INSTALLED_DRIVERS];
        for seen_len in 0..installed_count {
            let current_name = validate_manifest_wire(payload, &mut pos, has_launch_mode)
                .map_err(|_| "corrupt installed driver manifest")?;
            let has_prev = read_u8(payload, &mut pos)?;
            match has_prev {
                0 => {}
                1 => {
                    let prev_name = validate_manifest_wire(payload, &mut pos, has_launch_mode)
                        .map_err(|_| "corrupt rollback driver manifest")?;
                    if prev_name != current_name {
                        return Err("rollback manifest name mismatch");
                    }
                }
                _ => return Err("invalid rollback presence flag"),
            }
            if seen_names[..seen_len].contains(&current_name) {
                return Err("duplicate installed driver name in store");
            }
            seen_names[seen_len] = current_name;
        }
        let receipt_count = read_u32(payload, &mut pos)? as usize;
        if receipt_count > MAX_DRIVER_RECEIPTS {
            return Err("too many receipts in driver store");
        }
        for _ in 0..receipt_count {
            let action = read_str_slice(payload, &mut pos)?;
            let _driver = read_str_slice(payload, &mut pos)?;
            let _revision = read_u32(payload, &mut pos)?;
            let _elf_sha256 = read_hash(payload, &mut pos)?;
            match read_u8(payload, &mut pos)? {
                0 | 1 => {}
                _ => return Err("invalid receipt ok flag"),
            }
            match read_u8(payload, &mut pos)? {
                0 => {}
                1 => {
                    let _ = read_u64(payload, &mut pos)?;
                }
                _ => return Err("invalid receipt fault flag"),
            }
            let detail = read_str_slice(payload, &mut pos)?;
            if action.len() > MAX_RECEIPT_ACTION_BYTES || detail.len() > MAX_RECEIPT_DETAIL_BYTES {
                return Err("oversized receipt string in driver store");
            }
        }
        if pos != payload.len() {
            return Err("trailing bytes in driver store");
        }
        Ok(generation)
    }

    /// Atomically decodes and validates a persisted driver registry blob into `self`, reusing
    /// existing receipt and matching installed-driver buffers. Leaves `self` untouched on error.
    pub fn decode_into(&mut self, raw: &[u8]) -> Result<(), &'static str> {
        let generation = Self::verify_store_blob_full(raw)?;
        let has_launch_mode = &raw[0..8] == DRIVER_STORE_MAGIC;
        let payload = &raw[12..];
        let mut pos = 8usize;
        let installed_count = read_u32(payload, &mut pos)? as usize;

        let mut keep_names = [""; MAX_INSTALLED_DRIVERS];
        for name_slot in &mut keep_names[..installed_count] {
            let name_start = pos;
            let current_name = read_str_slice(payload, &mut pos)?;
            *name_slot = current_name;
            pos = name_start;
            if let Some(entry) = self.installed.get_mut(current_name) {
                decode_manifest_into(payload, &mut pos, has_launch_mode, &mut entry.current)?;
                let has_prev = read_u8(payload, &mut pos)?;
                if has_prev == 1 {
                    if let Some(prev) = entry.previous.as_mut() {
                        decode_manifest_into(payload, &mut pos, has_launch_mode, prev)?;
                    } else {
                        entry.previous = Some(decode_manifest(payload, &mut pos, has_launch_mode)?);
                    }
                } else {
                    entry.previous = None;
                }
            } else {
                let current = decode_manifest(payload, &mut pos, has_launch_mode)?;
                let has_prev = read_u8(payload, &mut pos)?;
                let previous = if has_prev == 1 {
                    Some(decode_manifest(payload, &mut pos, has_launch_mode)?)
                } else {
                    None
                };
                self.installed
                    .insert(current.name.clone(), InstalledDriver { current, previous });
            }
        }
        let active_names = &keep_names[..installed_count];
        self.installed
            .retain(|name, _| active_names.contains(&name.as_str()));

        let receipt_count = read_u32(payload, &mut pos)? as usize;
        if self.receipts.capacity() < receipt_count {
            self.receipts
                .reserve(receipt_count.saturating_sub(self.receipts.len()));
        }
        let mut receipts_encoded_bytes = 0usize;
        for idx in 0..receipt_count {
            let action = read_str_slice(payload, &mut pos)?;
            let driver = read_str_slice(payload, &mut pos)?;
            let revision = read_u32(payload, &mut pos)?;
            let elf_sha256 = read_hash(payload, &mut pos)?;
            let ok = read_u8(payload, &mut pos)? == 1;
            let fault_vector = if read_u8(payload, &mut pos)? == 1 {
                Some(read_u64(payload, &mut pos)?)
            } else {
                None
            };
            let detail = read_str_slice(payload, &mut pos)?;
            if idx < self.receipts.len() {
                let slot = &mut self.receipts[idx];
                slot.action.clear();
                slot.action.push_str(action);
                slot.driver.clear();
                slot.driver.push_str(driver);
                slot.revision = revision;
                slot.elf_sha256 = elf_sha256;
                slot.ok = ok;
                slot.fault_vector = fault_vector;
                slot.detail.clear();
                slot.detail.push_str(detail);
                receipts_encoded_bytes =
                    receipts_encoded_bytes.saturating_add(receipt_encoded_len(slot));
            } else {
                let r = DriverReceipt {
                    action: String::from(action),
                    driver: String::from(driver),
                    revision,
                    elf_sha256,
                    ok,
                    fault_vector,
                    detail: String::from(detail),
                };
                receipts_encoded_bytes =
                    receipts_encoded_bytes.saturating_add(receipt_encoded_len(&r));
                self.receipts.push(r);
            }
        }
        self.receipts.truncate(receipt_count);
        self.generation = generation;
        self.trial_passed.clear();
        self.receipts_encoded_bytes = receipts_encoded_bytes;
        Ok(())
    }

    /// Decodes and validates a persisted driver registry blob.
    pub fn decode(raw: &[u8]) -> Result<Self, &'static str> {
        let mut out = Self::new();
        out.decode_into(raw)?;
        Ok(out)
    }
}

/// Abstract ESP storage interface for crash-safe two-bank generational driver registry persistence.
pub trait DriverStoreIo {
    /// Reads `path` up to `max_bytes`. Returns `Ok(None)` ONLY when the file does not exist.
    fn read_bank(&self, path: &str, max_bytes: usize) -> Result<Option<Vec<u8>>, String>;
    /// Persists `data` atomically with readback verification to `path`.
    fn write_bank(&mut self, path: &str, data: &[u8]) -> Result<(), String>;
}

/// Result of restoring the persistent two-bank driver registry on boot.
#[derive(Clone, Debug)]
pub struct RestoredRegistry {
    pub registry: DriverRegistry,
    pub active_bank: Option<usize>,
    pub warnings: Vec<String>,
}

/// Reads both persistent driver registry banks and selects the valid bank with the highest
/// generation number, preserving recovery even if one bank is missing or corrupted.
pub fn restore_registry_from(io: &dyn DriverStoreIo) -> RestoredRegistry {
    let mut best: Option<(usize, DriverRegistry)> = None;
    let mut warnings = Vec::new();
    for (idx, path) in DRIVER_STORE_BANKS.iter().enumerate() {
        match io.read_bank(path, MAX_DRIVER_STORE_BYTES) {
            Ok(None) => {}
            Ok(Some(raw)) => match DriverRegistry::decode(&raw) {
                Ok(reg) => {
                    let take = match &best {
                        None => true,
                        Some((_, cur)) => reg.generation() > cur.generation(),
                    };
                    if take {
                        best = Some((idx, reg));
                    }
                }
                Err(err) => warnings.push({
                    let mut s = String::with_capacity(path.len() + err.len() + 12);
                    s.push_str(path);
                    s.push_str(" invalid (");
                    s.push_str(err);
                    s.push(')');
                    s
                }),
            },
            Err(err) => warnings.push({
                let mut s = String::with_capacity(path.len() + err.len() + 16);
                s.push_str(path);
                s.push_str(" read failed (");
                s.push_str(&err);
                s.push(')');
                s
            }),
        }
    }
    match best {
        Some((idx, registry)) => RestoredRegistry {
            registry,
            active_bank: Some(idx),
            warnings,
        },
        None => RestoredRegistry {
            registry: DriverRegistry::new(),
            active_bank: None,
            warnings,
        },
    }
}

/// Persists `next` into the inactive bank using caller-reusable `scratch` storage with zero
/// buffer reallocations across consecutive commits once warmed.
pub fn persist_registry_to_with_scratch(
    io: &mut dyn DriverStoreIo,
    active_bank: Option<usize>,
    next: &mut DriverRegistry,
    scratch: &mut Vec<u8>,
) -> Result<usize, String> {
    let target_bank = match active_bank {
        Some(0) => 1,
        _ => 0,
    };
    let target_path = DRIVER_STORE_BANKS[target_bank];
    let base_gen = next.generation();
    let next_gen = base_gen
        .checked_add(1)
        .ok_or_else(|| String::from("driver store generation overflow"))?;

    match io.read_bank(target_path, MAX_DRIVER_STORE_BYTES) {
        Ok(None) => {}
        Ok(Some(raw)) => {
            if let Ok(existing_gen) = DriverRegistry::verify_store_blob_full(&raw)
                && existing_gen > base_gen
            {
                let mut msg = String::with_capacity(88 + target_path.len());
                msg.push_str("refusing to overwrite newer driver store generation ");
                push_u64_dec(&mut msg, existing_gen);
                msg.push_str(" on ");
                msg.push_str(target_path);
                msg.push_str(" (base gen ");
                push_u64_dec(&mut msg, base_gen);
                msg.push(')');
                return Err(msg);
            }
        }
        Err(err) => {
            let mut msg = String::with_capacity(52 + target_path.len() + err.len());
            msg.push_str("refusing to overwrite unreadable driver store bank ");
            msg.push_str(target_path);
            msg.push_str(": ");
            msg.push_str(&err);
            return Err(msg);
        }
    }

    next.set_generation(next_gen);
    if let Err(err) = next.encode_vec_into(scratch) {
        next.set_generation(base_gen);
        return Err(String::from(err));
    }
    if let Err(err) = io.write_bank(target_path, scratch) {
        next.set_generation(base_gen);
        return Err(err);
    }
    Ok(target_bank)
}

/// Writes `next` with `generation + 1` exclusively to the inactive bank (`1 - active_bank`),
/// re-reading the destination bank first so an unreadable bank or a valid generation newer than
/// `next.generation()` is never clobbered. Missing or verified-corrupt destination banks remain
/// valid repair targets, and `next.generation()` is restored if persistence fails.
pub fn persist_registry_to(
    io: &mut dyn DriverStoreIo,
    active_bank: Option<usize>,
    next: &mut DriverRegistry,
) -> Result<usize, String> {
    let mut scratch = Vec::new();
    persist_registry_to_with_scratch(io, active_bank, next, &mut scratch)
}

trait StoreSink {
    fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), &'static str>;

    #[inline]
    fn write_u8(&mut self, v: u8) -> Result<(), &'static str> {
        self.write_bytes(&[v])
    }

    #[inline]
    fn write_u16(&mut self, v: u16) -> Result<(), &'static str> {
        self.write_bytes(&v.to_le_bytes())
    }

    #[inline]
    fn write_u32(&mut self, v: u32) -> Result<(), &'static str> {
        self.write_bytes(&v.to_le_bytes())
    }

    #[inline]
    fn write_u64(&mut self, v: u64) -> Result<(), &'static str> {
        self.write_bytes(&v.to_le_bytes())
    }

    #[inline]
    fn write_str(&mut self, s: &str) -> Result<(), &'static str> {
        let len = u16::try_from(s.len()).map_err(|_| "driver store string too long")?;
        self.write_u16(len)?;
        self.write_bytes(s.as_bytes())
    }
}

struct VecSink<'a>(&'a mut Vec<u8>);

impl StoreSink for VecSink<'_> {
    #[inline]
    fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), &'static str> {
        self.0.extend_from_slice(bytes);
        Ok(())
    }
}

struct SliceSink<'a> {
    buf: &'a mut [u8],
    pos: usize,
}

impl<'a> SliceSink<'a> {
    #[inline]
    fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, pos: 0 }
    }
}

impl StoreSink for SliceSink<'_> {
    #[inline]
    fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), &'static str> {
        let end = self
            .pos
            .checked_add(bytes.len())
            .ok_or("driver store buffer overflow")?;
        let dst = self
            .buf
            .get_mut(self.pos..end)
            .ok_or("driver store output buffer too small")?;
        dst.copy_from_slice(bytes);
        self.pos = end;
        Ok(())
    }
}

fn manifest_encoded_len(m: &DriverManifest) -> Result<usize, &'static str> {
    if u16::try_from(m.name.len()).is_err() {
        return Err("driver store string too long");
    }
    if m.capabilities.len() > usize::from(u8::MAX) {
        return Err("too many capabilities");
    }
    let mut n = 2usize + m.name.len() + 8 + 4;
    n += if m.rollback_revision.is_some() { 5 } else { 1 };
    n += if m.source_sha256.is_some() { 33 } else { 1 };
    n += 32;
    n += match m.device {
        DeviceMatch::Sim { .. } | DeviceMatch::Pci { .. } => 5,
        DeviceMatch::UsbHid { .. } | DeviceMatch::UsbInterface { .. } => 6,
    };
    n += 8 + 1;
    for cap in &m.capabilities {
        n += match *cap {
            DriverCapability::SimDevice { .. } => 8,
            DriverCapability::UsbHid { .. } => 6,
            DriverCapability::PciDma { .. } => 13,
            DriverCapability::IrqNotify { .. } => 5,
            DriverCapability::UsbInterface { .. } => 8,
            DriverCapability::PciMmio { .. } => 14,
            DriverCapability::PciIrq { .. } => 4,
        };
    }
    n += 1;
    Ok(n)
}

fn read_u8(data: &[u8], pos: &mut usize) -> Result<u8, &'static str> {
    let b = *data.get(*pos).ok_or("truncated driver store")?;
    *pos += 1;
    Ok(b)
}

fn read_u16(data: &[u8], pos: &mut usize) -> Result<u16, &'static str> {
    let end = pos.checked_add(2).ok_or("truncated driver store")?;
    let slice = data.get(*pos..end).ok_or("truncated driver store")?;
    *pos = end;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32(data: &[u8], pos: &mut usize) -> Result<u32, &'static str> {
    let end = pos.checked_add(4).ok_or("truncated driver store")?;
    let slice = data.get(*pos..end).ok_or("truncated driver store")?;
    *pos = end;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64(data: &[u8], pos: &mut usize) -> Result<u64, &'static str> {
    let end = pos.checked_add(8).ok_or("truncated driver store")?;
    let slice = data.get(*pos..end).ok_or("truncated driver store")?;
    *pos = end;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn read_hash(data: &[u8], pos: &mut usize) -> Result<[u8; 32], &'static str> {
    let end = pos.checked_add(32).ok_or("truncated driver store")?;
    let slice = data.get(*pos..end).ok_or("truncated driver store")?;
    *pos = end;
    let mut hash = [0u8; 32];
    hash.copy_from_slice(slice);
    Ok(hash)
}

fn read_str_slice<'a>(data: &'a [u8], pos: &mut usize) -> Result<&'a str, &'static str> {
    let len = usize::from(read_u16(data, pos)?);
    let end = pos
        .checked_add(len)
        .ok_or("truncated driver store string")?;
    let slice = data.get(*pos..end).ok_or("truncated driver store string")?;
    *pos = end;
    core::str::from_utf8(slice).map_err(|_| "invalid UTF-8 in driver store")
}

fn read_capability(data: &[u8], pos: &mut usize) -> Result<DriverCapability, &'static str> {
    match read_u8(data, pos)? {
        GRANT_KIND_SIM => Ok(DriverCapability::SimDevice {
            device_id: read_u32(data, pos)?,
            max_regs: read_u16(data, pos)?,
            allow_write: match read_u8(data, pos)? {
                0 => false,
                1 => true,
                _ => return Err("invalid allow_write flag"),
            },
        }),
        GRANT_KIND_USB_HID => Ok(DriverCapability::UsbHid {
            vendor_id: read_u16(data, pos)?,
            product_id: read_u16(data, pos)?,
            interface: read_u8(data, pos)?,
        }),
        GRANT_KIND_PCI_DMA => Ok(DriverCapability::PciDma {
            bus: read_u8(data, pos)?,
            dev: read_u8(data, pos)?,
            func: read_u8(data, pos)?,
            max_dma_bytes: usize::try_from(read_u64(data, pos)?)
                .map_err(|_| "pci dma size overflow")?,
            iommu_required: match read_u8(data, pos)? {
                0 => false,
                1 => true,
                _ => return Err("invalid iommu_required flag"),
            },
        }),
        GRANT_KIND_IRQ => Ok(DriverCapability::IrqNotify {
            device_id: read_u32(data, pos)?,
        }),
        GRANT_KIND_USB_INTERFACE => Ok(DriverCapability::UsbInterface {
            vendor_id: read_u16(data, pos)?,
            product_id: read_u16(data, pos)?,
            interface: read_u8(data, pos)?,
            allow_control: match read_u8(data, pos)? {
                0 => false,
                1 => true,
                _ => return Err("invalid allow_control flag"),
            },
            allow_bulk: match read_u8(data, pos)? {
                0 => false,
                1 => true,
                _ => return Err("invalid allow_bulk flag"),
            },
        }),
        GRANT_KIND_PCI_MMIO => Ok(DriverCapability::PciMmio {
            bus: read_u8(data, pos)?,
            dev: read_u8(data, pos)?,
            func: read_u8(data, pos)?,
            bar_index: read_u8(data, pos)?,
            max_bytes: usize::try_from(read_u64(data, pos)?)
                .map_err(|_| "pci mmio size overflow")?,
            allow_write: match read_u8(data, pos)? {
                0 => false,
                1 => true,
                _ => return Err("invalid allow_write flag"),
            },
        }),
        GRANT_KIND_PCI_IRQ => Ok(DriverCapability::PciIrq {
            bus: read_u8(data, pos)?,
            dev: read_u8(data, pos)?,
            func: read_u8(data, pos)?,
        }),
        _ => Err("invalid capability tag"),
    }
}

fn validate_manifest_structural_parts(p: &ManifestParts<'_>) -> Result<(), DriverPolicyError> {
    let name = p.name;
    let abi_version = p.abi_version;
    let revision = p.revision;
    let rollback_revision = p.rollback_revision;
    let source_sha256 = p.source_sha256;
    let elf_sha256 = p.elf_sha256;
    let device = p.device;
    let capabilities = p.capabilities;
    let dma_budget_bytes = p.dma_budget_bytes;
    if name.is_empty()
        || name.len() > 64
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(DriverPolicyError::InvalidName);
    }
    if abi_version != DRIVER_ABI_VERSION {
        return Err(DriverPolicyError::UnsupportedAbi(abi_version));
    }
    if elf_sha256 == [0u8; 32] || source_sha256 == Some([0u8; 32]) {
        return Err(DriverPolicyError::MissingHash);
    }
    if revision == 0 {
        return Err(DriverPolicyError::InvalidRollbackRevision);
    }
    if let Some(prev) = rollback_revision
        && prev >= revision
    {
        return Err(DriverPolicyError::InvalidRollbackRevision);
    }
    if capabilities.is_empty() {
        return Err(DriverPolicyError::NoCapabilities);
    }
    if capabilities.len() > MAX_DRIVER_GRANTS {
        return Err(DriverPolicyError::TooManyCapabilities);
    }
    if dma_budget_bytes > MAX_DRIVER_DMA_BYTES {
        return Err(DriverPolicyError::DmaBudgetExceeded);
    }

    let mut total_dma = 0usize;
    let mut pci_bdf: Option<(u8, u8, u8)> = None;
    let mut pci_dma_seen = false;
    let mut pci_irq_seen = false;
    let mut pci_mmio_bars = [false; 6];
    for (i, cap) in capabilities.iter().enumerate() {
        if capabilities[..i].contains(cap) {
            return Err(DriverPolicyError::DuplicateCapability);
        }
        match (device, *cap) {
            (
                DeviceMatch::Sim { device_id },
                DriverCapability::SimDevice {
                    device_id: cap_id,
                    max_regs,
                    ..
                },
            ) => {
                if cap_id != device_id {
                    return Err(DriverPolicyError::CapabilityDeviceMismatch);
                }
                if max_regs == 0 || max_regs > SIM_REG_COUNT {
                    return Err(DriverPolicyError::InvalidRegisterBounds);
                }
            }
            (DeviceMatch::Sim { device_id }, DriverCapability::IrqNotify { device_id: cap_id }) => {
                if cap_id != device_id {
                    return Err(DriverPolicyError::CapabilityDeviceMismatch);
                }
            }
            (
                DeviceMatch::UsbHid {
                    vendor_id,
                    product_id,
                    interface,
                },
                DriverCapability::UsbHid {
                    vendor_id: cv,
                    product_id: cp,
                    interface: ci,
                },
            ) => {
                if vendor_id == 0
                    || product_id == 0
                    || cv != vendor_id
                    || cp != product_id
                    || ci != interface
                {
                    return Err(DriverPolicyError::CapabilityDeviceMismatch);
                }
            }
            (
                DeviceMatch::UsbInterface {
                    vendor_id,
                    product_id,
                    interface,
                },
                DriverCapability::UsbInterface {
                    vendor_id: cv,
                    product_id: cp,
                    interface: ci,
                    allow_control,
                    allow_bulk,
                },
            ) => {
                if vendor_id == 0
                    || product_id == 0
                    || cv != vendor_id
                    || cp != product_id
                    || ci != interface
                    || (!allow_control && !allow_bulk)
                {
                    return Err(DriverPolicyError::CapabilityDeviceMismatch);
                }
            }
            (
                DeviceMatch::Pci {
                    vendor_id,
                    device_id,
                },
                DriverCapability::PciDma {
                    bus,
                    dev,
                    func,
                    max_dma_bytes,
                    iommu_required,
                },
            ) => {
                if vendor_id == 0 || device_id == 0 || dev >= 32 || func >= 8 {
                    return Err(DriverPolicyError::CapabilityDeviceMismatch);
                }
                if let Some(prev) = pci_bdf
                    && prev != (bus, dev, func)
                {
                    return Err(DriverPolicyError::CapabilityDeviceMismatch);
                }
                pci_bdf = Some((bus, dev, func));
                if pci_dma_seen {
                    return Err(DriverPolicyError::DuplicateCapability);
                }
                pci_dma_seen = true;
                if !iommu_required {
                    return Err(DriverPolicyError::IommuRequiredForDma);
                }
                if !(4096..=MAX_DRIVER_DMA_BYTES).contains(&max_dma_bytes)
                    || !max_dma_bytes.is_multiple_of(4096)
                {
                    return Err(DriverPolicyError::DmaBudgetExceeded);
                }
                total_dma = total_dma
                    .checked_add(max_dma_bytes)
                    .ok_or(DriverPolicyError::DmaBudgetExceeded)?;
            }
            (
                DeviceMatch::Pci {
                    vendor_id,
                    device_id,
                },
                DriverCapability::PciMmio {
                    bus,
                    dev,
                    func,
                    bar_index,
                    max_bytes,
                    ..
                },
            ) => {
                if vendor_id == 0 || device_id == 0 || dev >= 32 || func >= 8 || bar_index >= 6 {
                    return Err(DriverPolicyError::CapabilityDeviceMismatch);
                }
                if let Some(prev) = pci_bdf
                    && prev != (bus, dev, func)
                {
                    return Err(DriverPolicyError::CapabilityDeviceMismatch);
                }
                pci_bdf = Some((bus, dev, func));
                if pci_mmio_bars[usize::from(bar_index)] {
                    return Err(DriverPolicyError::DuplicateCapability);
                }
                pci_mmio_bars[usize::from(bar_index)] = true;
                if !(4..=MAX_DRIVER_MMIO_BYTES).contains(&max_bytes) || !max_bytes.is_multiple_of(4)
                {
                    return Err(DriverPolicyError::InvalidRegisterBounds);
                }
            }
            (
                DeviceMatch::Pci {
                    vendor_id,
                    device_id,
                },
                DriverCapability::PciIrq { bus, dev, func },
            ) => {
                if vendor_id == 0 || device_id == 0 || dev >= 32 || func >= 8 {
                    return Err(DriverPolicyError::CapabilityDeviceMismatch);
                }
                if let Some(prev) = pci_bdf
                    && prev != (bus, dev, func)
                {
                    return Err(DriverPolicyError::CapabilityDeviceMismatch);
                }
                pci_bdf = Some((bus, dev, func));
                if pci_irq_seen {
                    return Err(DriverPolicyError::DuplicateCapability);
                }
                pci_irq_seen = true;
            }
            _ => return Err(DriverPolicyError::CapabilityDeviceMismatch),
        }
    }
    if total_dma > dma_budget_bytes {
        return Err(DriverPolicyError::DmaBudgetMismatch);
    }
    Ok(())
}

fn validate_manifest_wire<'a>(
    data: &'a [u8],
    pos: &mut usize,
    has_launch_mode: bool,
) -> Result<&'a str, &'static str> {
    let name = read_str_slice(data, pos)?;
    let abi_version = read_u64(data, pos)?;
    let revision = read_u32(data, pos)?;
    let rollback_revision = match read_u8(data, pos)? {
        0 => None,
        1 => Some(read_u32(data, pos)?),
        _ => return Err("invalid rollback flag"),
    };
    let source_sha256 = match read_u8(data, pos)? {
        0 => None,
        1 => Some(read_hash(data, pos)?),
        _ => return Err("invalid source_sha256 flag"),
    };
    let elf_sha256 = read_hash(data, pos)?;
    let device = match read_u8(data, pos)? {
        1 => DeviceMatch::Sim {
            device_id: read_u32(data, pos)?,
        },
        2 => DeviceMatch::UsbHid {
            vendor_id: read_u16(data, pos)?,
            product_id: read_u16(data, pos)?,
            interface: read_u8(data, pos)?,
        },
        3 => DeviceMatch::Pci {
            vendor_id: read_u16(data, pos)?,
            device_id: read_u16(data, pos)?,
        },
        4 => DeviceMatch::UsbInterface {
            vendor_id: read_u16(data, pos)?,
            product_id: read_u16(data, pos)?,
            interface: read_u8(data, pos)?,
        },
        _ => return Err("invalid device match tag"),
    };
    let dma_budget_bytes =
        usize::try_from(read_u64(data, pos)?).map_err(|_| "dma budget overflow")?;
    let cap_count = usize::from(read_u8(data, pos)?);
    if cap_count > MAX_DRIVER_GRANTS {
        return Err("too many capabilities in manifest");
    }
    let mut caps = [DriverCapability::IrqNotify { device_id: 0 }; MAX_DRIVER_GRANTS];
    for slot in &mut caps[..cap_count] {
        *slot = read_capability(data, pos)?;
    }
    if has_launch_mode {
        match read_u8(data, pos)? {
            0 | 1 => {}
            _ => return Err("invalid launch_mode flag"),
        }
    }
    validate_manifest_structural_parts(&ManifestParts {
        name,
        abi_version,
        revision,
        rollback_revision,
        source_sha256,
        elf_sha256,
        device,
        capabilities: &caps[..cap_count],
        dma_budget_bytes,
    })
    .map_err(|_| "corrupt driver manifest")?;
    Ok(name)
}

fn decode_manifest_into(
    data: &[u8],
    pos: &mut usize,
    has_launch_mode: bool,
    out: &mut DriverManifest,
) -> Result<(), &'static str> {
    let name = read_str_slice(data, pos)?;
    out.name.clear();
    out.name.push_str(name);
    out.abi_version = read_u64(data, pos)?;
    out.revision = read_u32(data, pos)?;
    out.rollback_revision = match read_u8(data, pos)? {
        0 => None,
        1 => Some(read_u32(data, pos)?),
        _ => return Err("invalid rollback flag"),
    };
    out.source_sha256 = match read_u8(data, pos)? {
        0 => None,
        1 => Some(read_hash(data, pos)?),
        _ => return Err("invalid source_sha256 flag"),
    };
    out.elf_sha256 = read_hash(data, pos)?;
    out.device = match read_u8(data, pos)? {
        1 => DeviceMatch::Sim {
            device_id: read_u32(data, pos)?,
        },
        2 => DeviceMatch::UsbHid {
            vendor_id: read_u16(data, pos)?,
            product_id: read_u16(data, pos)?,
            interface: read_u8(data, pos)?,
        },
        3 => DeviceMatch::Pci {
            vendor_id: read_u16(data, pos)?,
            device_id: read_u16(data, pos)?,
        },
        4 => DeviceMatch::UsbInterface {
            vendor_id: read_u16(data, pos)?,
            product_id: read_u16(data, pos)?,
            interface: read_u8(data, pos)?,
        },
        _ => return Err("invalid device match tag"),
    };
    out.dma_budget_bytes =
        usize::try_from(read_u64(data, pos)?).map_err(|_| "dma budget overflow")?;
    let cap_count = usize::from(read_u8(data, pos)?);
    if cap_count > MAX_DRIVER_GRANTS {
        return Err("too many capabilities in manifest");
    }
    out.capabilities.clear();
    if out.capabilities.capacity() < cap_count {
        out.capabilities.reserve(cap_count);
    }
    for _ in 0..cap_count {
        out.capabilities.push(read_capability(data, pos)?);
    }
    out.launch_mode = if has_launch_mode {
        match read_u8(data, pos)? {
            0 => DriverLaunchMode::OneShot,
            1 => DriverLaunchMode::Service,
            _ => return Err("invalid launch_mode flag"),
        }
    } else {
        DriverLaunchMode::OneShot
    };
    Ok(())
}

fn encode_manifest_to<S: StoreSink>(cur: &mut S, m: &DriverManifest) -> Result<(), &'static str> {
    cur.write_str(&m.name)?;
    cur.write_u64(m.abi_version)?;
    cur.write_u32(m.revision)?;
    match m.rollback_revision {
        Some(r) => {
            cur.write_u8(1)?;
            cur.write_u32(r)?;
        }
        None => cur.write_u8(0)?,
    }
    match m.source_sha256 {
        Some(hash) => {
            cur.write_u8(1)?;
            cur.write_bytes(&hash)?;
        }
        None => cur.write_u8(0)?,
    }
    cur.write_bytes(&m.elf_sha256)?;
    match m.device {
        DeviceMatch::Sim { device_id } => {
            cur.write_u8(1)?;
            cur.write_u32(device_id)?;
        }
        DeviceMatch::UsbHid {
            vendor_id,
            product_id,
            interface,
        } => {
            cur.write_u8(2)?;
            cur.write_u16(vendor_id)?;
            cur.write_u16(product_id)?;
            cur.write_u8(interface)?;
        }
        DeviceMatch::Pci {
            vendor_id,
            device_id,
        } => {
            cur.write_u8(3)?;
            cur.write_u16(vendor_id)?;
            cur.write_u16(device_id)?;
        }
        DeviceMatch::UsbInterface {
            vendor_id,
            product_id,
            interface,
        } => {
            cur.write_u8(4)?;
            cur.write_u16(vendor_id)?;
            cur.write_u16(product_id)?;
            cur.write_u8(interface)?;
        }
    }
    cur.write_u64(m.dma_budget_bytes as u64)?;
    let cap_count = u8::try_from(m.capabilities.len()).map_err(|_| "too many capabilities")?;
    cur.write_u8(cap_count)?;
    for cap in &m.capabilities {
        match *cap {
            DriverCapability::SimDevice {
                device_id,
                max_regs,
                allow_write,
            } => {
                cur.write_u8(GRANT_KIND_SIM)?;
                cur.write_u32(device_id)?;
                cur.write_u16(max_regs)?;
                cur.write_u8(u8::from(allow_write))?;
            }
            DriverCapability::UsbHid {
                vendor_id,
                product_id,
                interface,
            } => {
                cur.write_u8(GRANT_KIND_USB_HID)?;
                cur.write_u16(vendor_id)?;
                cur.write_u16(product_id)?;
                cur.write_u8(interface)?;
            }
            DriverCapability::PciDma {
                bus,
                dev,
                func,
                max_dma_bytes,
                iommu_required,
            } => {
                cur.write_u8(GRANT_KIND_PCI_DMA)?;
                cur.write_u8(bus)?;
                cur.write_u8(dev)?;
                cur.write_u8(func)?;
                cur.write_u64(max_dma_bytes as u64)?;
                cur.write_u8(u8::from(iommu_required))?;
            }
            DriverCapability::IrqNotify { device_id } => {
                cur.write_u8(GRANT_KIND_IRQ)?;
                cur.write_u32(device_id)?;
            }
            DriverCapability::UsbInterface {
                vendor_id,
                product_id,
                interface,
                allow_control,
                allow_bulk,
            } => {
                cur.write_u8(GRANT_KIND_USB_INTERFACE)?;
                cur.write_u16(vendor_id)?;
                cur.write_u16(product_id)?;
                cur.write_u8(interface)?;
                cur.write_u8(u8::from(allow_control))?;
                cur.write_u8(u8::from(allow_bulk))?;
            }
            DriverCapability::PciMmio {
                bus,
                dev,
                func,
                bar_index,
                max_bytes,
                allow_write,
            } => {
                cur.write_u8(GRANT_KIND_PCI_MMIO)?;
                cur.write_u8(bus)?;
                cur.write_u8(dev)?;
                cur.write_u8(func)?;
                cur.write_u8(bar_index)?;
                cur.write_u64(max_bytes as u64)?;
                cur.write_u8(u8::from(allow_write))?;
            }
            DriverCapability::PciIrq { bus, dev, func } => {
                cur.write_u8(GRANT_KIND_PCI_IRQ)?;
                cur.write_u8(bus)?;
                cur.write_u8(dev)?;
                cur.write_u8(func)?;
            }
        }
    }
    cur.write_u8(match m.launch_mode {
        DriverLaunchMode::OneShot => 0,
        DriverLaunchMode::Service => 1,
    })?;
    Ok(())
}

fn decode_manifest(
    data: &[u8],
    pos: &mut usize,
    has_launch_mode: bool,
) -> Result<DriverManifest, &'static str> {
    let mut out = DriverManifest {
        name: String::new(),
        abi_version: 0,
        revision: 0,
        rollback_revision: None,
        source_sha256: None,
        elf_sha256: [0u8; 32],
        device: DeviceMatch::Sim { device_id: 0 },
        capabilities: Vec::new(),
        dma_budget_bytes: 0,
        launch_mode: DriverLaunchMode::OneShot,
    };
    decode_manifest_into(data, pos, has_launch_mode, &mut out)?;
    Ok(out)
}
