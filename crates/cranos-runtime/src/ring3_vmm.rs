//! Isolated Ring-3 VMM service contract, typed wire codecs, strict-`W^X` ELF64 VMM service binary,
//! and restart/fault supervisor (#2).
//!
//! Moves Ring-0 VMM responsibilities out of `crates/cranos-kernel/src/svm.rs` into an isolated
//! Ring-3 (`CPL=3`) service process with zero direct hardware or guest-RAM grants:
//! - Linux x86-64 `boot_params`, e820 memory map, and kernel command-line builder;
//! - `virtio-mmio` v2 device register state machine and split-virtqueue descriptor-chain validator;
//! - 4-level and 5-level (`CR4.LA57`) guest GVA -> GPA page-table walker over read-only snapshots;
//! - Guest window surface transport validation (`HC_WINDOW_PRESENT_GVA`) and input event queue
//!   (`HC_WINDOW_POLL_EVENT`).
//!
//! Ring 0 retains only the minimal privileged virtualization substrate: VMCB/`VMRUN`, nested page
//! tables (NPT), ASIDs, interrupt injection, and IOMMU domains.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

use crate::driver_sdk::DRV_OP_PCI_MMIO_READ;
use crate::driver_service::SVC_MAX_PAYLOAD_LEN;
use crate::kernel_gpu_vulkan_livewin_hotpath::{push_bool, push_hex_u64_0x16, write_u64_dec_into};
use crate::ring3_services::{
    CC_A, CC_AE, CC_B, CC_E, CC_NE, CORE_SERVICE_BACKOFF_BASE_NS, CORE_SERVICE_BACKOFF_MAX_NS,
    CoreServiceBudget, R8, R9, R10, R11, R12, R13, R14, R15, RAX, RBP, RBX, RCX, RDI, RDX,
    RING3_CORE_NO_SPAWN_DEPTH, RSI, RestartDecision, Ring3FaultInjection, SVC_CODE_VA,
    SVC_DATA_PAGES, ServiceHealthState, X64Asm, emit_service_preamble_at, fnv1a32,
    wrap_service_elf_pages,
};
use crate::surface::{MAX_SURFACE_H, MAX_SURFACE_W};
use crate::worker::{
    COMPACT_SERVICE_STACK_LEN, EACCES, EAGAIN, EFAULT, EINVAL, ELOOP, WORKER_PAGE,
};

/// Privileged hypervisor mechanisms that remain in Ring 0.
pub const RING0_RETAINED_RESPONSIBILITIES: [&str; 5] = [
    "vmcb_vmrun",
    "nested_page_tables",
    "asids",
    "interrupt_injection",
    "iommu_domains",
];

/// VMM responsibilities moved out of Ring 0 into the isolated Ring-3 VMM service.
pub const RING3_MOVED_RESPONSIBILITIES: [&str; 4] = [
    "boot_params",
    "virtio_devices",
    "gva_page_table_walk",
    "window_surface_transport",
];

/// Wire opcode: build validated Linux x86-64 `boot_params` header, e820 table, and cmdline hash.
pub const OP_VMM_BUILD_BOOT_PARAMS: u8 = 0x11;
/// Wire opcode: `virtio-mmio` v2 register read/write and split-virtqueue descriptor validation.
pub const OP_VMM_VIRTIO_MMIO: u8 = 0x12;
/// Wire opcode: 4-level and 5-level (`LA57`) guest GVA -> GPA page-table walk in Ring 3.
pub const OP_VMM_WALK_GVA: u8 = 0x13;
/// Wire opcode: guest window surface transport (`HC_WINDOW_PRESENT_GVA` / `HC_WINDOW_POLL_EVENT`).
pub const OP_VMM_WINDOW_TRANSPORT: u8 = 0x14;

/// `OP_VMM_VIRTIO_MMIO` sub-operation: initialize device registers and reset queues.
pub const VIRTIO_SUBOP_INIT: u8 = 0;
/// `OP_VMM_VIRTIO_MMIO` sub-operation: read 32-bit MMIO register.
pub const VIRTIO_SUBOP_READ32: u8 = 1;
/// `OP_VMM_VIRTIO_MMIO` sub-operation: write 32-bit MMIO register.
pub const VIRTIO_SUBOP_WRITE32: u8 = 2;
/// `OP_VMM_VIRTIO_MMIO` sub-operation: validate split-virtqueue descriptor chain bounds and cycles.
pub const VIRTIO_SUBOP_VALIDATE_VIRTQ: u8 = 3;

/// `OP_VMM_WINDOW_TRANSPORT` sub-operation: validate `HC_WINDOW_PRESENT_GVA` geometry and span.
pub const WINDOW_SUBOP_PRESENT_VALIDATE: u8 = 0;
/// `OP_VMM_WINDOW_TRANSPORT` sub-operation: enqueue a 64-bit input event into Ring-3's ring.
pub const WINDOW_SUBOP_PUSH_EVENT: u8 = 1;
/// `OP_VMM_WINDOW_TRANSPORT` sub-operation: pop the oldest 64-bit input event (`HC_WINDOW_POLL_EVENT`).
pub const WINDOW_SUBOP_POLL_EVENT: u8 = 2;

/// VirtIO MMIO v2 magic (`"virt"`).
pub const VIRTIO_MMIO_MAGIC: u32 = 0x7472_6976;
/// CranOS VirtIO MMIO vendor ID (`"CRAN"`).
pub const VIRTIO_MMIO_VENDOR_CRAN: u32 = 0x4352_414E;
/// Maximum VirtIO split-virtqueue descriptors validated in one Ring-3 IPC request.
pub const RING3_VMM_MAX_VIRTQ_DESCS: usize = 64;
/// Maximum read-only guest page-table snapshot entries per GVA walk request.
pub const RING3_VMM_MAX_PT_ENTRIES: usize = 16;
/// Maximum Linux kernel command-line bytes accepted by the Ring-3 boot-params builder.
pub const RING3_VMM_MAX_CMDLINE_BYTES: usize = 1024;
/// Maximum Linux e820 entries emitted by the Ring-3 boot-params builder.
pub const RING3_VMM_MAX_E820_ENTRIES: usize = 4;
/// Capacity of the persistent Ring-3 window input event ring.
pub const RING3_VMM_WINDOW_EVENT_RING_CAP: usize = 32;
/// Maximum total framebuffer stride * height span accepted by Ring-3 window transport (128 MiB).
pub const RING3_VMM_MAX_WINDOW_SPAN_BYTES: u64 = 128 << 20;
/// Virtual PCI ECAM base GPA reserved in e820 when passthrough ECAM is enabled.
pub const RING3_VMM_VIRTUAL_ECAM_BASE: u64 = 0xF800_0000;
/// Virtual PCI ECAM size in bytes (1 MiB).
pub const RING3_VMM_VIRTUAL_ECAM_SIZE: u64 = 0x0010_0000;
/// Minimum valid guest low RAM size (2 MiB).
pub const RING3_VMM_MIN_LOW_RAM_BYTES: u64 = 0x0020_0000;
/// Standard Linux x86-64 boot protocol signature (`boot_params[0x1FE..0x200]`).
pub const LINUX_BOOT_FLAG: u16 = 0xAA55;
/// Standard Linux x86-64 setup header magic `"HdrS"` (`boot_params[0x202..0x206]`).
pub const LINUX_HDR_MAGIC: u32 = 0x5372_6448;
/// Linux x86-64 unassigned/custom bootloader ID (`boot_params[0x210]`).
pub const LINUX_TYPE_OF_LOADER_CUSTOM: u8 = 0xFF;

/// VirtIO descriptor flag: buffer continues via `next`.
pub const VRING_DESC_F_NEXT: u16 = 1;
/// VirtIO descriptor flag: device-writable buffer.
pub const VRING_DESC_F_WRITE: u16 = 2;

/// GVA walk flag: enable 5-level paging (`CR4.LA57`, 57-bit canonical addresses).
pub const GVA_WALK_FLAG_LA57: u8 = 1 << 0;
/// GVA walk flag: require `WRITABLE` bit (`1 << 1`) at every page-table level.
pub const GVA_WALK_FLAG_WRITE: u8 = 1 << 1;
/// GVA walk flag: require `USER` bit (`1 << 2`) at every page-table level.
pub const GVA_WALK_FLAG_USER: u8 = 1 << 2;

/// Window surface pixel format: `ARGB8888`.
pub const WINDOW_FMT_ARGB8888: u8 = 0;
/// Window surface pixel format: `XRGB8888`.
pub const WINDOW_FMT_XRGB8888: u8 = 1;

/// Re-exported spawn-depth ceiling preventing the Ring-3 VMM from spawning child processes.
pub const RING3_VMM_NO_SPAWN_DEPTH: u8 = RING3_CORE_NO_SPAWN_DEPTH;

// Number of RX text pages mapped for the Ring-3 VMM service ELF.
const VMM_CODE_PAGES: usize = 2;
const VMM_DATA_VA: u64 = SVC_CODE_VA + ((VMM_CODE_PAGES + 1) * WORKER_PAGE) as u64;
const VMM_REQ_VA: u64 = VMM_DATA_VA;
const VMM_REP_VA: u64 = VMM_DATA_VA + 0x1100;
const VMM_SCRATCH_VA: u64 = VMM_DATA_VA + 0x2200;

/// Default resource and isolation budget for the Ring-3 VMM service.
pub const fn default_vmm_service_budget() -> CoreServiceBudget {
    CoreServiceBudget {
        memory_limit: 32 << 20,
        stack_len: COMPACT_SERVICE_STACK_LEN,
        max_request_bytes: SVC_MAX_PAYLOAD_LEN,
        slice_ms: 8,
        timeout_ns: 500_000_000,
        max_restarts: 8,
        readonly_workspace: true,
    }
}

/// Fault classification reported by [`Ring3GvaWalkReply`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GvaWalkFaultReason {
    None = 0,
    NonCanonical = 1,
    MissingPte = 2,
    NotPresent = 3,
    PermissionDenied = 4,
    ReservedPsBit = 5,
    GpaOutOfBounds = 6,
}

impl GvaWalkFaultReason {
    /// Decodes a wire fault-reason byte.
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::None),
            1 => Some(Self::NonCanonical),
            2 => Some(Self::MissingPte),
            3 => Some(Self::NotPresent),
            4 => Some(Self::PermissionDenied),
            5 => Some(Self::ReservedPsBit),
            6 => Some(Self::GpaOutOfBounds),
            _ => None,
        }
    }

    /// Machine-readable snake_case label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::NonCanonical => "non_canonical",
            Self::MissingPte => "missing_pte",
            Self::NotPresent => "not_present",
            Self::PermissionDenied => "permission_denied",
            Self::ReservedPsBit => "reserved_ps_bit",
            Self::GpaOutOfBounds => "gpa_out_of_bounds",
        }
    }
}

/// Decoded leaf page size returned by [`Ring3GvaWalkReply`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GvaLeafPageSize {
    None = 0,
    Page4KiB = 1,
    Page2MiB = 2,
    Page1GiB = 3,
}

impl GvaLeafPageSize {
    /// Decodes a wire page-size tag byte.
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::None),
            1 => Some(Self::Page4KiB),
            2 => Some(Self::Page2MiB),
            3 => Some(Self::Page1GiB),
            _ => None,
        }
    }

    /// Page size in bytes (`0` when translation failed).
    pub const fn bytes(self) -> u64 {
        match self {
            Self::None => 0,
            Self::Page4KiB => 4096,
            Self::Page2MiB => 2 << 20,
            Self::Page1GiB => 1 << 30,
        }
    }
}

/// Request payload for `OP_VMM_BUILD_BOOT_PARAMS`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ring3BootParamsReq<'a> {
    pub low_ram_bytes: u64,
    pub high_ram_start: u64,
    pub high_ram_end: u64,
    pub include_ecam: bool,
    pub ramdisk_addr: u64,
    pub ramdisk_size: u64,
    pub cmdline: &'a [u8],
}

impl<'a> Ring3BootParamsReq<'a> {
    /// Fixed header length before `cmdline` bytes.
    pub const HDR_LEN: usize = 48;

    /// Encodes the boot-params request into `out`.
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), i32> {
        if self.cmdline.len() > RING3_VMM_MAX_CMDLINE_BYTES {
            return Err(EINVAL as i32);
        }
        let total = Self::HDR_LEN + self.cmdline.len();
        if total > SVC_MAX_PAYLOAD_LEN {
            return Err(EINVAL as i32);
        }
        out.clear();
        out.reserve(total);
        out.push(OP_VMM_BUILD_BOOT_PARAMS);
        out.push(u8::from(self.include_ecam));
        out.extend_from_slice(&(self.cmdline.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&self.low_ram_bytes.to_le_bytes());
        out.extend_from_slice(&self.high_ram_start.to_le_bytes());
        out.extend_from_slice(&self.high_ram_end.to_le_bytes());
        out.extend_from_slice(&self.ramdisk_addr.to_le_bytes());
        out.extend_from_slice(&self.ramdisk_size.to_le_bytes());
        out.extend_from_slice(self.cmdline);
        Ok(())
    }
}

/// Single 20-byte Linux e820 memory map entry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct E820Entry {
    pub addr: u64,
    pub size: u64,
    pub entry_type: u32,
}

/// Decoded reply produced in Ring 3 (`CPL=3`) by `OP_VMM_BUILD_BOOT_PARAMS`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ring3BootParamsReply {
    pub cpl: u16,
    pub e820_count: u8,
    pub type_of_loader: u8,
    pub boot_flag: u16,
    pub cmdline_len: u16,
    pub hdr_magic: u32,
    pub cmdline_fnv32: u32,
    pub ramdisk_image: u32,
    pub ramdisk_size: u32,
    pub usable_ram_bytes: u64,
    pub e820_raw: [u8; RING3_VMM_MAX_E820_ENTRIES * 20],
}

impl Ring3BootParamsReply {
    /// Wire length of the reply payload in bytes.
    pub const WIRE_LEN: usize = 32 + RING3_VMM_MAX_E820_ENTRIES * 20;

    /// Decodes a `Ring3BootParamsReply` from raw reply bytes.
    pub fn decode(raw: &[u8]) -> Option<Self> {
        if raw.len() < Self::WIRE_LEN {
            return None;
        }
        let e820_count = raw[2];
        if usize::from(e820_count) > RING3_VMM_MAX_E820_ENTRIES {
            return None;
        }
        let mut e820_raw = [0u8; RING3_VMM_MAX_E820_ENTRIES * 20];
        e820_raw.copy_from_slice(&raw[32..Self::WIRE_LEN]);
        Some(Self {
            cpl: u16::from_le_bytes([raw[0], raw[1]]),
            e820_count,
            type_of_loader: raw[3],
            boot_flag: u16::from_le_bytes([raw[4], raw[5]]),
            cmdline_len: u16::from_le_bytes([raw[6], raw[7]]),
            hdr_magic: u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
            cmdline_fnv32: u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]),
            ramdisk_image: u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]),
            ramdisk_size: u32::from_le_bytes([raw[20], raw[21], raw[22], raw[23]]),
            usable_ram_bytes: u64::from_le_bytes([
                raw[24], raw[25], raw[26], raw[27], raw[28], raw[29], raw[30], raw[31],
            ]),
            e820_raw,
        })
    }

    /// Returns the packed e820 slice (`e820_count * 20` bytes) ready to copy into `boot_params + 0x2D0`.
    pub fn e820_bytes(&self) -> &[u8] {
        &self.e820_raw[..usize::from(self.e820_count) * 20]
    }

    /// Returns the decoded `index`-th e820 entry if `< e820_count`.
    pub fn entry(&self, index: usize) -> Option<E820Entry> {
        if index >= usize::from(self.e820_count) {
            return None;
        }
        let b = &self.e820_raw[index * 20..(index + 1) * 20];
        Some(E820Entry {
            addr: u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
            size: u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]),
            entry_type: u32::from_le_bytes([b[16], b[17], b[18], b[19]]),
        })
    }

    /// Stamps the validated Ring-3 fields and e820 table into a 4 KiB Linux `boot_params` zero page.
    pub fn apply_to_zero_page(&self, zero_page: &mut [u8; 4096], cmdline_gpa: u32) {
        zero_page[0x1E8] = self.e820_count;
        zero_page[0x1FE..0x200].copy_from_slice(&self.boot_flag.to_le_bytes());
        zero_page[0x202..0x206].copy_from_slice(&self.hdr_magic.to_le_bytes());
        zero_page[0x210] = self.type_of_loader;
        zero_page[0x218..0x21C].copy_from_slice(&self.ramdisk_image.to_le_bytes());
        zero_page[0x21C..0x220].copy_from_slice(&self.ramdisk_size.to_le_bytes());
        zero_page[0x228..0x22C].copy_from_slice(&cmdline_gpa.to_le_bytes());
        let bytes = self.e820_bytes();
        zero_page[0x2D0..0x2D0 + bytes.len()].copy_from_slice(bytes);
    }
}

/// Decoded reply produced in Ring 3 (`CPL=3`) for VirtIO-MMIO v2 `INIT` / `READ32` / `WRITE32`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ring3VirtioMmioReply {
    pub cpl: u16,
    pub subop: u8,
    pub notify_triggered: bool,
    pub value: u32,
    pub status: u32,
    pub irq_status: u32,
    pub notifies: u32,
    pub queue_sel: u32,
}

impl Ring3VirtioMmioReply {
    /// Wire length of the reply payload in bytes.
    pub const WIRE_LEN: usize = 24;

    /// Encodes a VirtIO-MMIO v2 `INIT` request into `out`.
    pub fn encode_init(
        device_id: u32,
        feat_lo: u32,
        queue_count: u8,
        queue_max_size: u32,
        cfg_u64: u64,
        out: &mut Vec<u8>,
    ) -> Result<(), i32> {
        if queue_count == 0
            || queue_count > 3
            || queue_max_size == 0
            || queue_max_size > RING3_VMM_MAX_VIRTQ_DESCS as u32
        {
            return Err(EINVAL as i32);
        }
        out.clear();
        out.reserve(24);
        out.push(OP_VMM_VIRTIO_MMIO);
        out.push(VIRTIO_SUBOP_INIT);
        out.push(queue_count);
        out.push(0);
        out.extend_from_slice(&device_id.to_le_bytes());
        out.extend_from_slice(&feat_lo.to_le_bytes());
        out.extend_from_slice(&queue_max_size.to_le_bytes());
        out.extend_from_slice(&cfg_u64.to_le_bytes());
        Ok(())
    }

    /// Encodes a VirtIO-MMIO v2 `READ32` request into `out`.
    pub fn encode_read32(reg_off: u32, out: &mut Vec<u8>) {
        out.clear();
        out.reserve(16);
        out.push(OP_VMM_VIRTIO_MMIO);
        out.push(VIRTIO_SUBOP_READ32);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&reg_off.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
    }

    /// Encodes a VirtIO-MMIO v2 `WRITE32` request into `out`.
    pub fn encode_write32(reg_off: u32, val: u32, out: &mut Vec<u8>) {
        out.clear();
        out.reserve(16);
        out.push(OP_VMM_VIRTIO_MMIO);
        out.push(VIRTIO_SUBOP_WRITE32);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&reg_off.to_le_bytes());
        out.extend_from_slice(&val.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
    }

    /// Decodes a `Ring3VirtioMmioReply` from raw reply bytes.
    pub fn decode(raw: &[u8]) -> Option<Self> {
        if raw.len() < Self::WIRE_LEN {
            return None;
        }
        Some(Self {
            cpl: u16::from_le_bytes([raw[0], raw[1]]),
            subop: raw[2],
            notify_triggered: raw[3] != 0,
            value: u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
            status: u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
            irq_status: u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]),
            notifies: u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]),
            queue_sel: u32::from_le_bytes([raw[20], raw[21], raw[22], raw[23]]),
        })
    }
}

/// One VirtIO 1.x split-virtqueue descriptor passed to Ring-3 descriptor-chain validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ring3VirtqDesc {
    pub addr: u64,
    pub len: u32,
    pub flags: u16,
    pub next: u16,
}

/// Decoded reply produced in Ring 3 (`CPL=3`) by `VIRTIO_SUBOP_VALIDATE_VIRTQ`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ring3VirtqValidateReply {
    pub cpl: u16,
    pub chain_len: u16,
    pub last_idx: u32,
    pub readable_bytes: u64,
    pub writable_bytes: u64,
}

impl Ring3VirtqValidateReply {
    /// Wire length of the reply payload in bytes.
    pub const WIRE_LEN: usize = 24;

    /// Encodes a split-virtqueue descriptor-chain validation request into `out`.
    pub fn encode_request(
        head_idx: u16,
        guest_ram_limit: u64,
        descs: &[Ring3VirtqDesc],
        out: &mut Vec<u8>,
    ) -> Result<(), i32> {
        if descs.is_empty() || descs.len() > RING3_VMM_MAX_VIRTQ_DESCS {
            return Err(EINVAL as i32);
        }
        let total = 24 + descs.len() * 16;
        if total > SVC_MAX_PAYLOAD_LEN {
            return Err(EINVAL as i32);
        }
        out.clear();
        out.reserve(total);
        out.push(OP_VMM_VIRTIO_MMIO);
        out.push(VIRTIO_SUBOP_VALIDATE_VIRTQ);
        out.extend_from_slice(&head_idx.to_le_bytes());
        out.extend_from_slice(&(descs.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&guest_ram_limit.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        for d in descs {
            out.extend_from_slice(&d.addr.to_le_bytes());
            out.extend_from_slice(&d.len.to_le_bytes());
            out.extend_from_slice(&d.flags.to_le_bytes());
            out.extend_from_slice(&d.next.to_le_bytes());
        }
        Ok(())
    }

    /// Decodes a `Ring3VirtqValidateReply` from raw reply bytes.
    pub fn decode(raw: &[u8]) -> Option<Self> {
        if raw.len() < Self::WIRE_LEN {
            return None;
        }
        Some(Self {
            cpl: u16::from_le_bytes([raw[0], raw[1]]),
            chain_len: u16::from_le_bytes([raw[2], raw[3]]),
            last_idx: u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
            readable_bytes: u64::from_le_bytes([
                raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
            ]),
            writable_bytes: u64::from_le_bytes([
                raw[16], raw[17], raw[18], raw[19], raw[20], raw[21], raw[22], raw[23],
            ]),
        })
    }
}

/// One read-only `(entry_gpa, pte_value)` guest page-table snapshot entry for Ring-3 GVA walking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ring3GvaWalkEntry {
    pub entry_gpa: u64,
    pub pte_value: u64,
}

/// Decoded reply produced in Ring 3 (`CPL=3`) by `OP_VMM_WALK_GVA`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ring3GvaWalkReply {
    pub cpl: u16,
    pub levels_walked: u8,
    pub page_size: GvaLeafPageSize,
    pub fault_reason: GvaWalkFaultReason,
    pub gpa: u64,
    pub leaf_pte: u64,
}

impl Ring3GvaWalkReply {
    /// Wire length of the reply payload in bytes.
    pub const WIRE_LEN: usize = 24;

    /// Encodes a 4-level or 5-level (`LA57`) guest GVA walk request into `out`.
    pub fn encode_request(
        flags: u8,
        cr3: u64,
        gva: u64,
        guest_ram_limit: u64,
        entries: &[Ring3GvaWalkEntry],
        out: &mut Vec<u8>,
    ) -> Result<(), i32> {
        if entries.is_empty() || entries.len() > RING3_VMM_MAX_PT_ENTRIES {
            return Err(EINVAL as i32);
        }
        let total = 32 + entries.len() * 16;
        if total > SVC_MAX_PAYLOAD_LEN {
            return Err(EINVAL as i32);
        }
        out.clear();
        out.reserve(total);
        out.push(OP_VMM_WALK_GVA);
        out.push(flags);
        out.push(entries.len() as u8);
        out.push(0);
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&cr3.to_le_bytes());
        out.extend_from_slice(&gva.to_le_bytes());
        out.extend_from_slice(&guest_ram_limit.to_le_bytes());
        for e in entries {
            out.extend_from_slice(&e.entry_gpa.to_le_bytes());
            out.extend_from_slice(&e.pte_value.to_le_bytes());
        }
        Ok(())
    }

    /// Decodes a `Ring3GvaWalkReply` from raw reply bytes.
    pub fn decode(raw: &[u8]) -> Option<Self> {
        if raw.len() < Self::WIRE_LEN {
            return None;
        }
        let page_size = GvaLeafPageSize::from_u8(raw[3])?;
        let fault_reason = GvaWalkFaultReason::from_u8(raw[4])?;
        Some(Self {
            cpl: u16::from_le_bytes([raw[0], raw[1]]),
            levels_walked: raw[2],
            page_size,
            fault_reason,
            gpa: u64::from_le_bytes([
                raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
            ]),
            leaf_pte: u64::from_le_bytes([
                raw[16], raw[17], raw[18], raw[19], raw[20], raw[21], raw[22], raw[23],
            ]),
        })
    }
}

/// Decoded reply produced in Ring 3 (`CPL=3`) by `WINDOW_SUBOP_PRESENT_VALIDATE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ring3WindowSurfaceReply {
    pub cpl: u16,
    pub subop: u8,
    pub accepted: bool,
    pub page_count: u32,
    pub row_bytes: u32,
    pub presents_ok: u32,
    pub total_bytes: u64,
}

impl Ring3WindowSurfaceReply {
    /// Wire length of the reply payload in bytes.
    pub const WIRE_LEN: usize = 24;

    /// Encodes an `HC_WINDOW_PRESENT_GVA` / `HC_WINDOW_XRGB_GVA` geometry validation request.
    pub fn encode_present_request(
        format_code: u8,
        width: u32,
        height: u32,
        stride: u32,
        base_gva: u64,
        out: &mut Vec<u8>,
    ) {
        out.clear();
        out.reserve(32);
        out.push(OP_VMM_WINDOW_TRANSPORT);
        out.push(WINDOW_SUBOP_PRESENT_VALIDATE);
        out.push(format_code);
        out.push(0);
        out.extend_from_slice(&width.to_le_bytes());
        out.extend_from_slice(&height.to_le_bytes());
        out.extend_from_slice(&stride.to_le_bytes());
        out.extend_from_slice(&base_gva.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
    }

    /// Decodes a `Ring3WindowSurfaceReply` from raw reply bytes.
    pub fn decode(raw: &[u8]) -> Option<Self> {
        if raw.len() < Self::WIRE_LEN {
            return None;
        }
        Some(Self {
            cpl: u16::from_le_bytes([raw[0], raw[1]]),
            subop: raw[2],
            accepted: raw[3] != 0,
            page_count: u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
            row_bytes: u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
            presents_ok: u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]),
            total_bytes: u64::from_le_bytes([
                raw[16], raw[17], raw[18], raw[19], raw[20], raw[21], raw[22], raw[23],
            ]),
        })
    }
}

/// Decoded reply produced in Ring 3 (`CPL=3`) by `WINDOW_SUBOP_PUSH_EVENT` / `POLL_EVENT`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ring3WindowEventReply {
    pub cpl: u16,
    pub subop: u8,
    pub pending_count: u8,
    pub dropped_count: u32,
    pub event: u64,
    pub presents_ok: u32,
    pub presents_rejected: u32,
}

impl Ring3WindowEventReply {
    /// Wire length of the reply payload in bytes.
    pub const WIRE_LEN: usize = 24;

    /// Encodes a `WINDOW_SUBOP_PUSH_EVENT` request into `out`.
    pub fn encode_push_event(event: u64, out: &mut Vec<u8>) {
        out.clear();
        out.reserve(16);
        out.push(OP_VMM_WINDOW_TRANSPORT);
        out.push(WINDOW_SUBOP_PUSH_EVENT);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&event.to_le_bytes());
    }

    /// Encodes a `WINDOW_SUBOP_POLL_EVENT` request into `out`.
    pub fn encode_poll_event(out: &mut Vec<u8>) {
        out.clear();
        out.reserve(8);
        out.push(OP_VMM_WINDOW_TRANSPORT);
        out.push(WINDOW_SUBOP_POLL_EVENT);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
    }

    /// Decodes a `Ring3WindowEventReply` from raw reply bytes.
    pub fn decode(raw: &[u8]) -> Option<Self> {
        if raw.len() < Self::WIRE_LEN {
            return None;
        }
        Some(Self {
            cpl: u16::from_le_bytes([raw[0], raw[1]]),
            subop: raw[2],
            pending_count: raw[3],
            dropped_count: u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
            event: u64::from_le_bytes([
                raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
            ]),
            presents_ok: u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]),
            presents_rejected: u32::from_le_bytes([raw[20], raw[21], raw[22], raw[23]]),
        })
    }
}

/// Deterministic fault-isolation, restart, and accounting supervisor for the Ring-3 VMM service.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ring3VmmSupervisor {
    pub state: ServiceHealthState,
    pub max_consecutive_faults: u32,
    pub consecutive_faults: u32,
    pub instance_id: u64,
    pub requests_served: u64,
    pub boot_params_calls: u64,
    pub virtio_calls: u64,
    pub gva_walk_calls: u64,
    pub window_transport_calls: u64,
    pub faults_trapped: u64,
    pub timeouts_trapped: u64,
    pub oversized_rejected: u64,
    pub unauthorized_denied: u64,
    pub restarts_completed: u64,
    pub last_fault_vector: Option<u64>,
    pub last_fault_rip: u64,
    pub leaked_bytes_total: u64,
    pub active_grants_after_last_teardown: usize,
    pub cpl_verified: bool,
    pub last_cr3: u64,
    pub last_cpu_ns: u64,
    pub peak_bytes: usize,
}

impl Ring3VmmSupervisor {
    /// Creates a new stopped Ring-3 VMM supervisor with default restart ceiling.
    pub const fn new() -> Self {
        let budget = default_vmm_service_budget();
        Self {
            state: ServiceHealthState::Stopped,
            max_consecutive_faults: budget.max_restarts,
            consecutive_faults: 0,
            instance_id: 0,
            requests_served: 0,
            boot_params_calls: 0,
            virtio_calls: 0,
            gva_walk_calls: 0,
            window_transport_calls: 0,
            faults_trapped: 0,
            timeouts_trapped: 0,
            oversized_rejected: 0,
            unauthorized_denied: 0,
            restarts_completed: 0,
            last_fault_vector: None,
            last_fault_rip: 0,
            leaked_bytes_total: 0,
            active_grants_after_last_teardown: 0,
            cpl_verified: false,
            last_cr3: 0,
            last_cpu_ns: 0,
            peak_bytes: 0,
        }
    }

    /// Records a newly spawned Ring-3 VMM process and its hardware `CR3` root address.
    pub fn on_started(&mut self, instance_id: u64, cr3: u64, is_restart: bool) {
        self.instance_id = instance_id;
        self.last_cr3 = cr3;
        self.state = ServiceHealthState::Running { instance_id };
        if is_restart {
            self.restarts_completed = self.restarts_completed.saturating_add(1);
        }
    }

    /// Records a clean Ring-3 VMM request for `op`, resetting any consecutive fault streak.
    pub fn on_request_ok(&mut self, op: u8, cpl: u16, cpu_ns: u64, peak_bytes: usize) {
        self.requests_served = self.requests_served.saturating_add(1);
        match op {
            OP_VMM_BUILD_BOOT_PARAMS => {
                self.boot_params_calls = self.boot_params_calls.saturating_add(1);
            }
            OP_VMM_VIRTIO_MMIO => {
                self.virtio_calls = self.virtio_calls.saturating_add(1);
            }
            OP_VMM_WALK_GVA => {
                self.gva_walk_calls = self.gva_walk_calls.saturating_add(1);
            }
            OP_VMM_WINDOW_TRANSPORT => {
                self.window_transport_calls = self.window_transport_calls.saturating_add(1);
            }
            _ => {}
        }
        self.consecutive_faults = 0;
        if cpl == 3 {
            self.cpl_verified = true;
        }
        self.last_cpu_ns = cpu_ns;
        if peak_bytes > self.peak_bytes {
            self.peak_bytes = peak_bytes;
        }
    }

    /// Records a clean stop and teardown leak/grant verification.
    pub fn on_stopped(&mut self, leaked_bytes: usize, active_grants_after: usize) {
        self.leaked_bytes_total = self.leaked_bytes_total.saturating_add(leaked_bytes as u64);
        self.active_grants_after_last_teardown = active_grants_after;
        self.state = ServiceHealthState::Stopped;
    }

    /// Records a Ring-3 hardware trap or LAPIC preemption timeout and computes restart backoff.
    pub fn on_fault(
        &mut self,
        now_ns: u64,
        vector: u64,
        rip: u64,
        leaked_bytes: usize,
        active_grants_after: usize,
    ) -> RestartDecision {
        self.leaked_bytes_total = self.leaked_bytes_total.saturating_add(leaked_bytes as u64);
        self.active_grants_after_last_teardown = active_grants_after;
        self.last_fault_vector = Some(vector);
        self.last_fault_rip = rip;
        if vector == 0x40 {
            self.timeouts_trapped = self.timeouts_trapped.saturating_add(1);
        } else {
            self.faults_trapped = self.faults_trapped.saturating_add(1);
        }
        self.consecutive_faults = self.consecutive_faults.saturating_add(1);
        if self.consecutive_faults > self.max_consecutive_faults {
            self.state = ServiceHealthState::CircuitOpen;
            return RestartDecision::TripCircuitBreaker {
                total_faults: self.faults_trapped.saturating_add(self.timeouts_trapped),
            };
        }
        let shift = (self.consecutive_faults.saturating_sub(1)).min(5);
        let backoff_ns = CORE_SERVICE_BACKOFF_BASE_NS
            .saturating_mul(1u64 << shift)
            .min(CORE_SERVICE_BACKOFF_MAX_NS);
        self.state = ServiceHealthState::Backoff {
            next_restart_ns: now_ns.saturating_add(backoff_ns),
        };
        RestartDecision::ScheduleRestart {
            backoff_ns,
            attempt: self.consecutive_faults,
        }
    }

    /// Records an oversized request rejected fail-closed before crossing into Ring 3.
    pub fn record_oversized_rejected(&mut self) {
        self.oversized_rejected = self.oversized_rejected.saturating_add(1);
    }

    /// Records an unauthorized privileged operation denied with `-EACCES`.
    pub fn record_unauthorized_denied(&mut self) {
        self.unauthorized_denied = self.unauthorized_denied.saturating_add(1);
    }
}

impl Default for Ring3VmmSupervisor {
    fn default() -> Self {
        Self::new()
    }
}

/// Snapshot view rendered by `GET /vmm/ring3/status`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ring3VmmStatusView {
    pub ring3_ready: bool,
    pub persistent: bool,
    pub state: ServiceHealthState,
    pub instance_id: u64,
    pub kernel_cr3: u64,
    pub vmm_cr3: u64,
    pub cpl_verified: bool,
    pub memory_limit: usize,
    pub bytes: usize,
    pub peak_bytes: usize,
    pub ring3_allocated_bytes: usize,
    pub core_service_allocated_bytes: usize,
    pub requests_served: u64,
    pub boot_params_calls: u64,
    pub virtio_calls: u64,
    pub gva_walk_calls: u64,
    pub window_transport_calls: u64,
    pub faults_trapped: u64,
    pub timeouts_trapped: u64,
    pub oversized_rejected: u64,
    pub unauthorized_denied: u64,
    pub restarts_completed: u64,
    pub last_fault_vector: Option<u64>,
    pub leaked_bytes_total: u64,
    pub active_grants_after: usize,
    pub last_cpu_ns: u64,
}

/// Encodes [`Ring3VmmStatusView`] as compact JSON without `format!`.
pub fn push_ring3_vmm_status_json_into(out: &mut String, v: &Ring3VmmStatusView) {
    out.push_str("{\"ok\":true,\"ring3_ready\":");
    push_bool(out, v.ring3_ready);
    out.push_str(",\"persistent\":");
    push_bool(out, v.persistent);
    out.push_str(",\"state\":\"");
    out.push_str(v.state.as_str());
    out.push_str("\",\"instance_id\":");
    write_u64_dec_into(out, v.instance_id);
    out.push_str(",\"kernel_cr3\":\"");
    push_hex_u64_0x16(out, v.kernel_cr3);
    out.push_str("\",\"vmm_cr3\":\"");
    push_hex_u64_0x16(out, v.vmm_cr3);
    out.push_str("\",\"distinct_cr3\":");
    push_bool(out, v.vmm_cr3 != 0 && v.vmm_cr3 != v.kernel_cr3);
    out.push_str(",\"cpl_verified\":");
    push_bool(out, v.cpl_verified);
    out.push_str(",\"memory_limit\":");
    write_u64_dec_into(out, v.memory_limit as u64);
    out.push_str(",\"bytes\":");
    write_u64_dec_into(out, v.bytes as u64);
    out.push_str(",\"peak_bytes\":");
    write_u64_dec_into(out, v.peak_bytes as u64);
    out.push_str(",\"ring3_allocated_bytes\":");
    write_u64_dec_into(out, v.ring3_allocated_bytes as u64);
    out.push_str(",\"core_service_allocated_bytes\":");
    write_u64_dec_into(out, v.core_service_allocated_bytes as u64);
    out.push_str(",\"requests_served\":");
    write_u64_dec_into(out, v.requests_served);
    out.push_str(",\"boot_params_calls\":");
    write_u64_dec_into(out, v.boot_params_calls);
    out.push_str(",\"virtio_calls\":");
    write_u64_dec_into(out, v.virtio_calls);
    out.push_str(",\"gva_walk_calls\":");
    write_u64_dec_into(out, v.gva_walk_calls);
    out.push_str(",\"window_transport_calls\":");
    write_u64_dec_into(out, v.window_transport_calls);
    out.push_str(",\"faults_trapped\":");
    write_u64_dec_into(out, v.faults_trapped);
    out.push_str(",\"timeouts_trapped\":");
    write_u64_dec_into(out, v.timeouts_trapped);
    out.push_str(",\"oversized_rejected\":");
    write_u64_dec_into(out, v.oversized_rejected);
    out.push_str(",\"unauthorized_denied\":");
    write_u64_dec_into(out, v.unauthorized_denied);
    out.push_str(",\"restarts_completed\":");
    write_u64_dec_into(out, v.restarts_completed);
    out.push_str(",\"last_fault_vector\":");
    match v.last_fault_vector {
        Some(vec_no) => write_u64_dec_into(out, vec_no),
        None => out.push_str("null"),
    }
    out.push_str(",\"leaked_bytes_total\":");
    write_u64_dec_into(out, v.leaked_bytes_total);
    out.push_str(",\"active_grants_after\":");
    write_u64_dec_into(out, v.active_grants_after as u64);
    out.push_str(",\"last_cpu_ns\":");
    write_u64_dec_into(out, v.last_cpu_ns);
    out.push_str(",\"ring0_retained\":[");
    for (i, item) in RING0_RETAINED_RESPONSIBILITIES.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('"');
        out.push_str(item);
        out.push('"');
    }
    out.push_str("],\"ring3_moved\":[");
    for (i, item) in RING3_MOVED_RESPONSIBILITIES.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('"');
        out.push_str(item);
        out.push('"');
    }
    out.push_str("]}");
}

/// Computes the 32-bit FNV-1a checksum used by [`Ring3BootParamsReply::cmdline_fnv32`].
#[inline]
pub fn boot_cmdline_fnv1a32(bytes: &[u8]) -> u32 {
    fnv1a32(bytes)
}

/// Parses a Ring-3 VMM verification fault tag using the canonical [`Ring3FaultInjection`] taxonomy.
#[inline]
pub fn parse_vmm_fault_tag(tag: &str) -> Option<Ring3FaultInjection> {
    Ring3FaultInjection::parse(tag)
}

// ============================================================================
// Pure-Safe Strict-W^X ELF64 Ring-3 VMM Service Binary Builder
// ============================================================================

// Persistent scratch offsets relative to `R14 = VMM_SCRATCH_VA`.
const VMM_ST_DEV_ID: i32 = 0x200;
const VMM_ST_FEAT_LO: i32 = 0x204;
const VMM_ST_DEV_FEAT_SEL: i32 = 0x208;
const VMM_ST_DRV_FEAT_SEL: i32 = 0x20C;
const VMM_ST_DRV_FEAT_0: i32 = 0x210;
const VMM_ST_DRV_FEAT_1: i32 = 0x214;
const VMM_ST_QSEL: i32 = 0x218;
const VMM_ST_STATUS: i32 = 0x21C;
const VMM_ST_IRQ: i32 = 0x220;
const VMM_ST_NOTIFIES: i32 = 0x224;
const VMM_ST_QCOUNT: i32 = 0x228;
const VMM_ST_QMAX: i32 = 0x22C;
const VMM_ST_CFG_LO: i32 = 0x230;
const VMM_ST_CFG_HI: i32 = 0x234;
const VMM_ST_QUEUES_BASE: i32 = 0x240; // 3 queues * 32 bytes = 0x240..0x2A0

const VMM_WIN_HEAD: i32 = 0x400;
const VMM_WIN_TAIL: i32 = 0x404;
const VMM_WIN_COUNT: i32 = 0x408;
const VMM_WIN_DROPPED: i32 = 0x40C;
const VMM_WIN_PRESENTS_OK: i32 = 0x410;
const VMM_WIN_PRESENTS_REJ: i32 = 0x414;
const VMM_WIN_RING_BASE: i32 = 0x420; // 32 * u64 = 0x420..0x520

/// Builds the strict-`W^X` ELF64 Ring-3 (`CPL=3`) VMM service binary.
///
/// The resulting binary maps 2 RX text pages (`PF_R | PF_X`), 1 unmapped guard page, and 3 RW NX
/// data/IPC pages (`PF_R | PF_W`). It handles all four VMM responsibilities in genuine hardware
/// Ring 3 (`CPL=3`) and embeds hardware `CS & 3` proof on every reply.
pub fn build_ring3_vmm_service_elf() -> Vec<u8> {
    let mut a = X64Asm::new();
    let (_, send_reply, err_einval) = emit_service_preamble_at(
        &mut a,
        VMM_REQ_VA,
        VMM_REP_VA,
        VMM_SCRATCH_VA,
        DRV_OP_PCI_MMIO_READ,
        true,
    );

    let lbl_boot = a.label();
    let lbl_virtio = a.label();
    let lbl_walk = a.label();
    let lbl_window = a.label();

    a.cmp_r64_imm32(RAX, i32::from(OP_VMM_BUILD_BOOT_PARAMS));
    a.jcc(CC_E, lbl_boot);
    a.cmp_r64_imm32(RAX, i32::from(OP_VMM_VIRTIO_MMIO));
    a.jcc(CC_E, lbl_virtio);
    a.cmp_r64_imm32(RAX, i32::from(OP_VMM_WALK_GVA));
    a.jcc(CC_E, lbl_walk);
    a.cmp_r64_imm32(RAX, i32::from(OP_VMM_WINDOW_TRANSPORT));
    a.jcc(CC_E, lbl_window);
    a.jmp(err_einval);

    emit_op_boot_params(&mut a, lbl_boot, send_reply, err_einval);
    emit_op_virtio_mmio(&mut a, lbl_virtio, send_reply, err_einval);
    emit_op_walk_gva(&mut a, lbl_walk, send_reply, err_einval);
    emit_op_window_transport(&mut a, lbl_window, send_reply, err_einval);

    let code = a.finish();
    wrap_service_elf_pages(&code, VMM_CODE_PAGES, SVC_DATA_PAGES)
}

fn emit_op_boot_params(
    a: &mut X64Asm,
    lbl_entry: crate::ring3_services::Label,
    send_reply: crate::ring3_services::Label,
    err_einval: crate::ring3_services::Label,
) {
    a.bind(lbl_entry);
    // Require payload_len >= 48.
    a.cmp_r64_imm32(R15, Ring3BootParamsReq::HDR_LEN as i32);
    a.jcc(CC_B, err_einval);

    // cmdline_len in R8, validate <= 1024 and 48 + cmdline_len <= R15.
    a.load_u16_disp(R8, R12, 18);
    a.cmp_r64_imm32(R8, RING3_VMM_MAX_CMDLINE_BYTES as i32);
    a.jcc(CC_A, err_einval);
    a.mov_r64_r64(RAX, R8);
    a.add_r64_imm32(RAX, Ring3BootParamsReq::HDR_LEN as i32);
    a.cmp_r64_r64(RAX, R15);
    a.jcc(CC_A, err_einval);

    // Validate low_ram_bytes in [2 MiB, VIRTUAL_ECAM_BASE].
    a.load_u64_disp(R9, R12, 24); // low_ram_bytes
    a.mov_r32_imm32(RAX, RING3_VMM_MIN_LOW_RAM_BYTES as u32);
    a.cmp_r64_r64(R9, RAX);
    a.jcc(CC_B, err_einval);
    a.mov_r32_imm32(RAX, RING3_VMM_VIRTUAL_ECAM_BASE as u32);
    a.cmp_r64_r64(R9, RAX);
    a.jcc(CC_A, err_einval);

    // Validate optional high_ram_start (R10) / high_ram_end (R11).
    a.load_u64_disp(R10, R12, 32);
    a.load_u64_disp(R11, R12, 40);
    let high_ok = a.label();
    let high_nonempty = a.label();
    a.cmp_r64_imm32(R10, 0);
    a.jcc(CC_NE, high_nonempty);
    a.cmp_r64_imm32(R11, 0);
    a.jcc(CC_E, high_ok);
    a.jmp(err_einval);

    a.bind(high_nonempty);
    a.mov_r64_imm64(RAX, 0x1_0000_0000);
    a.cmp_r64_r64(R10, RAX);
    a.jcc(CC_B, err_einval);
    a.mov_r64_imm64(RAX, 1u64 << 52);
    a.cmp_r64_r64(R11, RAX);
    a.jcc(CC_A, err_einval);
    a.cmp_r64_r64(R11, R10);
    a.jcc(CC_B, err_einval);
    a.cmp_r64_r64(R11, R10);
    a.jcc(CC_E, err_einval);
    a.bind(high_ok);

    // Validate ramdisk_addr (RBX) and ramdisk_size (RDX): must fit u32 and stay within low_ram_bytes.
    a.load_u64_disp(RBX, R12, 48);
    a.load_u64_disp(RDX, R12, 56);
    let rd_ok = a.label();
    let rd_check = a.label();
    a.cmp_r64_imm32(RBX, 0);
    a.jcc(CC_NE, rd_check);
    a.cmp_r64_imm32(RDX, 0);
    a.jcc(CC_E, rd_ok);
    a.bind(rd_check);
    a.mov_r32_imm32(RAX, u32::MAX);
    a.cmp_r64_r64(RBX, RAX);
    a.jcc(CC_A, err_einval);
    a.cmp_r64_r64(RDX, RAX);
    a.jcc(CC_A, err_einval);
    a.mov_r64_r64(RAX, RBX);
    a.add_r64_r64(RAX, RDX);
    a.cmp_r64_r64(RAX, R9);
    a.jcc(CC_A, err_einval);
    a.bind(rd_ok);

    // Validate cmdline bytes (reject control < 0x20 or DEL 0x7F) and compute FNV-1a 32-bit in RDI.
    a.mov_r64_r64(RSI, R12);
    a.add_r64_imm32(RSI, 16 + Ring3BootParamsReq::HDR_LEN as i32);
    a.xor_r32_r32(RCX, RCX);
    a.mov_r32_imm32(RDI, 0x811c_9dc5);
    let cmd_loop = a.label();
    let cmd_done = a.label();
    a.bind(cmd_loop);
    a.cmp_r64_r64(RCX, R8);
    a.jcc(CC_AE, cmd_done);
    a.load_u8_idx(RAX, RSI, RCX);
    a.cmp_r64_imm32(RAX, 0x20);
    a.jcc(CC_B, err_einval);
    a.cmp_r64_imm32(RAX, 0x7F);
    a.jcc(CC_E, err_einval);
    a.xor_r32_r32(RDI, RAX);
    a.imul_r32_imm32(RDI, RDI, 0x0100_0193);
    a.add_r64_imm32(RCX, 1);
    a.jmp(cmd_loop);
    a.bind(cmd_done);

    // Zero all 80 bytes of e820 table in reply [R13 + 48 .. R13 + 128].
    a.xor_r32_r32(RAX, RAX);
    for off in (48..128).step_by(8) {
        a.store_u64_disp(R13, off, RAX);
    }

    // Build e820 entries into R13 + 48; RBP = entry cursor ptr, RCX = e820_count, RSI = usable_ram_bytes.
    a.mov_r64_r64(RBP, R13);
    a.add_r64_imm32(RBP, 48);
    a.xor_r32_r32(RCX, RCX);
    a.xor_r32_r32(RSI, RSI);

    // Entry 0: [0, 0x0009_FC00, type=1]
    a.xor_r32_r32(RAX, RAX);
    a.store_u64_disp(RBP, 0, RAX);
    a.mov_r32_imm32(RAX, 0x0009_FC00);
    a.store_u64_disp(RBP, 8, RAX);
    a.add_r64_r64(RSI, RAX);
    a.mov_r32_imm32(RAX, 1);
    a.store_u32_disp(RBP, 16, RAX);
    a.add_r64_imm32(RBP, 20);
    a.add_r64_imm32(RCX, 1);

    // Entry 1: [0x0010_0000, low_ram_bytes - 0x0010_0000, type=1]
    a.mov_r32_imm32(RAX, 0x0010_0000);
    a.store_u64_disp(RBP, 0, RAX);
    a.mov_r64_r64(RAX, R9);
    a.sub_r64_imm32(RAX, 0x0010_0000);
    a.store_u64_disp(RBP, 8, RAX);
    a.add_r64_r64(RSI, RAX);
    a.mov_r32_imm32(RAX, 1);
    a.store_u32_disp(RBP, 16, RAX);
    a.add_r64_imm32(RBP, 20);
    a.add_r64_imm32(RCX, 1);

    // Optional Entry: virtual ECAM if (flags & 1) != 0 -> [0xF800_0000, 0x0010_0000, type=2].
    let skip_ecam = a.label();
    a.load_u8_disp(RAX, R12, 17);
    a.and_r64_imm32(RAX, 1);
    a.cmp_r64_imm32(RAX, 0);
    a.jcc(CC_E, skip_ecam);
    a.mov_r32_imm32(RAX, RING3_VMM_VIRTUAL_ECAM_BASE as u32);
    a.store_u64_disp(RBP, 0, RAX);
    a.mov_r32_imm32(RAX, RING3_VMM_VIRTUAL_ECAM_SIZE as u32);
    a.store_u64_disp(RBP, 8, RAX);
    a.mov_r32_imm32(RAX, 2);
    a.store_u32_disp(RBP, 16, RAX);
    a.add_r64_imm32(RBP, 20);
    a.add_r64_imm32(RCX, 1);
    a.bind(skip_ecam);

    // Optional Entry: high RAM above 4 GiB if high_ram_end > high_ram_start.
    let skip_high = a.label();
    a.cmp_r64_imm32(R11, 0);
    a.jcc(CC_E, skip_high);
    a.store_u64_disp(RBP, 0, R10);
    a.mov_r64_r64(RAX, R11);
    a.sub_r64_r64(RAX, R10);
    a.store_u64_disp(RBP, 8, RAX);
    a.add_r64_r64(RSI, RAX);
    a.mov_r32_imm32(RAX, 1);
    a.store_u32_disp(RBP, 16, RAX);
    a.add_r64_imm32(RCX, 1);
    a.bind(skip_high);

    // Populate reply header and fixed 32-byte Ring3BootParamsReply prefix.
    a.xor_r32_r32(RAX, RAX);
    a.store_u32_disp(R13, 8, RAX); // status = 0
    a.mov_r32_imm32(RAX, Ring3BootParamsReply::WIRE_LEN as u32);
    a.store_u32_disp(R13, 12, RAX);
    a.read_cpl_to_eax();
    a.store_u16_disp(R13, 16, RAX); // cpl = 3
    a.store_u8_disp(R13, 18, RCX); // e820_count
    a.mov_r32_imm32(RAX, u32::from(LINUX_TYPE_OF_LOADER_CUSTOM));
    a.store_u8_disp(R13, 19, RAX); // type_of_loader
    a.mov_r32_imm32(RAX, u32::from(LINUX_BOOT_FLAG));
    a.store_u16_disp(R13, 20, RAX); // boot_flag = 0xAA55
    a.store_u16_disp(R13, 22, R8); // cmdline_len
    a.mov_r32_imm32(RAX, LINUX_HDR_MAGIC);
    a.store_u32_disp(R13, 24, RAX); // "HdrS"
    a.store_u32_disp(R13, 28, RDI); // cmdline_fnv32
    a.store_u32_disp(R13, 32, RBX); // ramdisk_image
    a.store_u32_disp(R13, 36, RDX); // ramdisk_size
    a.store_u64_disp(R13, 40, RSI); // usable_ram_bytes
    a.jmp(send_reply);
}

fn emit_op_virtio_mmio(
    a: &mut X64Asm,
    lbl_entry: crate::ring3_services::Label,
    send_reply: crate::ring3_services::Label,
    err_einval: crate::ring3_services::Label,
) {
    let sub_init = a.label();
    let sub_read = a.label();
    let sub_write = a.label();
    let sub_virtq = a.label();
    let mmio_reply = a.label();

    a.bind(lbl_entry);
    a.cmp_r64_imm32(R15, 16);
    a.jcc(CC_B, err_einval);
    a.load_u8_disp(RBX, R12, 17); // subop
    a.cmp_r64_imm32(RBX, i32::from(VIRTIO_SUBOP_INIT));
    a.jcc(CC_E, sub_init);
    a.cmp_r64_imm32(RBX, i32::from(VIRTIO_SUBOP_READ32));
    a.jcc(CC_E, sub_read);
    a.cmp_r64_imm32(RBX, i32::from(VIRTIO_SUBOP_WRITE32));
    a.jcc(CC_E, sub_write);
    a.cmp_r64_imm32(RBX, i32::from(VIRTIO_SUBOP_VALIDATE_VIRTQ));
    a.jcc(CC_E, sub_virtq);
    a.jmp(err_einval);

    // ---- VIRTIO_SUBOP_INIT ----
    a.bind(sub_init);
    a.cmp_r64_imm32(R15, 24);
    a.jcc(CC_B, err_einval);
    a.load_u8_disp(RCX, R12, 18); // queue_count
    a.cmp_r64_imm32(RCX, 1);
    a.jcc(CC_B, err_einval);
    a.cmp_r64_imm32(RCX, 3);
    a.jcc(CC_A, err_einval);
    a.load_u32_disp(RDX, R12, 28); // queue_max_size
    a.cmp_r64_imm32(RDX, 1);
    a.jcc(CC_B, err_einval);
    a.cmp_r64_imm32(RDX, RING3_VMM_MAX_VIRTQ_DESCS as i32);
    a.jcc(CC_A, err_einval);

    // Zero persistent device + queue state [R14 + 0x200 .. +0x2A0].
    a.xor_r32_r32(RAX, RAX);
    for off in (VMM_ST_DEV_ID..VMM_ST_QUEUES_BASE + 96).step_by(8) {
        a.store_u64_disp(R14, off, RAX);
    }
    a.load_u32_disp(R8, R12, 20); // device_id
    a.store_u32_disp(R14, VMM_ST_DEV_ID, R8);
    a.load_u32_disp(RAX, R12, 24); // feat_lo
    a.store_u32_disp(R14, VMM_ST_FEAT_LO, RAX);
    a.store_u32_disp(R14, VMM_ST_QCOUNT, RCX);
    a.store_u32_disp(R14, VMM_ST_QMAX, RDX);
    a.load_u64_disp(RAX, R12, 32); // cfg_u64
    a.store_u64_disp(R14, VMM_ST_CFG_LO, RAX);
    // R8 = reply value (device_id), R9 = notify_triggered (0)
    a.xor_r32_r32(R9, R9);
    a.jmp(mmio_reply);

    // ---- VIRTIO_SUBOP_READ32 ----
    a.bind(sub_read);
    a.load_u32_disp(RCX, R12, 20); // reg_off
    a.xor_r32_r32(R8, R8); // default 0
    a.xor_r32_r32(R9, R9); // notify_triggered = 0

    let r_004 = a.label();
    let r_008 = a.label();
    let r_00c = a.label();
    let r_010 = a.label();
    let r_034 = a.label();
    let r_044 = a.label();
    let r_060 = a.label();
    let r_070 = a.label();
    let r_0b0 = a.label();
    let r_100 = a.label();
    let r_104 = a.label();

    a.cmp_r64_imm32(RCX, 0x000);
    a.jcc(CC_NE, r_004);
    a.mov_r32_imm32(R8, VIRTIO_MMIO_MAGIC);
    a.jmp(mmio_reply);

    a.bind(r_004);
    a.cmp_r64_imm32(RCX, 0x004);
    a.jcc(CC_NE, r_008);
    a.mov_r32_imm32(R8, 2);
    a.jmp(mmio_reply);

    a.bind(r_008);
    a.cmp_r64_imm32(RCX, 0x008);
    a.jcc(CC_NE, r_00c);
    a.load_u32_disp(R8, R14, VMM_ST_DEV_ID);
    a.jmp(mmio_reply);

    a.bind(r_00c);
    a.cmp_r64_imm32(RCX, 0x00C);
    a.jcc(CC_NE, r_010);
    a.mov_r32_imm32(R8, VIRTIO_MMIO_VENDOR_CRAN);
    a.jmp(mmio_reply);

    a.bind(r_010);
    a.cmp_r64_imm32(RCX, 0x010);
    a.jcc(CC_NE, r_034);
    a.load_u32_disp(RAX, R14, VMM_ST_DEV_FEAT_SEL);
    let r_010_s1 = a.label();
    a.cmp_r64_imm32(RAX, 0);
    a.jcc(CC_NE, r_010_s1);
    a.load_u32_disp(R8, R14, VMM_ST_FEAT_LO);
    a.jmp(mmio_reply);
    a.bind(r_010_s1);
    a.cmp_r64_imm32(RAX, 1);
    a.jcc(CC_NE, mmio_reply);
    a.mov_r32_imm32(R8, 1); // VIRTIO_F_VERSION_1
    a.jmp(mmio_reply);

    a.bind(r_034);
    a.cmp_r64_imm32(RCX, 0x034);
    a.jcc(CC_NE, r_044);
    a.load_u32_disp(RAX, R14, VMM_ST_QSEL);
    a.load_u32_disp(RDX, R14, VMM_ST_QCOUNT);
    a.cmp_r64_r64(RAX, RDX);
    a.jcc(CC_AE, mmio_reply);
    a.load_u32_disp(R8, R14, VMM_ST_QMAX);
    a.jmp(mmio_reply);

    a.bind(r_044);
    a.cmp_r64_imm32(RCX, 0x044);
    a.jcc(CC_NE, r_060);
    a.load_u32_disp(RAX, R14, VMM_ST_QSEL);
    a.load_u32_disp(RDX, R14, VMM_ST_QCOUNT);
    a.cmp_r64_r64(RAX, RDX);
    a.jcc(CC_AE, mmio_reply);
    a.shl_r64_imm8(RAX, 5);
    a.add_r64_r64(RAX, R14);
    a.load_u32_disp(R8, RAX, VMM_ST_QUEUES_BASE + 4);
    a.jmp(mmio_reply);

    a.bind(r_060);
    a.cmp_r64_imm32(RCX, 0x060);
    a.jcc(CC_NE, r_070);
    a.load_u32_disp(R8, R14, VMM_ST_IRQ);
    a.jmp(mmio_reply);

    a.bind(r_070);
    a.cmp_r64_imm32(RCX, 0x070);
    a.jcc(CC_NE, r_0b0);
    a.load_u32_disp(R8, R14, VMM_ST_STATUS);
    a.jmp(mmio_reply);

    a.bind(r_0b0);
    let r_0b0_hit = a.label();
    a.cmp_r64_imm32(RCX, 0x0B0);
    a.jcc(CC_E, r_0b0_hit);
    a.cmp_r64_imm32(RCX, 0x0B4);
    a.jcc(CC_NE, r_100);
    a.bind(r_0b0_hit);
    a.mov_r32_imm32(R8, u32::MAX);
    a.jmp(mmio_reply);

    a.bind(r_100);
    a.cmp_r64_imm32(RCX, 0x100);
    a.jcc(CC_NE, r_104);
    a.load_u32_disp(R8, R14, VMM_ST_CFG_LO);
    a.jmp(mmio_reply);

    a.bind(r_104);
    a.cmp_r64_imm32(RCX, 0x104);
    a.jcc(CC_NE, mmio_reply);
    a.load_u32_disp(R8, R14, VMM_ST_CFG_HI);
    a.jmp(mmio_reply);

    // ---- VIRTIO_SUBOP_WRITE32 ----
    a.bind(sub_write);
    a.load_u32_disp(RCX, R12, 20); // reg_off
    a.load_u32_disp(R8, R12, 24); // val
    a.xor_r32_r32(R9, R9); // notify_triggered = 0

    let w_020 = a.label();
    let w_024 = a.label();
    let w_030 = a.label();
    let w_038 = a.label();
    let w_044 = a.label();
    let w_050 = a.label();
    let w_064 = a.label();
    let w_070 = a.label();
    let w_080 = a.label();

    a.cmp_r64_imm32(RCX, 0x014);
    a.jcc(CC_NE, w_020);
    a.store_u32_disp(R14, VMM_ST_DEV_FEAT_SEL, R8);
    a.jmp(mmio_reply);

    a.bind(w_020);
    a.cmp_r64_imm32(RCX, 0x020);
    a.jcc(CC_NE, w_024);
    a.load_u32_disp(RAX, R14, VMM_ST_DRV_FEAT_SEL);
    let w_020_s1 = a.label();
    a.cmp_r64_imm32(RAX, 0);
    a.jcc(CC_NE, w_020_s1);
    a.store_u32_disp(R14, VMM_ST_DRV_FEAT_0, R8);
    a.jmp(mmio_reply);
    a.bind(w_020_s1);
    a.cmp_r64_imm32(RAX, 1);
    a.jcc(CC_NE, mmio_reply);
    a.store_u32_disp(R14, VMM_ST_DRV_FEAT_1, R8);
    a.jmp(mmio_reply);

    a.bind(w_024);
    a.cmp_r64_imm32(RCX, 0x024);
    a.jcc(CC_NE, w_030);
    a.store_u32_disp(R14, VMM_ST_DRV_FEAT_SEL, R8);
    a.jmp(mmio_reply);

    a.bind(w_030);
    a.cmp_r64_imm32(RCX, 0x030);
    a.jcc(CC_NE, w_038);
    a.store_u32_disp(R14, VMM_ST_QSEL, R8);
    a.jmp(mmio_reply);

    a.bind(w_038);
    a.cmp_r64_imm32(RCX, 0x038);
    a.jcc(CC_NE, w_044);
    a.load_u32_disp(RAX, R14, VMM_ST_QSEL);
    a.load_u32_disp(RDX, R14, VMM_ST_QCOUNT);
    a.cmp_r64_r64(RAX, RDX);
    a.jcc(CC_AE, mmio_reply);
    a.mov_r64_r64(R10, R8);
    a.load_u32_disp(R11, R14, VMM_ST_QMAX);
    let qnum_ok = a.label();
    a.cmp_r64_r64(R10, R11);
    a.jcc(CC_B, qnum_ok);
    a.mov_r64_r64(R10, R11);
    a.bind(qnum_ok);
    a.shl_r64_imm8(RAX, 5);
    a.add_r64_r64(RAX, R14);
    a.store_u32_disp(RAX, VMM_ST_QUEUES_BASE, R10);
    a.jmp(mmio_reply);

    a.bind(w_044);
    a.cmp_r64_imm32(RCX, 0x044);
    a.jcc(CC_NE, w_050);
    a.load_u32_disp(RAX, R14, VMM_ST_QSEL);
    a.load_u32_disp(RDX, R14, VMM_ST_QCOUNT);
    a.cmp_r64_r64(RAX, RDX);
    a.jcc(CC_AE, mmio_reply);
    a.xor_r32_r32(R10, R10);
    let qready_store = a.label();
    a.cmp_r64_imm32(R8, 0);
    a.jcc(CC_E, qready_store);
    a.mov_r32_imm32(R10, 1);
    a.bind(qready_store);
    a.shl_r64_imm8(RAX, 5);
    a.add_r64_r64(RAX, R14);
    a.store_u32_disp(RAX, VMM_ST_QUEUES_BASE + 4, R10);
    a.jmp(mmio_reply);

    a.bind(w_050);
    a.cmp_r64_imm32(RCX, 0x050);
    a.jcc(CC_NE, w_064);
    a.load_u32_disp(RAX, R14, VMM_ST_NOTIFIES);
    a.add_r64_imm32(RAX, 1);
    a.store_u32_disp(R14, VMM_ST_NOTIFIES, RAX);
    a.load_u32_disp(RAX, R14, VMM_ST_IRQ);
    a.or_r32_imm8(RAX, 1);
    a.store_u32_disp(R14, VMM_ST_IRQ, RAX);
    a.mov_r32_imm32(R9, 1); // notify_triggered = 1
    a.jmp(mmio_reply);

    a.bind(w_064);
    a.cmp_r64_imm32(RCX, 0x064);
    a.jcc(CC_NE, w_070);
    a.load_u32_disp(RAX, R14, VMM_ST_IRQ);
    a.mov_r64_r64(RDX, R8);
    a.not_r64(RDX);
    a.and_r64_r64(RAX, RDX);
    a.store_u32_disp(R14, VMM_ST_IRQ, RAX);
    a.jmp(mmio_reply);

    a.bind(w_070);
    a.cmp_r64_imm32(RCX, 0x070);
    a.jcc(CC_NE, w_080);
    a.store_u32_disp(R14, VMM_ST_STATUS, R8);
    a.cmp_r64_imm32(R8, 0);
    a.jcc(CC_NE, mmio_reply);
    // Reset status == 0 clears irq_status, notifies, qsel, and all 3 queues.
    a.xor_r32_r32(RAX, RAX);
    a.store_u32_disp(R14, VMM_ST_IRQ, RAX);
    a.store_u32_disp(R14, VMM_ST_NOTIFIES, RAX);
    a.store_u32_disp(R14, VMM_ST_QSEL, RAX);
    for off in (VMM_ST_QUEUES_BASE..VMM_ST_QUEUES_BASE + 96).step_by(8) {
        a.store_u64_disp(R14, off, RAX);
    }
    a.jmp(mmio_reply);

    // Queue descriptor / driver / device GPA low & high 32-bit writes (0x080..0x0A4).
    a.bind(w_080);
    a.load_u32_disp(RAX, R14, VMM_ST_QSEL);
    a.load_u32_disp(RDX, R14, VMM_ST_QCOUNT);
    a.cmp_r64_r64(RAX, RDX);
    a.jcc(CC_AE, mmio_reply);
    a.shl_r64_imm8(RAX, 5);
    a.add_r64_r64(RAX, R14);
    for (reg_off, field_disp) in [
        (0x080, VMM_ST_QUEUES_BASE + 8),
        (0x084, VMM_ST_QUEUES_BASE + 12),
        (0x090, VMM_ST_QUEUES_BASE + 16),
        (0x094, VMM_ST_QUEUES_BASE + 20),
        (0x0A0, VMM_ST_QUEUES_BASE + 24),
        (0x0A4, VMM_ST_QUEUES_BASE + 28),
    ] {
        let next = a.label();
        a.cmp_r64_imm32(RCX, reg_off);
        a.jcc(CC_NE, next);
        a.store_u32_disp(RAX, field_disp, R8);
        a.jmp(mmio_reply);
        a.bind(next);
    }
    a.jmp(mmio_reply);

    // ---- Shared reply for INIT / READ32 / WRITE32 ----
    a.bind(mmio_reply);
    a.xor_r32_r32(RAX, RAX);
    a.store_u32_disp(R13, 8, RAX); // status = 0
    a.mov_r32_imm32(RAX, Ring3VirtioMmioReply::WIRE_LEN as u32);
    a.store_u32_disp(R13, 12, RAX);
    a.read_cpl_to_eax();
    a.store_u16_disp(R13, 16, RAX); // cpl
    a.store_u8_disp(R13, 18, RBX); // subop
    a.store_u8_disp(R13, 19, R9); // notify_triggered
    a.store_u32_disp(R13, 20, R8); // value
    a.load_u32_disp(RAX, R14, VMM_ST_STATUS);
    a.store_u32_disp(R13, 24, RAX);
    a.load_u32_disp(RAX, R14, VMM_ST_IRQ);
    a.store_u32_disp(R13, 28, RAX);
    a.load_u32_disp(RAX, R14, VMM_ST_NOTIFIES);
    a.store_u32_disp(R13, 32, RAX);
    a.load_u32_disp(RAX, R14, VMM_ST_QSEL);
    a.store_u32_disp(R13, 36, RAX);
    a.jmp(send_reply);

    // ---- VIRTIO_SUBOP_VALIDATE_VIRTQ ----
    a.bind(sub_virtq);
    a.cmp_r64_imm32(R15, 24);
    a.jcc(CC_B, err_einval);
    a.load_u16_disp(RBX, R12, 18); // cur = head_idx
    a.load_u16_disp(R8, R12, 20); // desc_count
    a.cmp_r64_imm32(R8, 1);
    a.jcc(CC_B, err_einval);
    a.cmp_r64_imm32(R8, RING3_VMM_MAX_VIRTQ_DESCS as i32);
    a.jcc(CC_A, err_einval);
    // Validate 24 + desc_count * 16 <= R15.
    a.mov_r64_r64(RAX, R8);
    a.shl_r64_imm8(RAX, 4);
    a.add_r64_imm32(RAX, 24);
    a.cmp_r64_r64(RAX, R15);
    a.jcc(CC_A, err_einval);

    // R9 = guest_ram_limit, R10 = desc_base (R12 + 40), R11 = visited_mask (0).
    // RDI = chain_len (0), RSI = readable_bytes (0), RBP = writable_bytes (0).
    a.load_u64_disp(R9, R12, 24);
    a.mov_r64_r64(R10, R12);
    a.add_r64_imm32(R10, 40);
    a.xor_r32_r32(R11, R11);
    a.xor_r32_r32(RDI, RDI);
    a.xor_r32_r32(RSI, RSI);
    a.xor_r32_r32(RBP, RBP);

    let vq_loop = a.label();
    let vq_ok = a.label();
    let vq_err_eloop = a.label();
    let vq_err_efault = a.label();
    let vq_err_einval = a.label();
    let vq_emit = a.label();

    a.bind(vq_loop);
    a.cmp_r64_r64(RBX, R8);
    a.jcc(CC_AE, vq_err_einval);
    // Cycle check: bit = 1u64 << (RBX as cl).
    a.mov_r64_r64(RCX, RBX);
    a.mov_r32_imm32(RAX, 1);
    a.shl_r64_cl(RAX);
    a.test_r64_r64(R11, RAX);
    a.jcc(CC_NE, vq_err_eloop);
    a.or_r64_r64(R11, RAX);

    // Load descriptor [R10 + RBX * 16]: addr (RAX), len (RDX), flags (RCX).
    a.mov_r64_r64(RCX, RBX);
    a.shl_r64_imm8(RCX, 4);
    a.add_r64_r64(RCX, R10);
    a.load_u64_disp(RAX, RCX, 0); // addr
    a.load_u32_disp(RDX, RCX, 8); // len
    a.cmp_r64_imm32(RDX, 0);
    a.jcc(CC_E, vq_err_einval);
    // Overflow-checked addr + len <= guest_ram_limit.
    a.add_r64_r64(RAX, RDX);
    a.jcc(CC_B, vq_err_efault); // unsigned wrap
    a.cmp_r64_r64(RAX, R9);
    a.jcc(CC_A, vq_err_efault);

    // Account readable vs writable bytes using VRING_DESC_F_WRITE (bit 1).
    a.add_r64_imm32(RDI, 1);
    a.load_u16_disp(RAX, RCX, 12); // flags
    let vq_is_read = a.label();
    let vq_acc_done = a.label();
    a.mov_r64_r64(RCX, RAX);
    a.and_r64_imm32(RCX, i32::from(VRING_DESC_F_WRITE));
    a.cmp_r64_imm32(RCX, 0);
    a.jcc(CC_E, vq_is_read);
    a.add_r64_r64(RBP, RDX);
    a.jmp(vq_acc_done);
    a.bind(vq_is_read);
    a.add_r64_r64(RSI, RDX);
    a.bind(vq_acc_done);

    // Check VRING_DESC_F_NEXT (bit 0).
    a.and_r64_imm32(RAX, i32::from(VRING_DESC_F_NEXT));
    a.cmp_r64_imm32(RAX, 0);
    a.jcc(CC_E, vq_ok);
    // Load next index from [R10 + RBX * 16 + 14].
    a.shl_r64_imm8(RBX, 4);
    a.add_r64_r64(RBX, R10);
    a.load_u16_disp(RBX, RBX, 14);
    a.jmp(vq_loop);

    a.bind(vq_ok);
    a.xor_r32_r32(RAX, RAX);
    a.jmp(vq_emit);
    a.bind(vq_err_eloop);
    a.mov_r32_imm32(RAX, ELOOP as i32 as u32);
    a.jmp(vq_emit);
    a.bind(vq_err_efault);
    a.mov_r32_imm32(RAX, EFAULT as i32 as u32);
    a.jmp(vq_emit);
    a.bind(vq_err_einval);
    a.mov_r32_imm32(RAX, EINVAL as i32 as u32);

    a.bind(vq_emit);
    a.store_u32_disp(R13, 8, RAX); // status
    a.mov_r32_imm32(RAX, Ring3VirtqValidateReply::WIRE_LEN as u32);
    a.store_u32_disp(R13, 12, RAX);
    a.read_cpl_to_eax();
    a.store_u16_disp(R13, 16, RAX); // cpl
    a.store_u16_disp(R13, 18, RDI); // chain_len
    a.store_u32_disp(R13, 20, RBX); // last_idx
    a.store_u64_disp(R13, 24, RSI); // readable_bytes
    a.store_u64_disp(R13, 32, RBP); // writable_bytes
    a.jmp(send_reply);
}

fn emit_op_walk_gva(
    a: &mut X64Asm,
    lbl_entry: crate::ring3_services::Label,
    send_reply: crate::ring3_services::Label,
    err_einval: crate::ring3_services::Label,
) {
    // Scratch slots at [R14 + 0x000..0x040]:
    // +0x00: req_mask (u64)
    // +0x08: entry_count (u64)
    // +0x10: guest_ram_limit (u64)
    // +0x18: addr_mask (u64 = 0x000F_FFFF_FFFF_F000)
    // +0x20: levels_walked (u64)
    // +0x28: gva (u64)
    const OFF_REQ_MASK: i32 = 0x00;
    const OFF_ENTRY_CNT: i32 = 0x08;
    const OFF_RAM_LIMIT: i32 = 0x10;
    const OFF_ADDR_MASK: i32 = 0x18;
    const OFF_LEVELS: i32 = 0x20;
    const OFF_GVA: i32 = 0x28;

    a.bind(lbl_entry);
    a.cmp_r64_imm32(R15, 32);
    a.jcc(CC_B, err_einval);
    a.load_u8_disp(RBX, R12, 17); // flags
    a.load_u8_disp(R8, R12, 18); // entry_count
    a.cmp_r64_imm32(R8, 1);
    a.jcc(CC_B, err_einval);
    a.cmp_r64_imm32(R8, RING3_VMM_MAX_PT_ENTRIES as i32);
    a.jcc(CC_A, err_einval);
    a.mov_r64_r64(RAX, R8);
    a.shl_r64_imm8(RAX, 4);
    a.add_r64_imm32(RAX, 32);
    a.cmp_r64_r64(RAX, R15);
    a.jcc(CC_A, err_einval);

    a.store_u64_disp(R14, OFF_ENTRY_CNT, R8);
    a.load_u64_disp(RAX, R12, 40); // guest_ram_limit
    a.store_u64_disp(R14, OFF_RAM_LIMIT, RAX);
    a.mov_r64_imm64(RAX, 0x000F_FFFF_FFFF_F000);
    a.store_u64_disp(R14, OFF_ADDR_MASK, RAX);
    a.xor_r32_r32(RAX, RAX);
    a.store_u64_disp(R14, OFF_LEVELS, RAX);

    // Build required PTE permission mask: PRESENT(1) | WRITE(2 if flag bit1) | USER(4 if flag bit2).
    // Conveniently flags bits 1 and 2 ALREADY match PTE W(bit1) and U(bit2)!
    a.mov_r64_r64(RAX, RBX);
    a.and_r64_imm32(RAX, 6);
    a.or_r32_imm8(RAX, 1);
    a.store_u64_disp(R14, OFF_REQ_MASK, RAX);

    a.load_u64_disp(R9, R12, 32); // gva
    a.store_u64_disp(R14, OFF_GVA, R9);

    let err_non_canon = a.label();
    let err_missing = a.label();
    let err_not_present = a.label();
    let err_perm = a.label();
    let err_resv_ps = a.label();
    let err_oob = a.label();
    let walk_emit = a.label();

    // Canonical check: 57-bit if LA57 (flags & 1), else 48-bit.
    let canon_la57 = a.label();
    let canon_ok = a.label();
    a.mov_r64_r64(RAX, RBX);
    a.and_r64_imm32(RAX, i32::from(GVA_WALK_FLAG_LA57));
    a.cmp_r64_imm32(RAX, 0);
    a.jcc(CC_NE, canon_la57);
    // 4-level 48-bit canonical check; start shift = 39.
    a.mov_r64_r64(RAX, R9);
    a.shl_r64_imm8(RAX, 16);
    a.sar_r64_imm8(RAX, 16);
    a.cmp_r64_r64(RAX, R9);
    a.jcc(CC_NE, err_non_canon);
    a.mov_r32_imm32(RCX, 39);
    a.jmp(canon_ok);

    a.bind(canon_la57);
    // 5-level 57-bit canonical check; start shift = 48.
    a.mov_r64_r64(RAX, R9);
    a.shl_r64_imm8(RAX, 7);
    a.sar_r64_imm8(RAX, 7);
    a.cmp_r64_r64(RAX, R9);
    a.jcc(CC_NE, err_non_canon);
    a.mov_r32_imm32(RCX, 48);

    a.bind(canon_ok);
    // R10 = table_gpa = cr3 & ADDR_MASK; RCX = current shift (48 or 39 down to 12 by 9).
    a.load_u64_disp(R10, R12, 24); // cr3
    a.load_u64_disp(RAX, R14, OFF_ADDR_MASK);
    a.and_r64_r64(R10, RAX);

    let lvl_loop = a.label();
    let scan_loop = a.label();
    let scan_found = a.label();
    let is_leaf = a.label();

    a.bind(lvl_loop);
    a.load_u64_disp(RAX, R14, OFF_LEVELS);
    a.add_r64_imm32(RAX, 1);
    a.store_u64_disp(R14, OFF_LEVELS, RAX);

    // pte_gpa in R11 = table_gpa + (((gva >> cl) & 0x1FF) << 3).
    a.mov_r64_r64(RAX, R9);
    a.shr_r64_cl(RAX);
    a.and_r64_imm32(RAX, 0x1FF);
    a.shl_r64_imm8(RAX, 3);
    a.mov_r64_r64(R11, R10);
    a.add_r64_r64(R11, RAX);

    // Search snapshot entries [R12 + 48 + i*16] for entry_gpa == R11.
    a.xor_r32_r32(RSI, RSI);
    a.load_u64_disp(RDI, R14, OFF_ENTRY_CNT);
    a.mov_r64_r64(RBP, R12);
    a.add_r64_imm32(RBP, 48);
    a.bind(scan_loop);
    a.cmp_r64_r64(RSI, RDI);
    a.jcc(CC_AE, err_missing);
    a.load_u64_disp(RAX, RBP, 0);
    a.cmp_r64_r64(RAX, R11);
    a.jcc(CC_E, scan_found);
    a.add_r64_imm32(RBP, 16);
    a.add_r64_imm32(RSI, 1);
    a.jmp(scan_loop);

    a.bind(scan_found);
    a.load_u64_disp(RDX, RBP, 8); // RDX = pte_value
    // Check PRESENT first for precise fault_reason.
    a.mov_r64_r64(RAX, RDX);
    a.and_r64_imm32(RAX, 1);
    a.cmp_r64_imm32(RAX, 0);
    a.jcc(CC_E, err_not_present);
    // Check full required permission mask (P|W|U).
    a.load_u64_disp(RSI, R14, OFF_REQ_MASK);
    a.mov_r64_r64(RAX, RDX);
    a.and_r64_r64(RAX, RSI);
    a.cmp_r64_r64(RAX, RSI);
    a.jcc(CC_NE, err_perm);

    // If shift == 12 -> 4 KiB leaf.
    a.cmp_r64_imm32(RCX, 12);
    a.jcc(CC_E, is_leaf);

    // Check PS bit (0x80).
    let not_ps = a.label();
    a.mov_r64_r64(RAX, RDX);
    a.and_r64_imm32(RAX, 0x80);
    a.cmp_r64_imm32(RAX, 0);
    a.jcc(CC_E, not_ps);
    // PS bit is legal ONLY at shift == 30 (1 GiB) or shift == 21 (2 MiB).
    a.cmp_r64_imm32(RCX, 39);
    a.jcc(CC_AE, err_resv_ps);
    a.jmp(is_leaf);

    a.bind(not_ps);
    // Descend to next table: table_gpa = pte & ADDR_MASK; shift -= 9.
    a.load_u64_disp(RAX, R14, OFF_ADDR_MASK);
    a.mov_r64_r64(R10, RDX);
    a.and_r64_r64(R10, RAX);
    a.sub_r64_imm32(RCX, 9);
    a.jmp(lvl_loop);

    // ---- Leaf resolution ----
    // RCX = shift (12, 21, or 30), RDX = leaf_pte, R9 = gva.
    a.bind(is_leaf);
    // off_mask = (1u64 << cl) - 1 in RSI.
    a.mov_r32_imm32(RSI, 1);
    a.shl_r64_cl(RSI);
    a.sub_r64_imm32(RSI, 1);
    // frame_gpa = leaf_pte & ADDR_MASK & !off_mask in R10.
    a.mov_r64_r64(R10, RSI);
    a.not_r64(R10);
    a.load_u64_disp(RAX, R14, OFF_ADDR_MASK);
    a.and_r64_r64(R10, RAX);
    a.and_r64_r64(R10, RDX);
    // final_gpa = frame_gpa | (gva & off_mask) in R10.
    a.mov_r64_r64(RAX, R9);
    a.and_r64_r64(RAX, RSI);
    a.or_r64_r64(R10, RAX);

    // Bounds check: translated 4 KiB page end ((final_gpa & !0xFFF) + 0x1000) <= guest_ram_limit.
    a.load_u64_disp(R11, R14, OFF_RAM_LIMIT);
    a.mov_r64_r64(RAX, R10);
    a.and_r64_imm32(RAX, !0xFFF);
    a.add_r64_imm32(RAX, 0x1000);
    a.jcc(CC_B, err_oob);
    a.cmp_r64_r64(RAX, R11);
    a.jcc(CC_A, err_oob);

    // Page size code in RDI: 12 -> 1, 21 -> 2, 30 -> 3.
    let ps_2m = a.label();
    let ps_1g = a.label();
    let ps_done = a.label();
    a.cmp_r64_imm32(RCX, 12);
    a.jcc(CC_NE, ps_2m);
    a.mov_r32_imm32(RDI, 1);
    a.jmp(ps_done);
    a.bind(ps_2m);
    a.cmp_r64_imm32(RCX, 21);
    a.jcc(CC_NE, ps_1g);
    a.mov_r32_imm32(RDI, 2);
    a.jmp(ps_done);
    a.bind(ps_1g);
    a.mov_r32_imm32(RDI, 3);
    a.bind(ps_done);

    a.xor_r32_r32(RAX, RAX); // status = 0
    a.xor_r32_r32(R8, R8); // fault_reason = 0 (None)
    a.jmp(walk_emit);

    // Error exits (preserve RDX = leaf/offending pte when available, zero R10 = gpa, RDI = page_size 0).
    a.bind(err_non_canon);
    a.xor_r32_r32(RDX, RDX);
    a.xor_r32_r32(R10, R10);
    a.xor_r32_r32(RDI, RDI);
    a.mov_r32_imm32(R8, GvaWalkFaultReason::NonCanonical as u32);
    a.mov_r32_imm32(RAX, EFAULT as i32 as u32);
    a.jmp(walk_emit);

    a.bind(err_missing);
    a.xor_r32_r32(RDX, RDX);
    a.xor_r32_r32(R10, R10);
    a.xor_r32_r32(RDI, RDI);
    a.mov_r32_imm32(R8, GvaWalkFaultReason::MissingPte as u32);
    a.mov_r32_imm32(RAX, EFAULT as i32 as u32);
    a.jmp(walk_emit);

    a.bind(err_not_present);
    a.xor_r32_r32(R10, R10);
    a.xor_r32_r32(RDI, RDI);
    a.mov_r32_imm32(R8, GvaWalkFaultReason::NotPresent as u32);
    a.mov_r32_imm32(RAX, EFAULT as i32 as u32);
    a.jmp(walk_emit);

    a.bind(err_perm);
    a.xor_r32_r32(R10, R10);
    a.xor_r32_r32(RDI, RDI);
    a.mov_r32_imm32(R8, GvaWalkFaultReason::PermissionDenied as u32);
    a.mov_r32_imm32(RAX, EACCES as i32 as u32);
    a.jmp(walk_emit);

    a.bind(err_resv_ps);
    a.xor_r32_r32(R10, R10);
    a.xor_r32_r32(RDI, RDI);
    a.mov_r32_imm32(R8, GvaWalkFaultReason::ReservedPsBit as u32);
    a.mov_r32_imm32(RAX, EINVAL as i32 as u32);
    a.jmp(walk_emit);

    a.bind(err_oob);
    a.xor_r32_r32(R10, R10);
    a.xor_r32_r32(RDI, RDI);
    a.mov_r32_imm32(R8, GvaWalkFaultReason::GpaOutOfBounds as u32);
    a.mov_r32_imm32(RAX, EFAULT as i32 as u32);

    a.bind(walk_emit);
    a.store_u32_disp(R13, 8, RAX); // status
    a.mov_r32_imm32(RAX, Ring3GvaWalkReply::WIRE_LEN as u32);
    a.store_u32_disp(R13, 12, RAX);
    a.read_cpl_to_eax();
    a.store_u16_disp(R13, 16, RAX); // cpl
    a.load_u64_disp(RAX, R14, OFF_LEVELS);
    a.store_u8_disp(R13, 18, RAX); // levels_walked
    a.store_u8_disp(R13, 19, RDI); // page_size_code
    a.store_u8_disp(R13, 20, R8); // fault_reason
    a.xor_r32_r32(RAX, RAX);
    a.store_u8_disp(R13, 21, RAX);
    a.store_u16_disp(R13, 22, RAX);
    a.store_u64_disp(R13, 24, R10); // gpa
    a.store_u64_disp(R13, 32, RDX); // leaf_pte
    a.jmp(send_reply);
}

fn emit_op_window_transport(
    a: &mut X64Asm,
    lbl_entry: crate::ring3_services::Label,
    send_reply: crate::ring3_services::Label,
    err_einval: crate::ring3_services::Label,
) {
    let sub_present = a.label();
    let sub_push_ev = a.label();
    let sub_poll_ev = a.label();

    a.bind(lbl_entry);
    a.cmp_r64_imm32(R15, 8);
    a.jcc(CC_B, err_einval);
    a.load_u8_disp(RBX, R12, 17); // subop
    a.cmp_r64_imm32(RBX, i32::from(WINDOW_SUBOP_PRESENT_VALIDATE));
    a.jcc(CC_E, sub_present);
    a.cmp_r64_imm32(RBX, i32::from(WINDOW_SUBOP_PUSH_EVENT));
    a.jcc(CC_E, sub_push_ev);
    a.cmp_r64_imm32(RBX, i32::from(WINDOW_SUBOP_POLL_EVENT));
    a.jcc(CC_E, sub_poll_ev);
    a.jmp(err_einval);

    // ---- WINDOW_SUBOP_PRESENT_VALIDATE ----
    a.bind(sub_present);
    a.cmp_r64_imm32(R15, 32);
    a.jcc(CC_B, err_einval);

    let pres_rej = a.label();
    let pres_emit = a.label();

    // format_code <= 1, width in 1..=MAX_SURFACE_W, height in 1..=MAX_SURFACE_H.
    a.load_u8_disp(RAX, R12, 18);
    a.cmp_r64_imm32(RAX, i32::from(WINDOW_FMT_XRGB8888));
    a.jcc(CC_A, pres_rej);
    a.load_u32_disp(R8, R12, 20); // width
    a.cmp_r64_imm32(R8, 1);
    a.jcc(CC_B, pres_rej);
    a.cmp_r64_imm32(R8, MAX_SURFACE_W as i32);
    a.jcc(CC_A, pres_rej);
    a.load_u32_disp(R9, R12, 24); // height
    a.cmp_r64_imm32(R9, 1);
    a.jcc(CC_B, pres_rej);
    a.cmp_r64_imm32(R9, MAX_SURFACE_H as i32);
    a.jcc(CC_A, pres_rej);

    // row_bytes = width * 4 in R10; require stride (R11) >= row_bytes.
    a.mov_r64_r64(R10, R8);
    a.shl_r64_imm8(R10, 2);
    a.load_u32_disp(R11, R12, 28); // stride
    a.cmp_r64_r64(R11, R10);
    a.jcc(CC_B, pres_rej);

    // span = stride * height (64-bit mul; overflow if RDX != 0 or span > 128 MiB).
    a.mov_r64_r64(RAX, R11);
    a.mul_r64(R9);
    a.cmp_r64_imm32(RDX, 0);
    a.jcc(CC_NE, pres_rej);
    a.mov_r64_r64(RSI, RAX); // RSI = span_bytes
    a.mov_r32_imm32(RAX, RING3_VMM_MAX_WINDOW_SPAN_BYTES as u32);
    a.cmp_r64_r64(RSI, RAX);
    a.jcc(CC_A, pres_rej);

    // Validate base_gva != 0, 48-bit canonical, and [base_gva .. base_gva + span - 1] stays canonical.
    a.load_u64_disp(RDI, R12, 32); // base_gva
    a.cmp_r64_imm32(RDI, 0);
    a.jcc(CC_E, pres_rej);
    a.mov_r64_r64(RAX, RDI);
    a.shl_r64_imm8(RAX, 16);
    a.sar_r64_imm8(RAX, 16);
    a.cmp_r64_r64(RAX, RDI);
    a.jcc(CC_NE, pres_rej);

    a.mov_r64_r64(RBP, RDI);
    a.add_r64_r64(RBP, RSI);
    a.jcc(CC_B, pres_rej); // unsigned wrap
    a.sub_r64_imm32(RBP, 1); // last_byte_gva
    a.mov_r64_r64(RAX, RBP);
    a.shl_r64_imm8(RAX, 16);
    a.sar_r64_imm8(RAX, 16);
    a.cmp_r64_r64(RAX, RBP);
    a.jcc(CC_NE, pres_rej);

    // page_count = (last_byte_gva >> 12) - (base_gva >> 12) + 1 in RCX.
    a.shr_r64_imm8(RBP, 12);
    a.shr_r64_imm8(RDI, 12);
    a.mov_r64_r64(RCX, RBP);
    a.sub_r64_r64(RCX, RDI);
    a.add_r64_imm32(RCX, 1);

    // total_bytes = row_bytes * height in RSI.
    a.mov_r64_r64(RAX, R10);
    a.mul_r64(R9);
    a.mov_r64_r64(RSI, RAX);

    // Increment persistent presents_ok.
    a.load_u32_disp(RAX, R14, VMM_WIN_PRESENTS_OK);
    a.add_r64_imm32(RAX, 1);
    a.store_u32_disp(R14, VMM_WIN_PRESENTS_OK, RAX);
    a.mov_r32_imm32(RDX, 1); // accepted = 1
    a.xor_r32_r32(RAX, RAX); // status = 0
    a.jmp(pres_emit);

    a.bind(pres_rej);
    a.load_u32_disp(RAX, R14, VMM_WIN_PRESENTS_REJ);
    a.add_r64_imm32(RAX, 1);
    a.store_u32_disp(R14, VMM_WIN_PRESENTS_REJ, RAX);
    a.xor_r32_r32(RCX, RCX); // page_count = 0
    a.xor_r32_r32(R10, R10); // row_bytes = 0
    a.xor_r32_r32(RSI, RSI); // total_bytes = 0
    a.xor_r32_r32(RDX, RDX); // accepted = 0
    a.mov_r32_imm32(RAX, EINVAL as i32 as u32);

    a.bind(pres_emit);
    a.store_u32_disp(R13, 8, RAX); // status
    a.mov_r32_imm32(RAX, Ring3WindowSurfaceReply::WIRE_LEN as u32);
    a.store_u32_disp(R13, 12, RAX);
    a.read_cpl_to_eax();
    a.store_u16_disp(R13, 16, RAX); // cpl
    a.store_u8_disp(R13, 18, RBX); // subop
    a.store_u8_disp(R13, 19, RDX); // accepted
    a.store_u32_disp(R13, 20, RCX); // page_count
    a.store_u32_disp(R13, 24, R10); // row_bytes
    a.load_u32_disp(RAX, R14, VMM_WIN_PRESENTS_OK);
    a.store_u32_disp(R13, 28, RAX); // presents_ok
    a.store_u64_disp(R13, 32, RSI); // total_bytes
    a.jmp(send_reply);

    // ---- WINDOW_SUBOP_PUSH_EVENT ----
    let ev_reply = a.label();
    a.bind(sub_push_ev);
    a.cmp_r64_imm32(R15, 16);
    a.jcc(CC_B, err_einval);
    a.load_u64_disp(R8, R12, 24); // event (must be non-zero)
    a.cmp_r64_imm32(R8, 0);
    a.jcc(CC_E, err_einval);
    a.load_u32_disp(R9, R14, VMM_WIN_COUNT);
    let push_full = a.label();
    a.cmp_r64_imm32(R9, RING3_VMM_WINDOW_EVENT_RING_CAP as i32);
    a.jcc(CC_AE, push_full);
    // ring[tail] = event; tail = (tail + 1) & 31; count += 1
    a.load_u32_disp(RCX, R14, VMM_WIN_TAIL);
    a.mov_r64_r64(RAX, RCX);
    a.shl_r64_imm8(RAX, 3);
    a.add_r64_r64(RAX, R14);
    a.store_u64_disp(RAX, VMM_WIN_RING_BASE, R8);
    a.add_r64_imm32(RCX, 1);
    a.and_r64_imm32(RCX, (RING3_VMM_WINDOW_EVENT_RING_CAP - 1) as i32);
    a.store_u32_disp(R14, VMM_WIN_TAIL, RCX);
    a.add_r64_imm32(R9, 1);
    a.store_u32_disp(R14, VMM_WIN_COUNT, R9);
    a.xor_r32_r32(RAX, RAX); // status = 0
    a.jmp(ev_reply);

    a.bind(push_full);
    a.load_u32_disp(RAX, R14, VMM_WIN_DROPPED);
    a.add_r64_imm32(RAX, 1);
    a.store_u32_disp(R14, VMM_WIN_DROPPED, RAX);
    a.mov_r32_imm32(RAX, EAGAIN as i32 as u32);
    a.jmp(ev_reply);

    // ---- WINDOW_SUBOP_POLL_EVENT ----
    a.bind(sub_poll_ev);
    a.load_u32_disp(R9, R14, VMM_WIN_COUNT);
    let poll_empty = a.label();
    a.cmp_r64_imm32(R9, 0);
    a.jcc(CC_E, poll_empty);
    a.load_u32_disp(RCX, R14, VMM_WIN_HEAD);
    a.mov_r64_r64(RAX, RCX);
    a.shl_r64_imm8(RAX, 3);
    a.add_r64_r64(RAX, R14);
    a.load_u64_disp(R8, RAX, VMM_WIN_RING_BASE);
    a.add_r64_imm32(RCX, 1);
    a.and_r64_imm32(RCX, (RING3_VMM_WINDOW_EVENT_RING_CAP - 1) as i32);
    a.store_u32_disp(R14, VMM_WIN_HEAD, RCX);
    a.sub_r64_imm32(R9, 1);
    a.store_u32_disp(R14, VMM_WIN_COUNT, R9);
    a.xor_r32_r32(RAX, RAX);
    a.jmp(ev_reply);

    a.bind(poll_empty);
    a.xor_r32_r32(R8, R8); // event = 0
    a.xor_r32_r32(RAX, RAX); // status = 0

    // ---- Shared reply for PUSH_EVENT / POLL_EVENT ----
    a.bind(ev_reply);
    a.store_u32_disp(R13, 8, RAX); // status
    a.mov_r32_imm32(RAX, Ring3WindowEventReply::WIRE_LEN as u32);
    a.store_u32_disp(R13, 12, RAX);
    a.read_cpl_to_eax();
    a.store_u16_disp(R13, 16, RAX); // cpl
    a.store_u8_disp(R13, 18, RBX); // subop
    a.store_u8_disp(R13, 19, R9); // pending_count
    a.load_u32_disp(RAX, R14, VMM_WIN_DROPPED);
    a.store_u32_disp(R13, 20, RAX); // dropped_count
    a.store_u64_disp(R13, 24, R8); // event
    a.load_u32_disp(RAX, R14, VMM_WIN_PRESENTS_OK);
    a.store_u32_disp(R13, 32, RAX); // presents_ok
    a.load_u32_disp(RAX, R14, VMM_WIN_PRESENTS_REJ);
    a.store_u32_disp(R13, 36, RAX); // presents_rejected
    a.jmp(send_reply);
}
