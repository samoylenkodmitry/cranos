//! Pure-safe (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`) Intel VT-x Phase 20 runtime:
//! - Strict x86-64 Linux `bzImage` boot-protocol parser (`"HdrS"`, protocol `>= 0x020C`,
//!   `LOADED_HIGH`, `XLF_KERNEL_64`) and non-overlapping guest memory planner (supporting both
//!   real Linux 6.18 `bzImage` and a deterministic minimal Linux-protocol fallback image when
//!   built without an embedded kernel).
//! - VirtIO-PCI Modern (`1AF4:1043`) [`VtxVirtioPciConsole`] and (`1AF4:105A`)
//!   [`VtxVirtioPciFsPortal`] reusing [`VtxVirtioPciTransport`], [`VtxMsixTable`], and the
//!   shared cycle-checked split-virtqueue walker with zero steady-state heap allocations and
//!   strict fail-closed path-confinement & grant enforcement.
//! - Unified 5-device VirtIO-PCI Modern bus ([`VtxLinuxVirtioBus`]: Blk, Net, GPU, Console, FS
//!   Grant Portal) with CRC32-authenticated snapshot/restore (`CRNVTXM2`) and zero-alloc guest
//!   DMA split-virtqueue submission helpers.
//! - Persistent sparse LZ4 live Linux Zygote codec ([`VtxPersistedLinuxZygote`], `CRNVTXL2`)
//!   carrying multi-vCPU `CRNVTXS1` + per-vCPU LAPIC + legacy/VirtIO-Modern device snapshots +
//!   sparse non-zero 4 KiB RAM pages protected by header CRC32, SHA-256, and full payload CRC32,
//!   plus zero-alloc [`verify_crnvtxl2_header_noalloc`].
//! - Embedded static 64-bit Ring-3 Linux `/init` (`build_vtx_linux_zygote_initramfs`), fallback
//!   64-bit guest image (`populate_vtx_linux_fallback_ram`), and [`VtxLinuxZygoteSummary`].

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

use lz4_flex::block::{
    CompressTable, compress_into_with_table, decompress_into, get_maximum_output_size,
};
use sha2::{Digest, Sha256};

use crate::npt_plan::{PAGE_2M, PAGE_4K};
use crate::vtx_devices::VtxPicUartExtState;
use crate::vtx_ept::{
    DEFAULT_GUEST_PAT, EFER_LMA, EFER_LME, VmcsGuestState, VmcsValidationError, VmxCapabilities,
    VtxLinuxBootPlan,
};
use crate::vtx_gpu_snap::{
    VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING, VIRTIO_GPU_CMD_RESOURCE_CREATE_2D,
    VIRTIO_GPU_CMD_RESOURCE_FLUSH, VIRTIO_GPU_CMD_SET_SCANOUT, VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D,
    VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM,
};
use crate::vtx_mmio::{VtxGuestSnapshot, crc32_ieee};
use crate::vtx_net_fb::VIRTIO_NET_HDR_BYTES;
use crate::vtx_ovmf_platform::{build_vtx_e1000_frame, verify_vtx_e1000_frame};
use crate::vtx_ovmf_zygote::VtxLapicSavedState;
use crate::vtx_pci_smp_linux::{VTX_ACPI_RSDP_GPA, VTX_PCIE_ECAM_BASE, VtxAcpiTables};
use crate::vtx_smp::build_vtx_initramfs_with_init;
use crate::vtx_smp_huge::VTX_LAPIC_MMIO_BASE;
use crate::vtx_virtio::{
    VIRTIO_BLK_SECTOR_BYTES, VIRTIO_BLK_T_IN, VIRTIO_BLK_T_OUT, VIRTIO_F_VERSION_1,
    VIRTIO_STATUS_ACKNOWLEDGE, VIRTIO_STATUS_DRIVER, VIRTIO_STATUS_DRIVER_OK,
    VIRTIO_STATUS_FEATURES_OK, VIRTQ_DESC_F_NEXT, VIRTQ_DESC_F_WRITE,
};
use crate::vtx_virtio_dual_os::{
    VTX_BAR4_COMMON_OFF, VTX_BAR4_DEVICE_OFF, VTX_BAR4_ISR_OFF, VTX_BAR4_MSIX_PBA_OFF,
    VTX_BAR4_MSIX_TABLE_OFF, VTX_BAR4_NOTIFY_OFF, VTX_PCI_CAP_MSIX_OFF, VTX_VMOD_BLK_BAR4_GPA,
    VTX_VMOD_BLK_DEV, VTX_VMOD_GPU_BAR4_GPA, VTX_VMOD_GPU_DEV, VTX_VMOD_GPU_HEIGHT,
    VTX_VMOD_GPU_WIDTH, VTX_VMOD_MAX_CHAIN, VTX_VMOD_NET_BAR4_GPA, VTX_VMOD_NET_DEV,
    VTX_VMOD_NET_ECHO_XOR, VirtqDesc, VtxMsixDelivery, VtxVirtioModernBus, VtxVirtioModernError,
    VtxVirtioPciTransport, collect_desc_chain, gpa_range_valid, push_used_entry, read_avail_idx,
    read_avail_ring_head,
};
use crate::win_snapshot::bin::{BinReader, BinWriter};

// ============================================================================
// Constants & Hypercall ABI
// ============================================================================

/// VirtIO-PCI Modern Console device ID (`0x1043`).
pub const VIRTIO_PCI_DEV_CONSOLE: u16 = 0x1043;
/// VirtIO-PCI Modern File-System / Grant Portal device ID (`0x105A`).
pub const VIRTIO_PCI_DEV_FS: u16 = 0x105A;

/// PCI device number on Bus 0 for Modern VirtIO-Console (`00:09.0`).
pub const VTX_VMOD_CONSOLE_DEV: u8 = 9;
/// PCI device number on Bus 0 for Modern VirtIO-FS Grant Portal (`00:0A.0`).
pub const VTX_VMOD_FS_DEV: u8 = 10;

/// Default BAR4 MMIO base GPA for Modern VirtIO-Console (`16 KiB`).
pub const VTX_VMOD_CONSOLE_BAR4_GPA: u64 = 0xD009_0000;
/// Default BAR4 MMIO base GPA for Modern VirtIO-FS Grant Portal (`16 KiB`).
pub const VTX_VMOD_FS_BAR4_GPA: u64 = 0xD00A_0000;

/// VirtIO-Console feature: console dimensions (`cols`, `rows`) valid in config space.
pub const VIRTIO_CONSOLE_F_SIZE: u64 = 1 << 0;
/// VirtIO-Console feature: emergency single-byte write register at config offset `+0x08`.
pub const VIRTIO_CONSOLE_F_EMERG_WRITE: u64 = 1 << 2;

/// Fixed inline TX ring buffer capacity for [`VtxVirtioPciConsole`] (`4 KiB`, zero-alloc).
pub const VTX_CONSOLE_TX_CAP: usize = 4096;
/// Fixed inline RX buffer capacity for [`VtxVirtioPciConsole`] (`512 B`, zero-alloc).
pub const VTX_CONSOLE_RX_CAP: usize = 512;

/// Maximum per-container allowlist grants in [`VtxVirtioPciFsPortal`].
pub const VTX_PORTAL_MAX_GRANTS: usize = 8;
/// Maximum hosted files/symlinks in [`VtxVirtioPciFsPortal`].
pub const VTX_PORTAL_MAX_FILES: usize = 16;
/// Maximum UTF-8 path length in [`VtxVirtioPciFsPortal`].
pub const VTX_PORTAL_MAX_PATH: usize = 128;
/// Maximum grant prefix length in [`VtxVirtioPciFsPortal`].
pub const VTX_PORTAL_MAX_PREFIX: usize = 64;
/// Maximum file payload size in [`VtxVirtioPciFsPortal`].
pub const VTX_PORTAL_MAX_DATA: usize = 512;
/// Fixed 36-byte VirtIO-FS configuration tag length.
pub const VTX_PORTAL_TAG_LEN: usize = 36;
/// Default VirtIO-FS Grant Portal mount tag.
pub const VTX_PORTAL_DEFAULT_TAG: &[u8] = b"cranos-portal";

/// Portal wire op: read file bytes.
pub const PORTAL_OP_READ: u32 = 1;
/// Portal wire op: write file bytes.
pub const PORTAL_OP_WRITE: u32 = 2;
/// Portal wire op: stat file size.
pub const PORTAL_OP_STAT: u32 = 3;
/// Portal wire op: list allowed directory entries.
pub const PORTAL_OP_LIST: u32 = 4;

/// Portal wire status: success (`0`).
pub const PORTAL_STATUS_OK: u32 = 0;
/// Portal wire status: not found (`ENOENT = 2`).
pub const PORTAL_STATUS_ENOENT: u32 = 2;
/// Portal wire status: permission denied / confinement rejection (`EACCES = 13`).
pub const PORTAL_STATUS_EACCES: u32 = 13;
/// Portal wire status: invalid request or malformed path (`EINVAL = 22`).
pub const PORTAL_STATUS_EINVAL: u32 = 22;
/// Portal wire status: table full (`ENOSPC = 28`).
pub const PORTAL_STATUS_ENOSPC: u32 = 28;
/// Portal wire status: symlink escape blocked (`ELOOP = 40`).
pub const PORTAL_STATUS_ELOOP: u32 = 40;

/// Magic header for unified 5-device [`VtxLinuxVirtioBus`] snapshots (`"CRNVTXM2"`).
pub const VTX_LINUX_BUS_SNAPSHOT_MAGIC: [u8; 8] = *b"CRNVTXM2";
/// Format version for `CRNVTXM2`.
pub const VTX_LINUX_BUS_SNAPSHOT_VERSION: u32 = 1;

/// Magic header for persistent sparse LZ4 live Linux Zygote bundles (`"CRNVTXL2"`).
pub const CRNVTXL2_MAGIC: [u8; 8] = *b"CRNVTXL2";
/// Format version for `CRNVTXL2`.
pub const CRNVTXL2_VERSION: u32 = 1;
/// Fixed 64-byte `CRNVTXL2` header length (including Header CRC32 at `60..64`).
pub const CRNVTXL2_HEADER_BYTES: usize = 64;
/// Fixed 36-byte `CRNVTXL2` trailer (`SHA-256` 32 B + full payload IEEE `CRC32` 4 B).
pub const CRNVTXL2_TRAILER_BYTES: usize = 36;
/// `CRNVTXL2` flag: sparse non-zero pages use LZ4 block compression.
pub const CRNVTXL2_FLAG_LZ4: u32 = 1 << 0;
/// `CRNVTXL2` flag: captured from a real Linux x86-64 `bzImage` guest.
pub const CRNVTXL2_FLAG_REAL_LINUX: u32 = 1 << 1;
/// `CRNVTXL2` flag: captured from a 2+ vCPU SMP Linux guest.
pub const CRNVTXL2_FLAG_SMP_2VCPU: u32 = 1 << 2;
/// Maximum vCPUs accepted in a `CRNVTXL2` bundle.
pub const CRNVTXL2_MAX_VCPUS: u32 = 8;
/// Maximum serialized metadata size inside a `CRNVTXL2` bundle (`4 MiB`).
pub const CRNVTXL2_MAX_META_BYTES: usize = 4 * 1024 * 1024;

/// x86-64 Linux `bzImage` boot-sector magic at offset `0x1FE`.
pub const LINUX_BOOT_FLAG: u16 = 0xAA55;
/// x86-64 Linux `bzImage` setup-header signature `"HdrS"` at offset `0x202`.
pub const LINUX_HDRS_MAGIC: u32 = 0x5372_6448;
/// Minimum Linux x86-64 boot protocol version accepted (`2.12 = 0x020C`).
pub const LINUX_MIN_PROTO_VER: u16 = 0x020C;
/// `loadflags` bit 0 (`LOADED_HIGH`): kernel loads at `0x0010_0000`+.
pub const LINUX_LOADFLAG_HIGH: u8 = 1 << 0;
/// `xloadflags` bit 0 (`XLF_KERNEL_64`): 64-bit entry supported.
pub const LINUX_XLF_KERNEL_64: u16 = 1 << 0;

/// Number of 2 MiB sparse frames backing real Linux 6.18 E820 RAM (`128 MiB`).
pub const VTX_LZ2_LINUX_RAM_CHUNKS: usize = 64;
/// Number of 2 MiB sparse frames reserved above Linux E820 RAM for VirtIO-PCI Modern DMA (`2 MiB`).
pub const VTX_LZ2_DMA_CHUNKS: usize = 1;
/// Total 2 MiB sparse frames for real Linux 6.18 Zygote (`65 * 2 MiB = 130 MiB`).
pub const VTX_LZ2_TOTAL_CHUNKS: usize = VTX_LZ2_LINUX_RAM_CHUNKS + VTX_LZ2_DMA_CHUNKS;
/// Dedicated VirtIO-PCI Modern DMA base GPA for real Linux 6.18 (`128 MiB`).
pub const VTX_LZ2_DMA_BASE_GPA: u64 = (VTX_LZ2_LINUX_RAM_CHUNKS as u64) * PAGE_2M;

/// Total 2 MiB sparse frames for minimal fallback guest (`2 * 2 MiB = 4 MiB`).
pub const VTX_LZ2_FALLBACK_CHUNKS: usize = 2;
/// Dedicated VirtIO-PCI Modern DMA base GPA for fallback guest (`2 MiB`).
pub const VTX_LZ2_FALLBACK_DMA_GPA: u64 = PAGE_2M;

/// Ring-3 `/init` private RW scratch virtual address (`8 KiB` `PT_LOAD 1`).
pub const VTX_LZ2_RW_BASE_VA: u64 = 0x0040_2000;
/// Fallback guest private work buffer GPA (`1 MiB`).
pub const VTX_LZ2_FALLBACK_WORK_GPA: u64 = 0x0010_0000;

/// Hypercall: transmit bytes through Modern [`VtxVirtioPciConsole`] (`1AF4:1043`).
pub const VTX_LZ2_VMCALL_CONSOLE_TX: u64 = 0x4C5A_0001;
/// Hypercall: execute a path-confined read through Modern [`VtxVirtioPciFsPortal`] (`1AF4:105A`).
pub const VTX_LZ2_VMCALL_PORTAL_OP: u64 = 0x4C5A_0002;
/// Hypercall: freeze live Linux 6.18 Zygote base and persist into `CRNVTXL2`.
pub const VTX_LZ2_VMCALL_CHECKPOINT: u64 = 0x4C5A_0003;
/// Hypercall: exercise clone-private VirtIO-PCI Modern Blk + Net + GPU over CoW DMA rings.
pub const VTX_LZ2_VMCALL_CLONE_IO: u64 = 0x4C5A_0004;
/// Hypercall: complete clone execution with mutated sentinel and portal verdict bits.
pub const VTX_LZ2_VMCALL_CLONE_DONE: u64 = 0x4C5A_0005;

/// Base private memory sentinel written before checkpoint (`"ZYL2"`).
pub const VTX_LZ2_BASE_SENTINEL: u64 = 0x5A59_4C32_0000_0001;
/// Deterministic clone sentinel XOR multiplier.
pub const VTX_LZ2_CLONE_MULT: u64 = 0x1010_0001;
/// Clone A identifier.
pub const VTX_LZ2_CLONE_A_ID: u64 = 1;
/// Clone B identifier.
pub const VTX_LZ2_CLONE_B_ID: u64 = 2;

/// Expected Ring-3 banner printed by the booted Linux Zygote base before checkpoint.
pub const VTX_LZ2_READY_BANNER: &[u8] = b"CRANOS_VTX_REAL_LINUX_READY\n";
/// Expected Ring-3 banner printed by Clone A after sub-ms CoW fork.
pub const VTX_LZ2_CLONE_A_BANNER: &[u8] = b"CRANOS_VTX_LINUX_CLONE_A_OK\n";
/// Expected Ring-3 banner printed by Clone B after sub-ms CoW fork.
pub const VTX_LZ2_CLONE_B_BANNER: &[u8] = b"CRANOS_VTX_LINUX_CLONE_B_OK\n";

/// Shared read-only portal path verified by base & clones.
pub const VTX_LZ2_SHARED_WELCOME_PATH: &str = "/shared/welcome.txt";
/// Shared read-only portal file payload.
pub const VTX_LZ2_SHARED_WELCOME_DATA: &[u8] = b"CRANOS_PORTAL_WELCOME_V20";
/// Clone A private portal path.
pub const VTX_LZ2_CLONE_A_TOKEN_PATH: &str = "/clone_a/token.txt";
/// Clone A private portal token.
pub const VTX_LZ2_CLONE_A_TOKEN_DATA: &[u8] = b"TOKEN_CLONE_A_V20";
/// Clone B private portal path.
pub const VTX_LZ2_CLONE_B_TOKEN_PATH: &str = "/clone_b/token.txt";
/// Clone B private portal token.
pub const VTX_LZ2_CLONE_B_TOKEN_DATA: &[u8] = b"TOKEN_CLONE_B_V20";
/// Path-traversal escape attempt that must always fail closed with `EACCES`.
pub const VTX_LZ2_TRAVERSAL_PROBE_PATH: &str = "/shared/../etc/shadow";
/// Symlink path seeded inside `/shared` that must always fail closed with `ELOOP`.
pub const VTX_LZ2_SYMLINK_ESCAPE_PATH: &str = "/shared/escape_link";

/// Private VirtIO-Blk test sector LBA mutated per clone.
pub const VTX_LZ2_CLONE_BLK_LBA: u64 = 12;
/// Base magic written to `VTX_LZ2_CLONE_BLK_LBA` before checkpoint.
pub const VTX_LZ2_BASE_BLK_MAGIC: u64 = 0x4C49_4E58_0000_BA5E;
/// Clone A private VirtIO-Blk sector magic.
pub const VTX_LZ2_CLONE_A_BLK_MAGIC: u64 = 0x4C49_4E58_4141_0001;
/// Clone B private VirtIO-Blk sector magic.
pub const VTX_LZ2_CLONE_B_BLK_MAGIC: u64 = 0x4C49_4E58_4242_0002;
/// Clone A VirtIO-Net Ethernet echo tag.
pub const VTX_LZ2_CLONE_A_NET_TAG: u32 = 0x4C41_2001;
/// Clone B VirtIO-Net Ethernet echo tag.
pub const VTX_LZ2_CLONE_B_NET_TAG: u32 = 0x4C42_2002;
/// Base VirtIO-GPU RGBA8888 fill color.
pub const VTX_LZ2_BASE_GPU_COLOR: u32 = 0xFF1E_3A8A;
/// Clone A VirtIO-GPU RGBA8888 fill color.
pub const VTX_LZ2_CLONE_A_GPU_COLOR: u32 = 0xFF10_B981;
/// Clone B VirtIO-GPU RGBA8888 fill color.
pub const VTX_LZ2_CLONE_B_GPU_COLOR: u32 = 0xFF8B_5CF6;

/// Expected mutated private sentinel for `clone_id`.
#[inline]
pub const fn expected_lz2_mutated_sentinel(clone_id: u64) -> u64 {
    VTX_LZ2_BASE_SENTINEL ^ clone_id.wrapping_mul(VTX_LZ2_CLONE_MULT)
}

// ============================================================================
// Part 1: Strict x86-64 Linux `bzImage` Boot-Protocol Loader & Memory Planner
// ============================================================================

/// Fail-closed validation errors returned by [`parse_bzimage_header`] and [`VtxLinuxKernelPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VtxLinuxBootError {
    ImageTooShort,
    BadBootFlag(u16),
    BadHeaderMagic(u32),
    UnsupportedProtocol(u16),
    SetupExtendsPastImage,
    EmptyKernelPayload,
    NotLoadedHigh,
    Not64BitCapable,
    InvalidKernelAlignment(u32),
    InitSizeSmallerThanPayload,
    InvalidVcpuCount(u8),
    InvalidCmdline,
    RamMisaligned,
    RamTooSmall,
    RegionOverlap(&'static str, &'static str),
    UnderlyingPlanFailed,
}

/// Parsed, bounds-checked x86-64 Linux `bzImage` setup header (`"HdrS"`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtxLinuxBzImageHeader {
    pub protocol_version: u16,
    pub setup_sects: usize,
    pub payload_offset: usize,
    pub payload_len: usize,
    pub loadflags: u8,
    pub xloadflags: u16,
    pub kernel_alignment: u32,
    pub init_size: u32,
    pub pref_address: u64,
    pub relocatable_kernel: bool,
}

/// Parses and strictly validates an x86-64 Linux `bzImage` boot-protocol header fail-closed.
pub fn parse_bzimage_header(bzimage: &[u8]) -> Result<VtxLinuxBzImageHeader, VtxLinuxBootError> {
    if bzimage.len() < 0x268 {
        return Err(VtxLinuxBootError::ImageTooShort);
    }
    let boot_flag = u16::from_le_bytes(bzimage[0x1FE..0x200].try_into().unwrap());
    if boot_flag != LINUX_BOOT_FLAG {
        return Err(VtxLinuxBootError::BadBootFlag(boot_flag));
    }
    let magic = u32::from_le_bytes(bzimage[0x202..0x206].try_into().unwrap());
    if magic != LINUX_HDRS_MAGIC {
        return Err(VtxLinuxBootError::BadHeaderMagic(magic));
    }
    let protocol_version = u16::from_le_bytes(bzimage[0x206..0x208].try_into().unwrap());
    if protocol_version < LINUX_MIN_PROTO_VER {
        return Err(VtxLinuxBootError::UnsupportedProtocol(protocol_version));
    }
    let raw_sects = bzimage[0x1F1];
    let setup_sects = if raw_sects == 0 {
        4usize
    } else {
        usize::from(raw_sects)
    };
    let payload_offset = (setup_sects + 1)
        .checked_mul(512)
        .ok_or(VtxLinuxBootError::SetupExtendsPastImage)?;
    if payload_offset >= bzimage.len() {
        return Err(VtxLinuxBootError::SetupExtendsPastImage);
    }
    let payload_len = bzimage.len() - payload_offset;
    if payload_len == 0 {
        return Err(VtxLinuxBootError::EmptyKernelPayload);
    }
    let loadflags = bzimage[0x211];
    if (loadflags & LINUX_LOADFLAG_HIGH) == 0 {
        return Err(VtxLinuxBootError::NotLoadedHigh);
    }
    let kernel_alignment = u32::from_le_bytes(bzimage[0x230..0x234].try_into().unwrap());
    if kernel_alignment != 0 && !kernel_alignment.is_power_of_two() {
        return Err(VtxLinuxBootError::InvalidKernelAlignment(kernel_alignment));
    }
    let relocatable_kernel = bzimage[0x234] != 0;
    let xloadflags = u16::from_le_bytes(bzimage[0x236..0x238].try_into().unwrap());
    if (xloadflags & LINUX_XLF_KERNEL_64) == 0 {
        return Err(VtxLinuxBootError::Not64BitCapable);
    }
    let pref_address = u64::from_le_bytes(bzimage[0x258..0x260].try_into().unwrap());
    let init_size = u32::from_le_bytes(bzimage[0x260..0x264].try_into().unwrap());
    if (init_size as usize) < payload_len {
        return Err(VtxLinuxBootError::InitSizeSmallerThanPayload);
    }

    Ok(VtxLinuxBzImageHeader {
        protocol_version,
        setup_sects,
        payload_offset,
        payload_len,
        loadflags,
        xloadflags,
        kernel_alignment: if kernel_alignment == 0 {
            PAGE_2M as u32
        } else {
            kernel_alignment
        },
        init_size,
        pref_address,
        relocatable_kernel,
    })
}

/// Named guest-physical address span validated for non-overlap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtxLinuxMemoryRegion {
    pub name: &'static str,
    pub start: u64,
    pub len: u64,
}

impl VtxLinuxMemoryRegion {
    const fn end(self) -> Option<u64> {
        self.start.checked_add(self.len)
    }
}

fn validate_non_overlapping_regions(
    regions: &[VtxLinuxMemoryRegion],
    ram_limit: u64,
) -> Result<(), VtxLinuxBootError> {
    for (i, a) in regions.iter().enumerate() {
        let a_end = a.end().ok_or(VtxLinuxBootError::RamTooSmall)?;
        if a_end > ram_limit {
            return Err(VtxLinuxBootError::RamTooSmall);
        }
        if a.len == 0 {
            continue;
        }
        for b in &regions[i + 1..] {
            if b.len == 0 {
                continue;
            }
            let b_end = b.end().ok_or(VtxLinuxBootError::RamTooSmall)?;
            if a.start < b_end && b.start < a_end {
                return Err(VtxLinuxBootError::RegionOverlap(a.name, b.name));
            }
        }
    }
    Ok(())
}

/// Validated guest-physical memory plan for either a real Linux `bzImage` or minimal fallback guest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxLinuxKernelPlan {
    pub real_linux: bool,
    pub vcpu_count: u8,
    pub linux_ram_bytes: usize,
    pub total_ram_bytes: usize,
    pub dma_base_gpa: u64,
    pub acpi_rsdp_gpa: u64,
    pub header: Option<VtxLinuxBzImageHeader>,
    pub boot_plan: Option<VtxLinuxBootPlan>,
}

impl VtxLinuxKernelPlan {
    /// Plans and strictly validates guest memory layout, ACPI/MP placement, and non-overlap.
    /// When `bzimage` is `Some`, validates the real x86-64 Linux `"HdrS"` boot protocol; when
    /// `None`, produces the deterministic 4 MiB fallback Linux-protocol plan.
    pub fn plan(
        bzimage: Option<&[u8]>,
        initrd_len: usize,
        cmdline: &str,
        linux_ram_bytes: usize,
        vcpu_count: u8,
    ) -> Result<Self, VtxLinuxBootError> {
        if vcpu_count == 0 || (vcpu_count as u32) > CRNVTXL2_MAX_VCPUS {
            return Err(VtxLinuxBootError::InvalidVcpuCount(vcpu_count));
        }
        if cmdline.len() > 2048 || cmdline.as_bytes().contains(&0) {
            return Err(VtxLinuxBootError::InvalidCmdline);
        }
        if linux_ram_bytes == 0 || !(linux_ram_bytes as u64).is_multiple_of(PAGE_2M) {
            return Err(VtxLinuxBootError::RamMisaligned);
        }

        if let Some(img) = bzimage {
            let header = parse_bzimage_header(img)?;
            let boot_plan = VtxLinuxBootPlan::plan(img, initrd_len, cmdline, linux_ram_bytes)
                .map_err(|_| VtxLinuxBootError::UnderlyingPlanFailed)?;
            let kernel_span = (header.init_size as u64).max(boot_plan.payload_len as u64);
            let mut regions = [
                VtxLinuxMemoryRegion {
                    name: "gdt_tss",
                    start: boot_plan.gdt_gpa,
                    len: PAGE_4K * 2,
                },
                VtxLinuxMemoryRegion {
                    name: "page_tables",
                    start: boot_plan.pml4_gpa,
                    len: PAGE_4K * 6,
                },
                VtxLinuxMemoryRegion {
                    name: "boot_params",
                    start: boot_plan.boot_params_gpa,
                    len: PAGE_4K,
                },
                VtxLinuxMemoryRegion {
                    name: "cmdline",
                    start: boot_plan.cmdline_gpa,
                    len: (cmdline.len() as u64) + 1,
                },
                VtxLinuxMemoryRegion {
                    name: "acpi",
                    start: VTX_ACPI_RSDP_GPA,
                    len: PAGE_4K,
                },
                VtxLinuxMemoryRegion {
                    name: "mp_table",
                    start: crate::mp_table::MP_FP_GPA,
                    len: PAGE_4K,
                },
                VtxLinuxMemoryRegion {
                    name: "kernel",
                    start: boot_plan.kernel_load_gpa,
                    len: kernel_span,
                },
                VtxLinuxMemoryRegion {
                    name: "initrd",
                    start: boot_plan.initrd_gpa.unwrap_or(0),
                    len: if boot_plan.initrd_gpa.is_some() {
                        initrd_len as u64
                    } else {
                        0
                    },
                },
            ];
            if regions[7].len == 0 {
                regions[7].start = 0;
            }
            validate_non_overlapping_regions(&regions, linux_ram_bytes as u64)?;
            let dma_base_gpa = linux_ram_bytes as u64;
            let total_ram_bytes = linux_ram_bytes
                .checked_add(PAGE_2M as usize)
                .ok_or(VtxLinuxBootError::RamTooSmall)?;
            Ok(Self {
                real_linux: true,
                vcpu_count,
                linux_ram_bytes,
                total_ram_bytes,
                dma_base_gpa,
                acpi_rsdp_gpa: VTX_ACPI_RSDP_GPA,
                header: Some(header),
                boot_plan: Some(boot_plan),
            })
        } else {
            if linux_ram_bytes < PAGE_2M as usize {
                return Err(VtxLinuxBootError::RamTooSmall);
            }
            let regions = [
                VtxLinuxMemoryRegion {
                    name: "fallback_tables",
                    start: FB_PML4_GPA,
                    len: PAGE_4K * 5,
                },
                VtxLinuxMemoryRegion {
                    name: "fallback_gdt_tss",
                    start: FB_GDT_GPA,
                    len: PAGE_4K * 2,
                },
                VtxLinuxMemoryRegion {
                    name: "fallback_boot_params",
                    start: FB_BOOT_PARAMS_GPA,
                    len: PAGE_4K,
                },
                VtxLinuxMemoryRegion {
                    name: "fallback_code",
                    start: FB_CODE_GPA,
                    len: PAGE_4K,
                },
                VtxLinuxMemoryRegion {
                    name: "fallback_stack",
                    start: FB_STACK_GPA - PAGE_4K,
                    len: PAGE_4K,
                },
                VtxLinuxMemoryRegion {
                    name: "acpi",
                    start: VTX_ACPI_RSDP_GPA,
                    len: PAGE_4K,
                },
                VtxLinuxMemoryRegion {
                    name: "fallback_work",
                    start: VTX_LZ2_FALLBACK_WORK_GPA,
                    len: PAGE_4K * 2,
                },
            ];
            validate_non_overlapping_regions(&regions, linux_ram_bytes as u64)?;
            let dma_base_gpa = linux_ram_bytes as u64;
            let total_ram_bytes = linux_ram_bytes
                .checked_add(PAGE_2M as usize)
                .ok_or(VtxLinuxBootError::RamTooSmall)?;
            Ok(Self {
                real_linux: false,
                vcpu_count,
                linux_ram_bytes,
                total_ram_bytes,
                dma_base_gpa,
                acpi_rsdp_gpa: VTX_ACPI_RSDP_GPA,
                header: None,
                boot_plan: None,
            })
        }
    }
}

// ============================================================================
// Part 2: VirtIO-PCI Modern Console (`1AF4:1043`, `00:09.0`, BAR4 `0xD009_0000`)
// ============================================================================

/// Pure-safe VirtIO 1.2 PCI Modern Console (`1AF4:1043`) reusing [`VtxVirtioPciTransport`].
/// Queue 0 = `receiveq` (host -> guest), Queue 1 = `transmitq` (guest -> host).
#[derive(Clone, Debug)]
pub struct VtxVirtioPciConsole {
    pub transport: VtxVirtioPciTransport,
    pub cols: u16,
    pub rows: u16,
    pub max_nr_ports: u32,
    tx_buf: [u8; VTX_CONSOLE_TX_CAP],
    tx_len: usize,
    pub tx_bytes_total: u64,
    pub tx_chunks: u64,
    pub rx_bytes_total: u64,
    pub rx_chunks: u64,
    pub emerg_writes: u64,
}

impl PartialEq for VtxVirtioPciConsole {
    fn eq(&self, other: &Self) -> bool {
        self.transport == other.transport
            && self.cols == other.cols
            && self.rows == other.rows
            && self.max_nr_ports == other.max_nr_ports
            && self.tx_len == other.tx_len
            && self.tx_buf[..self.tx_len] == other.tx_buf[..other.tx_len]
            && self.tx_bytes_total == other.tx_bytes_total
            && self.tx_chunks == other.tx_chunks
            && self.rx_bytes_total == other.rx_bytes_total
            && self.rx_chunks == other.rx_chunks
            && self.emerg_writes == other.emerg_writes
    }
}

impl Eq for VtxVirtioPciConsole {}

impl VtxVirtioPciConsole {
    /// Creates a Modern VirtIO-Console device at `bar4_base` with `80x25` geometry and emergency write.
    pub fn new(bar4_base: u64) -> Self {
        Self {
            transport: VtxVirtioPciTransport::new(
                VIRTIO_PCI_DEV_CONSOLE,
                3,
                [0x07, 0x80, 0x00],
                2,
                VIRTIO_CONSOLE_F_SIZE | VIRTIO_CONSOLE_F_EMERG_WRITE,
                bar4_base,
            ),
            cols: 80,
            rows: 25,
            max_nr_ports: 1,
            tx_buf: [0u8; VTX_CONSOLE_TX_CAP],
            tx_len: 0,
            tx_bytes_total: 0,
            tx_chunks: 0,
            rx_bytes_total: 0,
            rx_chunks: 0,
            emerg_writes: 0,
        }
    }

    /// Returns all captured guest TX console bytes (zero allocations).
    #[inline]
    pub fn tx_bytes(&self) -> &[u8] {
        &self.tx_buf[..self.tx_len]
    }

    /// Clears captured guest TX console output (retaining cumulative counters).
    #[inline]
    pub fn clear_tx_buffer(&mut self) {
        self.tx_len = 0;
    }

    #[inline]
    fn push_tx_bytes(&mut self, data: &[u8]) {
        for &b in data {
            if self.tx_len < VTX_CONSOLE_TX_CAP {
                self.tx_buf[self.tx_len] = b;
                self.tx_len += 1;
            } else {
                self.tx_buf.copy_within(1..VTX_CONSOLE_TX_CAP, 0);
                self.tx_buf[VTX_CONSOLE_TX_CAP - 1] = b;
            }
        }
        self.tx_bytes_total = self.tx_bytes_total.saturating_add(data.len() as u64);
    }

    /// Reads 32-bit BAR4 MMIO register with zero heap allocations.
    #[inline]
    pub fn bar4_read(&mut self, offset: u64) -> u32 {
        if offset < VTX_BAR4_COMMON_OFF + 0x100 {
            self.transport.read_common_u32(offset)
        } else if (VTX_BAR4_ISR_OFF..VTX_BAR4_ISR_OFF + 0x20).contains(&offset) {
            let v = u32::from(self.transport.isr_status);
            self.transport.isr_status = 0;
            v
        } else if (VTX_BAR4_DEVICE_OFF..VTX_BAR4_DEVICE_OFF + 0x100).contains(&offset) {
            match (offset - VTX_BAR4_DEVICE_OFF) & !3 {
                0x00 => u32::from(self.cols) | (u32::from(self.rows) << 16),
                0x04 => self.max_nr_ports,
                _ => 0,
            }
        } else if (VTX_BAR4_MSIX_TABLE_OFF..VTX_BAR4_MSIX_PBA_OFF).contains(&offset) {
            self.transport
                .msix
                .read_table_u32(offset - VTX_BAR4_MSIX_TABLE_OFF)
        } else if (VTX_BAR4_MSIX_PBA_OFF..VTX_BAR4_MSIX_PBA_OFF + 0x20).contains(&offset) {
            self.transport.msix.pba as u32
        } else {
            0
        }
    }

    /// Writes BAR4 MMIO register; kicking Queue 1 (`transmitq`) drains posted TX chains and returns MSI-X.
    pub fn bar4_write<R, W>(
        &mut self,
        offset: u64,
        width: u8,
        val: u32,
        guest_ram_bytes: u64,
        read_gpa: &mut R,
        write_gpa: &mut W,
    ) -> Option<VtxMsixDelivery>
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        if offset < VTX_BAR4_COMMON_OFF + 0x100 {
            self.transport.write_common(offset, width, val);
            return None;
        }
        if (VTX_BAR4_DEVICE_OFF..VTX_BAR4_DEVICE_OFF + 0x100).contains(&offset) {
            if ((offset - VTX_BAR4_DEVICE_OFF) & !3) == 0x08
                && (self.transport.driver_features & VIRTIO_CONSOLE_F_EMERG_WRITE) != 0
            {
                let byte = [(val & 0xFF) as u8];
                self.push_tx_bytes(&byte);
                self.emerg_writes = self.emerg_writes.saturating_add(1);
            }
            return None;
        }
        if (VTX_BAR4_MSIX_TABLE_OFF..VTX_BAR4_MSIX_PBA_OFF).contains(&offset) {
            let off = offset - VTX_BAR4_MSIX_TABLE_OFF;
            self.transport
                .msix
                .write_table_u32(off, val, self.transport.device_id);
            return None;
        }
        if (VTX_BAR4_NOTIFY_OFF..VTX_BAR4_NOTIFY_OFF + 0x100).contains(&offset) {
            self.transport.notifies = self.transport.notifies.saturating_add(1);
            let qidx = ((offset - VTX_BAR4_NOTIFY_OFF) / 4) as usize;
            if qidx == 1 {
                return self.process_tx_queue(guest_ram_bytes, read_gpa, write_gpa);
            }
        }
        None
    }

    /// Processes all available guest TX chains on Queue 1 (`transmitq`) with zero allocations.
    pub fn process_tx_queue<R, W>(
        &mut self,
        guest_ram_bytes: u64,
        read_gpa: &mut R,
        write_gpa: &mut W,
    ) -> Option<VtxMsixDelivery>
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        if !self.transport.is_driver_ok() {
            return None;
        }
        let q = self.transport.queues[1];
        if !q.is_valid_ready(guest_ram_bytes) {
            return None;
        }
        let avail_idx = read_avail_idx(&q, guest_ram_bytes, read_gpa)?;
        let mut last = q.last_avail_idx;
        let mut completed = 0u32;
        let mut descs = [VirtqDesc {
            addr: 0,
            len: 0,
            flags: 0,
            next: 0,
        }; VTX_VMOD_MAX_CHAIN];
        let mut scratch = [0u8; 256];

        while last != avail_idx && completed < u32::from(q.size) {
            let Some(head) = read_avail_ring_head(&q, last, guest_ram_bytes, read_gpa) else {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                break;
            };
            last = last.wrapping_add(1);
            let Some(n) = collect_desc_chain(&q, head, guest_ram_bytes, read_gpa, &mut descs)
            else {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                continue;
            };
            let mut valid_tx = false;
            for d in &descs[..n] {
                if (d.flags & VIRTQ_DESC_F_WRITE) != 0 {
                    self.transport.malformed_chains =
                        self.transport.malformed_chains.saturating_add(1);
                    valid_tx = false;
                    break;
                }
                let mut rem = (d.len as usize).min(VTX_CONSOLE_TX_CAP);
                let mut off = 0u64;
                while rem > 0 {
                    let take = rem.min(scratch.len());
                    if !read_gpa(d.addr + off, &mut scratch[..take]) {
                        self.transport.malformed_chains =
                            self.transport.malformed_chains.saturating_add(1);
                        valid_tx = false;
                        break;
                    }
                    self.push_tx_bytes(&scratch[..take]);
                    off += take as u64;
                    rem -= take;
                    valid_tx = true;
                }
            }
            if valid_tx {
                self.tx_chunks = self.tx_chunks.saturating_add(1);
            }
            let _ = push_used_entry(&q, head, 0, guest_ram_bytes, read_gpa, write_gpa);
            completed += 1;
        }
        self.transport.queues[1].last_avail_idx = last;
        if completed > 0 {
            self.transport.raise_queue_irq(1)
        } else {
            None
        }
    }

    /// Injects host -> guest console bytes into the next posted Queue 0 (`receiveq`) buffer (0 allocs).
    pub fn inject_rx_bytes<R, W>(
        &mut self,
        data: &[u8],
        guest_ram_bytes: u64,
        read_gpa: &mut R,
        write_gpa: &mut W,
    ) -> Option<VtxMsixDelivery>
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        if data.is_empty() || data.len() > VTX_CONSOLE_RX_CAP || !self.transport.is_driver_ok() {
            return None;
        }
        let q = self.transport.queues[0];
        if !q.is_valid_ready(guest_ram_bytes) {
            return None;
        }
        let avail_idx = read_avail_idx(&q, guest_ram_bytes, read_gpa)?;
        if q.last_avail_idx == avail_idx {
            return None;
        }
        let head = read_avail_ring_head(&q, q.last_avail_idx, guest_ram_bytes, read_gpa)?;
        let mut descs = [VirtqDesc {
            addr: 0,
            len: 0,
            flags: 0,
            next: 0,
        }; VTX_VMOD_MAX_CHAIN];
        let n = collect_desc_chain(&q, head, guest_ram_bytes, read_gpa, &mut descs)?;
        let mut written = 0usize;
        for d in &descs[..n] {
            if (d.flags & VIRTQ_DESC_F_WRITE) == 0 {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                return None;
            }
            let take = (data.len() - written).min(d.len as usize);
            if take > 0 {
                if !write_gpa(d.addr, &data[written..written + take]) {
                    return None;
                }
                written += take;
            }
            if written == data.len() {
                break;
            }
        }
        if written == 0 {
            return None;
        }
        self.transport.queues[0].last_avail_idx = q.last_avail_idx.wrapping_add(1);
        let _ = push_used_entry(
            &q,
            head,
            written as u32,
            guest_ram_bytes,
            read_gpa,
            write_gpa,
        );
        self.rx_bytes_total = self.rx_bytes_total.saturating_add(written as u64);
        self.rx_chunks = self.rx_chunks.saturating_add(1);
        self.transport.raise_queue_irq(0)
    }

    fn encode(&self, w: &mut BinWriter) {
        self.transport.encode(w);
        w.put_u16(self.cols);
        w.put_u16(self.rows);
        w.put_u32(self.max_nr_ports);
        w.put_u16(self.tx_len as u16);
        w.put_raw(&self.tx_buf[..self.tx_len]);
        w.put_u64(self.tx_bytes_total);
        w.put_u64(self.tx_chunks);
        w.put_u64(self.rx_bytes_total);
        w.put_u64(self.rx_chunks);
        w.put_u64(self.emerg_writes);
    }

    fn decode(r: &mut BinReader<'_>) -> Result<Self, VtxVirtioModernError> {
        let transport =
            VtxVirtioPciTransport::decode(r, VIRTIO_PCI_DEV_CONSOLE, 3, [0x07, 0x80, 0x00])?;
        let cols = r
            .take_u16()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("con cols"))?;
        let rows = r
            .take_u16()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("con rows"))?;
        let max_nr_ports = r
            .take_u32()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("con ports"))?;
        let tx_len = usize::from(
            r.take_u16()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("con txlen"))?,
        );
        if tx_len > VTX_CONSOLE_TX_CAP {
            return Err(VtxVirtioModernError::InvalidPayload("con txlen cap"));
        }
        let tx_slice = r
            .take_slice(tx_len)
            .map_err(|_| VtxVirtioModernError::InvalidPayload("con txdata"))?;
        let mut tx_buf = [0u8; VTX_CONSOLE_TX_CAP];
        tx_buf[..tx_len].copy_from_slice(tx_slice);
        let tx_bytes_total = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("con tx tot"))?;
        let tx_chunks = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("con tx chk"))?;
        let rx_bytes_total = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("con rx tot"))?;
        let rx_chunks = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("con rx chk"))?;
        let emerg_writes = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("con emerg"))?;
        Ok(Self {
            transport,
            cols,
            rows,
            max_nr_ports,
            tx_buf,
            tx_len,
            tx_bytes_total,
            tx_chunks,
            rx_bytes_total,
            rx_chunks,
            emerg_writes,
        })
    }
}

// ============================================================================
// Part 3: VirtIO-PCI Modern FS / VFS Grant Portal (`1AF4:105A`, `00:0A.0`)
// ============================================================================

/// Strictly validates a portal path fail-closed: requires canonical absolute UTF-8 path with no
/// `..`/`.` segments, no NUL/backslash/control characters, no double slashes, and no trailing slash
/// (except `"/"`).
pub fn validate_portal_path(path: &[u8]) -> bool {
    if path.is_empty() || path.len() > VTX_PORTAL_MAX_PATH || path[0] != b'/' {
        return false;
    }
    if path.len() == 1 {
        return true;
    }
    if path[path.len() - 1] == b'/' {
        return false;
    }
    let mut seg_start = 1usize;
    for (idx, &b) in path.iter().enumerate().skip(1) {
        if b == 0 || b == b'\\' || !(0x20..0x7F).contains(&b) {
            return false;
        }
        if b == b'/' {
            let seg = &path[seg_start..idx];
            if seg.is_empty() || seg == b"." || seg == b".." {
                return false;
            }
            seg_start = idx + 1;
        }
    }
    let last = &path[seg_start..];
    !last.is_empty() && last != b"." && last != b".."
}

/// One allowlisted path prefix grant in [`VtxVirtioPciFsPortal`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtxPortalGrant {
    pub prefix: [u8; VTX_PORTAL_MAX_PREFIX],
    pub prefix_len: u8,
    pub writable: bool,
}

impl VtxPortalGrant {
    const fn empty() -> Self {
        Self {
            prefix: [0u8; VTX_PORTAL_MAX_PREFIX],
            prefix_len: 0,
            writable: false,
        }
    }

    /// Creates a strictly validated grant prefix (`validate_portal_path`).
    pub fn new(prefix: &str, writable: bool) -> Option<Self> {
        let bytes = prefix.as_bytes();
        if bytes.len() > VTX_PORTAL_MAX_PREFIX || !validate_portal_path(bytes) {
            return None;
        }
        let mut buf = [0u8; VTX_PORTAL_MAX_PREFIX];
        buf[..bytes.len()].copy_from_slice(bytes);
        Some(Self {
            prefix: buf,
            prefix_len: bytes.len() as u8,
            writable,
        })
    }

    /// Returns the active prefix bytes.
    #[inline]
    pub fn prefix_bytes(&self) -> &[u8] {
        &self.prefix[..usize::from(self.prefix_len)]
    }

    /// Returns `true` when canonical `path` lies inside this grant on a clean path-segment boundary.
    #[inline]
    pub fn matches_path(&self, path: &[u8]) -> bool {
        let p = self.prefix_bytes();
        if p.is_empty() {
            return false;
        }
        if p == b"/" {
            return path.starts_with(b"/");
        }
        path == p || (path.len() > p.len() && path.starts_with(p) && path[p.len()] == b'/')
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PortalFileSlot {
    used: bool,
    is_symlink: bool,
    path: [u8; VTX_PORTAL_MAX_PATH],
    path_len: u8,
    data: [u8; VTX_PORTAL_MAX_DATA],
    data_len: u16,
}

impl PortalFileSlot {
    const fn empty() -> Self {
        Self {
            used: false,
            is_symlink: false,
            path: [0u8; VTX_PORTAL_MAX_PATH],
            path_len: 0,
            data: [0u8; VTX_PORTAL_MAX_DATA],
            data_len: 0,
        }
    }

    #[inline]
    fn path_bytes(&self) -> &[u8] {
        &self.path[..usize::from(self.path_len)]
    }

    #[inline]
    fn data_bytes(&self) -> &[u8] {
        &self.data[..usize::from(self.data_len)]
    }
}

/// Result of a zero-alloc [`VtxVirtioPciFsPortal`] file operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtxPortalOpResult {
    pub status: u32,
    pub bytes_written: usize,
}

/// Pure-safe VirtIO 1.2 PCI Modern File-System / VFS Grant Portal (`1AF4:105A`).
/// Queue 0 = `hiprio`, Queue 1 = `requestq`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxVirtioPciFsPortal {
    pub transport: VtxVirtioPciTransport,
    pub mount_tag: [u8; VTX_PORTAL_TAG_LEN],
    grants: [VtxPortalGrant; VTX_PORTAL_MAX_GRANTS],
    grant_count: usize,
    files: [PortalFileSlot; VTX_PORTAL_MAX_FILES],
    pub reads_ok: u64,
    pub writes_ok: u64,
    pub stats_ok: u64,
    pub lists_ok: u64,
    pub denied_count: u64,
    pub traversal_blocked_count: u64,
    pub symlink_blocked_count: u64,
}

impl VtxVirtioPciFsPortal {
    /// Creates an empty, fail-closed (zero grants) VirtIO-FS Grant Portal at `bar4_base`.
    pub fn new(bar4_base: u64, tag: &[u8]) -> Self {
        let mut mount_tag = [0u8; VTX_PORTAL_TAG_LEN];
        let copy_len = tag.len().min(VTX_PORTAL_TAG_LEN);
        mount_tag[..copy_len].copy_from_slice(&tag[..copy_len]);
        Self {
            transport: VtxVirtioPciTransport::new(
                VIRTIO_PCI_DEV_FS,
                26,
                [0x01, 0x80, 0x00],
                2,
                0,
                bar4_base,
            ),
            mount_tag,
            grants: [VtxPortalGrant::empty(); VTX_PORTAL_MAX_GRANTS],
            grant_count: 0,
            files: [PortalFileSlot::empty(); VTX_PORTAL_MAX_FILES],
            reads_ok: 0,
            writes_ok: 0,
            stats_ok: 0,
            lists_ok: 0,
            denied_count: 0,
            traversal_blocked_count: 0,
            symlink_blocked_count: 0,
        }
    }

    /// Removes all active container grants (fail-closed until new grants are added).
    pub fn clear_grants(&mut self) {
        self.grant_count = 0;
        for g in &mut self.grants {
            *g = VtxPortalGrant::empty();
        }
    }

    /// Adds a strictly validated allowlist grant rule.
    pub fn add_grant(&mut self, prefix: &str, writable: bool) -> bool {
        if self.grant_count >= VTX_PORTAL_MAX_GRANTS {
            return false;
        }
        let Some(rule) = VtxPortalGrant::new(prefix, writable) else {
            return false;
        };
        self.grants[self.grant_count] = rule;
        self.grant_count += 1;
        true
    }

    /// Seeds a regular file at canonical `path` with `data`.
    pub fn seed_file(&mut self, path: &str, data: &[u8]) -> bool {
        self.seed_entry(path, data, false)
    }

    /// Seeds a symlink at canonical `path` (always blocked fail-closed with `ELOOP`).
    pub fn seed_symlink(&mut self, path: &str, target: &[u8]) -> bool {
        self.seed_entry(path, target, true)
    }

    fn seed_entry(&mut self, path: &str, data: &[u8], is_symlink: bool) -> bool {
        let p = path.as_bytes();
        if !validate_portal_path(p) || p == b"/" || data.len() > VTX_PORTAL_MAX_DATA {
            return false;
        }
        for slot in &mut self.files {
            if slot.used && slot.path_bytes() == p {
                slot.is_symlink = is_symlink;
                slot.data[..data.len()].copy_from_slice(data);
                slot.data_len = data.len() as u16;
                return true;
            }
        }
        for slot in &mut self.files {
            if !slot.used {
                slot.used = true;
                slot.is_symlink = is_symlink;
                slot.path[..p.len()].copy_from_slice(p);
                slot.path_len = p.len() as u8;
                slot.data[..data.len()].copy_from_slice(data);
                slot.data_len = data.len() as u16;
                return true;
            }
        }
        false
    }

    /// Seeds standard Phase 20 shared + per-clone files and applies base `/shared` (RO) grant.
    pub fn seed_default_zygote_portal(&mut self) {
        self.clear_grants();
        let _ = self.add_grant("/shared", false);
        let _ = self.seed_file(VTX_LZ2_SHARED_WELCOME_PATH, VTX_LZ2_SHARED_WELCOME_DATA);
        let _ = self.seed_file(VTX_LZ2_CLONE_A_TOKEN_PATH, VTX_LZ2_CLONE_A_TOKEN_DATA);
        let _ = self.seed_file(VTX_LZ2_CLONE_B_TOKEN_PATH, VTX_LZ2_CLONE_B_TOKEN_DATA);
        let _ = self.seed_symlink(VTX_LZ2_SYMLINK_ESCAPE_PATH, b"/etc/shadow");
    }

    /// Applies strict clone-scoped grants: `/shared` (RO) + `/clone_a` (RW) or `/clone_b` (RW).
    pub fn apply_clone_grants(&mut self, clone_id: u64) {
        self.clear_grants();
        let _ = self.add_grant("/shared", false);
        if clone_id == VTX_LZ2_CLONE_A_ID {
            let _ = self.add_grant("/clone_a", true);
        } else if clone_id == VTX_LZ2_CLONE_B_ID {
            let _ = self.add_grant("/clone_b", true);
        }
    }

    fn has_symlink_on_path(&self, path: &[u8]) -> bool {
        for slot in &self.files {
            if !slot.used || !slot.is_symlink {
                continue;
            }
            let sp = slot.path_bytes();
            if path == sp
                || (path.len() > sp.len() && path.starts_with(sp) && path[sp.len()] == b'/')
            {
                return true;
            }
        }
        false
    }

    fn check_access(&mut self, path: &[u8], need_write: bool) -> Result<(), u32> {
        if !validate_portal_path(path) {
            self.traversal_blocked_count = self.traversal_blocked_count.saturating_add(1);
            self.denied_count = self.denied_count.saturating_add(1);
            return Err(PORTAL_STATUS_EACCES);
        }
        if self.has_symlink_on_path(path) {
            self.symlink_blocked_count = self.symlink_blocked_count.saturating_add(1);
            self.denied_count = self.denied_count.saturating_add(1);
            return Err(PORTAL_STATUS_ELOOP);
        }
        let mut allowed = false;
        for g in &self.grants[..self.grant_count] {
            if g.matches_path(path) && (!need_write || g.writable) {
                allowed = true;
                break;
            }
        }
        if !allowed {
            self.denied_count = self.denied_count.saturating_add(1);
            return Err(PORTAL_STATUS_EACCES);
        }
        Ok(())
    }

    /// Executes one path-confined portal operation strictly without heap allocations.
    pub fn execute_op_noalloc(
        &mut self,
        op: u32,
        path: &[u8],
        offset: u32,
        write_data: &[u8],
        out: &mut [u8],
    ) -> VtxPortalOpResult {
        match op {
            PORTAL_OP_READ => {
                if let Err(st) = self.check_access(path, false) {
                    return VtxPortalOpResult {
                        status: st,
                        bytes_written: 0,
                    };
                }
                for slot in &self.files {
                    if slot.used && !slot.is_symlink && slot.path_bytes() == path {
                        let data = slot.data_bytes();
                        let off = (offset as usize).min(data.len());
                        let take = (data.len() - off).min(out.len());
                        out[..take].copy_from_slice(&data[off..off + take]);
                        self.reads_ok = self.reads_ok.saturating_add(1);
                        return VtxPortalOpResult {
                            status: PORTAL_STATUS_OK,
                            bytes_written: take,
                        };
                    }
                }
                VtxPortalOpResult {
                    status: PORTAL_STATUS_ENOENT,
                    bytes_written: 0,
                }
            }
            PORTAL_OP_WRITE => {
                if let Err(st) = self.check_access(path, true) {
                    return VtxPortalOpResult {
                        status: st,
                        bytes_written: 0,
                    };
                }
                if path == b"/" || write_data.len() > VTX_PORTAL_MAX_DATA || offset != 0 {
                    return VtxPortalOpResult {
                        status: PORTAL_STATUS_EINVAL,
                        bytes_written: 0,
                    };
                }
                for slot in &mut self.files {
                    if slot.used && slot.path_bytes() == path {
                        slot.data[..write_data.len()].copy_from_slice(write_data);
                        slot.data_len = write_data.len() as u16;
                        self.writes_ok = self.writes_ok.saturating_add(1);
                        return VtxPortalOpResult {
                            status: PORTAL_STATUS_OK,
                            bytes_written: write_data.len(),
                        };
                    }
                }
                for slot in &mut self.files {
                    if !slot.used {
                        slot.used = true;
                        slot.is_symlink = false;
                        slot.path[..path.len()].copy_from_slice(path);
                        slot.path_len = path.len() as u8;
                        slot.data[..write_data.len()].copy_from_slice(write_data);
                        slot.data_len = write_data.len() as u16;
                        self.writes_ok = self.writes_ok.saturating_add(1);
                        return VtxPortalOpResult {
                            status: PORTAL_STATUS_OK,
                            bytes_written: write_data.len(),
                        };
                    }
                }
                VtxPortalOpResult {
                    status: PORTAL_STATUS_ENOSPC,
                    bytes_written: 0,
                }
            }
            PORTAL_OP_STAT => {
                if let Err(st) = self.check_access(path, false) {
                    return VtxPortalOpResult {
                        status: st,
                        bytes_written: 0,
                    };
                }
                if out.len() < 8 {
                    return VtxPortalOpResult {
                        status: PORTAL_STATUS_EINVAL,
                        bytes_written: 0,
                    };
                }
                for slot in &self.files {
                    if slot.used && !slot.is_symlink && slot.path_bytes() == path {
                        out[0..8].copy_from_slice(&(u64::from(slot.data_len)).to_le_bytes());
                        self.stats_ok = self.stats_ok.saturating_add(1);
                        return VtxPortalOpResult {
                            status: PORTAL_STATUS_OK,
                            bytes_written: 8,
                        };
                    }
                }
                VtxPortalOpResult {
                    status: PORTAL_STATUS_ENOENT,
                    bytes_written: 0,
                }
            }
            PORTAL_OP_LIST => {
                if let Err(st) = self.check_access(path, false) {
                    return VtxPortalOpResult {
                        status: st,
                        bytes_written: 0,
                    };
                }
                let mut pos = 0usize;
                for slot in &self.files {
                    if !slot.used || slot.is_symlink {
                        continue;
                    }
                    let fp = slot.path_bytes();
                    let under = if path == b"/" {
                        true
                    } else {
                        fp.len() > path.len() && fp.starts_with(path) && fp[path.len()] == b'/'
                    };
                    if under && pos + fp.len() < out.len() {
                        out[pos..pos + fp.len()].copy_from_slice(fp);
                        out[pos + fp.len()] = b'\n';
                        pos += fp.len() + 1;
                    }
                }
                self.lists_ok = self.lists_ok.saturating_add(1);
                VtxPortalOpResult {
                    status: PORTAL_STATUS_OK,
                    bytes_written: pos,
                }
            }
            _ => VtxPortalOpResult {
                status: PORTAL_STATUS_EINVAL,
                bytes_written: 0,
            },
        }
    }

    /// Reads 32-bit BAR4 MMIO register with zero allocations.
    #[inline]
    pub fn bar4_read(&mut self, offset: u64) -> u32 {
        if offset < VTX_BAR4_COMMON_OFF + 0x100 {
            self.transport.read_common_u32(offset)
        } else if (VTX_BAR4_ISR_OFF..VTX_BAR4_ISR_OFF + 0x20).contains(&offset) {
            let v = u32::from(self.transport.isr_status);
            self.transport.isr_status = 0;
            v
        } else if (VTX_BAR4_DEVICE_OFF..VTX_BAR4_DEVICE_OFF + 0x100).contains(&offset) {
            let rel = (offset - VTX_BAR4_DEVICE_OFF) as usize;
            if rel < VTX_PORTAL_TAG_LEN {
                let mut b = [0u8; 4];
                for i in 0..4 {
                    if rel + i < VTX_PORTAL_TAG_LEN {
                        b[i] = self.mount_tag[rel + i];
                    }
                }
                u32::from_le_bytes(b)
            } else if (rel & !3) == VTX_PORTAL_TAG_LEN {
                1 // num_request_queues = 1
            } else {
                0
            }
        } else if (VTX_BAR4_MSIX_TABLE_OFF..VTX_BAR4_MSIX_PBA_OFF).contains(&offset) {
            self.transport
                .msix
                .read_table_u32(offset - VTX_BAR4_MSIX_TABLE_OFF)
        } else if (VTX_BAR4_MSIX_PBA_OFF..VTX_BAR4_MSIX_PBA_OFF + 0x20).contains(&offset) {
            self.transport.msix.pba as u32
        } else {
            0
        }
    }

    /// Writes BAR4 MMIO register; kicking Queue 1 (`requestq`) executes split-virtqueue portal ops.
    pub fn bar4_write<R, W>(
        &mut self,
        offset: u64,
        width: u8,
        val: u32,
        guest_ram_bytes: u64,
        read_gpa: &mut R,
        write_gpa: &mut W,
    ) -> Option<VtxMsixDelivery>
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        if offset < VTX_BAR4_COMMON_OFF + 0x100 {
            self.transport.write_common(offset, width, val);
            return None;
        }
        if (VTX_BAR4_MSIX_TABLE_OFF..VTX_BAR4_MSIX_PBA_OFF).contains(&offset) {
            let off = offset - VTX_BAR4_MSIX_TABLE_OFF;
            self.transport
                .msix
                .write_table_u32(off, val, self.transport.device_id);
            return None;
        }
        if (VTX_BAR4_NOTIFY_OFF..VTX_BAR4_NOTIFY_OFF + 0x100).contains(&offset) {
            self.transport.notifies = self.transport.notifies.saturating_add(1);
            let qidx = ((offset - VTX_BAR4_NOTIFY_OFF) / 4) as usize;
            if qidx == 1 {
                return self.process_request_queue(guest_ram_bytes, read_gpa, write_gpa);
            }
        }
        None
    }

    /// Processes all available portal requests on Queue 1 (`requestq`) strictly without heap allocations.
    pub fn process_request_queue<R, W>(
        &mut self,
        guest_ram_bytes: u64,
        read_gpa: &mut R,
        write_gpa: &mut W,
    ) -> Option<VtxMsixDelivery>
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        if !self.transport.is_driver_ok() {
            return None;
        }
        let q = self.transport.queues[1];
        if !q.is_valid_ready(guest_ram_bytes) {
            return None;
        }
        let avail_idx = read_avail_idx(&q, guest_ram_bytes, read_gpa)?;
        let mut last = q.last_avail_idx;
        let mut completed = 0u32;
        let mut descs = [VirtqDesc {
            addr: 0,
            len: 0,
            flags: 0,
            next: 0,
        }; VTX_VMOD_MAX_CHAIN];
        let mut req_buf = [0u8; 16 + VTX_PORTAL_MAX_PATH + VTX_PORTAL_MAX_DATA];
        let mut resp_buf = [0u8; 8 + VTX_PORTAL_MAX_DATA];

        while last != avail_idx && completed < u32::from(q.size) {
            let Some(head) = read_avail_ring_head(&q, last, guest_ram_bytes, read_gpa) else {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                break;
            };
            last = last.wrapping_add(1);
            let Some(n) = collect_desc_chain(&q, head, guest_ram_bytes, read_gpa, &mut descs)
            else {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                continue;
            };
            if n != 2
                || (descs[0].flags & VIRTQ_DESC_F_WRITE) != 0
                || (descs[1].flags & VIRTQ_DESC_F_WRITE) == 0
                || descs[0].len < 16
                || (descs[0].len as usize) > req_buf.len()
                || descs[1].len < 8
            {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                continue;
            }
            let rlen = descs[0].len as usize;
            if !read_gpa(descs[0].addr, &mut req_buf[..rlen]) {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                continue;
            }
            let op = u32::from_le_bytes(req_buf[0..4].try_into().unwrap());
            let path_len = u32::from_le_bytes(req_buf[4..8].try_into().unwrap()) as usize;
            let offset = u32::from_le_bytes(req_buf[8..12].try_into().unwrap());
            let data_len = u32::from_le_bytes(req_buf[12..16].try_into().unwrap()) as usize;

            let max_payload = (descs[1].len as usize - 8).min(VTX_PORTAL_MAX_DATA);
            let res = if path_len > VTX_PORTAL_MAX_PATH
                || data_len > VTX_PORTAL_MAX_DATA
                || 16usize
                    .checked_add(path_len)
                    .and_then(|v| v.checked_add(data_len))
                    .is_none_or(|tot| tot > rlen)
            {
                self.denied_count = self.denied_count.saturating_add(1);
                VtxPortalOpResult {
                    status: PORTAL_STATUS_EINVAL,
                    bytes_written: 0,
                }
            } else {
                let path = &req_buf[16..16 + path_len];
                let wdata = &req_buf[16 + path_len..16 + path_len + data_len];
                self.execute_op_noalloc(op, path, offset, wdata, &mut resp_buf[8..8 + max_payload])
            };
            resp_buf[0..4].copy_from_slice(&res.status.to_le_bytes());
            resp_buf[4..8].copy_from_slice(&(res.bytes_written as u32).to_le_bytes());
            let total_resp = 8 + res.bytes_written;
            if !write_gpa(descs[1].addr, &resp_buf[..total_resp]) {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                continue;
            }
            let _ = push_used_entry(
                &q,
                head,
                total_resp as u32,
                guest_ram_bytes,
                read_gpa,
                write_gpa,
            );
            completed += 1;
        }
        self.transport.queues[1].last_avail_idx = last;
        if completed > 0 {
            self.transport.raise_queue_irq(1)
        } else {
            None
        }
    }

    fn encode(&self, w: &mut BinWriter) {
        self.transport.encode(w);
        w.put_raw(&self.mount_tag);
        w.put_u8(self.grant_count as u8);
        for g in &self.grants[..self.grant_count] {
            w.put_u8(g.prefix_len);
            w.put_raw(g.prefix_bytes());
            w.put_u8(u8::from(g.writable));
        }
        let used_files = self.files.iter().filter(|f| f.used).count();
        w.put_u8(used_files as u8);
        for f in &self.files {
            if f.used {
                w.put_u8(u8::from(f.is_symlink));
                w.put_u8(f.path_len);
                w.put_raw(f.path_bytes());
                w.put_u16(f.data_len);
                w.put_raw(f.data_bytes());
            }
        }
        w.put_u64(self.reads_ok);
        w.put_u64(self.writes_ok);
        w.put_u64(self.stats_ok);
        w.put_u64(self.lists_ok);
        w.put_u64(self.denied_count);
        w.put_u64(self.traversal_blocked_count);
        w.put_u64(self.symlink_blocked_count);
    }

    fn decode(r: &mut BinReader<'_>) -> Result<Self, VtxVirtioModernError> {
        let transport =
            VtxVirtioPciTransport::decode(r, VIRTIO_PCI_DEV_FS, 26, [0x01, 0x80, 0x00])?;
        let tag_slice = r
            .take_slice(VTX_PORTAL_TAG_LEN)
            .map_err(|_| VtxVirtioModernError::InvalidPayload("fs tag"))?;
        let mut mount_tag = [0u8; VTX_PORTAL_TAG_LEN];
        mount_tag.copy_from_slice(tag_slice);
        let grant_count = usize::from(
            r.take_u8()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("fs gcnt"))?,
        );
        if grant_count > VTX_PORTAL_MAX_GRANTS {
            return Err(VtxVirtioModernError::InvalidPayload("fs gcnt cap"));
        }
        let mut grants = [VtxPortalGrant::empty(); VTX_PORTAL_MAX_GRANTS];
        for g in grants.iter_mut().take(grant_count) {
            let plen = usize::from(
                r.take_u8()
                    .map_err(|_| VtxVirtioModernError::InvalidPayload("fs plen"))?,
            );
            if plen > VTX_PORTAL_MAX_PREFIX {
                return Err(VtxVirtioModernError::InvalidPayload("fs plen cap"));
            }
            let pbytes = r
                .take_slice(plen)
                .map_err(|_| VtxVirtioModernError::InvalidPayload("fs pbytes"))?;
            if !validate_portal_path(pbytes) {
                return Err(VtxVirtioModernError::InvalidPayload("fs invalid grant"));
            }
            let wr = r
                .take_u8()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("fs wr"))?;
            if wr > 1 {
                return Err(VtxVirtioModernError::InvalidPayload("fs wr bool"));
            }
            g.prefix[..plen].copy_from_slice(pbytes);
            g.prefix_len = plen as u8;
            g.writable = wr == 1;
        }
        let file_count = usize::from(
            r.take_u8()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("fs fcnt"))?,
        );
        if file_count > VTX_PORTAL_MAX_FILES {
            return Err(VtxVirtioModernError::InvalidPayload("fs fcnt cap"));
        }
        let mut files = [PortalFileSlot::empty(); VTX_PORTAL_MAX_FILES];
        for f in files.iter_mut().take(file_count) {
            let is_sym = r
                .take_u8()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("fs sym"))?;
            if is_sym > 1 {
                return Err(VtxVirtioModernError::InvalidPayload("fs sym bool"));
            }
            let plen = usize::from(
                r.take_u8()
                    .map_err(|_| VtxVirtioModernError::InvalidPayload("fs fplen"))?,
            );
            if plen > VTX_PORTAL_MAX_PATH {
                return Err(VtxVirtioModernError::InvalidPayload("fs fplen cap"));
            }
            let pbytes = r
                .take_slice(plen)
                .map_err(|_| VtxVirtioModernError::InvalidPayload("fs fpbytes"))?;
            if !validate_portal_path(pbytes) {
                return Err(VtxVirtioModernError::InvalidPayload("fs bad fpath"));
            }
            let dlen = usize::from(
                r.take_u16()
                    .map_err(|_| VtxVirtioModernError::InvalidPayload("fs fdlen"))?,
            );
            if dlen > VTX_PORTAL_MAX_DATA {
                return Err(VtxVirtioModernError::InvalidPayload("fs fdlen cap"));
            }
            let dbytes = r
                .take_slice(dlen)
                .map_err(|_| VtxVirtioModernError::InvalidPayload("fs fdbytes"))?;
            f.used = true;
            f.is_symlink = is_sym == 1;
            f.path[..plen].copy_from_slice(pbytes);
            f.path_len = plen as u8;
            f.data[..dlen].copy_from_slice(dbytes);
            f.data_len = dlen as u16;
        }
        let reads_ok = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("fs rd"))?;
        let writes_ok = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("fs wr"))?;
        let stats_ok = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("fs st"))?;
        let lists_ok = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("fs ls"))?;
        let denied_count = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("fs den"))?;
        let traversal_blocked_count = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("fs trav"))?;
        let symlink_blocked_count = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("fs symblk"))?;
        Ok(Self {
            transport,
            mount_tag,
            grants,
            grant_count,
            files,
            reads_ok,
            writes_ok,
            stats_ok,
            lists_ok,
            denied_count,
            traversal_blocked_count,
            symlink_blocked_count,
        })
    }
}

// ============================================================================
// Part 4: Unified 5-Device VirtIO-PCI Modern Bus (`CRNVTXM2`) & DMA Helpers
// ============================================================================

// DMA window layout offsets inside `dma_base_gpa` (`2 MiB` window, `64 KiB` used).
const DMA_CON_RX_RING: u64 = 0x0000;
const DMA_CON_TX_RING: u64 = 0x1000;
const DMA_CON_BUF: u64 = 0x2000;
const DMA_FS_REQ_RING: u64 = 0x3000;
const DMA_FS_REQ_BUF: u64 = 0x4000;
const DMA_FS_RESP_BUF: u64 = 0x4800;
const DMA_BLK_RING: u64 = 0x5000;
const DMA_BLK_HDR: u64 = 0x6000;
const DMA_BLK_DATA: u64 = 0x6200;
const DMA_BLK_STATUS: u64 = 0x6600;
const DMA_NET_RX_RING: u64 = 0x7000;
const DMA_NET_TX_RING: u64 = 0x8000;
const DMA_NET_TX_BUF: u64 = 0x9000;
const DMA_NET_RX_BUF: u64 = 0x9800;
const DMA_GPU_RING: u64 = 0xA000;
const DMA_GPU_CMD: u64 = 0xB000;
const DMA_GPU_RESP: u64 = 0xB800;
const DMA_GPU_PIXELS: u64 = 0xC000; // 8 KiB RGBA8888 (0xC000..0xE000)

/// Unified 5-device VirtIO-PCI Modern bus: Blk (`00:06.0`), Net (`00:07.0`), GPU (`00:08.0`),
/// Console (`00:09.0`), and FS Grant Portal (`00:0A.0`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxLinuxVirtioBus {
    pub core: VtxVirtioModernBus,
    pub console: VtxVirtioPciConsole,
    pub portal: VtxVirtioPciFsPortal,
    pub dma_base_gpa: u64,
    pub total_msix_deliveries: u64,
    pub console_msix_deliveries: u64,
    pub portal_msix_deliveries: u64,
}

impl VtxLinuxVirtioBus {
    /// Creates a 5-device VirtIO-PCI Modern bus bounded to `guest_ram_bytes` with dedicated DMA at
    /// `dma_base_gpa`.
    pub fn new(guest_ram_bytes: u64, dma_base_gpa: u64, net_mac: [u8; 6]) -> Self {
        let mut portal = VtxVirtioPciFsPortal::new(VTX_VMOD_FS_BAR4_GPA, VTX_PORTAL_DEFAULT_TAG);
        portal.seed_default_zygote_portal();
        let mut core = VtxVirtioModernBus::new(guest_ram_bytes, net_mac);
        let mut base_sec = [0u8; VIRTIO_BLK_SECTOR_BYTES];
        base_sec[0..8].copy_from_slice(&VTX_LZ2_BASE_BLK_MAGIC.to_le_bytes());
        let _ = core.blk.cow_overlay.put(VTX_LZ2_CLONE_BLK_LBA, &base_sec);
        Self {
            core,
            console: VtxVirtioPciConsole::new(VTX_VMOD_CONSOLE_BAR4_GPA),
            portal,
            dma_base_gpa,
            total_msix_deliveries: 0,
            console_msix_deliveries: 0,
            portal_msix_deliveries: 0,
        }
    }

    /// Returns `true` when `gpa` targets PCIe ECAM (`00:06..=0A.0`) or any BAR4 MMIO window.
    #[inline]
    pub const fn contains_gpa(&self, gpa: u64) -> bool {
        if self.core.contains_gpa(gpa) {
            return true;
        }
        if gpa >= VTX_PCIE_ECAM_BASE && gpa < VTX_PCIE_ECAM_BASE + (16 * 8 * PAGE_4K) {
            let dev = ((gpa - VTX_PCIE_ECAM_BASE) >> 15) as u8;
            let func = (((gpa - VTX_PCIE_ECAM_BASE) >> 12) & 0x7) as u8;
            if func == 0 && (dev == VTX_VMOD_CONSOLE_DEV || dev == VTX_VMOD_FS_DEV) {
                return true;
            }
        }
        self.console.transport.contains_bar4_gpa(gpa)
            || self.portal.transport.contains_bar4_gpa(gpa)
    }

    /// Reads 1/2/4 bytes from ECAM or BAR4 MMIO across all 5 VirtIO-PCI Modern devices (0 allocs).
    #[inline]
    pub fn mmio_read(&mut self, gpa: u64) -> u32 {
        if self.core.contains_gpa(gpa) {
            return self.core.mmio_read(gpa);
        }
        if (VTX_PCIE_ECAM_BASE..VTX_PCIE_ECAM_BASE + (16 * 8 * PAGE_4K)).contains(&gpa) {
            let off = gpa - VTX_PCIE_ECAM_BASE;
            let dev = (off >> 15) as u8;
            let func = ((off >> 12) & 0x7) as u8;
            let reg = (off & 0xFFF) as u16;
            if func != 0 {
                return 0xFFFF_FFFF;
            }
            let d = match dev {
                VTX_VMOD_CONSOLE_DEV => self.console.transport.read_ecam_u32(reg),
                VTX_VMOD_FS_DEV => self.portal.transport.read_ecam_u32(reg),
                _ => 0xFFFF_FFFF,
            };
            let shift = ((reg & 3) * 8) as u32;
            return d >> shift;
        }
        if self.console.transport.contains_bar4_gpa(gpa) {
            let off = gpa - self.console.transport.bar4_base;
            let shift = ((off & 3) * 8) as u32;
            return self.console.bar4_read(off & !3) >> shift;
        }
        if self.portal.transport.contains_bar4_gpa(gpa) {
            let off = gpa - self.portal.transport.bar4_base;
            let shift = ((off & 3) * 8) as u32;
            return self.portal.bar4_read(off & !3) >> shift;
        }
        0xFFFF_FFFF
    }

    /// Writes 1/2/4 bytes to ECAM or BAR4 MMIO across all 5 VirtIO-PCI Modern devices (0 allocs).
    pub fn mmio_write<R, W>(
        &mut self,
        gpa: u64,
        width: u8,
        val: u32,
        auto_net_echo: bool,
        read_gpa: &mut R,
        write_gpa: &mut W,
    ) -> [Option<VtxMsixDelivery>; 2]
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        if self.core.contains_gpa(gpa) {
            let ds = self
                .core
                .mmio_write(gpa, width, val, auto_net_echo, read_gpa, write_gpa);
            for d in ds.iter().flatten() {
                let _ = d;
                self.total_msix_deliveries = self.total_msix_deliveries.saturating_add(1);
            }
            return ds;
        }
        if (VTX_PCIE_ECAM_BASE..VTX_PCIE_ECAM_BASE + (16 * 8 * PAGE_4K)).contains(&gpa) {
            let off = gpa - VTX_PCIE_ECAM_BASE;
            let dev = (off >> 15) as u8;
            let func = ((off >> 12) & 0x7) as u8;
            let reg = (off & 0xFFF) as u16;
            if func == 0 {
                let shift = ((reg & 3) * 8) as u32;
                let mask: u32 = match width {
                    1 => 0xFF << shift,
                    2 => 0xFFFF << shift,
                    _ => 0xFFFF_FFFF,
                };
                let tr = match dev {
                    VTX_VMOD_CONSOLE_DEV => Some(&mut self.console.transport),
                    VTX_VMOD_FS_DEV => Some(&mut self.portal.transport),
                    _ => None,
                };
                if let Some(t) = tr {
                    let cur = t.read_ecam_u32(reg & !3);
                    let merged = (cur & !mask) | ((val << shift) & mask);
                    t.write_ecam_u32(reg & !3, merged);
                }
            }
            return [None, None];
        }
        let ram = self.core.guest_ram_bytes;
        if self.console.transport.contains_bar4_gpa(gpa) {
            let off = gpa - self.console.transport.bar4_base;
            let d = self
                .console
                .bar4_write(off, width, val, ram, read_gpa, write_gpa);
            if d.is_some() {
                self.total_msix_deliveries = self.total_msix_deliveries.saturating_add(1);
                self.console_msix_deliveries = self.console_msix_deliveries.saturating_add(1);
            }
            return [d, None];
        }
        if self.portal.transport.contains_bar4_gpa(gpa) {
            let off = gpa - self.portal.transport.bar4_base;
            let d = self
                .portal
                .bar4_write(off, width, val, ram, read_gpa, write_gpa);
            if d.is_some() {
                self.total_msix_deliveries = self.total_msix_deliveries.saturating_add(1);
                self.portal_msix_deliveries = self.portal_msix_deliveries.saturating_add(1);
            }
            return [d, None];
        }
        [None, None]
    }

    /// Probes ECAM for all 5 Modern VirtIO-PCI devices (`1AF4:1042/1041/1050/1043/105A`), programs
    /// MSI-X vectors (`0x70..=0x77`), negotiates `VIRTIO_F_VERSION_1 | DRIVER_OK`, and enables all
    /// split-virtqueue rings inside `self.dma_base_gpa` (zero allocations).
    pub fn configure_all_dma_rings<R, W>(
        &mut self,
        target_apic_id: u8,
        read_gpa: &mut R,
        write_gpa: &mut W,
    ) -> bool
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        let base = self.dma_base_gpa;
        if !gpa_range_valid(base, 0x1_0000, self.core.guest_ram_bytes) {
            return false;
        }
        // Discover all 5 PCIe ECAM Vendor/Device IDs strictly.
        let checks = [
            (VTX_VMOD_BLK_DEV, 0x1042u16),
            (VTX_VMOD_NET_DEV, 0x1041u16),
            (VTX_VMOD_GPU_DEV, 0x1050u16),
            (VTX_VMOD_CONSOLE_DEV, VIRTIO_PCI_DEV_CONSOLE),
            (VTX_VMOD_FS_DEV, VIRTIO_PCI_DEV_FS),
        ];
        for (dev, expected_id) in checks {
            let ecam = VTX_PCIE_ECAM_BASE + (u64::from(dev) << 15);
            let id = self.mmio_read(ecam);
            if (id & 0xFFFF) != 0x1AF4 || ((id >> 16) as u16) != expected_id {
                return false;
            }
            // Enable PCI Memory Space + Bus Master and MSI-X.
            self.mmio_write(ecam + 0x04, 4, 0x0006, false, read_gpa, write_gpa);
            self.mmio_write(
                ecam + u64::from(VTX_PCI_CAP_MSIX_OFF),
                4,
                0x8003_0011,
                false,
                read_gpa,
                write_gpa,
            );
        }

        let lapic_addr = (VTX_LAPIC_MMIO_BASE as u32) | (u32::from(target_apic_id) << 12);
        let setup_dev = |bus: &mut Self,
                         bar4: u64,
                         features_lo: u32,
                         vec0: u8,
                         vec1: u8,
                         q0_base: Option<u64>,
                         q1_base: Option<u64>,
                         r: &mut R,
                         w: &mut W| {
            // Program MSI-X entries 0 and 1.
            for (slot, vec) in [(0u64, vec0), (1u64, vec1)] {
                let e = bar4 + VTX_BAR4_MSIX_TABLE_OFF + slot * 16;
                bus.mmio_write(e, 4, lapic_addr, false, r, w);
                bus.mmio_write(e + 4, 4, 0, false, r, w);
                bus.mmio_write(e + 8, 4, u32::from(vec), false, r, w);
                bus.mmio_write(e + 12, 4, 0, false, r, w);
            }
            // Negotiate VIRTIO_F_VERSION_1 + device features.
            bus.mmio_write(bar4 + 0x14, 1, 0, false, r, w);
            bus.mmio_write(
                bar4 + 0x14,
                1,
                VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER,
                false,
                r,
                w,
            );
            bus.mmio_write(bar4 + 0x08, 4, 0, false, r, w);
            bus.mmio_write(bar4 + 0x0C, 4, features_lo, false, r, w);
            bus.mmio_write(bar4 + 0x08, 4, 1, false, r, w);
            bus.mmio_write(
                bar4 + 0x0C,
                4,
                (VIRTIO_F_VERSION_1 >> 32) as u32,
                false,
                r,
                w,
            );
            bus.mmio_write(
                bar4 + 0x14,
                1,
                VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER | VIRTIO_STATUS_FEATURES_OK,
                false,
                r,
                w,
            );
            for (qidx, ring_opt) in [(0u16, q0_base), (1u16, q1_base)] {
                if let Some(ring_gpa) = ring_opt {
                    let desc = ring_gpa;
                    let avail = ring_gpa + 0x400;
                    let used = ring_gpa + 0x800;
                    bus.mmio_write(bar4 + 0x16, 2, u32::from(qidx), false, r, w);
                    bus.mmio_write(bar4 + 0x18, 2, 16, false, r, w);
                    bus.mmio_write(bar4 + 0x1A, 2, u32::from(qidx), false, r, w);
                    bus.mmio_write(bar4 + 0x20, 4, desc as u32, false, r, w);
                    bus.mmio_write(bar4 + 0x24, 4, (desc >> 32) as u32, false, r, w);
                    bus.mmio_write(bar4 + 0x28, 4, avail as u32, false, r, w);
                    bus.mmio_write(bar4 + 0x2C, 4, (avail >> 32) as u32, false, r, w);
                    bus.mmio_write(bar4 + 0x30, 4, used as u32, false, r, w);
                    bus.mmio_write(bar4 + 0x34, 4, (used >> 32) as u32, false, r, w);
                    bus.mmio_write(bar4 + 0x1C, 2, 1, false, r, w);
                }
            }
            bus.mmio_write(
                bar4 + 0x14,
                1,
                VIRTIO_STATUS_ACKNOWLEDGE
                    | VIRTIO_STATUS_DRIVER
                    | VIRTIO_STATUS_FEATURES_OK
                    | VIRTIO_STATUS_DRIVER_OK,
                false,
                r,
                w,
            );
        };

        setup_dev(
            self,
            VTX_VMOD_CONSOLE_BAR4_GPA,
            (VIRTIO_CONSOLE_F_SIZE | VIRTIO_CONSOLE_F_EMERG_WRITE) as u32,
            0x70,
            0x71,
            Some(base + DMA_CON_RX_RING),
            Some(base + DMA_CON_TX_RING),
            read_gpa,
            write_gpa,
        );
        setup_dev(
            self,
            VTX_VMOD_FS_BAR4_GPA,
            0,
            0x72,
            0x73,
            None,
            Some(base + DMA_FS_REQ_RING),
            read_gpa,
            write_gpa,
        );
        setup_dev(
            self,
            VTX_VMOD_BLK_BAR4_GPA,
            0,
            0x74,
            0x74,
            Some(base + DMA_BLK_RING),
            None,
            read_gpa,
            write_gpa,
        );
        setup_dev(
            self,
            VTX_VMOD_NET_BAR4_GPA,
            (1 << 5) | (1 << 16), // MAC | STATUS
            0x75,
            0x76,
            Some(base + DMA_NET_RX_RING),
            Some(base + DMA_NET_TX_RING),
            read_gpa,
            write_gpa,
        );
        setup_dev(
            self,
            VTX_VMOD_GPU_BAR4_GPA,
            0,
            0x77,
            0x77,
            Some(base + DMA_GPU_RING),
            None,
            read_gpa,
            write_gpa,
        );

        self.console.transport.is_driver_ok()
            && self.portal.transport.is_driver_ok()
            && self.core.blk.transport.is_driver_ok()
            && self.core.net.transport.is_driver_ok()
            && self.core.gpu.transport.is_driver_ok()
    }

    /// Submits a guest console TX chunk through Modern [`VtxVirtioPciConsole`] Queue 1 in guest DMA
    /// RAM and kicks BAR4 `NOTIFY_CFG`, returning the resulting MSI-X delivery (0 allocs).
    pub fn submit_console_tx_ring<R, W>(
        &mut self,
        payload: &[u8],
        read_gpa: &mut R,
        write_gpa: &mut W,
    ) -> Option<VtxMsixDelivery>
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        if payload.is_empty() || payload.len() > 256 {
            return None;
        }
        let ring = self.dma_base_gpa + DMA_CON_TX_RING;
        let buf = self.dma_base_gpa + DMA_CON_BUF;
        let idx = self.console.transport.queues[1].last_avail_idx;
        let head = idx & 15;
        if !write_gpa(buf, payload) {
            return None;
        }
        if !write_desc_entry(ring, head, buf, payload.len() as u32, 0, 0, write_gpa) {
            return None;
        }
        if !write_avail_and_advance(ring, idx, head, write_gpa) {
            return None;
        }
        self.mmio_write(
            VTX_VMOD_CONSOLE_BAR4_GPA + VTX_BAR4_NOTIFY_OFF + 4,
            2,
            1,
            false,
            read_gpa,
            write_gpa,
        )[0]
    }

    /// Submits a path-confined read request through Modern [`VtxVirtioPciFsPortal`] Queue 1 in
    /// guest DMA RAM, kicks BAR4 `NOTIFY_CFG`, and returns `(status, bytes_read, msix)` (0 allocs).
    pub fn submit_portal_read_ring<R, W>(
        &mut self,
        path: &[u8],
        out: &mut [u8],
        read_gpa: &mut R,
        write_gpa: &mut W,
    ) -> Option<(u32, usize, Option<VtxMsixDelivery>)>
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        if path.len() > VTX_PORTAL_MAX_PATH {
            return None;
        }
        let ring = self.dma_base_gpa + DMA_FS_REQ_RING;
        let req_gpa = self.dma_base_gpa + DMA_FS_REQ_BUF;
        let resp_gpa = self.dma_base_gpa + DMA_FS_RESP_BUF;
        let idx = self.portal.transport.queues[1].last_avail_idx;
        let d0 = (idx * 2) & 15;
        let d1 = (d0 + 1) & 15;

        let mut req = [0u8; 16 + VTX_PORTAL_MAX_PATH];
        req[0..4].copy_from_slice(&PORTAL_OP_READ.to_le_bytes());
        req[4..8].copy_from_slice(&(path.len() as u32).to_le_bytes());
        req[8..12].copy_from_slice(&0u32.to_le_bytes());
        req[12..16].copy_from_slice(&0u32.to_le_bytes());
        req[16..16 + path.len()].copy_from_slice(path);
        let req_len = 16 + path.len();
        let resp_cap = (8 + out.len().min(VTX_PORTAL_MAX_DATA)) as u32;

        if !write_gpa(req_gpa, &req[..req_len]) {
            return None;
        }
        if !write_desc_entry(
            ring,
            d0,
            req_gpa,
            req_len as u32,
            VIRTQ_DESC_F_NEXT,
            d1,
            write_gpa,
        ) {
            return None;
        }
        if !write_desc_entry(
            ring,
            d1,
            resp_gpa,
            resp_cap,
            VIRTQ_DESC_F_WRITE,
            0,
            write_gpa,
        ) {
            return None;
        }
        if !write_avail_and_advance(ring, idx, d0, write_gpa) {
            return None;
        }
        let msix = self.mmio_write(
            VTX_VMOD_FS_BAR4_GPA + VTX_BAR4_NOTIFY_OFF + 4,
            2,
            1,
            false,
            read_gpa,
            write_gpa,
        )[0];
        let mut hdr = [0u8; 8];
        if !read_gpa(resp_gpa, &mut hdr) {
            return None;
        }
        let status = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
        let len = (u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize).min(out.len());
        if len > 0 && !read_gpa(resp_gpa + 8, &mut out[..len]) {
            return None;
        }
        Some((status, len, msix))
    }

    /// Writes `magic` to `lba` and reads it back through Modern [`VtxVirtioPciBlk`] Queue 0 (0 allocs).
    pub fn submit_blk_write_read_ring<R, W>(
        &mut self,
        lba: u64,
        magic: u64,
        read_gpa: &mut R,
        write_gpa: &mut W,
    ) -> Option<(u64, u32)>
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        let ring = self.dma_base_gpa + DMA_BLK_RING;
        let hdr_gpa = self.dma_base_gpa + DMA_BLK_HDR;
        let data_gpa = self.dma_base_gpa + DMA_BLK_DATA;
        let st_gpa = self.dma_base_gpa + DMA_BLK_STATUS;
        let mut msix_cnt = 0u32;

        // 1. OUT write sector
        let mut hdr = [0u8; 16];
        hdr[0..4].copy_from_slice(&VIRTIO_BLK_T_OUT.to_le_bytes());
        hdr[8..16].copy_from_slice(&lba.to_le_bytes());
        let mut sec = [0u8; VIRTIO_BLK_SECTOR_BYTES];
        sec[0..8].copy_from_slice(&magic.to_le_bytes());
        if !write_gpa(hdr_gpa, &hdr) || !write_gpa(data_gpa, &sec) || !write_gpa(st_gpa, &[0xFF]) {
            return None;
        }
        let idx0 = self.core.blk.transport.queues[0].last_avail_idx;
        let a = (idx0 * 3) & 15;
        let b = (a + 1) & 15;
        let c = (a + 2) & 15;
        if !write_desc_entry(ring, a, hdr_gpa, 16, VIRTQ_DESC_F_NEXT, b, write_gpa)
            || !write_desc_entry(ring, b, data_gpa, 512, VIRTQ_DESC_F_NEXT, c, write_gpa)
            || !write_desc_entry(ring, c, st_gpa, 1, VIRTQ_DESC_F_WRITE, 0, write_gpa)
            || !write_avail_and_advance(ring, idx0, a, write_gpa)
        {
            return None;
        }
        if self.mmio_write(
            VTX_VMOD_BLK_BAR4_GPA + VTX_BAR4_NOTIFY_OFF,
            2,
            0,
            false,
            read_gpa,
            write_gpa,
        )[0]
        .is_some()
        {
            msix_cnt += 1;
        }

        // 2. IN read sector back into cleared buffer
        hdr[0..4].copy_from_slice(&VIRTIO_BLK_T_IN.to_le_bytes());
        sec.fill(0);
        if !write_gpa(hdr_gpa, &hdr) || !write_gpa(data_gpa, &sec) || !write_gpa(st_gpa, &[0xFF]) {
            return None;
        }
        let idx1 = self.core.blk.transport.queues[0].last_avail_idx;
        let d = (idx1 * 3) & 15;
        let e = (d + 1) & 15;
        let f = (d + 2) & 15;
        if !write_desc_entry(ring, d, hdr_gpa, 16, VIRTQ_DESC_F_NEXT, e, write_gpa)
            || !write_desc_entry(
                ring,
                e,
                data_gpa,
                512,
                VIRTQ_DESC_F_NEXT | VIRTQ_DESC_F_WRITE,
                f,
                write_gpa,
            )
            || !write_desc_entry(ring, f, st_gpa, 1, VIRTQ_DESC_F_WRITE, 0, write_gpa)
            || !write_avail_and_advance(ring, idx1, d, write_gpa)
        {
            return None;
        }
        if self.mmio_write(
            VTX_VMOD_BLK_BAR4_GPA + VTX_BAR4_NOTIFY_OFF,
            2,
            0,
            false,
            read_gpa,
            write_gpa,
        )[0]
        .is_some()
        {
            msix_cnt += 1;
        }
        let mut st = [0xFFu8; 1];
        let mut rb = [0u8; 8];
        if !read_gpa(st_gpa, &mut st) || st[0] != 0 || !read_gpa(data_gpa, &mut rb) {
            return None;
        }
        Some((u64::from_le_bytes(rb), msix_cnt))
    }

    /// Posts a VirtIO-Net RX buffer, transmits a tagged Ethernet frame through Queue 1 with
    /// automatic authenticated echo, and returns `(echo_tag, msix_count)` (0 allocs).
    pub fn submit_net_echo_ring<R, W>(
        &mut self,
        tag: u32,
        read_gpa: &mut R,
        write_gpa: &mut W,
    ) -> Option<(u32, u32)>
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        let rx_ring = self.dma_base_gpa + DMA_NET_RX_RING;
        let tx_ring = self.dma_base_gpa + DMA_NET_TX_RING;
        let tx_buf = self.dma_base_gpa + DMA_NET_TX_BUF;
        let rx_buf = self.dma_base_gpa + DMA_NET_RX_BUF;

        // Post RX descriptor on Queue 0.
        let rx_idx = self.core.net.transport.queues[0].last_avail_idx;
        let rx_head = rx_idx & 15;
        if !write_desc_entry(
            rx_ring,
            rx_head,
            rx_buf,
            128,
            VIRTQ_DESC_F_WRITE,
            0,
            write_gpa,
        ) || !write_avail_and_advance(rx_ring, rx_idx, rx_head, write_gpa)
        {
            return None;
        }
        // Build virtio_net_hdr_v1 (12 B) + 64 B authenticated CranOS Ethernet frame.
        let host_mac = [0x02, 0x43, 0x52, 0x41, 0x4E, 0x20];
        let frame = build_vtx_e1000_frame(host_mac, self.core.net.mac, tag);
        let mut pkt = [0u8; VIRTIO_NET_HDR_BYTES + 64];
        pkt[VIRTIO_NET_HDR_BYTES..].copy_from_slice(&frame);
        let tx_idx = self.core.net.transport.queues[1].last_avail_idx;
        let tx_head = tx_idx & 15;
        if !write_gpa(tx_buf, &pkt)
            || !write_desc_entry(tx_ring, tx_head, tx_buf, pkt.len() as u32, 0, 0, write_gpa)
            || !write_avail_and_advance(tx_ring, tx_idx, tx_head, write_gpa)
        {
            return None;
        }
        let ds = self.mmio_write(
            VTX_VMOD_NET_BAR4_GPA + VTX_BAR4_NOTIFY_OFF + 4,
            2,
            1,
            true,
            read_gpa,
            write_gpa,
        );
        let msix_cnt = u32::from(ds[0].is_some()) + u32::from(ds[1].is_some());
        let mut rx_pkt = [0u8; VIRTIO_NET_HDR_BYTES + 64];
        if !read_gpa(rx_buf, &mut rx_pkt) {
            return None;
        }
        let echo_tag = verify_vtx_e1000_frame(&rx_pkt[VIRTIO_NET_HDR_BYTES..])?;
        if echo_tag != (tag ^ VTX_VMOD_NET_ECHO_XOR) {
            return None;
        }
        Some((echo_tag, msix_cnt))
    }

    /// Renders a solid `rgba_color` 64×32 frame through Modern [`VtxVirtioPciGpu`] Queue 0 and
    /// returns `(scanout_crc32, msix_count)` (0 allocs).
    pub fn submit_gpu_frame_ring<R, W>(
        &mut self,
        res_id: u32,
        create_res: bool,
        rgba_color: u32,
        read_gpa: &mut R,
        write_gpa: &mut W,
    ) -> Option<(u32, u32)>
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        let ring = self.dma_base_gpa + DMA_GPU_RING;
        let cmd_gpa = self.dma_base_gpa + DMA_GPU_CMD;
        let resp_gpa = self.dma_base_gpa + DMA_GPU_RESP;
        let pix_gpa = self.dma_base_gpa + DMA_GPU_PIXELS;

        // Fill 8 KiB pixel backing buffer in 256-byte stack chunks (0 allocs).
        let mut chunk = [0u8; 256];
        let cbytes = rgba_color.to_le_bytes();
        for px in chunk.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&cbytes);
        }
        for i in 0..32u64 {
            if !write_gpa(pix_gpa + i * 256, &chunk) {
                return None;
            }
        }

        let mut msix_cnt = 0u32;
        let mut send_cmd = |bus: &mut Self, cmd: &[u8]| -> bool {
            let idx = bus.core.gpu.transport.queues[0].last_avail_idx;
            let d0 = (idx * 2) & 15;
            let d1 = (d0 + 1) & 15;
            if !write_gpa(cmd_gpa, cmd)
                || !write_desc_entry(
                    ring,
                    d0,
                    cmd_gpa,
                    cmd.len() as u32,
                    VIRTQ_DESC_F_NEXT,
                    d1,
                    write_gpa,
                )
                || !write_desc_entry(ring, d1, resp_gpa, 24, VIRTQ_DESC_F_WRITE, 0, write_gpa)
                || !write_avail_and_advance(ring, idx, d0, write_gpa)
            {
                return false;
            }
            if bus.mmio_write(
                VTX_VMOD_GPU_BAR4_GPA + VTX_BAR4_NOTIFY_OFF,
                2,
                0,
                false,
                read_gpa,
                write_gpa,
            )[0]
            .is_some()
            {
                msix_cnt += 1;
            }
            true
        };

        if create_res {
            let mut c = [0u8; 40];
            c[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_CREATE_2D.to_le_bytes());
            c[24..28].copy_from_slice(&res_id.to_le_bytes());
            c[28..32].copy_from_slice(&VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM.to_le_bytes());
            c[32..36].copy_from_slice(&VTX_VMOD_GPU_WIDTH.to_le_bytes());
            c[36..40].copy_from_slice(&VTX_VMOD_GPU_HEIGHT.to_le_bytes());
            if !send_cmd(self, &c) {
                return None;
            }
            let mut a = [0u8; 48];
            a[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING.to_le_bytes());
            a[24..28].copy_from_slice(&res_id.to_le_bytes());
            a[28..32].copy_from_slice(&1u32.to_le_bytes());
            a[32..40].copy_from_slice(&pix_gpa.to_le_bytes());
            a[40..44].copy_from_slice(&8192u32.to_le_bytes());
            if !send_cmd(self, &a) {
                return None;
            }
            let mut s = [0u8; 48];
            s[0..4].copy_from_slice(&VIRTIO_GPU_CMD_SET_SCANOUT.to_le_bytes());
            s[32..36].copy_from_slice(&VTX_VMOD_GPU_WIDTH.to_le_bytes());
            s[36..40].copy_from_slice(&VTX_VMOD_GPU_HEIGHT.to_le_bytes());
            s[40..44].copy_from_slice(&0u32.to_le_bytes());
            s[44..48].copy_from_slice(&res_id.to_le_bytes());
            if !send_cmd(self, &s) {
                return None;
            }
        }
        let mut t = [0u8; 56];
        t[0..4].copy_from_slice(&VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D.to_le_bytes());
        t[32..36].copy_from_slice(&VTX_VMOD_GPU_WIDTH.to_le_bytes());
        t[36..40].copy_from_slice(&VTX_VMOD_GPU_HEIGHT.to_le_bytes());
        t[48..52].copy_from_slice(&res_id.to_le_bytes());
        if !send_cmd(self, &t) {
            return None;
        }
        let mut f = [0u8; 48];
        f[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_FLUSH.to_le_bytes());
        f[32..36].copy_from_slice(&VTX_VMOD_GPU_WIDTH.to_le_bytes());
        f[36..40].copy_from_slice(&VTX_VMOD_GPU_HEIGHT.to_le_bytes());
        f[40..44].copy_from_slice(&res_id.to_le_bytes());
        if !send_cmd(self, &f) {
            return None;
        }
        Some((self.core.gpu.scanout0_crc32, msix_cnt))
    }

    /// Serializes the 5-device VirtIO-PCI Modern bus into a CRC32-authenticated `CRNVTXM2` blob.
    pub fn encode_snapshot(&self) -> Vec<u8> {
        let core_blob = self.core.encode_snapshot();
        let mut w = BinWriter::with_capacity(core_blob.len() + 2048);
        w.put_raw(&VTX_LINUX_BUS_SNAPSHOT_MAGIC);
        w.put_u32(VTX_LINUX_BUS_SNAPSHOT_VERSION);
        w.put_u64(self.dma_base_gpa);
        w.put_u64(self.total_msix_deliveries);
        w.put_u64(self.console_msix_deliveries);
        w.put_u64(self.portal_msix_deliveries);
        w.put_u32(core_blob.len() as u32);
        w.put_raw(&core_blob);
        self.console.encode(&mut w);
        self.portal.encode(&mut w);
        let mut out = w.into_vec();
        let crc = crc32_ieee(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    /// Decodes and CRC32-verifies a `CRNVTXM2` 5-device bus snapshot fail-closed.
    pub fn decode_snapshot(bytes: &[u8]) -> Result<Self, VtxVirtioModernError> {
        if bytes.len() < 48 {
            return Err(VtxVirtioModernError::BufferTooShort);
        }
        if bytes[0..8] != VTX_LINUX_BUS_SNAPSHOT_MAGIC {
            return Err(VtxVirtioModernError::BadMagic);
        }
        let body_len = bytes.len() - 4;
        let expected = u32::from_le_bytes(bytes[body_len..].try_into().unwrap());
        let actual = crc32_ieee(&bytes[..body_len]);
        if expected != actual {
            return Err(VtxVirtioModernError::CrcMismatch { expected, actual });
        }
        let mut r = BinReader::new(&bytes[8..body_len]);
        let ver = r
            .take_u32()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("m2 ver"))?;
        if ver != VTX_LINUX_BUS_SNAPSHOT_VERSION {
            return Err(VtxVirtioModernError::UnsupportedVersion(ver));
        }
        let dma_base_gpa = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("m2 dma"))?;
        let total_msix_deliveries = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("m2 msix"))?;
        let console_msix_deliveries = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("m2 cmsix"))?;
        let portal_msix_deliveries = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("m2 pmsix"))?;
        let core_len =
            r.take_u32()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("m2 clen"))? as usize;
        let core_slice = r
            .take_slice(core_len)
            .map_err(|_| VtxVirtioModernError::InvalidPayload("m2 cbytes"))?;
        let core = VtxVirtioModernBus::decode_snapshot(core_slice)?;
        let console = VtxVirtioPciConsole::decode(&mut r)?;
        let portal = VtxVirtioPciFsPortal::decode(&mut r)?;
        if r.remaining() != 0 {
            return Err(VtxVirtioModernError::InvalidPayload("m2 trailing"));
        }
        Ok(Self {
            core,
            console,
            portal,
            dma_base_gpa,
            total_msix_deliveries,
            console_msix_deliveries,
            portal_msix_deliveries,
        })
    }

    /// Zero-allocation header + IEEE CRC32 check of a `CRNVTXM2` bus snapshot.
    pub fn verify_snapshot_noalloc(bytes: &[u8]) -> Result<(), VtxVirtioModernError> {
        if bytes.len() < 48 {
            return Err(VtxVirtioModernError::BufferTooShort);
        }
        if bytes[0..8] != VTX_LINUX_BUS_SNAPSHOT_MAGIC {
            return Err(VtxVirtioModernError::BadMagic);
        }
        let ver = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if ver != VTX_LINUX_BUS_SNAPSHOT_VERSION {
            return Err(VtxVirtioModernError::UnsupportedVersion(ver));
        }
        let body_len = bytes.len() - 4;
        let expected = u32::from_le_bytes(bytes[body_len..].try_into().unwrap());
        let actual = crc32_ieee(&bytes[..body_len]);
        if expected != actual {
            return Err(VtxVirtioModernError::CrcMismatch { expected, actual });
        }
        Ok(())
    }
}

#[inline]
pub(crate) fn write_desc_entry<W>(
    ring_base: u64,
    slot: u16,
    addr: u64,
    len: u32,
    flags: u16,
    next: u16,
    write_gpa: &mut W,
) -> bool
where
    W: FnMut(u64, &[u8]) -> bool,
{
    let mut raw = [0u8; 16];
    raw[0..8].copy_from_slice(&addr.to_le_bytes());
    raw[8..12].copy_from_slice(&len.to_le_bytes());
    raw[12..14].copy_from_slice(&flags.to_le_bytes());
    raw[14..16].copy_from_slice(&next.to_le_bytes());
    write_gpa(ring_base + u64::from(slot) * 16, &raw)
}

#[inline]
pub(crate) fn write_avail_and_advance<W>(
    ring_base: u64,
    idx: u16,
    head: u16,
    write_gpa: &mut W,
) -> bool
where
    W: FnMut(u64, &[u8]) -> bool,
{
    let avail = ring_base + 0x400;
    let slot = u64::from(idx & 15);
    write_gpa(avail + 4 + slot * 2, &head.to_le_bytes())
        && write_gpa(avail + 2, &idx.wrapping_add(1).to_le_bytes())
}

// ============================================================================
// Part 5: Persistent Sparse LZ4 Live Linux Zygote Codec (`CRNVTXL2`)
// ============================================================================

/// Errors returned by [`verify_crnvtxl2_header_noalloc`] and [`VtxPersistedLinuxZygote`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Crnvtxl2Error {
    TooShort,
    BadMagic,
    UnsupportedVersion(u32),
    InvalidFlags(u32),
    InvalidVcpuCount(u32),
    HeaderCrcMismatch { expected: u32, actual: u32 },
    FullCrcMismatch { expected: u32, actual: u32 },
    Sha256Mismatch,
    MisalignedRam,
    MetaTooLarge,
    RamSizeMismatch { expected: u64, actual: u64 },
    CorruptMeta(&'static str),
    CorruptPageStream,
    Lz4DecompressFailed,
    PageIndexOutOfOrder,
    PageIndexOutOfBounds,
    TrailingBytes,
}

/// Decoded 64-byte `CRNVTXL2` header validated with zero heap allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Crnvtxl2Header {
    pub version: u32,
    pub flags: u32,
    pub vcpu_count: u32,
    pub stored_ram_pages: u32,
    pub total_ram_pages: u32,
    pub meta_blob_len: u32,
    pub ram_bytes: u64,
    pub dma_base_gpa: u64,
    pub header_crc32: u32,
}

impl Crnvtxl2Header {
    /// Returns `true` when this bundle was captured from a real Linux x86-64 `bzImage`.
    pub const fn is_real_linux(&self) -> bool {
        (self.flags & CRNVTXL2_FLAG_REAL_LINUX) != 0
    }

    /// Returns `true` when this bundle captured a 2+ vCPU SMP Linux guest.
    pub const fn is_smp(&self) -> bool {
        (self.flags & CRNVTXL2_FLAG_SMP_2VCPU) != 0
    }
}

/// Strictly validates the 64-byte `CRNVTXL2` header, header CRC32, and envelope bounds with
/// strictly zero heap allocations.
pub fn verify_crnvtxl2_header_noalloc(blob: &[u8]) -> Result<Crnvtxl2Header, Crnvtxl2Error> {
    if blob.len() < CRNVTXL2_HEADER_BYTES + CRNVTXL2_TRAILER_BYTES {
        return Err(Crnvtxl2Error::TooShort);
    }
    if blob[0..8] != CRNVTXL2_MAGIC {
        return Err(Crnvtxl2Error::BadMagic);
    }
    let expected_hcrc = u32::from_le_bytes(blob[60..64].try_into().unwrap());
    let actual_hcrc = crc32_ieee(&blob[0..60]);
    if expected_hcrc != actual_hcrc {
        return Err(Crnvtxl2Error::HeaderCrcMismatch {
            expected: expected_hcrc,
            actual: actual_hcrc,
        });
    }
    let version = u32::from_le_bytes(blob[8..12].try_into().unwrap());
    if version != CRNVTXL2_VERSION {
        return Err(Crnvtxl2Error::UnsupportedVersion(version));
    }
    let flags = u32::from_le_bytes(blob[12..16].try_into().unwrap());
    let allowed_flags = CRNVTXL2_FLAG_LZ4 | CRNVTXL2_FLAG_REAL_LINUX | CRNVTXL2_FLAG_SMP_2VCPU;
    if (flags & !allowed_flags) != 0 {
        return Err(Crnvtxl2Error::InvalidFlags(flags));
    }
    let vcpu_count = u32::from_le_bytes(blob[16..20].try_into().unwrap());
    if vcpu_count == 0 || vcpu_count > CRNVTXL2_MAX_VCPUS {
        return Err(Crnvtxl2Error::InvalidVcpuCount(vcpu_count));
    }
    let stored_ram_pages = u32::from_le_bytes(blob[20..24].try_into().unwrap());
    let total_ram_pages = u32::from_le_bytes(blob[24..28].try_into().unwrap());
    let meta_blob_len = u32::from_le_bytes(blob[28..32].try_into().unwrap());
    let ram_bytes = u64::from_le_bytes(blob[32..40].try_into().unwrap());
    let dma_base_gpa = u64::from_le_bytes(blob[40..48].try_into().unwrap());
    let reserved0 = u64::from_le_bytes(blob[48..56].try_into().unwrap());
    let reserved1 = u32::from_le_bytes(blob[56..60].try_into().unwrap());
    if reserved0 != 0 || reserved1 != 0 {
        return Err(Crnvtxl2Error::CorruptMeta("reserved header non-zero"));
    }
    if ram_bytes == 0 || !ram_bytes.is_multiple_of(PAGE_4K) {
        return Err(Crnvtxl2Error::MisalignedRam);
    }
    if u64::from(total_ram_pages) * PAGE_4K != ram_bytes || stored_ram_pages > total_ram_pages {
        return Err(Crnvtxl2Error::CorruptMeta("page count mismatch"));
    }
    if (meta_blob_len as usize) > CRNVTXL2_MAX_META_BYTES {
        return Err(Crnvtxl2Error::MetaTooLarge);
    }
    let body_len = blob.len() - CRNVTXL2_HEADER_BYTES - CRNVTXL2_TRAILER_BYTES;
    if (meta_blob_len as usize) > body_len {
        return Err(Crnvtxl2Error::TooShort);
    }
    Ok(Crnvtxl2Header {
        version,
        flags,
        vcpu_count,
        stored_ram_pages,
        total_ram_pages,
        meta_blob_len,
        ram_bytes,
        dma_base_gpa,
        header_crc32: expected_hcrc,
    })
}

/// Full live multi-vCPU Linux Zygote metadata stored inside a `CRNVTXL2` bundle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxLinuxZygoteMeta {
    pub real_linux: bool,
    pub kernel_version: String,
    pub online_cpus: String,
    pub vcpu_blobs: Vec<Vec<u8>>,
    pub lapic_states: Vec<VtxLapicSavedState>,
    pub device_bus_blob: Vec<u8>,
    pub pic_uart_ext: VtxPicUartExtState,
    pub virtio_blk_mmio_blob: Vec<u8>,
    pub virtio_modern_blob: Vec<u8>,
    pub syscall_msrs: [u64; 5],
    pub shadow_msrs: Vec<(u32, u64)>,
    pub checkpoint_buf_va: u64,
    pub checkpoint_buf_gpa: u64,
    pub checkpoint_sentinel: u64,
    pub checkpoint_cpl: u8,
}

impl VtxLinuxZygoteMeta {
    /// Encodes all vCPU, LAPIC, legacy device, and 5-device VirtIO-Modern blobs into a byte stream.
    pub fn encode(&self) -> Vec<u8> {
        let mut w = BinWriter::with_capacity(8192);
        w.put_bool(self.real_linux);
        let kv = self.kernel_version.as_bytes();
        w.put_u16(kv.len() as u16);
        w.put_raw(kv);
        let oc = self.online_cpus.as_bytes();
        w.put_u16(oc.len() as u16);
        w.put_raw(oc);
        w.put_u32(self.vcpu_blobs.len() as u32);
        for b in &self.vcpu_blobs {
            w.put_u32(b.len() as u32);
            w.put_raw(b);
        }
        w.put_u32(self.lapic_states.len() as u32);
        for l in &self.lapic_states {
            l.encode_into(&mut w);
        }
        w.put_u32(self.device_bus_blob.len() as u32);
        w.put_raw(&self.device_bus_blob);
        w.put_u8(self.pic_uart_ext.master_icw_total);
        w.put_u8(self.pic_uart_ext.slave_icw_total);
        w.put_u8(self.pic_uart_ext.master_vec_base);
        w.put_u8(self.pic_uart_ext.slave_vec_base);
        w.put_u16(self.pic_uart_ext.pic_irr);
        w.put_u16(self.pic_uart_ext.pic_isr);
        w.put_bool(self.pic_uart_ext.uart_fifo_enabled);
        w.put_bool(self.pic_uart_ext.uart_thr_irq_pending);
        w.put_u32(self.virtio_blk_mmio_blob.len() as u32);
        w.put_raw(&self.virtio_blk_mmio_blob);
        w.put_u32(self.virtio_modern_blob.len() as u32);
        w.put_raw(&self.virtio_modern_blob);
        for &m in &self.syscall_msrs {
            w.put_u64(m);
        }
        w.put_u32(self.shadow_msrs.len() as u32);
        for &(k, v) in &self.shadow_msrs {
            w.put_u32(k);
            w.put_u64(v);
        }
        w.put_u64(self.checkpoint_buf_va);
        w.put_u64(self.checkpoint_buf_gpa);
        w.put_u64(self.checkpoint_sentinel);
        w.put_u8(self.checkpoint_cpl);
        w.into_vec()
    }

    /// Decodes [`VtxLinuxZygoteMeta`] strictly fail-closed.
    pub fn decode(bytes: &[u8]) -> Result<Self, Crnvtxl2Error> {
        let mut r = BinReader::new(bytes);
        let real_linux = r
            .take_bool()
            .map_err(|_| Crnvtxl2Error::CorruptMeta("real_linux"))?;
        let kv_len = usize::from(
            r.take_u16()
                .map_err(|_| Crnvtxl2Error::CorruptMeta("kv_len"))?,
        );
        if kv_len > 256 {
            return Err(Crnvtxl2Error::CorruptMeta("kv_len cap"));
        }
        let kv_bytes = r
            .take_slice(kv_len)
            .map_err(|_| Crnvtxl2Error::CorruptMeta("kv_bytes"))?;
        let kernel_version = String::from_utf8(kv_bytes.to_vec())
            .map_err(|_| Crnvtxl2Error::CorruptMeta("kv_utf8"))?;
        let oc_len = usize::from(
            r.take_u16()
                .map_err(|_| Crnvtxl2Error::CorruptMeta("oc_len"))?,
        );
        if oc_len > 64 {
            return Err(Crnvtxl2Error::CorruptMeta("oc_len cap"));
        }
        let oc_bytes = r
            .take_slice(oc_len)
            .map_err(|_| Crnvtxl2Error::CorruptMeta("oc_bytes"))?;
        let online_cpus = String::from_utf8(oc_bytes.to_vec())
            .map_err(|_| Crnvtxl2Error::CorruptMeta("oc_utf8"))?;
        let vcpu_count = r
            .take_u32()
            .map_err(|_| Crnvtxl2Error::CorruptMeta("vcpu_count"))?;
        if vcpu_count == 0 || vcpu_count > CRNVTXL2_MAX_VCPUS {
            return Err(Crnvtxl2Error::InvalidVcpuCount(vcpu_count));
        }
        let mut vcpu_blobs = Vec::with_capacity(vcpu_count as usize);
        for _ in 0..vcpu_count {
            let len =
                r.take_u32()
                    .map_err(|_| Crnvtxl2Error::CorruptMeta("vcpu_len"))? as usize;
            let s = r
                .take_slice(len)
                .map_err(|_| Crnvtxl2Error::CorruptMeta("vcpu_slice"))?;
            vcpu_blobs.push(s.to_vec());
        }
        let lapic_count = r
            .take_u32()
            .map_err(|_| Crnvtxl2Error::CorruptMeta("lapic_count"))?;
        if lapic_count != vcpu_count {
            return Err(Crnvtxl2Error::CorruptMeta("lapic_count mismatch"));
        }
        let mut lapic_states = Vec::with_capacity(lapic_count as usize);
        for _ in 0..lapic_count {
            let ls = VtxLapicSavedState::decode_from(&mut r)
                .map_err(|_| Crnvtxl2Error::CorruptMeta("lapic_state"))?;
            lapic_states.push(ls);
        }
        let db_len = r
            .take_u32()
            .map_err(|_| Crnvtxl2Error::CorruptMeta("db_len"))? as usize;
        let device_bus_blob = r
            .take_slice(db_len)
            .map_err(|_| Crnvtxl2Error::CorruptMeta("db_slice"))?
            .to_vec();
        let pic_uart_ext = VtxPicUartExtState {
            master_icw_total: r
                .take_u8()
                .map_err(|_| Crnvtxl2Error::CorruptMeta("pic m_icw"))?,
            slave_icw_total: r
                .take_u8()
                .map_err(|_| Crnvtxl2Error::CorruptMeta("pic s_icw"))?,
            master_vec_base: r
                .take_u8()
                .map_err(|_| Crnvtxl2Error::CorruptMeta("pic m_vec"))?,
            slave_vec_base: r
                .take_u8()
                .map_err(|_| Crnvtxl2Error::CorruptMeta("pic s_vec"))?,
            pic_irr: r
                .take_u16()
                .map_err(|_| Crnvtxl2Error::CorruptMeta("pic irr"))?,
            pic_isr: r
                .take_u16()
                .map_err(|_| Crnvtxl2Error::CorruptMeta("pic isr"))?,
            uart_fifo_enabled: r
                .take_bool()
                .map_err(|_| Crnvtxl2Error::CorruptMeta("uart fifo"))?,
            uart_thr_irq_pending: r
                .take_bool()
                .map_err(|_| Crnvtxl2Error::CorruptMeta("uart thr"))?,
        };
        let vb_len = r
            .take_u32()
            .map_err(|_| Crnvtxl2Error::CorruptMeta("vb_len"))? as usize;
        let virtio_blk_mmio_blob = r
            .take_slice(vb_len)
            .map_err(|_| Crnvtxl2Error::CorruptMeta("vb_slice"))?
            .to_vec();
        let vm_len = r
            .take_u32()
            .map_err(|_| Crnvtxl2Error::CorruptMeta("vm_len"))? as usize;
        let virtio_modern_blob = r
            .take_slice(vm_len)
            .map_err(|_| Crnvtxl2Error::CorruptMeta("vm_slice"))?
            .to_vec();
        let mut syscall_msrs = [0u64; 5];
        for slot in &mut syscall_msrs {
            *slot = r
                .take_u64()
                .map_err(|_| Crnvtxl2Error::CorruptMeta("syscall_msr"))?;
        }
        let sm_count = r
            .take_u32()
            .map_err(|_| Crnvtxl2Error::CorruptMeta("sm_count"))? as usize;
        if sm_count > 1024 {
            return Err(Crnvtxl2Error::CorruptMeta("sm_count cap"));
        }
        let mut shadow_msrs = Vec::with_capacity(sm_count);
        for _ in 0..sm_count {
            let k = r
                .take_u32()
                .map_err(|_| Crnvtxl2Error::CorruptMeta("sm_key"))?;
            let v = r
                .take_u64()
                .map_err(|_| Crnvtxl2Error::CorruptMeta("sm_val"))?;
            shadow_msrs.push((k, v));
        }
        let checkpoint_buf_va = r
            .take_u64()
            .map_err(|_| Crnvtxl2Error::CorruptMeta("buf_va"))?;
        let checkpoint_buf_gpa = r
            .take_u64()
            .map_err(|_| Crnvtxl2Error::CorruptMeta("buf_gpa"))?;
        let checkpoint_sentinel = r
            .take_u64()
            .map_err(|_| Crnvtxl2Error::CorruptMeta("sentinel"))?;
        let checkpoint_cpl = r.take_u8().map_err(|_| Crnvtxl2Error::CorruptMeta("cpl"))?;
        if checkpoint_cpl > 3 {
            return Err(Crnvtxl2Error::CorruptMeta("cpl bounds"));
        }
        if r.remaining() != 0 {
            return Err(Crnvtxl2Error::TrailingBytes);
        }
        Ok(Self {
            real_linux,
            kernel_version,
            online_cpus,
            vcpu_blobs,
            lapic_states,
            device_bus_blob,
            pic_uart_ext,
            virtio_blk_mmio_blob,
            virtio_modern_blob,
            syscall_msrs,
            shadow_msrs,
            checkpoint_buf_va,
            checkpoint_buf_gpa,
            checkpoint_sentinel,
            checkpoint_cpl,
        })
    }

    /// Decodes the `CRNVTXS1` guest snapshot for `vcpu_idx`.
    pub fn decode_vcpu(&self, vcpu_idx: usize) -> Result<VtxGuestSnapshot, Crnvtxl2Error> {
        let raw = self
            .vcpu_blobs
            .get(vcpu_idx)
            .ok_or(Crnvtxl2Error::CorruptMeta("vcpu idx"))?;
        VtxGuestSnapshot::decode(raw).map_err(|_| Crnvtxl2Error::CorruptMeta("vcpu crnvtxs1"))
    }
}

/// Telemetry returned by [`VtxPersistedLinuxZygote::encode_from_reader`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Crnvtxl2PersistStats {
    pub ram_bytes: u64,
    pub total_ram_pages: u32,
    pub nonzero_ram_pages: u32,
    pub zero_pages_elided: u32,
    pub lz4_pages: u32,
    pub raw_pages: u32,
    pub encoded_bytes: usize,
    pub compression_ratio_x100: u32,
    pub sha256: [u8; 32],
}

/// Result returned by [`VtxPersistedLinuxZygote::decode_and_restore`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Crnvtxl2Restored {
    pub header: Crnvtxl2Header,
    pub meta: VtxLinuxZygoteMeta,
    pub restored_ram_pages: u32,
    pub sha256: [u8; 32],
}

#[inline]
fn is_zero_page(page: &[u8; 4096]) -> bool {
    let mut acc = 0u64;
    for chunk in page.as_chunks::<8>().0 {
        acc |= u64::from_ne_bytes(*chunk);
    }
    acc == 0
}

/// Persistent sparse LZ4 live Linux Zygote codec (`CRNVTXL2`).
pub struct VtxPersistedLinuxZygote;

impl VtxPersistedLinuxZygote {
    /// Streams all 4 KiB guest RAM pages from `read_ram_page`, elides all-zero pages, compresses
    /// non-zero pages with LZ4, and seals the bundle with Header CRC32 + SHA-256 + Full CRC32.
    pub fn encode_from_reader<R>(
        meta: &VtxLinuxZygoteMeta,
        ram_bytes: u64,
        dma_base_gpa: u64,
        mut read_ram_page: R,
    ) -> Result<(Vec<u8>, Crnvtxl2PersistStats), Crnvtxl2Error>
    where
        R: FnMut(u32, &mut [u8; 4096]) -> bool,
    {
        let page_sz = PAGE_4K as usize;
        if ram_bytes == 0 || !ram_bytes.is_multiple_of(PAGE_4K) {
            return Err(Crnvtxl2Error::MisalignedRam);
        }
        let vcpu_count = meta.vcpu_blobs.len() as u32;
        if vcpu_count == 0
            || vcpu_count > CRNVTXL2_MAX_VCPUS
            || meta.lapic_states.len() as u32 != vcpu_count
        {
            return Err(Crnvtxl2Error::InvalidVcpuCount(vcpu_count));
        }
        let meta_bytes = meta.encode();
        if meta_bytes.len() > CRNVTXL2_MAX_META_BYTES {
            return Err(Crnvtxl2Error::MetaTooLarge);
        }
        let total_ram_pages = (ram_bytes / PAGE_4K) as u32;
        let flags = CRNVTXL2_FLAG_LZ4
            | if meta.real_linux {
                CRNVTXL2_FLAG_REAL_LINUX
            } else {
                0
            }
            | if vcpu_count >= 2 {
                CRNVTXL2_FLAG_SMP_2VCPU
            } else {
                0
            };

        let mut out = Vec::with_capacity(
            CRNVTXL2_HEADER_BYTES + meta_bytes.len() + 256 * 1024 + CRNVTXL2_TRAILER_BYTES,
        );
        out.resize(CRNVTXL2_HEADER_BYTES, 0);
        out.extend_from_slice(&meta_bytes);

        let mut table = CompressTable::small();
        let mut lz4_scratch = [0u8; get_maximum_output_size(PAGE_4K as usize)];
        let mut page_buf = [0u8; 4096];
        let mut nonzero_ram_pages = 0u32;
        let mut lz4_pages = 0u32;
        let mut raw_pages = 0u32;

        for idx in 0..total_ram_pages {
            if !read_ram_page(idx, &mut page_buf) {
                return Err(Crnvtxl2Error::CorruptPageStream);
            }
            if is_zero_page(&page_buf) {
                continue;
            }
            nonzero_ram_pages += 1;
            out.extend_from_slice(&idx.to_le_bytes());
            match compress_into_with_table(&page_buf, &mut lz4_scratch, &mut table) {
                Ok(n) if n > 0 && n < page_sz => {
                    out.push(1);
                    out.extend_from_slice(&(n as u16).to_le_bytes());
                    out.extend_from_slice(&lz4_scratch[..n]);
                    lz4_pages += 1;
                }
                _ => {
                    out.push(0);
                    out.extend_from_slice(&(page_sz as u16).to_le_bytes());
                    out.extend_from_slice(&page_buf);
                    raw_pages += 1;
                }
            }
        }

        // Write 64-byte header + header CRC32.
        out[0..8].copy_from_slice(&CRNVTXL2_MAGIC);
        out[8..12].copy_from_slice(&CRNVTXL2_VERSION.to_le_bytes());
        out[12..16].copy_from_slice(&flags.to_le_bytes());
        out[16..20].copy_from_slice(&vcpu_count.to_le_bytes());
        out[20..24].copy_from_slice(&nonzero_ram_pages.to_le_bytes());
        out[24..28].copy_from_slice(&total_ram_pages.to_le_bytes());
        out[28..32].copy_from_slice(&(meta_bytes.len() as u32).to_le_bytes());
        out[32..40].copy_from_slice(&ram_bytes.to_le_bytes());
        out[40..48].copy_from_slice(&dma_base_gpa.to_le_bytes());
        out[48..56].copy_from_slice(&0u64.to_le_bytes());
        out[56..60].copy_from_slice(&0u32.to_le_bytes());
        let hcrc = crc32_ieee(&out[0..60]);
        out[60..64].copy_from_slice(&hcrc.to_le_bytes());

        // Trailer: SHA-256 over [0..body_end], then IEEE CRC32 over [0..body_end+32].
        let mut hasher = Sha256::new();
        hasher.update(&out);
        let sha256: [u8; 32] = hasher.finalize().into();
        out.extend_from_slice(&sha256);
        let full_crc = crc32_ieee(&out);
        out.extend_from_slice(&full_crc.to_le_bytes());

        let encoded_bytes = out.len();
        let ratio_x100 = ((u128::from(ram_bytes) * 100) / (encoded_bytes.max(1) as u128))
            .min(u128::from(u32::MAX)) as u32;
        Ok((
            out,
            Crnvtxl2PersistStats {
                ram_bytes,
                total_ram_pages,
                nonzero_ram_pages,
                zero_pages_elided: total_ram_pages - nonzero_ram_pages,
                lz4_pages,
                raw_pages,
                encoded_bytes,
                compression_ratio_x100: ratio_x100,
                sha256,
            },
        ))
    }

    /// Authenticates `blob` (Header CRC32 + Full CRC32 + SHA-256 + strictly ascending sparse page
    /// stream) and restores all non-zero 4 KiB pages into caller memory.
    pub fn decode_and_restore<W>(
        blob: &[u8],
        expected_ram_bytes: u64,
        zero_elided: bool,
        mut write_ram_page: W,
    ) -> Result<Crnvtxl2Restored, Crnvtxl2Error>
    where
        W: FnMut(u32, &[u8; 4096]) -> bool,
    {
        let header = verify_crnvtxl2_header_noalloc(blob)?;
        if header.ram_bytes != expected_ram_bytes {
            return Err(Crnvtxl2Error::RamSizeMismatch {
                expected: expected_ram_bytes,
                actual: header.ram_bytes,
            });
        }
        let crc_off = blob.len() - 4;
        let expected_crc = u32::from_le_bytes(blob[crc_off..].try_into().unwrap());
        let actual_crc = crc32_ieee(&blob[..crc_off]);
        if expected_crc != actual_crc {
            return Err(Crnvtxl2Error::FullCrcMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }
        let sha_off = crc_off - 32;
        let expected_sha: [u8; 32] = blob[sha_off..crc_off].try_into().unwrap();
        let mut hasher = Sha256::new();
        hasher.update(&blob[..sha_off]);
        let actual_sha: [u8; 32] = hasher.finalize().into();
        if expected_sha != actual_sha {
            return Err(Crnvtxl2Error::Sha256Mismatch);
        }

        let meta_end = CRNVTXL2_HEADER_BYTES + (header.meta_blob_len as usize);
        let meta = VtxLinuxZygoteMeta::decode(&blob[CRNVTXL2_HEADER_BYTES..meta_end])?;
        if meta.vcpu_blobs.len() as u32 != header.vcpu_count {
            return Err(Crnvtxl2Error::InvalidVcpuCount(header.vcpu_count));
        }

        let mut s = &blob[meta_end..sha_off];
        let mut prev_idx: Option<u32> = None;
        let mut next_zero_idx = 0u32;
        let zero_page = [0u8; 4096];
        let mut decomp = [0u8; 4096];

        for _ in 0..header.stored_ram_pages {
            if s.len() < 7 {
                return Err(Crnvtxl2Error::CorruptPageStream);
            }
            let page_idx = u32::from_le_bytes(s[0..4].try_into().unwrap());
            let kind = s[4];
            let plen = usize::from(u16::from_le_bytes(s[5..7].try_into().unwrap()));
            s = &s[7..];
            if page_idx >= header.total_ram_pages {
                return Err(Crnvtxl2Error::PageIndexOutOfBounds);
            }
            if let Some(prev) = prev_idx
                && page_idx <= prev
            {
                return Err(Crnvtxl2Error::PageIndexOutOfOrder);
            }
            prev_idx = Some(page_idx);
            if s.len() < plen {
                return Err(Crnvtxl2Error::CorruptPageStream);
            }
            let payload = &s[..plen];
            s = &s[plen..];

            if zero_elided {
                while next_zero_idx < page_idx {
                    if !write_ram_page(next_zero_idx, &zero_page) {
                        return Err(Crnvtxl2Error::CorruptPageStream);
                    }
                    next_zero_idx += 1;
                }
            }
            match kind {
                0 => {
                    if plen != 4096 {
                        return Err(Crnvtxl2Error::CorruptPageStream);
                    }
                    decomp.copy_from_slice(payload);
                }
                1 => {
                    let n = decompress_into(payload, &mut decomp)
                        .map_err(|_| Crnvtxl2Error::Lz4DecompressFailed)?;
                    if n != 4096 {
                        return Err(Crnvtxl2Error::Lz4DecompressFailed);
                    }
                }
                _ => return Err(Crnvtxl2Error::CorruptPageStream),
            }
            if !write_ram_page(page_idx, &decomp) {
                return Err(Crnvtxl2Error::CorruptPageStream);
            }
            next_zero_idx = page_idx + 1;
        }
        if !s.is_empty() {
            return Err(Crnvtxl2Error::TrailingBytes);
        }
        if zero_elided {
            while next_zero_idx < header.total_ram_pages {
                if !write_ram_page(next_zero_idx, &zero_page) {
                    return Err(Crnvtxl2Error::CorruptPageStream);
                }
                next_zero_idx += 1;
            }
        }
        Ok(Crnvtxl2Restored {
            header,
            meta,
            restored_ram_pages: header.stored_ram_pages,
            sha256: expected_sha,
        })
    }
}

// ============================================================================
// Part 6: Static 64-bit Ring-3 Linux `/init` ELF + SVR4 CPIO Initramfs
// ============================================================================

/// Builds the static 64-bit Ring-3 Linux `/init` ELF executed inside live 2-vCPU Linux 6.18.65:
/// 1. Pre-faults its private RW buffer (`VTX_LZ2_RW_BASE_VA`) & stack with `VTX_LZ2_BASE_SENTINEL`.
/// 2. Mounts `/proc` + `/sys`, reads `/proc/version` and `/sys/devices/system/cpu/online`.
/// 3. Migrates `CPU 0 -> CPU 1 -> CPU 0` via `sched_setaffinity` + `getcpu`, staying pinned to CPU 0.
/// 4. Prints `CRANOS_VTX_REAL_LINUX_READY`, emits it through `VtxVirtioPciConsole`, reads
///    `/shared/welcome.txt` & probes `/shared/../etc/shadow` via `VtxVirtioPciFsPortal`.
/// 5. Issues `VTX_LZ2_VMCALL_CHECKPOINT`; upon sub-ms CoW clone resume (`RAX = clone_id`), mutates
///    its private RW sentinel, prints & transmits its clone banner, validates own/sibling/traversal
///    portal isolation, invokes `VTX_LZ2_VMCALL_CLONE_IO`, and signals `VTX_LZ2_VMCALL_CLONE_DONE`.
pub fn build_vtx_linux_zygote_init_elf() -> Vec<u8> {
    const BASE_VADDR: u64 = 0x0040_0000;
    const ELF_HDR_LEN: usize = 64;
    const PHDR_LEN: usize = 56;
    const PHDR_COUNT: usize = 2;
    const CODE_OFF: usize = ELF_HDR_LEN + PHDR_LEN * PHDR_COUNT;

    let blobs: [&[u8]; 12] = [
        b"/proc\0",                              // 0
        b"proc\0",                               // 1
        b"/proc/version\0",                      // 2
        b"/sys\0",                               // 3
        b"sysfs\0",                              // 4
        b"/sys/devices/system/cpu/online\0",     // 5
        VTX_LZ2_READY_BANNER,                    // 6
        VTX_LZ2_SHARED_WELCOME_PATH.as_bytes(),  // 7
        VTX_LZ2_TRAVERSAL_PROBE_PATH.as_bytes(), // 8
        VTX_LZ2_CLONE_A_BANNER,                  // 9
        VTX_LZ2_CLONE_B_BANNER,                  // 10
        VTX_LZ2_CLONE_A_TOKEN_PATH.as_bytes(),   // 11
    ];
    let clone_b_token_bytes = VTX_LZ2_CLONE_B_TOKEN_PATH.as_bytes(); // 12

    let mut c: Vec<u8> = Vec::with_capacity(1024);
    let mut patches: Vec<(usize, usize, usize)> = Vec::new();
    let mut emit_lea = |c: &mut Vec<u8>, reg_op: [u8; 3], label: usize| {
        c.extend_from_slice(&reg_op);
        let disp_off = c.len();
        c.extend_from_slice(&0i32.to_le_bytes());
        patches.push((disp_off, c.len(), label));
    };
    const LEA_RDI: [u8; 3] = [0x48, 0x8D, 0x3D];
    const LEA_RSI: [u8; 3] = [0x48, 0x8D, 0x35];
    const LEA_RDX: [u8; 3] = [0x48, 0x8D, 0x15];
    const LEA_RAX: [u8; 3] = [0x48, 0x8D, 0x05];

    // mov rbx, VTX_LZ2_RW_BASE_VA
    c.extend_from_slice(&[0x48, 0xBB]);
    c.extend_from_slice(&VTX_LZ2_RW_BASE_VA.to_le_bytes());

    // Pre-fault stack & RW page, write VTX_LZ2_BASE_SENTINEL to [rbx + 0].
    c.extend_from_slice(&[0x50, 0x58]); // push rax; pop rax
    c.extend_from_slice(&[0x48, 0xB8]);
    c.extend_from_slice(&VTX_LZ2_BASE_SENTINEL.to_le_bytes());
    c.extend_from_slice(&[0x48, 0x89, 0x03]); // mov [rbx], rax
    // Touch [rbx + 0x300] so clone portal output buffer is pre-mapped.
    c.extend_from_slice(&[0x48, 0xC7, 0x83, 0x00, 0x03, 0x00, 0x00, 0, 0, 0, 0]);

    // 1. mkdir("/proc", 0755) + mount("proc", "/proc", "proc", 0, NULL)
    c.extend_from_slice(&[0xB8, 83, 0, 0, 0]);
    emit_lea(&mut c, LEA_RDI, 0);
    c.extend_from_slice(&[0xBE, 0xED, 0x01, 0x00, 0x00]);
    c.extend_from_slice(&[0x0F, 0x05]);

    c.extend_from_slice(&[0xB8, 165, 0, 0, 0]);
    emit_lea(&mut c, LEA_RDI, 1);
    emit_lea(&mut c, LEA_RSI, 0);
    emit_lea(&mut c, LEA_RDX, 1);
    c.extend_from_slice(&[0x45, 0x31, 0xD2, 0x45, 0x31, 0xC0, 0x0F, 0x05]);

    // openat(-100, "/proc/version", 0, 0) -> read(fd, rbx+0x100, 96) -> r12 = len -> close(fd)
    c.extend_from_slice(&[0xB8, 0x01, 0x01, 0x00, 0x00]);
    c.extend_from_slice(&[0x48, 0xC7, 0xC7, 0x9C, 0xFF, 0xFF, 0xFF]);
    emit_lea(&mut c, LEA_RSI, 2);
    c.extend_from_slice(&[0x31, 0xD2, 0x45, 0x31, 0xD2, 0x0F, 0x05]);
    c.extend_from_slice(&[0x49, 0x89, 0xC7]); // mov r15, rax (fd)
    c.extend_from_slice(&[0x31, 0xC0, 0x4C, 0x89, 0xFF]); // xor eax,eax; mov rdi,r15
    c.extend_from_slice(&[0x48, 0x8D, 0xB3, 0x00, 0x01, 0x00, 0x00]); // lea rsi,[rbx+0x100]
    c.extend_from_slice(&[0xBA, 96, 0, 0, 0, 0x0F, 0x05]);
    c.extend_from_slice(&[0x49, 0x89, 0xC4]); // mov r12, rax (version_len)
    c.extend_from_slice(&[0xB8, 3, 0, 0, 0, 0x4C, 0x89, 0xFF, 0x0F, 0x05]);

    // 2. mkdir("/sys", 0755) + mount("sysfs", "/sys", "sysfs", 0, NULL)
    c.extend_from_slice(&[0xB8, 83, 0, 0, 0]);
    emit_lea(&mut c, LEA_RDI, 3);
    c.extend_from_slice(&[0xBE, 0xED, 0x01, 0x00, 0x00, 0x0F, 0x05]);

    c.extend_from_slice(&[0xB8, 165, 0, 0, 0]);
    emit_lea(&mut c, LEA_RDI, 4);
    emit_lea(&mut c, LEA_RSI, 3);
    emit_lea(&mut c, LEA_RDX, 4);
    c.extend_from_slice(&[0x45, 0x31, 0xD2, 0x45, 0x31, 0xC0, 0x0F, 0x05]);

    // openat(-100, "/sys/devices/system/cpu/online", 0, 0) -> read(fd, rbx+0x180, 16) -> r13 -> close
    c.extend_from_slice(&[0xB8, 0x01, 0x01, 0x00, 0x00]);
    c.extend_from_slice(&[0x48, 0xC7, 0xC7, 0x9C, 0xFF, 0xFF, 0xFF]);
    emit_lea(&mut c, LEA_RSI, 5);
    c.extend_from_slice(&[0x31, 0xD2, 0x45, 0x31, 0xD2, 0x0F, 0x05]);
    c.extend_from_slice(&[0x49, 0x89, 0xC7]); // mov r15, rax
    c.extend_from_slice(&[0x31, 0xC0, 0x4C, 0x89, 0xFF]);
    c.extend_from_slice(&[0x48, 0x8D, 0xB3, 0x80, 0x01, 0x00, 0x00]); // lea rsi,[rbx+0x180]
    c.extend_from_slice(&[0xBA, 16, 0, 0, 0, 0x0F, 0x05]);
    c.extend_from_slice(&[0x49, 0x89, 0xC5]); // mov r13, rax (online_len)
    c.extend_from_slice(&[0xB8, 3, 0, 0, 0, 0x4C, 0x89, 0xFF, 0x0F, 0x05]);

    // 3. Pin CPU 0 -> [rbx+0x220], CPU 1 -> [rbx+0x222], back CPU 0 -> [rbx+0x224].
    let emit_pin_store = |c: &mut Vec<u8>, mask: u32, dst_off: u32| {
        c.extend_from_slice(&[0x48, 0xC7, 0x83, 0x00, 0x02, 0x00, 0x00]);
        c.extend_from_slice(&mask.to_le_bytes());
        c.extend_from_slice(&[0xB8, 203, 0, 0, 0, 0x31, 0xFF, 0xBE, 8, 0, 0, 0]);
        c.extend_from_slice(&[0x48, 0x8D, 0x93, 0x00, 0x02, 0x00, 0x00, 0x0F, 0x05]);
        c.extend_from_slice(&[0xC7, 0x83, 0x10, 0x02, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF]);
        c.extend_from_slice(&[0xB8, 0x35, 0x01, 0x00, 0x00]); // getcpu (309)
        c.extend_from_slice(&[0x48, 0x8D, 0xBB, 0x10, 0x02, 0x00, 0x00]);
        c.extend_from_slice(&[0x31, 0xF6, 0x31, 0xD2, 0x0F, 0x05]);
        c.extend_from_slice(&[0x8B, 0x83, 0x10, 0x02, 0x00, 0x00]); // mov eax, [rbx+0x210]
        c.extend_from_slice(&[0x66, 0x89, 0x83]); // mov [rbx + dst_off], ax
        c.extend_from_slice(&dst_off.to_le_bytes());
    };
    emit_pin_store(&mut c, 0x1, 0x220);
    emit_pin_store(&mut c, 0x2, 0x222);
    emit_pin_store(&mut c, 0x1, 0x224);

    // 4. Write READY banner to ttyS0 + flush + VMCALL(CONSOLE_TX).
    c.extend_from_slice(&[0xB8, 1, 0, 0, 0, 0xBF, 1, 0, 0, 0]);
    emit_lea(&mut c, LEA_RSI, 6);
    c.push(0xBA);
    c.extend_from_slice(&(VTX_LZ2_READY_BANNER.len() as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x05]);
    c.extend_from_slice(&[
        0xB8, 16, 0, 0, 0, 0xBF, 1, 0, 0, 0, 0xBE, 0x09, 0x54, 0, 0, 0xBA, 1, 0, 0, 0, 0x0F, 0x05,
    ]);

    emit_lea(&mut c, LEA_RDI, 6);
    c.push(0xBE);
    c.extend_from_slice(&(VTX_LZ2_READY_BANNER.len() as u32).to_le_bytes());
    c.extend_from_slice(&[0x31, 0xD2]);
    c.push(0xB8);
    c.extend_from_slice(&(VTX_LZ2_VMCALL_CONSOLE_TX as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);

    // 5. Base Portal read /shared/welcome.txt -> [rbx+0x228] & traversal probe -> [rbx+0x230].
    emit_lea(&mut c, LEA_RDI, 7);
    c.push(0xBE);
    c.extend_from_slice(&(VTX_LZ2_SHARED_WELCOME_PATH.len() as u32).to_le_bytes());
    c.extend_from_slice(&[0x48, 0x8D, 0x93, 0x00, 0x03, 0x00, 0x00]); // lea rdx,[rbx+0x300]
    c.push(0xB8);
    c.extend_from_slice(&(VTX_LZ2_VMCALL_PORTAL_OP as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);
    c.extend_from_slice(&[0x48, 0x89, 0x83, 0x28, 0x02, 0x00, 0x00]); // mov [rbx+0x228], rax

    emit_lea(&mut c, LEA_RDI, 8);
    c.push(0xBE);
    c.extend_from_slice(&(VTX_LZ2_TRAVERSAL_PROBE_PATH.len() as u32).to_le_bytes());
    c.extend_from_slice(&[0x48, 0x8D, 0x93, 0x40, 0x03, 0x00, 0x00]); // lea rdx,[rbx+0x340]
    c.push(0xB8);
    c.extend_from_slice(&(VTX_LZ2_VMCALL_PORTAL_OP as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);
    c.extend_from_slice(&[0x48, 0x89, 0x83, 0x30, 0x02, 0x00, 0x00]); // mov [rbx+0x230], rax

    // 6. VMCALL(CHECKPOINT, rdi=rbx, rsi=BASE_SENTINEL, rdx=(r13 << 32) | (r12 & 0xFFFF_FFFF))
    c.extend_from_slice(&[0x48, 0x89, 0xDF]); // mov rdi, rbx
    c.extend_from_slice(&[0x48, 0xBE]);
    c.extend_from_slice(&VTX_LZ2_BASE_SENTINEL.to_le_bytes());
    c.extend_from_slice(&[0x4C, 0x89, 0xEA]); // mov rdx, r13
    c.extend_from_slice(&[0x48, 0xC1, 0xE2, 32]); // shl rdx, 32
    c.extend_from_slice(&[0x44, 0x89, 0xE0]); // mov eax, r12d (zero-extends to rax)
    c.extend_from_slice(&[0x48, 0x09, 0xC2]); // or rdx, rax
    c.push(0xB8);
    c.extend_from_slice(&(VTX_LZ2_VMCALL_CHECKPOINT as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);

    // === POST-FORK CLONE RESUME (RAX = clone_id: 1 or 2) ===
    c.extend_from_slice(&[0x49, 0x89, 0xC7]); // mov r15, rax (clone_id)
    // Mutate [rbx] ^= clone_id * CLONE_MULT; r14 = [rbx]
    c.extend_from_slice(&[0x48, 0x69, 0xC0]);
    c.extend_from_slice(&(VTX_LZ2_CLONE_MULT as u32).to_le_bytes());
    c.extend_from_slice(&[0x48, 0x31, 0x03]); // xor [rbx], rax
    c.extend_from_slice(&[0x4C, 0x8B, 0x33]); // mov r14, [rbx]

    // Branch on r15 == 1 -> store banner / own / sibling pointers in [rbx+0x240..0x270]
    c.extend_from_slice(&[0x49, 0x83, 0xFF, 0x01]); // cmp r15, 1
    c.extend_from_slice(&[0x0F, 0x85]); // jne clone_b
    let jne_disp_off = c.len();
    c.extend_from_slice(&0i32.to_le_bytes());
    let jne_next = c.len();

    // Clone A descriptors
    emit_lea(&mut c, LEA_RAX, 9);
    c.extend_from_slice(&[0x48, 0x89, 0x83, 0x40, 0x02, 0x00, 0x00]);
    c.extend_from_slice(&[0x48, 0xC7, 0x83, 0x48, 0x02, 0x00, 0x00]);
    c.extend_from_slice(&(VTX_LZ2_CLONE_A_BANNER.len() as u32).to_le_bytes());
    emit_lea(&mut c, LEA_RAX, 11);
    c.extend_from_slice(&[0x48, 0x89, 0x83, 0x50, 0x02, 0x00, 0x00]);
    c.extend_from_slice(&[0x48, 0xC7, 0x83, 0x58, 0x02, 0x00, 0x00]);
    c.extend_from_slice(&(VTX_LZ2_CLONE_A_TOKEN_PATH.len() as u32).to_le_bytes());
    emit_lea(&mut c, LEA_RAX, 12);
    c.extend_from_slice(&[0x48, 0x89, 0x83, 0x60, 0x02, 0x00, 0x00]);
    c.extend_from_slice(&[0x48, 0xC7, 0x83, 0x68, 0x02, 0x00, 0x00]);
    c.extend_from_slice(&(VTX_LZ2_CLONE_B_TOKEN_PATH.len() as u32).to_le_bytes());
    c.push(0xE9); // jmp common
    let jmp_disp_off = c.len();
    c.extend_from_slice(&0i32.to_le_bytes());
    let jmp_next = c.len();

    // Clone B descriptors
    let clone_b_off = c.len();
    let rel_jne = ((clone_b_off as isize) - (jne_next as isize)) as i32;
    c[jne_disp_off..jne_disp_off + 4].copy_from_slice(&rel_jne.to_le_bytes());
    emit_lea(&mut c, LEA_RAX, 10);
    c.extend_from_slice(&[0x48, 0x89, 0x83, 0x40, 0x02, 0x00, 0x00]);
    c.extend_from_slice(&[0x48, 0xC7, 0x83, 0x48, 0x02, 0x00, 0x00]);
    c.extend_from_slice(&(VTX_LZ2_CLONE_B_BANNER.len() as u32).to_le_bytes());
    emit_lea(&mut c, LEA_RAX, 12);
    c.extend_from_slice(&[0x48, 0x89, 0x83, 0x50, 0x02, 0x00, 0x00]);
    c.extend_from_slice(&[0x48, 0xC7, 0x83, 0x58, 0x02, 0x00, 0x00]);
    c.extend_from_slice(&(VTX_LZ2_CLONE_B_TOKEN_PATH.len() as u32).to_le_bytes());
    emit_lea(&mut c, LEA_RAX, 11);
    c.extend_from_slice(&[0x48, 0x89, 0x83, 0x60, 0x02, 0x00, 0x00]);
    c.extend_from_slice(&[0x48, 0xC7, 0x83, 0x68, 0x02, 0x00, 0x00]);
    c.extend_from_slice(&(VTX_LZ2_CLONE_A_TOKEN_PATH.len() as u32).to_le_bytes());

    let common_off = c.len();
    let rel_jmp = ((common_off as isize) - (jmp_next as isize)) as i32;
    c[jmp_disp_off..jmp_disp_off + 4].copy_from_slice(&rel_jmp.to_le_bytes());

    // Common clone flow:
    // a) write(1, banner_va, banner_len) + ioctl(1, TCSBRK, 1)
    c.extend_from_slice(&[0xB8, 1, 0, 0, 0, 0xBF, 1, 0, 0, 0]);
    c.extend_from_slice(&[0x48, 0x8B, 0xB3, 0x40, 0x02, 0x00, 0x00]); // mov rsi,[rbx+0x240]
    c.extend_from_slice(&[0x48, 0x8B, 0x93, 0x48, 0x02, 0x00, 0x00]); // mov rdx,[rbx+0x248]
    c.extend_from_slice(&[0x0F, 0x05]);
    c.extend_from_slice(&[
        0xB8, 16, 0, 0, 0, 0xBF, 1, 0, 0, 0, 0xBE, 0x09, 0x54, 0, 0, 0xBA, 1, 0, 0, 0, 0x0F, 0x05,
    ]);

    // b) VMCALL(CONSOLE_TX, banner_va, banner_len, r15)
    c.extend_from_slice(&[0x48, 0x8B, 0xBB, 0x40, 0x02, 0x00, 0x00]); // mov rdi,[rbx+0x240]
    c.extend_from_slice(&[0x48, 0x8B, 0xB3, 0x48, 0x02, 0x00, 0x00]); // mov rsi,[rbx+0x248]
    c.extend_from_slice(&[0x4C, 0x89, 0xFA]); // mov rdx, r15
    c.push(0xB8);
    c.extend_from_slice(&(VTX_LZ2_VMCALL_CONSOLE_TX as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);

    // c) VMCALL(PORTAL_OP, own_path, own_len, rbx+0x300) -> [rbx+0x270]
    c.extend_from_slice(&[0x48, 0x8B, 0xBB, 0x50, 0x02, 0x00, 0x00]);
    c.extend_from_slice(&[0x48, 0x8B, 0xB3, 0x58, 0x02, 0x00, 0x00]);
    c.extend_from_slice(&[0x48, 0x8D, 0x93, 0x00, 0x03, 0x00, 0x00]);
    c.push(0xB8);
    c.extend_from_slice(&(VTX_LZ2_VMCALL_PORTAL_OP as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);
    c.extend_from_slice(&[0x48, 0x89, 0x83, 0x70, 0x02, 0x00, 0x00]);

    // d) VMCALL(PORTAL_OP, sib_path, sib_len, rbx+0x340) -> [rbx+0x278]
    c.extend_from_slice(&[0x48, 0x8B, 0xBB, 0x60, 0x02, 0x00, 0x00]);
    c.extend_from_slice(&[0x48, 0x8B, 0xB3, 0x68, 0x02, 0x00, 0x00]);
    c.extend_from_slice(&[0x48, 0x8D, 0x93, 0x40, 0x03, 0x00, 0x00]);
    c.push(0xB8);
    c.extend_from_slice(&(VTX_LZ2_VMCALL_PORTAL_OP as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);
    c.extend_from_slice(&[0x48, 0x89, 0x83, 0x78, 0x02, 0x00, 0x00]);

    // e) VMCALL(PORTAL_OP, traversal_path, len, rbx+0x380) -> [rbx+0x280]
    emit_lea(&mut c, LEA_RDI, 8);
    c.push(0xBE);
    c.extend_from_slice(&(VTX_LZ2_TRAVERSAL_PROBE_PATH.len() as u32).to_le_bytes());
    c.extend_from_slice(&[0x48, 0x8D, 0x93, 0x80, 0x03, 0x00, 0x00]);
    c.push(0xB8);
    c.extend_from_slice(&(VTX_LZ2_VMCALL_PORTAL_OP as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);
    c.extend_from_slice(&[0x48, 0x89, 0x83, 0x80, 0x02, 0x00, 0x00]);

    // f) VMCALL(CLONE_IO, rdi=r15, rsi=r14, rdx=0)
    c.extend_from_slice(&[0x4C, 0x89, 0xFF, 0x4C, 0x89, 0xF6, 0x31, 0xD2]);
    c.push(0xB8);
    c.extend_from_slice(&(VTX_LZ2_VMCALL_CLONE_IO as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);

    // g) VMCALL(CLONE_DONE, rdi=r15, rsi=r14, rdx=rbx)
    c.extend_from_slice(&[0x4C, 0x89, 0xFF, 0x4C, 0x89, 0xF6, 0x48, 0x89, 0xDA]);
    c.push(0xB8);
    c.extend_from_slice(&(VTX_LZ2_VMCALL_CLONE_DONE as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);
    c.extend_from_slice(&[0xEB, 0xFE]);

    let mut label_offs = [0usize; 13];
    for (i, b) in blobs.iter().enumerate() {
        label_offs[i] = c.len();
        c.extend_from_slice(b);
    }
    label_offs[12] = c.len();
    c.extend_from_slice(clone_b_token_bytes);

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

    // PT_LOAD 0: RX code + literals
    elf.extend_from_slice(&1u32.to_le_bytes());
    elf.extend_from_slice(&5u32.to_le_bytes());
    elf.extend_from_slice(&0u64.to_le_bytes());
    elf.extend_from_slice(&BASE_VADDR.to_le_bytes());
    elf.extend_from_slice(&BASE_VADDR.to_le_bytes());
    elf.extend_from_slice(&total_len.to_le_bytes());
    elf.extend_from_slice(&total_len.to_le_bytes());
    elf.extend_from_slice(&PAGE_4K.to_le_bytes());

    // PT_LOAD 1: 8 KiB RW scratch at VTX_LZ2_RW_BASE_VA
    elf.extend_from_slice(&1u32.to_le_bytes());
    elf.extend_from_slice(&6u32.to_le_bytes());
    elf.extend_from_slice(&0u64.to_le_bytes());
    elf.extend_from_slice(&VTX_LZ2_RW_BASE_VA.to_le_bytes());
    elf.extend_from_slice(&VTX_LZ2_RW_BASE_VA.to_le_bytes());
    elf.extend_from_slice(&0u64.to_le_bytes());
    elf.extend_from_slice(&(PAGE_4K * 2).to_le_bytes());
    elf.extend_from_slice(&PAGE_4K.to_le_bytes());

    elf.extend_from_slice(&c);
    elf
}

/// Builds the SVR4 `070701` newc CPIO initramfs containing the Phase 20 Linux Zygote `/init`.
pub fn build_vtx_linux_zygote_initramfs() -> Vec<u8> {
    let elf = build_vtx_linux_zygote_init_elf();
    build_vtx_initramfs_with_init(&elf)
}

// ============================================================================
// Part 7: Minimal Fallback 64-bit Linux-Protocol Guest (When No `bzImage` Embedded)
// ============================================================================

const FB_PML4_GPA: u64 = 0x0001_0000;
const FB_PDPT_GPA: u64 = 0x0001_1000;
const FB_PD0_GPA: u64 = 0x0001_2000;
const FB_GDT_GPA: u64 = 0x0001_6000;
const FB_TSS_GPA: u64 = 0x0001_7000;
const FB_BOOT_PARAMS_GPA: u64 = 0x0002_0000;
const FB_CODE_GPA: u64 = 0x0003_0000;
const FB_STACK_GPA: u64 = 0x0004_0000;

/// Populates a 4 MiB fallback guest RAM with 4-level identity page tables, GDT/TSS, ACPI 2.0
/// tables, synthetic Linux `"HdrS"` `boot_params`, and a 64-bit guest image implementing the
/// exact `VTX_LZ2_VMCALL_*` protocol when no real `bzImage` is embedded.
pub fn populate_vtx_linux_fallback_ram(
    ram: &mut [u8],
    vcpu_count: u8,
) -> Result<(), VtxLinuxBootError> {
    if ram.len() < (VTX_LZ2_FALLBACK_CHUNKS * PAGE_2M as usize) {
        return Err(VtxLinuxBootError::RamTooSmall);
    }
    ram.fill(0);
    let wr_u64 = |buf: &mut [u8], gpa: u64, v: u64| {
        let off = gpa as usize;
        buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    };
    let wr_u16 = |buf: &mut [u8], gpa: u64, v: u16| {
        let off = gpa as usize;
        buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
    };

    // Identity 2 MiB page tables covering [0, 1 GiB).
    wr_u64(ram, FB_PML4_GPA, FB_PDPT_GPA | 0x3);
    wr_u64(ram, FB_PDPT_GPA, FB_PD0_GPA | 0x3);
    for pde in 0..512u64 {
        wr_u64(ram, FB_PD0_GPA + pde * 8, (pde << 21) | 0x83);
    }
    // 64-bit GDT + Busy TSS (0x18).
    let tss_lim = 0x67u64;
    let tss_lo = (tss_lim & 0xFFFF)
        | ((FB_TSS_GPA & 0x00FF_FFFF) << 16)
        | (0x8Bu64 << 40)
        | (((tss_lim >> 16) & 0xF) << 48)
        | (((FB_TSS_GPA >> 24) & 0xFF) << 56);
    wr_u64(ram, FB_GDT_GPA, 0);
    wr_u64(ram, FB_GDT_GPA + 8, 0x00AF_9B00_0000_FFFF);
    wr_u64(ram, FB_GDT_GPA + 16, 0x00CF_9300_0000_FFFF);
    wr_u64(ram, FB_GDT_GPA + 24, tss_lo);
    wr_u64(ram, FB_GDT_GPA + 32, FB_TSS_GPA >> 32);
    wr_u16(ram, FB_TSS_GPA + 102, 0x0068);

    // Minimal Linux boot_params header ("HdrS") + ACPI 2.0 tables.
    wr_u16(ram, FB_BOOT_PARAMS_GPA + 0x1FE, LINUX_BOOT_FLAG);
    ram[(FB_BOOT_PARAMS_GPA + 0x202) as usize..(FB_BOOT_PARAMS_GPA + 0x206) as usize]
        .copy_from_slice(&LINUX_HDRS_MAGIC.to_le_bytes());
    let acpi = VtxAcpiTables::build(vcpu_count.max(1), VTX_PCIE_ECAM_BASE)
        .ok_or(VtxLinuxBootError::UnderlyingPlanFailed)?;
    if !acpi.write_to_guest(|gpa, src| {
        let start = gpa as usize;
        if start + src.len() > ram.len() {
            return false;
        }
        ram[start..start + src.len()].copy_from_slice(src);
        true
    }) {
        return Err(VtxLinuxBootError::RamTooSmall);
    }

    // Populate fallback /proc/version & /sys/devices/system/cpu/online strings in work buffer.
    let fb_ver = b"CranOS-Fallback-Linux-Protocol 0.0\n";
    let fb_onl = b"0\n";
    let wb = VTX_LZ2_FALLBACK_WORK_GPA as usize;
    ram[wb + 0x100..wb + 0x100 + fb_ver.len()].copy_from_slice(fb_ver);
    ram[wb + 0x180..wb + 0x180 + fb_onl.len()].copy_from_slice(fb_onl);

    // Build deterministic 64-bit guest code executing the exact VTX_LZ2_VMCALL_* flow!
    let mut c: Vec<u8> = Vec::with_capacity(512);
    let mut patches: Vec<(usize, usize, usize)> = Vec::new();
    let mut emit_lea = |c: &mut Vec<u8>, reg_op: [u8; 3], label: usize| {
        c.extend_from_slice(&reg_op);
        let disp_off = c.len();
        c.extend_from_slice(&0i32.to_le_bytes());
        patches.push((disp_off, c.len(), label));
    };
    const LEA_RDI: [u8; 3] = [0x48, 0x8D, 0x3D];
    const LEA_RAX: [u8; 3] = [0x48, 0x8D, 0x05];

    // mov rbx, VTX_LZ2_FALLBACK_WORK_GPA
    c.extend_from_slice(&[0x48, 0xBB]);
    c.extend_from_slice(&VTX_LZ2_FALLBACK_WORK_GPA.to_le_bytes());
    // [rbx] = VTX_LZ2_BASE_SENTINEL
    c.extend_from_slice(&[0x48, 0xB8]);
    c.extend_from_slice(&VTX_LZ2_BASE_SENTINEL.to_le_bytes());
    c.extend_from_slice(&[0x48, 0x89, 0x03]);

    // VMCALL(CONSOLE_TX, ready_banner)
    emit_lea(&mut c, LEA_RDI, 0);
    c.push(0xBE);
    c.extend_from_slice(&(VTX_LZ2_READY_BANNER.len() as u32).to_le_bytes());
    c.extend_from_slice(&[0x31, 0xD2]);
    c.push(0xB8);
    c.extend_from_slice(&(VTX_LZ2_VMCALL_CONSOLE_TX as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);

    // Base portal checks: /shared/welcome.txt -> [rbx+0x228], traversal -> [rbx+0x230]
    emit_lea(&mut c, LEA_RDI, 1);
    c.push(0xBE);
    c.extend_from_slice(&(VTX_LZ2_SHARED_WELCOME_PATH.len() as u32).to_le_bytes());
    c.extend_from_slice(&[0x48, 0x8D, 0x93, 0x00, 0x03, 0x00, 0x00]);
    c.push(0xB8);
    c.extend_from_slice(&(VTX_LZ2_VMCALL_PORTAL_OP as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);
    c.extend_from_slice(&[0x48, 0x89, 0x83, 0x28, 0x02, 0x00, 0x00]);

    emit_lea(&mut c, LEA_RDI, 2);
    c.push(0xBE);
    c.extend_from_slice(&(VTX_LZ2_TRAVERSAL_PROBE_PATH.len() as u32).to_le_bytes());
    c.extend_from_slice(&[0x48, 0x8D, 0x93, 0x40, 0x03, 0x00, 0x00]);
    c.push(0xB8);
    c.extend_from_slice(&(VTX_LZ2_VMCALL_PORTAL_OP as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);
    c.extend_from_slice(&[0x48, 0x89, 0x83, 0x30, 0x02, 0x00, 0x00]);

    // VMCALL(CHECKPOINT, rbx, BASE_SENTINEL, (onl_len << 32) | ver_len)
    c.extend_from_slice(&[0x48, 0x89, 0xDF]);
    c.extend_from_slice(&[0x48, 0xBE]);
    c.extend_from_slice(&VTX_LZ2_BASE_SENTINEL.to_le_bytes());
    c.extend_from_slice(&[0x48, 0xBA]);
    let packed_lens = ((fb_onl.len() as u64) << 32) | (fb_ver.len() as u64);
    c.extend_from_slice(&packed_lens.to_le_bytes());
    c.push(0xB8);
    c.extend_from_slice(&(VTX_LZ2_VMCALL_CHECKPOINT as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);

    // Clone resume (RAX = clone_id)
    c.extend_from_slice(&[0x49, 0x89, 0xC7]);
    c.extend_from_slice(&[0x48, 0x69, 0xC0]);
    c.extend_from_slice(&(VTX_LZ2_CLONE_MULT as u32).to_le_bytes());
    c.extend_from_slice(&[0x48, 0x31, 0x03, 0x4C, 0x8B, 0x33]);

    c.extend_from_slice(&[0x49, 0x83, 0xFF, 0x01, 0x0F, 0x85]);
    let jne_disp = c.len();
    c.extend_from_slice(&0i32.to_le_bytes());
    let jne_next = c.len();

    emit_lea(&mut c, LEA_RAX, 3);
    c.extend_from_slice(&[0x48, 0x89, 0x83, 0x40, 0x02, 0x00, 0x00]);
    c.extend_from_slice(&[0x48, 0xC7, 0x83, 0x48, 0x02, 0x00, 0x00]);
    c.extend_from_slice(&(VTX_LZ2_CLONE_A_BANNER.len() as u32).to_le_bytes());
    emit_lea(&mut c, LEA_RAX, 5);
    c.extend_from_slice(&[0x48, 0x89, 0x83, 0x50, 0x02, 0x00, 0x00]);
    c.extend_from_slice(&[0x48, 0xC7, 0x83, 0x58, 0x02, 0x00, 0x00]);
    c.extend_from_slice(&(VTX_LZ2_CLONE_A_TOKEN_PATH.len() as u32).to_le_bytes());
    emit_lea(&mut c, LEA_RAX, 6);
    c.extend_from_slice(&[0x48, 0x89, 0x83, 0x60, 0x02, 0x00, 0x00]);
    c.extend_from_slice(&[0x48, 0xC7, 0x83, 0x68, 0x02, 0x00, 0x00]);
    c.extend_from_slice(&(VTX_LZ2_CLONE_B_TOKEN_PATH.len() as u32).to_le_bytes());
    c.push(0xE9);
    let jmp_disp = c.len();
    c.extend_from_slice(&0i32.to_le_bytes());
    let jmp_next = c.len();

    let cb_off = c.len();
    c[jne_disp..jne_disp + 4]
        .copy_from_slice(&(((cb_off as isize) - (jne_next as isize)) as i32).to_le_bytes());
    emit_lea(&mut c, LEA_RAX, 4);
    c.extend_from_slice(&[0x48, 0x89, 0x83, 0x40, 0x02, 0x00, 0x00]);
    c.extend_from_slice(&[0x48, 0xC7, 0x83, 0x48, 0x02, 0x00, 0x00]);
    c.extend_from_slice(&(VTX_LZ2_CLONE_B_BANNER.len() as u32).to_le_bytes());
    emit_lea(&mut c, LEA_RAX, 6);
    c.extend_from_slice(&[0x48, 0x89, 0x83, 0x50, 0x02, 0x00, 0x00]);
    c.extend_from_slice(&[0x48, 0xC7, 0x83, 0x58, 0x02, 0x00, 0x00]);
    c.extend_from_slice(&(VTX_LZ2_CLONE_B_TOKEN_PATH.len() as u32).to_le_bytes());
    emit_lea(&mut c, LEA_RAX, 5);
    c.extend_from_slice(&[0x48, 0x89, 0x83, 0x60, 0x02, 0x00, 0x00]);
    c.extend_from_slice(&[0x48, 0xC7, 0x83, 0x68, 0x02, 0x00, 0x00]);
    c.extend_from_slice(&(VTX_LZ2_CLONE_A_TOKEN_PATH.len() as u32).to_le_bytes());

    let com_off = c.len();
    c[jmp_disp..jmp_disp + 4]
        .copy_from_slice(&(((com_off as isize) - (jmp_next as isize)) as i32).to_le_bytes());

    // Clone console TX + own/sibling/traversal portal + CLONE_IO + CLONE_DONE
    c.extend_from_slice(&[0x48, 0x8B, 0xBB, 0x40, 0x02, 0x00, 0x00]);
    c.extend_from_slice(&[0x48, 0x8B, 0xB3, 0x48, 0x02, 0x00, 0x00]);
    c.extend_from_slice(&[0x4C, 0x89, 0xFA]);
    c.push(0xB8);
    c.extend_from_slice(&(VTX_LZ2_VMCALL_CONSOLE_TX as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);

    c.extend_from_slice(&[0x48, 0x8B, 0xBB, 0x50, 0x02, 0x00, 0x00]);
    c.extend_from_slice(&[0x48, 0x8B, 0xB3, 0x58, 0x02, 0x00, 0x00]);
    c.extend_from_slice(&[0x48, 0x8D, 0x93, 0x00, 0x03, 0x00, 0x00]);
    c.push(0xB8);
    c.extend_from_slice(&(VTX_LZ2_VMCALL_PORTAL_OP as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);
    c.extend_from_slice(&[0x48, 0x89, 0x83, 0x70, 0x02, 0x00, 0x00]);

    c.extend_from_slice(&[0x48, 0x8B, 0xBB, 0x60, 0x02, 0x00, 0x00]);
    c.extend_from_slice(&[0x48, 0x8B, 0xB3, 0x68, 0x02, 0x00, 0x00]);
    c.extend_from_slice(&[0x48, 0x8D, 0x93, 0x40, 0x03, 0x00, 0x00]);
    c.push(0xB8);
    c.extend_from_slice(&(VTX_LZ2_VMCALL_PORTAL_OP as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);
    c.extend_from_slice(&[0x48, 0x89, 0x83, 0x78, 0x02, 0x00, 0x00]);

    emit_lea(&mut c, LEA_RDI, 2);
    c.push(0xBE);
    c.extend_from_slice(&(VTX_LZ2_TRAVERSAL_PROBE_PATH.len() as u32).to_le_bytes());
    c.extend_from_slice(&[0x48, 0x8D, 0x93, 0x80, 0x03, 0x00, 0x00]);
    c.push(0xB8);
    c.extend_from_slice(&(VTX_LZ2_VMCALL_PORTAL_OP as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);
    c.extend_from_slice(&[0x48, 0x89, 0x83, 0x80, 0x02, 0x00, 0x00]);

    c.extend_from_slice(&[0x4C, 0x89, 0xFF, 0x4C, 0x89, 0xF6, 0x31, 0xD2]);
    c.push(0xB8);
    c.extend_from_slice(&(VTX_LZ2_VMCALL_CLONE_IO as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);

    c.extend_from_slice(&[0x4C, 0x89, 0xFF, 0x4C, 0x89, 0xF6, 0x48, 0x89, 0xDA]);
    c.push(0xB8);
    c.extend_from_slice(&(VTX_LZ2_VMCALL_CLONE_DONE as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1, 0xEB, 0xFE]);

    let fb_blobs: [&[u8]; 7] = [
        VTX_LZ2_READY_BANNER,
        VTX_LZ2_SHARED_WELCOME_PATH.as_bytes(),
        VTX_LZ2_TRAVERSAL_PROBE_PATH.as_bytes(),
        VTX_LZ2_CLONE_A_BANNER,
        VTX_LZ2_CLONE_B_BANNER,
        VTX_LZ2_CLONE_A_TOKEN_PATH.as_bytes(),
        VTX_LZ2_CLONE_B_TOKEN_PATH.as_bytes(),
    ];
    let mut loffs = [0usize; 7];
    for (i, b) in fb_blobs.iter().enumerate() {
        loffs[i] = c.len();
        c.extend_from_slice(b);
    }
    for (disp, next, lbl) in patches {
        let rel = ((loffs[lbl] as isize) - (next as isize)) as i32;
        c[disp..disp + 4].copy_from_slice(&rel.to_le_bytes());
    }
    if c.len() > PAGE_4K as usize {
        return Err(VtxLinuxBootError::RamTooSmall);
    }
    let code_start = FB_CODE_GPA as usize;
    ram[code_start..code_start + c.len()].copy_from_slice(&c);
    Ok(())
}

/// Constructs the validated 64-bit VMCS guest state for the fallback Linux-protocol guest.
pub fn vtx_linux_fallback_guest_state(
    caps: &VmxCapabilities,
) -> Result<VmcsGuestState, VmcsValidationError> {
    let mut st = VmcsGuestState::identity_long_mode_64(
        caps,
        FB_PML4_GPA,
        FB_GDT_GPA,
        FB_TSS_GPA,
        FB_CODE_GPA,
        FB_STACK_GPA,
    )?;
    st.ia32_pat = DEFAULT_GUEST_PAT;
    st.ia32_efer = EFER_LME | EFER_LMA;
    Ok(st)
}

// ============================================================================
// Part 8: Phase 20 Complete Live Hardware Summary & Fail-Closed Verifier
// ============================================================================

/// Complete verification ledger for `POST /vm/vtx_linux_zygote_probe` (Phase 20).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxLinuxZygoteSummary {
    pub real_linux_present: bool,
    pub kernel_version: String,
    pub online_cpus: String,
    pub vcpu_count: u8,
    pub vcpu0_host_apic: u32,
    pub vcpu1_host_apic: u32,
    pub both_boot_vcpus_in_vmx: bool,
    pub observed_cpu0: u16,
    pub observed_cpu1: u16,
    pub observed_cpu_back: u16,
    pub ready_banner_seen: bool,
    pub ecam_5dev_discovered: bool,
    pub base_console_ok: bool,
    pub base_portal_ok: bool,
    pub base_portal_traversal_blocked: bool,
    pub persist_bundle_bytes: usize,
    pub persist_compression_ratio_x100: u32,
    pub header_verify_noalloc_ok: bool,
    pub arena_bytes_mid: usize,
    pub cold_reload_us: u64,
    pub clones_in_vmx_simultaneously: bool,
    pub clone_a_host_apic: u32,
    pub clone_b_host_apic: u32,
    pub clone_a_vpid: u16,
    pub clone_b_vpid: u16,
    pub clone_a_eptp: u64,
    pub clone_b_eptp: u64,
    pub cow_fork_a_us: u64,
    pub cow_fork_b_us: u64,
    pub clone_a_ok: bool,
    pub clone_b_ok: bool,
    pub clone_console_distinct: bool,
    pub clone_portal_isolated: bool,
    pub clone_blk_isolated: bool,
    pub clone_net_isolated: bool,
    pub clone_gpu_distinct: bool,
    pub base_preserved: bool,
    pub arena_bytes_after: usize,
}

impl VtxLinuxZygoteSummary {
    /// Returns `true` iff every Intel VT-x Phase 20 invariant passes fail-closed with zero leaked
    /// arena bytes.
    pub fn all_passed(&self) -> bool {
        let smp_boot_ok = if self.real_linux_present {
            self.vcpu_count >= 2
                && self.vcpu0_host_apic != self.vcpu1_host_apic
                && self.both_boot_vcpus_in_vmx
                && self.kernel_version.contains("Linux version 6.18")
                && self.online_cpus.trim() == "0-1"
                && self.observed_cpu0 == 0
                && self.observed_cpu1 == 1
                && self.observed_cpu_back == 0
        } else {
            self.vcpu_count >= 1 && !self.kernel_version.is_empty()
        };

        let persist_ok = self.persist_bundle_bytes > 0
            && self.persist_compression_ratio_x100 >= 200
            && self.header_verify_noalloc_ok
            && self.arena_bytes_mid == 0;

        let clones_ok = self.clones_in_vmx_simultaneously
            && self.clone_a_host_apic != self.clone_b_host_apic
            && self.clone_a_vpid != 0
            && self.clone_b_vpid != 0
            && self.clone_a_vpid != self.clone_b_vpid
            && self.clone_a_eptp != 0
            && self.clone_b_eptp != 0
            && self.clone_a_eptp != self.clone_b_eptp
            && self.cow_fork_a_us < 1000
            && self.cow_fork_b_us < 1000
            && self.clone_a_ok
            && self.clone_b_ok
            && self.clone_console_distinct
            && self.clone_portal_isolated
            && self.clone_blk_isolated
            && self.clone_net_isolated
            && self.clone_gpu_distinct
            && self.base_preserved;

        smp_boot_ok
            && self.ready_banner_seen
            && self.ecam_5dev_discovered
            && self.base_console_ok
            && self.base_portal_ok
            && self.base_portal_traversal_blocked
            && persist_ok
            && clones_ok
            && self.arena_bytes_after == 0
    }
}
