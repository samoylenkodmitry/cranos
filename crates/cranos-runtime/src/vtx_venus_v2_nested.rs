//! Pure-safe (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`) Intel VT-x Phase 22 runtime:
//! - VirtIO-GPU 3D/Venus fence ring extension ([`VtxVirtioPciVenusGpu`]) reusing
//!   [`VtxVirtioPciGpu`], [`VtxVirtioPciTransport`], and [`VtxMsixTable`] with zero duplicated
//!   transport or 2D GPU logic: supports `GET_CAPSET_INFO`/`GET_CAPSET` (Venus capset 4),
//!   `CTX_CREATE`/`CTX_DESTROY`, `RESOURCE_CREATE_BLOB`, `CTX_ATTACH_RESOURCE`/`DETACH`,
//!   `CMD_SUBMIT_3D`, strictly monotonic fence retirement, strict GPA/blob-bounds checks, and
//!   zero steady-state heap allocations with real MSI-X completion.
//! - Intel VT-x `VMCALL` Zygote (`0xC4A0_0018..=0xC4A0_001A`) & Multi-Window Wire ABI v2
//!   (`0xC4A0_0022..=0xC4A0_0024`) bridge ([`VtxZygoteV2Bridge`]) reusing CranOS's authentic
//!   [`ZygoteCommand`], [`ZygoteEvent`], [`WindowMetaV2`], [`PresentV2`], [`PollEventV2`], and
//!   [`WindowSurfaceTableV2`] types directly.
//! - Multi-generation App Re-Snapshot (`Base -> Mutated App Child A -> CRNVTXL2 App Snapshot ->
//!   Concurrent Sub-ms Grandchildren A1 || A2`) device & lineage bundle ([`VtxPhase22DeviceSnapshot`],
//!   `CRNVTX22` with zero-alloc [`verify_crnvtx22_noalloc`]), embedded 64-bit Ring-3 Linux `/init`
//!   ELF (`build_vtx_venus_v2_initramfs`), 4 MiB fallback guest (`populate_vtx_venus_v2_fallback_ram`),
//!   and fail-closed [`VtxVenusV2NestedSummary`].

#![forbid(unsafe_code)]

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;

use crate::focus_contract::HostWindowId;
use crate::npt_plan::{PAGE_2M, PAGE_4K};
use crate::surface::{BUTTON, KEY};
use crate::venus_bridge::{
    VIRTIO_GPU_CMD_CTX_ATTACH_RESOURCE, VIRTIO_GPU_CMD_CTX_CREATE, VIRTIO_GPU_CMD_CTX_DESTROY,
    VIRTIO_GPU_CMD_CTX_DETACH_RESOURCE, VIRTIO_GPU_CMD_GET_CAPSET, VIRTIO_GPU_CMD_GET_CAPSET_INFO,
    VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB, VIRTIO_GPU_CMD_RESOURCE_UNREF, VIRTIO_GPU_CMD_SUBMIT_3D,
    VIRTIO_GPU_FLAG_FENCE, VIRTIO_GPU_RESP_ERR_INVALID_CONTEXT_ID,
    VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER, VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID,
    VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY, VIRTIO_GPU_RESP_OK_CAPSET, VIRTIO_GPU_RESP_OK_NODATA,
};
use crate::vtx_ept::{VmcsGuestState, VmcsValidationError, VmxCapabilities};
use crate::vtx_gpu_snap::VIRTIO_GPU_CAPSET_VENUS;
use crate::vtx_linux_zygote::{
    LINUX_BOOT_FLAG, LINUX_HDRS_MAGIC, VTX_LZ2_FALLBACK_CHUNKS, VtxLinuxBootError,
    write_avail_and_advance, write_desc_entry,
};
use crate::vtx_mmio::crc32_ieee;
use crate::vtx_pci_smp_linux::{VTX_PCIE_ECAM_BASE, VtxAcpiTables};
use crate::vtx_smp::build_vtx_initramfs_with_init;
use crate::vtx_smp_huge::VTX_LAPIC_MMIO_BASE;
use crate::vtx_virtio::{
    VIRTIO_STATUS_ACKNOWLEDGE, VIRTIO_STATUS_DRIVER, VIRTIO_STATUS_DRIVER_OK,
    VIRTIO_STATUS_FEATURES_OK, VIRTQ_DESC_F_NEXT, VIRTQ_DESC_F_WRITE,
};
use crate::vtx_virtio_dual_os::{
    VTX_BAR4_COMMON_OFF, VTX_BAR4_MSIX_TABLE_OFF, VTX_BAR4_NOTIFY_OFF, VTX_PCI_CAP_MSIX_OFF,
    VTX_VMOD_GPU_MAX_BACKING, VTX_VMOD_MAX_CHAIN, VirtqDesc, VtxMsixDelivery, VtxVirtioModernError,
    VtxVirtioPciGpu, collect_desc_chain, gpa_range_valid, push_used_entry, read_avail_idx,
    read_avail_ring_head,
};
use crate::win_snapshot::bin::{BinReader, BinWriter};
use crate::window_protocol_v2::{
    DEFAULT_SESSION_BYTE_BUDGET, HC_WINDOW_META_V2, HC_WINDOW_POLL_V2, HC_WINDOW_PRESENT_V2,
    META_FLAG_HAS_FRAME, META_FLAG_RESIZABLE, MetaOpV2, MetaResultV2, PRESENT_FLAG_OPAQUE,
    PixelFormatV2, PollEventV2, PresentResultV2, PresentV2, SCALE_1X_MILLI, STATE_ACTIVATED,
    WM_V2_MAGIC, WM_V2_PROBE_RBX, WM_V2_PROBE_RCX, WM_V2_VERSION, WindowMetaV2,
    WindowSurfaceTableV2,
};
use crate::zygote::{
    CAP_CGROUP2, CAP_NET, CAP_VENUS, CAP_VFS, CAP_WAYLAND, CMD_SPAWN, EVT_SPAWNED,
    MAX_ZYGOTE_MSG_BYTES, ZYGOTE_HEADER_BYTES, ZYGOTE_MAGIC, ZygoteCommand, ZygoteEvent,
    decode_event, encode_command_into,
};

// ============================================================================
// Constants & Phase 22 Hypercall / Wire ABI
// ============================================================================

/// VirtIO-GPU feature bit: VirGL / 3D support (`bit 0`).
pub const VIRTIO_GPU_F_VIRGL: u64 = 1 << 0;
/// VirtIO-GPU feature bit: Blob resources (`bit 3`).
pub const VIRTIO_GPU_F_RESOURCE_BLOB: u64 = 1 << 3;
/// VirtIO-GPU feature bit: Context init / Venus capset selection (`bit 4`).
pub const VIRTIO_GPU_F_CONTEXT_INIT: u64 = 1 << 4;

/// VirtIO-GPU blob memory domain: guest RAM pages (`1`).
pub const VIRTIO_GPU_BLOB_MEM_GUEST: u32 = 1;
/// VirtIO-GPU blob memory domain: host 3D VRAM (`2`).
pub const VIRTIO_GPU_BLOB_MEM_HOST3D: u32 = 2;
/// VirtIO-GPU blob memory domain: hybrid host 3D + guest pages (`3`).
pub const VIRTIO_GPU_BLOB_MEM_HOST3D_GUEST: u32 = 3;
/// Allowed VirtIO-GPU blob flag bitmask (`USE_MAPPABLE | USE_SHAREABLE | USE_CROSS_DEVICE`).
pub const VIRTIO_GPU_BLOB_FLAGS_MASK: u32 = 0x7;

/// Maximum active Venus 3D contexts per GPU device (`8`, inline zero-alloc).
pub const VTX_VENUS_MAX_CTXS: usize = 8;
/// Maximum active Venus 3D blob resources per GPU device (`16`, inline zero-alloc).
pub const VTX_VENUS_MAX_BLOBS: usize = 16;
/// Maximum single Venus blob size accepted (`64 KiB`).
pub const VTX_VENUS_MAX_BLOB_BYTES: u64 = 64 * 1024;
/// Maximum single `CMD_SUBMIT_3D` payload size (`256 B`).
pub const VTX_VENUS_MAX_SUBMIT_BYTES: usize = 256;
/// Fixed inline retired fence ring depth (`32`, zero-alloc).
pub const VTX_VENUS_FENCE_RING_CAP: usize = 32;
/// Fixed Venus capset response payload size (`64 B`).
pub const VTX_VENUS_CAPSET_PAYLOAD_BYTES: usize = 64;

/// CranOS Zygote hypercall: guest announces capabilities (`0xC4A0_0018`).
pub const HC_ZYGOTE_HELLO: u64 = 0xC4A0_0018;
/// CranOS Zygote hypercall: guest receives next host command (`0xC4A0_0019`).
pub const HC_ZYGOTE_RECV: u64 = 0xC4A0_0019;
/// CranOS Zygote hypercall: guest reports lifecycle event (`0xC4A0_001A`).
pub const HC_ZYGOTE_EVENT: u64 = 0xC4A0_001A;

/// Phase 22 hypercall: freeze Gen-0 Base into `CRNVTXL2`.
pub const VTX_P22_VMCALL_CHECKPOINT_GEN0: u64 = 0x5632_0001;
/// Phase 22 hypercall: execute Venus 3D command submit + monotonic fence retirement + MSI-X.
pub const VTX_P22_VMCALL_VENUS_3D: u64 = 0x5632_0002;
/// Phase 22 hypercall: freeze mutated Gen-1 App Child A into second-generation `CRNVTXL2`.
pub const VTX_P22_VMCALL_CHECKPOINT_GEN1: u64 = 0x5632_0003;
/// Phase 22 hypercall: finish Gen-2 Grandchild (`A1` or `A2`) with mutated sentinel & verdict bits.
pub const VTX_P22_VMCALL_GEN2_DONE: u64 = 0x5632_0004;

/// Ring-3 `/init` private RW scratch virtual address (`8 KiB` `PT_LOAD 1`, 2 resident pages).
pub const VTX_P22_RW_BASE_VA: u64 = 0x0040_2000;
/// Fallback 4 MiB guest private work buffer GPA (`1 MiB`).
pub const VTX_P22_FALLBACK_WORK_GPA: u64 = 0x0010_0000;

/// Gen-0 Base private sentinel written before `CHECKPOINT_GEN0`.
pub const VTX_P22_GEN0_SENTINEL: u64 = 0x5632_0000_0000_BA5E;
/// Gen-1 App Child A mutated sentinel written before `CHECKPOINT_GEN1`.
pub const VTX_P22_GEN1_SENTINEL: u64 = 0x5632_0001_A11A_0001;
/// Gen-1 App Child A initialized workspace marker inherited by Grandchildren A1 & A2.
pub const VTX_P22_CHILD_A_WORKSPACE_MAGIC: u64 = 0xCAFE_BABE_2201_0001;
/// Deterministic Gen-2 Grandchild sentinel XOR multiplier.
pub const VTX_P22_GEN2_MULT: u64 = 0x2222_0001;

/// App Child A identifier passed into Gen-0 resume `RAX`.
pub const VTX_P22_CHILD_A_ID: u64 = 10;
/// Grandchild A1 identifier passed into Gen-1 resume `RAX`.
pub const VTX_P22_GRANDCHILD_A1_ID: u64 = 1;
/// Grandchild A2 identifier passed into Gen-1 resume `RAX`.
pub const VTX_P22_GRANDCHILD_A2_ID: u64 = 2;

/// Local window ID for primary canvas window (`win1`).
pub const VTX_P22_WIN1_LOCAL_ID: u32 = 1;
/// Local window ID for secondary inspector dialog window (`win2`).
pub const VTX_P22_WIN2_LOCAL_ID: u32 = 2;
/// App ID spawned in Child A via `HC_ZYGOTE_RECV` / `HC_ZYGOTE_EVENT`.
pub const VTX_P22_APP_ID: u32 = 101;
/// Guest PID reported by Child A via `HC_ZYGOTE_EVENT(EVT_SPAWNED)`.
pub const VTX_P22_APP_PID: u32 = 1001;

/// `win1` raster width (`32`, 2048 B RGBA8888, shadow-cropped visible geometry `28x12`).
pub const VTX_P22_WIN1_W: u32 = 32;
/// `win1` raster height (`16`).
pub const VTX_P22_WIN1_H: u32 = 16;
/// `win2` raster width (`16`, 1024 B ARGB8888Premul).
pub const VTX_P22_WIN2_W: u32 = 16;
/// `win2` raster height (`16`).
pub const VTX_P22_WIN2_H: u32 = 16;

/// Child A `win1` RGBA8888 fill color.
pub const VTX_P22_CHILD_A_WIN1_COLOR: u32 = 0xFF22_66CC;
/// Child A `win2` ARGB8888 fill color.
pub const VTX_P22_CHILD_A_WIN2_COLOR: u32 = 0xFFCC_8822;
/// Grandchild A1 `win1` RGBA8888 fill color.
pub const VTX_P22_A1_WIN1_COLOR: u32 = 0xFF10_D070;
/// Grandchild A1 `win2` ARGB8888 fill color.
pub const VTX_P22_A1_WIN2_COLOR: u32 = 0xFF30_90F0;
/// Grandchild A2 `win1` RGBA8888 fill color.
pub const VTX_P22_A2_WIN1_COLOR: u32 = 0xFFE0_4050;
/// Grandchild A2 `win2` ARGB8888 fill color.
pub const VTX_P22_A2_WIN2_COLOR: u32 = 0xFFF0_C020;

/// Expected guest assertion bitmask at `CHECKPOINT_GEN1` (bits `0..=6` = `0x7F`).
pub const VTX_P22_GEN1_VERDICT_MASK: u64 = 0x007F;
/// Expected guest assertion bitmask at `GEN2_DONE` (bits `0..=9` = `0x3FF`).
pub const VTX_P22_GEN2_VERDICT_MASK: u64 = 0x03FF;

/// Maximum per-window tracked slots inside [`VtxZygoteV2Bridge`] inline fast tracker (`8`).
pub const VTX_P22_MAX_TRACKED_WINDOWS: usize = 8;
/// Maximum single raster frame size for inline zero-alloc crop/CRC scratch (`8 KiB`).
pub const VTX_P22_INLINE_SCRATCH_BYTES: usize = 8192;

/// Magic header for Phase 22 Venus 3D + Zygote/V2 + Lineage snapshot (`"CRNVTX22"`).
pub const CRNVTX22_MAGIC: [u8; 8] = *b"CRNVTX22";
/// Format version for `CRNVTX22`.
pub const CRNVTX22_VERSION: u32 = 1;

/// Computes the expected Gen-2 mutated sentinel for `gc_id`.
#[inline]
pub const fn expected_p22_gen2_sentinel(gc_id: u64) -> u64 {
    VTX_P22_GEN1_SENTINEL ^ gc_id.wrapping_mul(VTX_P22_GEN2_MULT)
}

// ============================================================================
// Part 1: VirtIO-GPU 3D/Venus Fence Ring Extension (`VtxVirtioPciVenusGpu`)
// ============================================================================

/// Active Venus 3D context slot stored inline inside [`VtxVirtioPciVenusGpu`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VenusContextSlot {
    pub active: bool,
    pub ctx_id: u32,
    pub capset_id: u32,
    pub submits_ok: u64,
}

/// Active Venus 3D blob resource slot stored inline inside [`VtxVirtioPciVenusGpu`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VenusBlobSlot {
    pub active: bool,
    pub resource_id: u32,
    pub blob_mem: u32,
    pub blob_flags: u32,
    pub blob_id: u64,
    pub size: u64,
    pub attached_ctx_id: u32,
    pub backing_count: u8,
    pub backing_addrs: [u64; VTX_VMOD_GPU_MAX_BACKING],
    pub backing_lens: [u32; VTX_VMOD_GPU_MAX_BACKING],
    pub backing_crc32: u32,
}

impl Default for VenusBlobSlot {
    fn default() -> Self {
        Self {
            active: false,
            resource_id: 0,
            blob_mem: 0,
            blob_flags: 0,
            blob_id: 0,
            size: 0,
            attached_ctx_id: 0,
            backing_count: 0,
            backing_addrs: [0u64; VTX_VMOD_GPU_MAX_BACKING],
            backing_lens: [0u32; VTX_VMOD_GPU_MAX_BACKING],
            backing_crc32: 0,
        }
    }
}

/// One retired monotonic Venus 3D fence record stored inline inside [`VtxVirtioPciVenusGpu`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VenusRetiredFence {
    pub fence_id: u64,
    pub ctx_id: u32,
    pub submit_crc32: u32,
}

/// Modern VirtIO-PCI GPU (`1AF4:1050`) extended with VirtIO-GPU 3D/Venus capset 4, blob
/// resources, `CMD_SUBMIT_3D`, and strictly monotonic fence retirement + MSI-X completion.
///
/// Wraps [`VtxVirtioPciGpu`] directly so all PCIe ECAM, BAR4 MMIO, MSI-X, and 2D scanout logic
/// is reused without duplication.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxVirtioPciVenusGpu {
    pub gpu: VtxVirtioPciGpu,
    contexts: [VenusContextSlot; VTX_VENUS_MAX_CTXS],
    blobs: [VenusBlobSlot; VTX_VENUS_MAX_BLOBS],
    retired_fences: [VenusRetiredFence; VTX_VENUS_FENCE_RING_CAP],
    fence_head: usize,
    fence_len: usize,
    pub last_retired_fence: u64,
    pub fences_retired: u64,
    pub capset_queries_ok: u64,
    pub ctx_creates_ok: u64,
    pub ctx_destroys_ok: u64,
    pub blobs_created_ok: u64,
    pub submits_3d_ok: u64,
    pub submits_3d_rejected: u64,
    pub last_submit_crc32: u32,
    pub msix_fence_deliveries: u64,
    pub dma_base_gpa: u64,
    ctrl_avail_idx: u16,
}

impl VtxVirtioPciVenusGpu {
    /// Creates a Venus-capable Modern VirtIO-PCI GPU (`1AF4:1050`) with zero steady-state allocs.
    pub fn new(bar4_base: u64, dma_base_gpa: u64) -> Self {
        let mut gpu = VtxVirtioPciGpu::new(bar4_base);
        gpu.transport.device_features |=
            VIRTIO_GPU_F_VIRGL | VIRTIO_GPU_F_RESOURCE_BLOB | VIRTIO_GPU_F_CONTEXT_INIT;
        Self {
            gpu,
            contexts: [VenusContextSlot::default(); VTX_VENUS_MAX_CTXS],
            blobs: [VenusBlobSlot::default(); VTX_VENUS_MAX_BLOBS],
            retired_fences: [VenusRetiredFence::default(); VTX_VENUS_FENCE_RING_CAP],
            fence_head: 0,
            fence_len: 0,
            last_retired_fence: 0,
            fences_retired: 0,
            capset_queries_ok: 0,
            ctx_creates_ok: 0,
            ctx_destroys_ok: 0,
            blobs_created_ok: 0,
            submits_3d_ok: 0,
            submits_3d_rejected: 0,
            last_submit_crc32: 0,
            msix_fence_deliveries: 0,
            dma_base_gpa,
            ctrl_avail_idx: 0,
        }
    }

    /// Returns the number of currently active Venus 3D contexts.
    #[inline]
    pub fn active_context_count(&self) -> usize {
        self.contexts.iter().filter(|c| c.active).count()
    }

    /// Returns the number of currently active Venus 3D blob resources.
    #[inline]
    pub fn active_blob_count(&self) -> usize {
        self.blobs.iter().filter(|b| b.active).count()
    }

    /// Looks up an active Venus context by `ctx_id`.
    #[inline]
    pub fn context(&self, ctx_id: u32) -> Option<&VenusContextSlot> {
        self.contexts
            .iter()
            .find(|c| c.active && c.ctx_id == ctx_id)
    }

    /// Looks up an active Venus blob by `resource_id`.
    #[inline]
    pub fn blob(&self, resource_id: u32) -> Option<&VenusBlobSlot> {
        self.blobs
            .iter()
            .find(|b| b.active && b.resource_id == resource_id)
    }

    /// Returns the most recently retired Venus 3D fence, if any.
    #[inline]
    pub fn latest_fence(&self) -> Option<VenusRetiredFence> {
        if self.fence_len == 0 {
            return None;
        }
        let idx = (self.fence_head + self.fence_len - 1) % VTX_VENUS_FENCE_RING_CAP;
        Some(self.retired_fences[idx])
    }

    /// Returns the number of retired fences retained in the inline ring.
    #[inline]
    pub fn retired_fence_ring_len(&self) -> usize {
        self.fence_len
    }

    /// Configures PCIe ECAM MSI-X & Control Queue 0 DMA rings in guest RAM with zero allocations.
    pub fn configure_dma_ring<W>(
        &mut self,
        dest_apic_id: u8,
        ram_bytes: u64,
        write_gpa: &mut W,
    ) -> bool
    where
        W: FnMut(u64, &[u8]) -> bool,
    {
        if !gpa_range_valid(self.dma_base_gpa, 0x6000, ram_bytes) {
            return false;
        }
        let t = &mut self.gpu.transport;
        t.write_ecam_u32(0x04, 0x0006); // MEM + BusMaster
        t.write_ecam_u32(u16::from(VTX_PCI_CAP_MSIX_OFF), 0x8000u32 << 16); // MSI-X Enable
        let addr_lo = (VTX_LAPIC_MMIO_BASE as u32) | (u32::from(dest_apic_id) << 12);
        let dev_id = t.device_id;
        t.msix.write_table_u32(0, addr_lo, dev_id);
        t.msix.write_table_u32(4, 0, dev_id);
        t.msix.write_table_u32(8, 0x74, dev_id); // Vector 0x74 for Venus GPU controlq
        t.msix.write_table_u32(12, 0, dev_id); // Unmasked

        t.write_common(0x14, 1, VIRTIO_STATUS_ACKNOWLEDGE);
        t.write_common(0x14, 1, VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER);
        let feat = t.device_features;
        t.write_common(0x08, 4, 0);
        t.write_common(0x0C, 4, feat as u32);
        t.write_common(0x08, 4, 1);
        t.write_common(0x0C, 4, (feat >> 32) as u32);
        let status_feat =
            VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER | VIRTIO_STATUS_FEATURES_OK;
        t.write_common(0x14, 1, status_feat);

        let ring_base = self.dma_base_gpa;
        let zeros = [0u8; 256];
        for off in (0..0x1000u64).step_by(256) {
            if !write_gpa(ring_base + off, &zeros) {
                return false;
            }
        }
        let desc = ring_base;
        let avail = ring_base + 0x400;
        let used = ring_base + 0x800;
        t.write_common(0x16, 2, 0); // queue_select = 0
        t.write_common(0x18, 2, 16); // queue_size = 16
        t.write_common(0x1A, 2, 0); // queue_msix_vector = 0
        t.write_common(0x20, 4, desc as u32);
        t.write_common(0x24, 4, (desc >> 32) as u32);
        t.write_common(0x28, 4, avail as u32);
        t.write_common(0x2C, 4, (avail >> 32) as u32);
        t.write_common(0x30, 4, used as u32);
        t.write_common(0x34, 4, (used >> 32) as u32);
        t.write_common(0x1C, 2, 1); // queue_enable = 1
        t.write_common(0x14, 1, status_feat | VIRTIO_STATUS_DRIVER_OK);
        self.ctrl_avail_idx = 0;
        true
    }

    /// Reads 32-bit BAR4 MMIO register by delegating directly to [`VtxVirtioPciGpu::bar4_read`].
    #[inline]
    pub fn bar4_read(&mut self, offset: u64) -> u32 {
        self.gpu.bar4_read(offset)
    }

    /// Writes BAR4 MMIO register; kicking Control Queue 0 executes Venus 3D and 2D commands with
    /// zero steady-state allocations and fires real MSI-X completion.
    pub fn bar4_write<R, W>(
        &mut self,
        offset: u64,
        width: u8,
        val: u32,
        ram_bytes: u64,
        read_gpa: &mut R,
        write_gpa: &mut W,
    ) -> Option<VtxMsixDelivery>
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        if offset < VTX_BAR4_COMMON_OFF + 0x100 {
            self.gpu.transport.write_common(offset, width, val);
            None
        } else if (VTX_BAR4_NOTIFY_OFF..VTX_BAR4_NOTIFY_OFF + 0x100).contains(&offset) {
            self.gpu.transport.notifies = self.gpu.transport.notifies.saturating_add(1);
            let q_idx = ((offset - VTX_BAR4_NOTIFY_OFF) / 4) as usize;
            if q_idx == 0 {
                self.process_control_queue(ram_bytes, read_gpa, write_gpa)
            } else {
                None
            }
        } else if (VTX_BAR4_MSIX_TABLE_OFF..VTX_BAR4_MSIX_TABLE_OFF + 0x40).contains(&offset) {
            let dev_id = self.gpu.transport.device_id;
            self.gpu
                .transport
                .msix
                .write_table_u32(offset - VTX_BAR4_MSIX_TABLE_OFF, val, dev_id)
        } else {
            None
        }
    }

    fn push_retired_fence(&mut self, rec: VenusRetiredFence) {
        if self.fence_len == VTX_VENUS_FENCE_RING_CAP {
            self.retired_fences[self.fence_head] = rec;
            self.fence_head = (self.fence_head + 1) % VTX_VENUS_FENCE_RING_CAP;
        } else {
            let tail = (self.fence_head + self.fence_len) % VTX_VENUS_FENCE_RING_CAP;
            self.retired_fences[tail] = rec;
            self.fence_len += 1;
        }
    }

    fn process_control_queue<R, W>(
        &mut self,
        ram_bytes: u64,
        read_gpa: &mut R,
        write_gpa: &mut W,
    ) -> Option<VtxMsixDelivery>
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        if !self.gpu.transport.is_driver_ok() {
            return None;
        }
        let q = self.gpu.transport.queues[0];
        if !q.is_valid_ready(ram_bytes) {
            return None;
        }
        let avail_idx = read_avail_idx(&q, ram_bytes, read_gpa)?;
        let mut completed = 0u32;
        let mut retired_fence_in_batch = false;
        let mut chain = [VirtqDesc::default(); VTX_VMOD_MAX_CHAIN];
        let mut cmd_buf = [0u8; 512];
        let mut resp_buf = [0u8; 416];

        while self.gpu.transport.queues[0].last_avail_idx != avail_idx
            && completed < u32::from(q.size)
        {
            let cur_avail = self.gpu.transport.queues[0].last_avail_idx;
            self.gpu.transport.queues[0].last_avail_idx = cur_avail.wrapping_add(1);

            let Some(head) = read_avail_ring_head(&q, cur_avail, ram_bytes, read_gpa) else {
                self.gpu.transport.malformed_chains =
                    self.gpu.transport.malformed_chains.saturating_add(1);
                break;
            };
            let Some(n_desc) = collect_desc_chain(&q, head, ram_bytes, read_gpa, &mut chain) else {
                self.gpu.transport.malformed_chains =
                    self.gpu.transport.malformed_chains.saturating_add(1);
                continue;
            };

            let mut cmd_len = 0usize;
            let mut resp_desc: Option<VirtqDesc> = None;
            let mut valid = true;
            let mut di = 0;
            while di < n_desc {
                let d = chain[di];
                if (d.flags & VIRTQ_DESC_F_WRITE) != 0 {
                    if resp_desc.is_none() {
                        resp_desc = Some(d);
                    }
                } else {
                    if resp_desc.is_some() {
                        valid = false;
                        break;
                    }
                    let dl = d.len as usize;
                    if cmd_len.saturating_add(dl) > cmd_buf.len()
                        || !read_gpa(d.addr, &mut cmd_buf[cmd_len..cmd_len + dl])
                    {
                        valid = false;
                        break;
                    }
                    cmd_len += dl;
                }
                di += 1;
            }

            let (resp_len, retired) = if valid && cmd_len >= 24 {
                self.exec_venus_or_2d_cmd(&cmd_buf[..cmd_len], &mut resp_buf, ram_bytes, read_gpa)
            } else {
                self.gpu.cmds_err = self.gpu.cmds_err.saturating_add(1);
                resp_buf[..24].fill(0);
                resp_buf[0..4]
                    .copy_from_slice(&VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER.to_le_bytes());
                (24, false)
            };
            if retired {
                retired_fence_in_batch = true;
            }

            let mut written = 0u32;
            if let Some(rd) = resp_desc {
                let n = resp_len.min(rd.len as usize);
                if write_gpa(rd.addr, &resp_buf[..n]) {
                    written = n as u32;
                }
            }
            if push_used_entry(&q, head, written, ram_bytes, read_gpa, write_gpa) {
                completed += 1;
            }
        }
        if completed > 0 {
            let msix = self.gpu.transport.raise_queue_irq(0);
            if retired_fence_in_batch && msix.is_some() {
                self.msix_fence_deliveries = self.msix_fence_deliveries.saturating_add(1);
            }
            msix
        } else {
            None
        }
    }

    fn exec_venus_or_2d_cmd<R>(
        &mut self,
        cmd: &[u8],
        resp: &mut [u8; 416],
        ram_bytes: u64,
        read_gpa: &mut R,
    ) -> (usize, bool)
    where
        R: FnMut(u64, &mut [u8]) -> bool,
    {
        resp[..24].fill(0);
        let cmd_type = u32::from_le_bytes(cmd[0..4].try_into().unwrap());
        let flags = u32::from_le_bytes(cmd[4..8].try_into().unwrap());
        let fence_id = u64::from_le_bytes(cmd[8..16].try_into().unwrap());
        let ctx_id = u32::from_le_bytes(cmd[16..20].try_into().unwrap());

        let write_hdr = |resp: &mut [u8; 416], code: u32, echo_fence: bool| {
            resp[0..4].copy_from_slice(&code.to_le_bytes());
            if echo_fence {
                resp[4..8].copy_from_slice(&(flags & VIRTIO_GPU_FLAG_FENCE).to_le_bytes());
                resp[8..16].copy_from_slice(&fence_id.to_le_bytes());
            } else {
                resp[4..16].fill(0);
            }
            resp[16..20].copy_from_slice(&ctx_id.to_le_bytes());
        };

        match cmd_type {
            VIRTIO_GPU_CMD_GET_CAPSET if cmd.len() >= 32 => {
                let capset_id = u32::from_le_bytes(cmd[24..28].try_into().unwrap());
                let capset_ver = u32::from_le_bytes(cmd[28..32].try_into().unwrap());
                if capset_id != VIRTIO_GPU_CAPSET_VENUS || capset_ver > 1 {
                    write_hdr(resp, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER, false);
                    self.gpu.cmds_err = self.gpu.cmds_err.saturating_add(1);
                    return (24, false);
                }
                write_hdr(resp, VIRTIO_GPU_RESP_OK_CAPSET, false);
                let cap = &mut resp[24..24 + VTX_VENUS_CAPSET_PAYLOAD_BYTES];
                cap.fill(0);
                // Venus capset descriptor: wire_format_version=1, vk_xml_version=1.3.268,
                // supports_blob_id_0=1, allow_vk_wait_timeline=1.
                cap[0..4].copy_from_slice(&1u32.to_le_bytes());
                cap[4..8].copy_from_slice(&0x0040_310Cu32.to_le_bytes());
                cap[8..12].copy_from_slice(&1u32.to_le_bytes());
                cap[12..16].copy_from_slice(&0x0000_000Fu32.to_le_bytes());
                self.capset_queries_ok = self.capset_queries_ok.saturating_add(1);
                self.gpu.cmds_ok = self.gpu.cmds_ok.saturating_add(1);
                (24 + VTX_VENUS_CAPSET_PAYLOAD_BYTES, false)
            }
            VIRTIO_GPU_CMD_CTX_CREATE if cmd.len() >= 32 => {
                let nlen = u32::from_le_bytes(cmd[24..28].try_into().unwrap()) as usize;
                let ctx_init = u32::from_le_bytes(cmd[28..32].try_into().unwrap());
                let capset = ctx_init & 0xFF;
                if ctx_id == 0 || capset != VIRTIO_GPU_CAPSET_VENUS || nlen > 64 {
                    write_hdr(resp, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER, false);
                    self.gpu.cmds_err = self.gpu.cmds_err.saturating_add(1);
                    return (24, false);
                }
                if self.contexts.iter().any(|c| c.active && c.ctx_id == ctx_id) {
                    write_hdr(resp, VIRTIO_GPU_RESP_ERR_INVALID_CONTEXT_ID, false);
                    self.gpu.cmds_err = self.gpu.cmds_err.saturating_add(1);
                    return (24, false);
                }
                let Some(slot) = self.contexts.iter_mut().find(|c| !c.active) else {
                    write_hdr(resp, VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY, false);
                    self.gpu.cmds_err = self.gpu.cmds_err.saturating_add(1);
                    return (24, false);
                };
                *slot = VenusContextSlot {
                    active: true,
                    ctx_id,
                    capset_id: capset,
                    submits_ok: 0,
                };
                self.ctx_creates_ok = self.ctx_creates_ok.saturating_add(1);
                self.gpu.cmds_ok = self.gpu.cmds_ok.saturating_add(1);
                write_hdr(resp, VIRTIO_GPU_RESP_OK_NODATA, false);
                (24, false)
            }
            VIRTIO_GPU_CMD_CTX_DESTROY => {
                let Some(slot) = self
                    .contexts
                    .iter_mut()
                    .find(|c| c.active && c.ctx_id == ctx_id)
                else {
                    write_hdr(resp, VIRTIO_GPU_RESP_ERR_INVALID_CONTEXT_ID, false);
                    self.gpu.cmds_err = self.gpu.cmds_err.saturating_add(1);
                    return (24, false);
                };
                *slot = VenusContextSlot::default();
                for blob in &mut self.blobs {
                    if blob.active && blob.attached_ctx_id == ctx_id {
                        blob.attached_ctx_id = 0;
                    }
                }
                self.ctx_destroys_ok = self.ctx_destroys_ok.saturating_add(1);
                self.gpu.cmds_ok = self.gpu.cmds_ok.saturating_add(1);
                write_hdr(resp, VIRTIO_GPU_RESP_OK_NODATA, false);
                (24, false)
            }
            VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB if cmd.len() >= 56 => {
                let res_id = u32::from_le_bytes(cmd[24..28].try_into().unwrap());
                let blob_mem = u32::from_le_bytes(cmd[28..32].try_into().unwrap());
                let blob_flags = u32::from_le_bytes(cmd[32..36].try_into().unwrap());
                let nr_entries = u32::from_le_bytes(cmd[36..40].try_into().unwrap()) as usize;
                let blob_id = u64::from_le_bytes(cmd[40..48].try_into().unwrap());
                let size = u64::from_le_bytes(cmd[48..56].try_into().unwrap());
                let mem_ok = matches!(
                    blob_mem,
                    VIRTIO_GPU_BLOB_MEM_GUEST
                        | VIRTIO_GPU_BLOB_MEM_HOST3D
                        | VIRTIO_GPU_BLOB_MEM_HOST3D_GUEST
                );
                let need_len = 56usize.saturating_add(nr_entries.saturating_mul(16));
                if res_id == 0
                    || !mem_ok
                    || (blob_flags & !VIRTIO_GPU_BLOB_FLAGS_MASK) != 0
                    || size == 0
                    || size > VTX_VENUS_MAX_BLOB_BYTES
                    || nr_entries > VTX_VMOD_GPU_MAX_BACKING
                    || cmd.len() < need_len
                    || (blob_mem != VIRTIO_GPU_BLOB_MEM_HOST3D && nr_entries == 0)
                {
                    write_hdr(resp, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER, false);
                    self.gpu.cmds_err = self.gpu.cmds_err.saturating_add(1);
                    return (24, false);
                }
                if self
                    .blobs
                    .iter()
                    .any(|b| b.active && b.resource_id == res_id)
                {
                    write_hdr(resp, VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID, false);
                    self.gpu.cmds_err = self.gpu.cmds_err.saturating_add(1);
                    return (24, false);
                }
                let mut addrs = [0u64; VTX_VMOD_GPU_MAX_BACKING];
                let mut lens = [0u32; VTX_VMOD_GPU_MAX_BACKING];
                let mut total_sg = 0u64;
                let mut sample = [0u8; 64];
                let mut sample_len = 0usize;
                for i in 0..nr_entries {
                    let off = 56 + i * 16;
                    let addr = u64::from_le_bytes(cmd[off..off + 8].try_into().unwrap());
                    let len = u32::from_le_bytes(cmd[off + 8..off + 12].try_into().unwrap());
                    if len == 0 || !gpa_range_valid(addr, u64::from(len), ram_bytes) {
                        write_hdr(resp, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER, false);
                        self.gpu.cmds_err = self.gpu.cmds_err.saturating_add(1);
                        return (24, false);
                    }
                    if i == 0 {
                        let take = (len as usize).min(sample.len());
                        if !read_gpa(addr, &mut sample[..take]) {
                            write_hdr(resp, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER, false);
                            self.gpu.cmds_err = self.gpu.cmds_err.saturating_add(1);
                            return (24, false);
                        }
                        sample_len = take;
                    }
                    addrs[i] = addr;
                    lens[i] = len;
                    total_sg = total_sg.saturating_add(u64::from(len));
                }
                if blob_mem != VIRTIO_GPU_BLOB_MEM_HOST3D && total_sg < size {
                    write_hdr(resp, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER, false);
                    self.gpu.cmds_err = self.gpu.cmds_err.saturating_add(1);
                    return (24, false);
                }
                let Some(slot) = self.blobs.iter_mut().find(|b| !b.active) else {
                    write_hdr(resp, VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY, false);
                    self.gpu.cmds_err = self.gpu.cmds_err.saturating_add(1);
                    return (24, false);
                };
                *slot = VenusBlobSlot {
                    active: true,
                    resource_id: res_id,
                    blob_mem,
                    blob_flags,
                    blob_id,
                    size,
                    attached_ctx_id: 0,
                    backing_count: nr_entries as u8,
                    backing_addrs: addrs,
                    backing_lens: lens,
                    backing_crc32: if sample_len > 0 {
                        crc32_ieee(&sample[..sample_len])
                    } else {
                        0
                    },
                };
                self.blobs_created_ok = self.blobs_created_ok.saturating_add(1);
                self.gpu.cmds_ok = self.gpu.cmds_ok.saturating_add(1);
                write_hdr(resp, VIRTIO_GPU_RESP_OK_NODATA, false);
                (24, false)
            }
            VIRTIO_GPU_CMD_RESOURCE_UNREF if cmd.len() >= 32 => {
                let res_id = u32::from_le_bytes(cmd[24..28].try_into().unwrap());
                if let Some(blob) = self
                    .blobs
                    .iter_mut()
                    .find(|b| b.active && b.resource_id == res_id)
                {
                    *blob = VenusBlobSlot::default();
                    self.gpu.cmds_ok = self.gpu.cmds_ok.saturating_add(1);
                    write_hdr(resp, VIRTIO_GPU_RESP_OK_NODATA, false);
                    (24, false)
                } else {
                    (self.gpu.exec_gpu_cmd(cmd, resp, ram_bytes, read_gpa), false)
                }
            }
            VIRTIO_GPU_CMD_CTX_ATTACH_RESOURCE if cmd.len() >= 32 => {
                let res_id = u32::from_le_bytes(cmd[24..28].try_into().unwrap());
                if !self.contexts.iter().any(|c| c.active && c.ctx_id == ctx_id) {
                    write_hdr(resp, VIRTIO_GPU_RESP_ERR_INVALID_CONTEXT_ID, false);
                    self.gpu.cmds_err = self.gpu.cmds_err.saturating_add(1);
                    return (24, false);
                }
                let Some(blob) = self
                    .blobs
                    .iter_mut()
                    .find(|b| b.active && b.resource_id == res_id)
                else {
                    write_hdr(resp, VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID, false);
                    self.gpu.cmds_err = self.gpu.cmds_err.saturating_add(1);
                    return (24, false);
                };
                blob.attached_ctx_id = ctx_id;
                self.gpu.cmds_ok = self.gpu.cmds_ok.saturating_add(1);
                write_hdr(resp, VIRTIO_GPU_RESP_OK_NODATA, false);
                (24, false)
            }
            VIRTIO_GPU_CMD_CTX_DETACH_RESOURCE if cmd.len() >= 32 => {
                let res_id = u32::from_le_bytes(cmd[24..28].try_into().unwrap());
                if !self.contexts.iter().any(|c| c.active && c.ctx_id == ctx_id) {
                    write_hdr(resp, VIRTIO_GPU_RESP_ERR_INVALID_CONTEXT_ID, false);
                    self.gpu.cmds_err = self.gpu.cmds_err.saturating_add(1);
                    return (24, false);
                }
                let Some(blob) = self
                    .blobs
                    .iter_mut()
                    .find(|b| b.active && b.resource_id == res_id && b.attached_ctx_id == ctx_id)
                else {
                    write_hdr(resp, VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID, false);
                    self.gpu.cmds_err = self.gpu.cmds_err.saturating_add(1);
                    return (24, false);
                };
                blob.attached_ctx_id = 0;
                self.gpu.cmds_ok = self.gpu.cmds_ok.saturating_add(1);
                write_hdr(resp, VIRTIO_GPU_RESP_OK_NODATA, false);
                (24, false)
            }
            VIRTIO_GPU_CMD_SUBMIT_3D if cmd.len() >= 28 => {
                let size = u32::from_le_bytes(cmd[24..28].try_into().unwrap()) as usize;
                let Some(ctx_pos) = self
                    .contexts
                    .iter()
                    .position(|c| c.active && c.ctx_id == ctx_id)
                else {
                    write_hdr(resp, VIRTIO_GPU_RESP_ERR_INVALID_CONTEXT_ID, false);
                    self.submits_3d_rejected = self.submits_3d_rejected.saturating_add(1);
                    self.gpu.cmds_err = self.gpu.cmds_err.saturating_add(1);
                    return (24, false);
                };
                if size == 0
                    || size > VTX_VENUS_MAX_SUBMIT_BYTES
                    || !size.is_multiple_of(4)
                    || cmd.len() < 28 + size
                {
                    write_hdr(resp, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER, false);
                    self.submits_3d_rejected = self.submits_3d_rejected.saturating_add(1);
                    self.gpu.cmds_err = self.gpu.cmds_err.saturating_add(1);
                    return (24, false);
                }
                let has_fence = (flags & VIRTIO_GPU_FLAG_FENCE) != 0;
                if has_fence && (fence_id == 0 || fence_id <= self.last_retired_fence) {
                    write_hdr(resp, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER, false);
                    self.submits_3d_rejected = self.submits_3d_rejected.saturating_add(1);
                    self.gpu.cmds_err = self.gpu.cmds_err.saturating_add(1);
                    return (24, false);
                }
                let mut hash_buf = [0u8; 12 + VTX_VENUS_MAX_SUBMIT_BYTES];
                hash_buf[0..4].copy_from_slice(&ctx_id.to_le_bytes());
                hash_buf[4..12].copy_from_slice(&fence_id.to_le_bytes());
                hash_buf[12..12 + size].copy_from_slice(&cmd[28..28 + size]);
                let submit_crc = crc32_ieee(&hash_buf[..12 + size]);

                self.contexts[ctx_pos].submits_ok =
                    self.contexts[ctx_pos].submits_ok.saturating_add(1);
                self.submits_3d_ok = self.submits_3d_ok.saturating_add(1);
                self.last_submit_crc32 = submit_crc;
                self.gpu.cmds_ok = self.gpu.cmds_ok.saturating_add(1);
                if has_fence {
                    self.last_retired_fence = fence_id;
                    self.fences_retired = self.fences_retired.saturating_add(1);
                    self.push_retired_fence(VenusRetiredFence {
                        fence_id,
                        ctx_id,
                        submit_crc32: submit_crc,
                    });
                }
                write_hdr(resp, VIRTIO_GPU_RESP_OK_NODATA, has_fence);
                (24, has_fence)
            }
            VIRTIO_GPU_CMD_GET_CAPSET_INFO => {
                let n = self.gpu.exec_gpu_cmd(cmd, resp, ram_bytes, read_gpa);
                if n >= 40
                    && u32::from_le_bytes(resp[24..28].try_into().unwrap())
                        == VIRTIO_GPU_CAPSET_VENUS
                {
                    self.capset_queries_ok = self.capset_queries_ok.saturating_add(1);
                }
                (n, false)
            }
            _ => (self.gpu.exec_gpu_cmd(cmd, resp, ram_bytes, read_gpa), false),
        }
    }

    /// Submits one raw controlq command over guest DMA rings with zero heap allocations,
    /// returning `(resp_code, resp_fence_id, msix)`.
    pub fn submit_ctrl_cmd_ring<R, W>(
        &mut self,
        cmd: &[u8],
        resp_out: &mut [u8],
        ram_bytes: u64,
        read_gpa: &mut R,
        write_gpa: &mut W,
    ) -> Option<(u32, u64, Option<VtxMsixDelivery>)>
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        if cmd.len() < 24 || cmd.len() > 512 || resp_out.len() < 24 || resp_out.len() > 416 {
            return None;
        }
        let ring = self.dma_base_gpa;
        let cmd_gpa = ring + 0x1000;
        let resp_gpa = ring + 0x1400;
        if !write_gpa(cmd_gpa, cmd) {
            return None;
        }
        if !write_desc_entry(
            ring,
            0,
            cmd_gpa,
            cmd.len() as u32,
            VIRTQ_DESC_F_NEXT,
            1,
            write_gpa,
        ) || !write_desc_entry(
            ring,
            1,
            resp_gpa,
            resp_out.len() as u32,
            VIRTQ_DESC_F_WRITE,
            0,
            write_gpa,
        ) || !write_avail_and_advance(ring, self.ctrl_avail_idx, 0, write_gpa)
        {
            return None;
        }
        self.ctrl_avail_idx = self.ctrl_avail_idx.wrapping_add(1);
        let msix = self.bar4_write(VTX_BAR4_NOTIFY_OFF, 2, 0, ram_bytes, read_gpa, write_gpa);
        if !read_gpa(resp_gpa, resp_out) {
            return None;
        }
        let code = u32::from_le_bytes(resp_out[0..4].try_into().unwrap());
        let fence = u64::from_le_bytes(resp_out[8..16].try_into().unwrap());
        Some((code, fence, msix))
    }

    /// Runs zero-alloc Venus capset discovery (`GET_CAPSET_INFO` + `GET_CAPSET` capset 4),
    /// `CTX_CREATE(ctx_id)`, `RESOURCE_CREATE_BLOB(res_id)` backed by guest DMA page, and
    /// `CTX_ATTACH_RESOURCE(ctx_id, res_id)`.
    pub fn setup_venus_ctx_and_blob_ring<R, W>(
        &mut self,
        ctx_id: u32,
        res_id: u32,
        ram_bytes: u64,
        read_gpa: &mut R,
        write_gpa: &mut W,
    ) -> Option<u32>
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        let blob_gpa = self.dma_base_gpa + 0x2000;
        let seed = [0x56u8, 0x45, 0x4E, 0x55, 0x53, 0x33, 0x44, 0x01];
        if !write_gpa(blob_gpa, &seed) {
            return None;
        }
        let mut resp = [0u8; 96];

        // 1. GET_CAPSET_INFO(idx=1 -> VENUS=4)
        let mut c_info = [0u8; 32];
        c_info[0..4].copy_from_slice(&VIRTIO_GPU_CMD_GET_CAPSET_INFO.to_le_bytes());
        c_info[24..28].copy_from_slice(&1u32.to_le_bytes());
        let (code, _, _) =
            self.submit_ctrl_cmd_ring(&c_info, &mut resp[..40], ram_bytes, read_gpa, write_gpa)?;
        if code != 0x1102
            || u32::from_le_bytes(resp[24..28].try_into().unwrap()) != VIRTIO_GPU_CAPSET_VENUS
        {
            return None;
        }

        // 2. GET_CAPSET(id=4, ver=1)
        let mut c_cap = [0u8; 32];
        c_cap[0..4].copy_from_slice(&VIRTIO_GPU_CMD_GET_CAPSET.to_le_bytes());
        c_cap[24..28].copy_from_slice(&VIRTIO_GPU_CAPSET_VENUS.to_le_bytes());
        c_cap[28..32].copy_from_slice(&1u32.to_le_bytes());
        let (code, _, _) =
            self.submit_ctrl_cmd_ring(&c_cap, &mut resp[..88], ram_bytes, read_gpa, write_gpa)?;
        if code != VIRTIO_GPU_RESP_OK_CAPSET {
            return None;
        }

        // 3. CTX_CREATE(ctx_id, VENUS)
        let mut c_ctx = [0u8; 96];
        c_ctx[0..4].copy_from_slice(&VIRTIO_GPU_CMD_CTX_CREATE.to_le_bytes());
        c_ctx[16..20].copy_from_slice(&ctx_id.to_le_bytes());
        c_ctx[24..28].copy_from_slice(&5u32.to_le_bytes());
        c_ctx[28..32].copy_from_slice(&VIRTIO_GPU_CAPSET_VENUS.to_le_bytes());
        c_ctx[32..37].copy_from_slice(b"venus");
        let (code, _, _) =
            self.submit_ctrl_cmd_ring(&c_ctx, &mut resp[..24], ram_bytes, read_gpa, write_gpa)?;
        if code != VIRTIO_GPU_RESP_OK_NODATA {
            return None;
        }

        // 4. RESOURCE_CREATE_BLOB(res_id, GUEST, 4096 B, 1 SG entry -> blob_gpa)
        let mut c_blob = [0u8; 72];
        c_blob[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB.to_le_bytes());
        c_blob[16..20].copy_from_slice(&ctx_id.to_le_bytes());
        c_blob[24..28].copy_from_slice(&res_id.to_le_bytes());
        c_blob[28..32].copy_from_slice(&VIRTIO_GPU_BLOB_MEM_GUEST.to_le_bytes());
        c_blob[32..36].copy_from_slice(&0x3u32.to_le_bytes());
        c_blob[36..40].copy_from_slice(&1u32.to_le_bytes());
        c_blob[40..48].copy_from_slice(&1u64.to_le_bytes());
        c_blob[48..56].copy_from_slice(&PAGE_4K.to_le_bytes());
        c_blob[56..64].copy_from_slice(&blob_gpa.to_le_bytes());
        c_blob[64..68].copy_from_slice(&(PAGE_4K as u32).to_le_bytes());
        let (code, _, _) =
            self.submit_ctrl_cmd_ring(&c_blob, &mut resp[..24], ram_bytes, read_gpa, write_gpa)?;
        if code != VIRTIO_GPU_RESP_OK_NODATA {
            return None;
        }

        // 5. CTX_ATTACH_RESOURCE(ctx_id, res_id)
        let mut c_att = [0u8; 32];
        c_att[0..4].copy_from_slice(&VIRTIO_GPU_CMD_CTX_ATTACH_RESOURCE.to_le_bytes());
        c_att[16..20].copy_from_slice(&ctx_id.to_le_bytes());
        c_att[24..28].copy_from_slice(&res_id.to_le_bytes());
        let (code, _, _) =
            self.submit_ctrl_cmd_ring(&c_att, &mut resp[..24], ram_bytes, read_gpa, write_gpa)?;
        if code != VIRTIO_GPU_RESP_OK_NODATA {
            return None;
        }
        Some(self.blob(res_id)?.backing_crc32)
    }

    /// Submits a fenced 3D Venus command batch over guest DMA rings with zero heap allocations,
    /// returning `(retired_fence_id, submit_crc32, msix)`.
    pub fn submit_venus_3d_fenced_ring<R, W>(
        &mut self,
        ctx_id: u32,
        fence_id: u64,
        shader_tag: u64,
        ram_bytes: u64,
        read_gpa: &mut R,
        write_gpa: &mut W,
    ) -> Option<(u64, u32, VtxMsixDelivery)>
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        // 24-byte hdr + 4-byte size (32) + 32-byte Venus command stream payload = 60 bytes.
        let mut cmd = [0u8; 60];
        cmd[0..4].copy_from_slice(&VIRTIO_GPU_CMD_SUBMIT_3D.to_le_bytes());
        cmd[4..8].copy_from_slice(&VIRTIO_GPU_FLAG_FENCE.to_le_bytes());
        cmd[8..16].copy_from_slice(&fence_id.to_le_bytes());
        cmd[16..20].copy_from_slice(&ctx_id.to_le_bytes());
        cmd[24..28].copy_from_slice(&32u32.to_le_bytes());
        // Deterministic Venus Vulkan command payload words:
        cmd[28..32].copy_from_slice(&0x564B_3344u32.to_le_bytes()); // "VK3D"
        cmd[32..40].copy_from_slice(&shader_tag.to_le_bytes());
        cmd[40..48].copy_from_slice(&fence_id.to_le_bytes());
        cmd[48..52].copy_from_slice(&ctx_id.to_le_bytes());
        cmd[52..60].copy_from_slice(&(shader_tag ^ 0xA5A5_5A5A_1234_5678).to_le_bytes());

        let mut resp = [0u8; 24];
        let (code, echoed_fence, msix) =
            self.submit_ctrl_cmd_ring(&cmd, &mut resp, ram_bytes, read_gpa, write_gpa)?;
        if code != VIRTIO_GPU_RESP_OK_NODATA || echoed_fence != fence_id {
            return None;
        }
        Some((echoed_fence, self.last_submit_crc32, msix?))
    }

    pub(crate) fn encode(&self, w: &mut BinWriter) {
        self.gpu.encode(w);
        w.put_u64(self.dma_base_gpa);
        w.put_u16(self.ctrl_avail_idx);
        w.put_u64(self.last_retired_fence);
        w.put_u64(self.fences_retired);
        w.put_u64(self.capset_queries_ok);
        w.put_u64(self.ctx_creates_ok);
        w.put_u64(self.ctx_destroys_ok);
        w.put_u64(self.blobs_created_ok);
        w.put_u64(self.submits_3d_ok);
        w.put_u64(self.submits_3d_rejected);
        w.put_u32(self.last_submit_crc32);
        w.put_u64(self.msix_fence_deliveries);

        let active_ctxs = self.active_context_count() as u8;
        w.put_u8(active_ctxs);
        for c in &self.contexts {
            if c.active {
                w.put_u32(c.ctx_id);
                w.put_u32(c.capset_id);
                w.put_u64(c.submits_ok);
            }
        }
        let active_blobs = self.active_blob_count() as u8;
        w.put_u8(active_blobs);
        for b in &self.blobs {
            if b.active {
                w.put_u32(b.resource_id);
                w.put_u32(b.blob_mem);
                w.put_u32(b.blob_flags);
                w.put_u64(b.blob_id);
                w.put_u64(b.size);
                w.put_u32(b.attached_ctx_id);
                w.put_u8(b.backing_count);
                for i in 0..usize::from(b.backing_count) {
                    w.put_u64(b.backing_addrs[i]);
                    w.put_u32(b.backing_lens[i]);
                }
                w.put_u32(b.backing_crc32);
            }
        }
        w.put_u8(self.fence_len as u8);
        for i in 0..self.fence_len {
            let f = self.retired_fences[(self.fence_head + i) % VTX_VENUS_FENCE_RING_CAP];
            w.put_u64(f.fence_id);
            w.put_u32(f.ctx_id);
            w.put_u32(f.submit_crc32);
        }
    }

    pub(crate) fn decode(r: &mut BinReader<'_>) -> Result<Self, VtxVirtioModernError> {
        let gpu = VtxVirtioPciGpu::decode(r)?;
        let dma_base_gpa = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("venus dma"))?;
        let mut dev = Self::new(gpu.transport.bar4_base, dma_base_gpa);
        dev.gpu = gpu;
        dev.ctrl_avail_idx = r
            .take_u16()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("venus avail"))?;
        dev.last_retired_fence = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("venus last_f"))?;
        dev.fences_retired = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("venus ret_f"))?;
        dev.capset_queries_ok = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("venus cap_q"))?;
        dev.ctx_creates_ok = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("venus ctx_c"))?;
        dev.ctx_destroys_ok = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("venus ctx_d"))?;
        dev.blobs_created_ok = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("venus blobs"))?;
        dev.submits_3d_ok = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("venus sub_ok"))?;
        dev.submits_3d_rejected = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("venus sub_rej"))?;
        dev.last_submit_crc32 = r
            .take_u32()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("venus crc"))?;
        dev.msix_fence_deliveries = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("venus msix"))?;

        let n_ctxs = r
            .take_u8()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("venus n_ctx"))?
            as usize;
        if n_ctxs > VTX_VENUS_MAX_CTXS {
            return Err(VtxVirtioModernError::InvalidPayload("venus n_ctx cap"));
        }
        for slot in dev.contexts.iter_mut().take(n_ctxs) {
            let ctx_id = r
                .take_u32()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("venus cid"))?;
            let capset_id = r
                .take_u32()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("venus capid"))?;
            let submits_ok = r
                .take_u64()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("venus csub"))?;
            if ctx_id == 0 || capset_id != VIRTIO_GPU_CAPSET_VENUS {
                return Err(VtxVirtioModernError::InvalidPayload("venus ctx inv"));
            }
            *slot = VenusContextSlot {
                active: true,
                ctx_id,
                capset_id,
                submits_ok,
            };
        }

        let n_blobs = r
            .take_u8()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("venus n_blob"))?
            as usize;
        if n_blobs > VTX_VENUS_MAX_BLOBS {
            return Err(VtxVirtioModernError::InvalidPayload("venus n_blob cap"));
        }
        for slot in dev.blobs.iter_mut().take(n_blobs) {
            let resource_id = r
                .take_u32()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("venus bid"))?;
            let blob_mem = r
                .take_u32()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("venus bmem"))?;
            let blob_flags = r
                .take_u32()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("venus bflg"))?;
            let blob_id = r
                .take_u64()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("venus b_id"))?;
            let size = r
                .take_u64()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("venus bsz"))?;
            let attached_ctx_id = r
                .take_u32()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("venus batt"))?;
            let bc = r
                .take_u8()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("venus bbc"))?;
            if resource_id == 0
                || size == 0
                || size > VTX_VENUS_MAX_BLOB_BYTES
                || usize::from(bc) > VTX_VMOD_GPU_MAX_BACKING
            {
                return Err(VtxVirtioModernError::InvalidPayload("venus blob inv"));
            }
            let mut addrs = [0u64; VTX_VMOD_GPU_MAX_BACKING];
            let mut lens = [0u32; VTX_VMOD_GPU_MAX_BACKING];
            for j in 0..usize::from(bc) {
                addrs[j] = r
                    .take_u64()
                    .map_err(|_| VtxVirtioModernError::InvalidPayload("venus ba"))?;
                lens[j] = r
                    .take_u32()
                    .map_err(|_| VtxVirtioModernError::InvalidPayload("venus bl"))?;
            }
            let backing_crc32 = r
                .take_u32()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("venus bcrc"))?;
            *slot = VenusBlobSlot {
                active: true,
                resource_id,
                blob_mem,
                blob_flags,
                blob_id,
                size,
                attached_ctx_id,
                backing_count: bc,
                backing_addrs: addrs,
                backing_lens: lens,
                backing_crc32,
            };
        }

        let n_fences = r
            .take_u8()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("venus n_f"))?
            as usize;
        if n_fences > VTX_VENUS_FENCE_RING_CAP {
            return Err(VtxVirtioModernError::InvalidPayload("venus n_f cap"));
        }
        let mut prev_fence = 0u64;
        for _ in 0..n_fences {
            let fence_id = r
                .take_u64()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("venus fid"))?;
            let ctx_id = r
                .take_u32()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("venus fcid"))?;
            let submit_crc32 = r
                .take_u32()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("venus fcrc"))?;
            if fence_id == 0 || fence_id <= prev_fence {
                return Err(VtxVirtioModernError::InvalidPayload("venus f_mono"));
            }
            prev_fence = fence_id;
            dev.push_retired_fence(VenusRetiredFence {
                fence_id,
                ctx_id,
                submit_crc32,
            });
        }
        if prev_fence > dev.last_retired_fence {
            return Err(VtxVirtioModernError::InvalidPayload("venus f_gt_last"));
        }
        Ok(dev)
    }
}

// ============================================================================
// Part 2: Intel VT-x `VMCALL` Zygote + Individual-Window V2 Bridge
// ============================================================================

/// Compact snapshot-able summary of one mapped V2 window tracked by [`VtxZygoteV2Bridge`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxTrackedWindowV2 {
    pub active: bool,
    pub local_win_id: u32,
    pub parent_local_id: u32,
    pub host_id: u64,
    pub host_token: u64,
    pub kind: u32,
    pub flags: u32,
    pub last_commit_seq: u64,
    pub visible_w: u32,
    pub visible_h: u32,
    pub frame_crc32: u32,
    pub nonzero_px: u32,
    pub present_count: u64,
    pub input_events_polled: u64,
}

/// Register-level reply returned by [`VtxZygoteV2Bridge::handle_vmcall`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtxVmcallReply {
    pub rax: u64,
    pub rdx: Option<u64>,
    pub r8: Option<u64>,
    pub r9: Option<u64>,
    pub r10: Option<u64>,
}

impl VtxVmcallReply {
    /// Returns a simple `RAX`-only hypercall return value.
    #[inline]
    pub const fn rax(val: u64) -> Self {
        Self {
            rax: val,
            rdx: None,
            r8: None,
            r9: None,
            r10: None,
        }
    }
}

/// Intel VT-x `VMCALL` bridge wiring CranOS's Zygote lifecycle (`HC_ZYGOTE_*`) and Multi-Window
/// Wire ABI v2 (`HC_WINDOW_*_V2`) directly to [`WindowSurfaceTableV2`] and `crate::zygote`.
pub struct VtxZygoteV2Bridge {
    pub zygote_ready: bool,
    pub zygote_caps: u32,
    pub wmv2_probed: bool,
    pub spawned_app_id: u32,
    pub spawned_guest_pid: u32,
    pub spawned_us: u32,
    pub zygote_events_ok: u64,
    pub zygote_events_rejected: u64,
    pub zygote_cmds_sent: u64,
    pub vmcall_rejected: u64,
    pub surfaces: WindowSurfaceTableV2,
    next_host_id: u64,
    cmd_queue: VecDeque<ZygoteCommand>,
    cmd_scratch: Vec<u8>,
    pixel_scratch: [u8; VTX_P22_INLINE_SCRATCH_BYTES],
    crop_scratch: [u8; VTX_P22_INLINE_SCRATCH_BYTES],
    tracked: [VtxTrackedWindowV2; VTX_P22_MAX_TRACKED_WINDOWS],
}

impl Clone for VtxZygoteV2Bridge {
    fn clone(&self) -> Self {
        let mut w = BinWriter::with_capacity(512);
        self.encode(&mut w);
        let bytes = w.into_vec();
        let mut r = BinReader::new(&bytes);
        Self::decode(&mut r).expect("VtxZygoteV2Bridge self-clone decode")
    }
}

impl core::fmt::Debug for VtxZygoteV2Bridge {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("VtxZygoteV2Bridge")
            .field("zygote_ready", &self.zygote_ready)
            .field("zygote_caps", &self.zygote_caps)
            .field("wmv2_probed", &self.wmv2_probed)
            .field("spawned_app_id", &self.spawned_app_id)
            .field("spawned_guest_pid", &self.spawned_guest_pid)
            .field("tracked_windows", &self.active_window_count())
            .finish()
    }
}

impl VtxZygoteV2Bridge {
    /// Creates a fresh bridge with pre-allocated scratch buffers so steady-state Zygote & V2
    /// hypercalls perform zero heap allocations.
    pub fn new() -> Self {
        Self {
            zygote_ready: false,
            zygote_caps: 0,
            wmv2_probed: false,
            spawned_app_id: 0,
            spawned_guest_pid: 0,
            spawned_us: 0,
            zygote_events_ok: 0,
            zygote_events_rejected: 0,
            zygote_cmds_sent: 0,
            vmcall_rejected: 0,
            surfaces: WindowSurfaceTableV2::new(DEFAULT_SESSION_BYTE_BUDGET),
            next_host_id: 100,
            cmd_queue: VecDeque::with_capacity(8),
            cmd_scratch: Vec::with_capacity(MAX_ZYGOTE_MSG_BYTES),
            pixel_scratch: [0u8; VTX_P22_INLINE_SCRATCH_BYTES],
            crop_scratch: [0u8; VTX_P22_INLINE_SCRATCH_BYTES],
            tracked: [VtxTrackedWindowV2::default(); VTX_P22_MAX_TRACKED_WINDOWS],
        }
    }

    /// Queues a host -> guest [`ZygoteCommand`] to be pulled via `HC_ZYGOTE_RECV`.
    pub fn enqueue_zygote_command(&mut self, cmd: ZygoteCommand) {
        self.cmd_queue.push_back(cmd);
    }

    /// Returns the number of currently mapped individual V2 windows.
    #[inline]
    pub fn active_window_count(&self) -> usize {
        self.tracked.iter().filter(|w| w.active).count()
    }

    /// Looks up a mapped V2 window summary by guest `local_win_id`.
    #[inline]
    pub fn window(&self, local_win_id: u32) -> Option<&VtxTrackedWindowV2> {
        self.tracked
            .iter()
            .find(|w| w.active && w.local_win_id == local_win_id)
    }

    /// Pushes a targeted `POLL_V2` input event (`KEY`, `BUTTON`, `MOTION`, `RESIZE`, `FOCUS`)
    /// exclusively to the window identified by `local_win_id`.
    pub fn push_targeted_event(
        &mut self,
        local_win_id: u32,
        kind: u16,
        a: u32,
        b: u32,
        state_flags: u64,
    ) -> bool {
        let Some(win) = self.window(local_win_id) else {
            return false;
        };
        self.surfaces.push_event(
            HostWindowId(win.host_id),
            kind,
            a,
            b,
            SCALE_1X_MILLI,
            state_flags,
        )
    }

    /// Dispatches one Intel VT-x `VMCALL` (`HC_ZYGOTE_*` or `HC_WINDOW_*_V2`).
    ///
    /// When `retain_in_table` is `false` (zero-alloc steady-state fast path), raster presents
    /// validate `PresentV2`, enforce token/monotonic-seq/budget invariants, and crop directly into
    /// inline scratch for exact IEEE CRC32 computation with **0 heap allocations**. When `true`,
    /// the frame is also committed into [`WindowSurfaceTableV2`] and latched to `front`.
    pub fn handle_vmcall<R, W>(
        &mut self,
        nr: u64,
        arg0: u64,
        arg1: u64,
        retain_in_table: bool,
        read_gva: &mut R,
        write_gva: &mut W,
    ) -> Option<VtxVmcallReply>
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        match nr {
            HC_ZYGOTE_HELLO => Some(self.handle_zygote_hello(arg0, arg1)),
            HC_ZYGOTE_RECV => Some(self.handle_zygote_recv(arg0, arg1, write_gva)),
            HC_ZYGOTE_EVENT => Some(self.handle_zygote_event(arg0, arg1, read_gva)),
            HC_WINDOW_META_V2 => Some(self.handle_window_meta_v2(arg0, arg1, read_gva)),
            HC_WINDOW_POLL_V2 => Some(self.handle_window_poll_v2()),
            HC_WINDOW_PRESENT_V2 => {
                Some(self.handle_window_present_v2(arg0, arg1, retain_in_table, read_gva))
            }
            _ => None,
        }
    }

    fn handle_zygote_hello(&mut self, caps_mask: u64, proto_ver: u64) -> VtxVmcallReply {
        let valid_caps_mask = u64::from(
            CAP_WAYLAND | CAP_VENUS | CAP_VFS | CAP_NET | CAP_CGROUP2 | crate::zygote::CAP_X11,
        );
        if proto_ver != 1 || caps_mask == 0 || (caps_mask & !valid_caps_mask) != 0 {
            self.vmcall_rejected = self.vmcall_rejected.saturating_add(1);
            return VtxVmcallReply::rax(0);
        }
        self.zygote_ready = true;
        self.zygote_caps = caps_mask as u32;
        VtxVmcallReply::rax(u64::from(ZYGOTE_MAGIC))
    }

    fn handle_zygote_recv<W>(
        &mut self,
        dst_gva: u64,
        dst_cap: u64,
        write_gva: &mut W,
    ) -> VtxVmcallReply
    where
        W: FnMut(u64, &[u8]) -> bool,
    {
        if !self.zygote_ready || dst_gva == 0 || dst_cap < ZYGOTE_HEADER_BYTES as u64 {
            self.vmcall_rejected = self.vmcall_rejected.saturating_add(1);
            return VtxVmcallReply::rax(u64::MAX);
        }
        let Some(cmd) = self.cmd_queue.front() else {
            return VtxVmcallReply::rax(0);
        };
        if encode_command_into(cmd, &mut self.cmd_scratch).is_err() {
            self.vmcall_rejected = self.vmcall_rejected.saturating_add(1);
            return VtxVmcallReply::rax(u64::MAX);
        }
        let n = self.cmd_scratch.len();
        if (n as u64) > dst_cap || !write_gva(dst_gva, &self.cmd_scratch[..n]) {
            self.vmcall_rejected = self.vmcall_rejected.saturating_add(1);
            return VtxVmcallReply::rax(u64::MAX);
        }
        let _ = self.cmd_queue.pop_front();
        self.zygote_cmds_sent = self.zygote_cmds_sent.saturating_add(1);
        VtxVmcallReply::rax(n as u64)
    }

    fn handle_zygote_event<R>(&mut self, src_gva: u64, len: u64, read_gva: &mut R) -> VtxVmcallReply
    where
        R: FnMut(u64, &mut [u8]) -> bool,
    {
        let n = usize::try_from(len).unwrap_or(usize::MAX);
        if !self.zygote_ready
            || src_gva == 0
            || !(ZYGOTE_HEADER_BYTES..=MAX_ZYGOTE_MSG_BYTES).contains(&n)
        {
            self.zygote_events_rejected = self.zygote_events_rejected.saturating_add(1);
            self.vmcall_rejected = self.vmcall_rejected.saturating_add(1);
            return VtxVmcallReply::rax(0);
        }
        let mut buf = [0u8; MAX_ZYGOTE_MSG_BYTES];
        if !read_gva(src_gva, &mut buf[..n]) {
            self.zygote_events_rejected = self.zygote_events_rejected.saturating_add(1);
            self.vmcall_rejected = self.vmcall_rejected.saturating_add(1);
            return VtxVmcallReply::rax(0);
        }
        match decode_event(&buf[..n]) {
            Ok(ZygoteEvent::Spawned {
                app_id,
                guest_pid,
                spawn_us,
            }) => {
                self.spawned_app_id = app_id;
                self.spawned_guest_pid = guest_pid;
                self.spawned_us = spawn_us;
                self.zygote_events_ok = self.zygote_events_ok.saturating_add(1);
                VtxVmcallReply::rax(1)
            }
            Ok(ZygoteEvent::Exited { .. } | ZygoteEvent::Error { .. }) => {
                self.zygote_events_ok = self.zygote_events_ok.saturating_add(1);
                VtxVmcallReply::rax(1)
            }
            Err(_) => {
                self.zygote_events_rejected = self.zygote_events_rejected.saturating_add(1);
                self.vmcall_rejected = self.vmcall_rejected.saturating_add(1);
                VtxVmcallReply::rax(0)
            }
        }
    }

    fn handle_window_meta_v2<R>(&mut self, arg0: u64, arg1: u64, read_gva: &mut R) -> VtxVmcallReply
    where
        R: FnMut(u64, &mut [u8]) -> bool,
    {
        if arg0 == WM_V2_PROBE_RBX && arg1 == WM_V2_PROBE_RCX {
            self.wmv2_probed = true;
            return VtxVmcallReply::rax(WM_V2_MAGIC);
        }
        if arg0 == 0 || arg1 != WindowMetaV2::WIRE_BYTES as u64 {
            self.vmcall_rejected = self.vmcall_rejected.saturating_add(1);
            return VtxVmcallReply::rax(0);
        }
        let mut raw = [0u8; WindowMetaV2::WIRE_BYTES];
        if !read_gva(arg0, &mut raw) {
            self.vmcall_rejected = self.vmcall_rejected.saturating_add(1);
            return VtxVmcallReply::rax(0);
        }
        let Some(meta) = WindowMetaV2::from_bytes(&raw) else {
            self.vmcall_rejected = self.vmcall_rejected.saturating_add(1);
            return VtxVmcallReply::rax(0);
        };
        if meta.op == MetaOpV2::Map as u32
            && self.active_window_count() >= VTX_P22_MAX_TRACKED_WINDOWS
        {
            self.vmcall_rejected = self.vmcall_rejected.saturating_add(1);
            return VtxVmcallReply::rax(0);
        }
        let next_id = &mut self.next_host_id;
        let res = self.surfaces.handle_meta(&meta, || {
            let id = HostWindowId(*next_id);
            *next_id = next_id.wrapping_add(1).max(1);
            id
        });
        match res {
            MetaResultV2::Mapped {
                host_id,
                host_token,
            } => {
                if let Some(slot) = self.tracked.iter_mut().find(|w| !w.active) {
                    *slot = VtxTrackedWindowV2 {
                        active: true,
                        local_win_id: meta.local_win_id,
                        parent_local_id: meta.parent_local_id,
                        host_id: host_id.0,
                        host_token,
                        kind: meta.kind,
                        flags: meta.flags,
                        last_commit_seq: 0,
                        visible_w: 0,
                        visible_h: 0,
                        frame_crc32: 0,
                        nonzero_px: 0,
                        present_count: 0,
                        input_events_polled: 0,
                    };
                }
                VtxVmcallReply::rax(host_token)
            }
            MetaResultV2::Unmapped(host_id) => {
                if let Some(slot) = self
                    .tracked
                    .iter_mut()
                    .find(|w| w.active && w.host_id == host_id.0)
                {
                    *slot = VtxTrackedWindowV2::default();
                }
                VtxVmcallReply::rax(1)
            }
            MetaResultV2::Rejected => {
                self.vmcall_rejected = self.vmcall_rejected.saturating_add(1);
                VtxVmcallReply::rax(0)
            }
            _ => VtxVmcallReply::rax(1),
        }
    }

    fn handle_window_poll_v2(&mut self) -> VtxVmcallReply {
        let ev = self.surfaces.poll_event();
        if ev == PollEventV2::EMPTY {
            return VtxVmcallReply {
                rax: 0,
                rdx: Some(0),
                r8: Some(0),
                r9: Some(0),
                r10: Some(0),
            };
        }
        if let Some(slot) = self
            .tracked
            .iter_mut()
            .find(|w| w.active && w.local_win_id == ev.local_win_id() && w.host_token == ev.r8)
        {
            slot.input_events_polled = slot.input_events_polled.saturating_add(1);
        }
        VtxVmcallReply {
            rax: ev.rax,
            rdx: Some(ev.rdx),
            r8: Some(ev.r8),
            r9: Some(ev.r9),
            r10: Some(ev.r10),
        }
    }

    fn handle_window_present_v2<R>(
        &mut self,
        desc_gva: u64,
        desc_len: u64,
        retain_in_table: bool,
        read_gva: &mut R,
    ) -> VtxVmcallReply
    where
        R: FnMut(u64, &mut [u8]) -> bool,
    {
        if desc_gva == 0 || desc_len != PresentV2::WIRE_BYTES as u64 {
            self.vmcall_rejected = self.vmcall_rejected.saturating_add(1);
            return VtxVmcallReply::rax(0);
        }
        let mut raw = [0u8; PresentV2::WIRE_BYTES];
        if !read_gva(desc_gva, &mut raw) {
            self.vmcall_rejected = self.vmcall_rejected.saturating_add(1);
            return VtxVmcallReply::rax(0);
        }
        let Some(desc) = PresentV2::from_bytes(&raw) else {
            self.vmcall_rejected = self.vmcall_rejected.saturating_add(1);
            return VtxVmcallReply::rax(0);
        };
        let Some(fmt) = PixelFormatV2::from_u32(desc.pixel_format) else {
            self.vmcall_rejected = self.vmcall_rejected.saturating_add(1);
            return VtxVmcallReply::rax(0);
        };
        let Some(slot_idx) = self.tracked.iter().position(|w| {
            w.active && w.local_win_id == desc.local_win_id && w.host_token == desc.host_token
        }) else {
            self.vmcall_rejected = self.vmcall_rejected.saturating_add(1);
            return VtxVmcallReply::rax(0);
        };
        if desc.commit_seq <= self.tracked[slot_idx].last_commit_seq {
            self.vmcall_rejected = self.vmcall_rejected.saturating_add(1);
            return VtxVmcallReply::rax(0);
        }

        let (vis_w, vis_h, crc, nz, tight_len) = if fmt == PixelFormatV2::VenusResId {
            // Venus resource-handle present: zero pixel copy & zero heap allocation!
            let res_tag = desc.pixels_gva.to_le_bytes();
            let crc = crc32_ieee(&res_tag);
            (
                desc.geom_w,
                desc.geom_h,
                crc,
                desc.geom_w * desc.geom_h,
                0usize,
            )
        } else {
            let Some(tight) = desc.tight_pixel_bytes() else {
                self.vmcall_rejected = self.vmcall_rejected.saturating_add(1);
                return VtxVmcallReply::rax(0);
            };
            if tight == 0 || tight > VTX_P22_INLINE_SCRATCH_BYTES {
                self.vmcall_rejected = self.vmcall_rejected.saturating_add(1);
                return VtxVmcallReply::rax(0);
            }
            let row_bytes = (desc.raster_w as usize) * 4;
            let stride = desc.stride_bytes as usize;
            if stride == row_bytes {
                if !read_gva(desc.pixels_gva, &mut self.pixel_scratch[..tight]) {
                    self.vmcall_rejected = self.vmcall_rejected.saturating_add(1);
                    return VtxVmcallReply::rax(0);
                }
            } else {
                for row in 0..(desc.raster_h as usize) {
                    let Some(src_va) = desc.pixels_gva.checked_add((row * stride) as u64) else {
                        self.vmcall_rejected = self.vmcall_rejected.saturating_add(1);
                        return VtxVmcallReply::rax(0);
                    };
                    let dst_off = row * row_bytes;
                    if !read_gva(
                        src_va,
                        &mut self.pixel_scratch[dst_off..dst_off + row_bytes],
                    ) {
                        self.vmcall_rejected = self.vmcall_rejected.saturating_add(1);
                        return VtxVmcallReply::rax(0);
                    }
                }
            }

            // Compute exact shadow-cropped visible geometry directly in inline scratch (0 allocs).
            let pixels_of = |points: u32, raster: u32, logical: u32| {
                ((u64::from(points) * u64::from(raster) * 2 + u64::from(logical))
                    / (u64::from(logical) * 2)) as u32
            };
            let left = pixels_of(desc.geom_x as u32, desc.raster_w, desc.logical_buffer_w)
                .min(desc.raster_w);
            let top = pixels_of(desc.geom_y as u32, desc.raster_h, desc.logical_buffer_h)
                .min(desc.raster_h);
            let vis_w = pixels_of(
                (desc.geom_x as u32).saturating_add(desc.geom_w),
                desc.raster_w,
                desc.logical_buffer_w,
            )
            .min(desc.raster_w)
            .saturating_sub(left);
            let vis_h = pixels_of(
                (desc.geom_y as u32).saturating_add(desc.geom_h),
                desc.raster_h,
                desc.logical_buffer_h,
            )
            .min(desc.raster_h)
            .saturating_sub(top);
            if vis_w == 0 || vis_h == 0 {
                self.vmcall_rejected = self.vmcall_rejected.saturating_add(1);
                return VtxVmcallReply::rax(0);
            }
            let crop_row = (vis_w as usize) * 4;
            let crop_total = crop_row * (vis_h as usize);
            if crop_total > self.crop_scratch.len() {
                self.vmcall_rejected = self.vmcall_rejected.saturating_add(1);
                return VtxVmcallReply::rax(0);
            }
            for row in 0..(vis_h as usize) {
                let sy = ((top as usize) + row) * row_bytes + (left as usize) * 4;
                let dy = row * crop_row;
                self.crop_scratch[dy..dy + crop_row]
                    .copy_from_slice(&self.pixel_scratch[sy..sy + crop_row]);
            }
            let cropped = &self.crop_scratch[..crop_total];
            let crc = crc32_ieee(cropped);
            let mut nz = 0u32;
            for px in cropped.as_chunks::<4>().0 {
                if (px[0] | px[1] | px[2]) != 0 {
                    nz += 1;
                }
            }
            (vis_w, vis_h, crc, nz, tight)
        };

        if retain_in_table || fmt == PixelFormatV2::VenusResId {
            let pixels = if fmt == PixelFormatV2::VenusResId {
                Vec::new()
            } else {
                self.pixel_scratch[..tight_len].to_vec()
            };
            match self.surfaces.present(&desc, pixels) {
                PresentResultV2::Accepted { host_id, .. } => {
                    let _ = self.surfaces.latch_front(host_id);
                }
                _ => {
                    self.vmcall_rejected = self.vmcall_rejected.saturating_add(1);
                    return VtxVmcallReply::rax(0);
                }
            }
        }

        let slot = &mut self.tracked[slot_idx];
        slot.last_commit_seq = desc.commit_seq;
        slot.visible_w = vis_w;
        slot.visible_h = vis_h;
        slot.frame_crc32 = crc;
        slot.nonzero_px = nz;
        slot.present_count = slot.present_count.saturating_add(1);
        VtxVmcallReply::rax(1)
    }

    pub(crate) fn encode(&self, w: &mut BinWriter) {
        w.put_u8(u8::from(self.zygote_ready));
        w.put_u32(self.zygote_caps);
        w.put_u8(u8::from(self.wmv2_probed));
        w.put_u32(self.spawned_app_id);
        w.put_u32(self.spawned_guest_pid);
        w.put_u32(self.spawned_us);
        w.put_u64(self.zygote_events_ok);
        w.put_u64(self.zygote_events_rejected);
        w.put_u64(self.zygote_cmds_sent);
        w.put_u64(self.vmcall_rejected);
        w.put_u64(self.next_host_id);
        let n_win = self.active_window_count() as u8;
        w.put_u8(n_win);
        for slot in &self.tracked {
            if slot.active {
                w.put_u32(slot.local_win_id);
                w.put_u32(slot.parent_local_id);
                w.put_u64(slot.host_id);
                w.put_u64(slot.host_token);
                w.put_u32(slot.kind);
                w.put_u32(slot.flags);
                w.put_u64(slot.last_commit_seq);
                w.put_u32(slot.visible_w);
                w.put_u32(slot.visible_h);
                w.put_u32(slot.frame_crc32);
                w.put_u32(slot.nonzero_px);
                w.put_u64(slot.present_count);
                w.put_u64(slot.input_events_polled);
            }
        }
    }

    pub(crate) fn decode(r: &mut BinReader<'_>) -> Result<Self, VtxVirtioModernError> {
        let mut br = Self::new();
        let zr = r
            .take_u8()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("z2 ready"))?;
        if zr > 1 {
            return Err(VtxVirtioModernError::InvalidPayload("z2 ready bool"));
        }
        br.zygote_ready = zr == 1;
        br.zygote_caps = r
            .take_u32()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("z2 caps"))?;
        let wp = r
            .take_u8()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("z2 wmv2"))?;
        if wp > 1 {
            return Err(VtxVirtioModernError::InvalidPayload("z2 wmv2 bool"));
        }
        br.wmv2_probed = wp == 1;
        br.spawned_app_id = r
            .take_u32()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("z2 app"))?;
        br.spawned_guest_pid = r
            .take_u32()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("z2 pid"))?;
        br.spawned_us = r
            .take_u32()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("z2 us"))?;
        br.zygote_events_ok = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("z2 ev_ok"))?;
        br.zygote_events_rejected = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("z2 ev_rej"))?;
        br.zygote_cmds_sent = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("z2 cmds"))?;
        br.vmcall_rejected = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("z2 rej"))?;
        br.next_host_id = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("z2 nhid"))?;
        let n_win =
            r.take_u8()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("z2 nwin"))? as usize;
        if n_win > VTX_P22_MAX_TRACKED_WINDOWS {
            return Err(VtxVirtioModernError::InvalidPayload("z2 nwin cap"));
        }
        for i in 0..n_win {
            let local_win_id = r
                .take_u32()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("z2 wid"))?;
            let parent_local_id = r
                .take_u32()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("z2 pid"))?;
            let host_id = r
                .take_u64()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("z2 hid"))?;
            let host_token = r
                .take_u64()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("z2 tok"))?;
            let kind = r
                .take_u32()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("z2 kind"))?;
            let flags = r
                .take_u32()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("z2 flg"))?;
            let last_commit_seq = r
                .take_u64()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("z2 seq"))?;
            let visible_w = r
                .take_u32()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("z2 vw"))?;
            let visible_h = r
                .take_u32()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("z2 vh"))?;
            let frame_crc32 = r
                .take_u32()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("z2 fcrc"))?;
            let nonzero_px = r
                .take_u32()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("z2 nz"))?;
            let present_count = r
                .take_u64()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("z2 pcnt"))?;
            let input_events_polled = r
                .take_u64()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("z2 icnt"))?;
            if local_win_id == 0 || host_id == 0 || host_token == 0 || kind > 3 {
                return Err(VtxVirtioModernError::InvalidPayload("z2 win inv"));
            }
            // Replay exact map into WindowSurfaceTableV2 so restored table preserves host_id & token!
            let mut meta =
                build_p22_window_meta(local_win_id, parent_local_id, kind, flags, "", "");
            meta.op = MetaOpV2::Map as u32;
            let mapped = br.surfaces.handle_meta(&meta, || HostWindowId(host_id));
            match mapped {
                MetaResultV2::Mapped {
                    host_token: assigned_tok,
                    ..
                } if assigned_tok == host_token => {}
                _ => return Err(VtxVirtioModernError::InvalidPayload("z2 win tok replay")),
            }
            br.tracked[i] = VtxTrackedWindowV2 {
                active: true,
                local_win_id,
                parent_local_id,
                host_id,
                host_token,
                kind,
                flags,
                last_commit_seq,
                visible_w,
                visible_h,
                frame_crc32,
                nonzero_px,
                present_count,
                input_events_polled,
            };
        }
        Ok(br)
    }
}

impl Default for VtxZygoteV2Bridge {
    fn default() -> Self {
        Self::new()
    }
}

/// Builds a validated 200-byte [`WindowMetaV2`] descriptor cleanly from Rust strings.
pub fn build_p22_window_meta(
    local_win_id: u32,
    parent_local_id: u32,
    kind: u32,
    flags: u32,
    title_str: &str,
    app_id_str: &str,
) -> WindowMetaV2 {
    let mut title = [0u8; 64];
    let tb = title_str.as_bytes();
    let tn = tb.len().min(63);
    title[..tn].copy_from_slice(&tb[..tn]);
    let mut app_id = [0u8; 48];
    let ab = app_id_str.as_bytes();
    let an = ab.len().min(47);
    app_id[..an].copy_from_slice(&ab[..an]);
    WindowMetaV2 {
        version: WM_V2_VERSION,
        op: MetaOpV2::Map as u32,
        local_win_id,
        parent_local_id,
        launch_id: VTX_P22_APP_ID,
        kind,
        modal_scope: 0,
        flags,
        min_w: 16,
        min_h: 16,
        max_w: 1024,
        max_h: 1024,
        anchor_x: 0,
        anchor_y: 0,
        anchor_w: 0,
        anchor_h: 0,
        host_token: 0,
        configure_serial: 0,
        title,
        app_id,
        reserved: [0u8; 8],
    }
}

/// Builds a validated 80-byte [`PresentV2`] descriptor for `win1` (`32x16` cropped to `28x12`)
/// or `win2` (`16x16`).
pub fn build_p22_present_template(
    local_win_id: u32,
    host_token: u64,
    commit_seq: u64,
    pixels_gva: u64,
    is_win1: bool,
) -> PresentV2 {
    if is_win1 {
        PresentV2 {
            version: WM_V2_VERSION,
            local_win_id,
            host_token,
            commit_seq,
            pixels_gva,
            pixel_format: PixelFormatV2::Xrgb8888 as u32,
            stride_bytes: VTX_P22_WIN1_W * 4,
            raster_w: VTX_P22_WIN1_W,
            raster_h: VTX_P22_WIN1_H,
            logical_buffer_w: VTX_P22_WIN1_W,
            logical_buffer_h: VTX_P22_WIN1_H,
            geom_x: 2,
            geom_y: 2,
            geom_w: VTX_P22_WIN1_W - 4,
            geom_h: VTX_P22_WIN1_H - 4,
            opaque_flags: PRESENT_FLAG_OPAQUE,
            request: 0,
        }
    } else {
        PresentV2 {
            version: WM_V2_VERSION,
            local_win_id,
            host_token,
            commit_seq,
            pixels_gva,
            pixel_format: PixelFormatV2::Argb8888Premul as u32,
            stride_bytes: VTX_P22_WIN2_W * 4,
            raster_w: VTX_P22_WIN2_W,
            raster_h: VTX_P22_WIN2_H,
            logical_buffer_w: VTX_P22_WIN2_W,
            logical_buffer_h: VTX_P22_WIN2_H,
            geom_x: 0,
            geom_y: 0,
            geom_w: VTX_P22_WIN2_W,
            geom_h: VTX_P22_WIN2_H,
            opaque_flags: 0,
            request: 0,
        }
    }
}

/// Builds the default `CMD_SPAWN` [`ZygoteCommand`] delivered to App Child A via `HC_ZYGOTE_RECV`.
pub fn build_p22_spawn_command() -> ZygoteCommand {
    ZygoteCommand::Spawn {
        app_id: VTX_P22_APP_ID,
        surface_id: 1,
        flags: crate::zygote::SPAWN_FLAG_WAYLAND | crate::zygote::SPAWN_FLAG_VENUS,
        mem_limit_mib: 128,
        program: String::from("cranos-venus-studio"),
        home_subpath: String::from("studio"),
        mounts_csv: String::new(),
        open_file: String::new(),
        wine_exe: String::new(),
        wine_workdir: String::new(),
        wine_args: String::new(),
    }
}

// ============================================================================
// Part 3: Multi-Generation Lineage & `CRNVTX22` Snapshot Codec
// ============================================================================

/// Multi-generation snapshot lineage metadata carried inside every `CRNVTX22` snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtxLineageRecord {
    /// Snapshot generation (`0` = Base, `1` = App Child A, `2` = Grandchild).
    pub generation: u32,
    /// SHA-256 of the parent generation's `CRNVTXL2` bundle (`[0; 32]` for Gen-0 Base).
    pub parent_sha256: [u8; 32],
}

/// Combined Phase 22 Venus 3D GPU + Zygote/V2 Multi-Window Bridge + Lineage snapshot (`CRNVTX22`),
/// stored inside `VtxLinuxZygoteMeta::virtio_modern_blob` of Gen-0 and Gen-1 `CRNVTXL2` bundles.
#[derive(Clone, Debug)]
pub struct VtxPhase22DeviceSnapshot {
    pub lineage: VtxLineageRecord,
    pub venus_gpu: VtxVirtioPciVenusGpu,
    pub bridge: VtxZygoteV2Bridge,
}

impl VtxPhase22DeviceSnapshot {
    /// Serializes `self` into an IEEE CRC32-authenticated `CRNVTX22` byte blob.
    pub fn encode(&self) -> Vec<u8> {
        let mut w = BinWriter::with_capacity(2048);
        w.put_raw(&CRNVTX22_MAGIC);
        w.put_u32(CRNVTX22_VERSION);
        w.put_u32(self.lineage.generation);
        w.put_raw(&self.lineage.parent_sha256);
        self.venus_gpu.encode(&mut w);
        self.bridge.encode(&mut w);
        let mut out = w.into_vec();
        let crc = crc32_ieee(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    /// Authenticates and decodes a `CRNVTX22` byte blob fail-closed.
    pub fn decode(bytes: &[u8]) -> Result<Self, VtxVirtioModernError> {
        verify_crnvtx22_noalloc(bytes)?;
        let body = &bytes[12..bytes.len() - 4];
        let mut r = BinReader::new(body);
        let generation = r
            .take_u32()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("p22 gen"))?;
        if generation > 8 {
            return Err(VtxVirtioModernError::InvalidPayload("p22 gen cap"));
        }
        let psha_slice = r
            .take_slice(32)
            .map_err(|_| VtxVirtioModernError::InvalidPayload("p22 psha"))?;
        let mut parent_sha256 = [0u8; 32];
        parent_sha256.copy_from_slice(psha_slice);
        if generation == 0 && parent_sha256 != [0u8; 32] {
            return Err(VtxVirtioModernError::InvalidPayload("p22 gen0 psha"));
        }
        if generation > 0 && parent_sha256 == [0u8; 32] {
            return Err(VtxVirtioModernError::InvalidPayload("p22 child psha0"));
        }
        let venus_gpu = VtxVirtioPciVenusGpu::decode(&mut r)?;
        let bridge = VtxZygoteV2Bridge::decode(&mut r)?;
        if r.remaining() != 0 {
            return Err(VtxVirtioModernError::InvalidPayload("p22 trailing"));
        }
        Ok(Self {
            lineage: VtxLineageRecord {
                generation,
                parent_sha256,
            },
            venus_gpu,
            bridge,
        })
    }
}

/// Zero-allocation header, version, and IEEE CRC32 verifier for `CRNVTX22` snapshots.
pub fn verify_crnvtx22_noalloc(bytes: &[u8]) -> Result<(), VtxVirtioModernError> {
    if bytes.len() < 52 {
        return Err(VtxVirtioModernError::BufferTooShort);
    }
    if bytes[0..8] != CRNVTX22_MAGIC {
        return Err(VtxVirtioModernError::BadMagic);
    }
    let ver = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    if ver != CRNVTX22_VERSION {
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

// ============================================================================
// Part 4: Embedded 64-bit Guest Code Generator (Real Linux `/init` + Fallback)
// ============================================================================

// Shared x86-64 machine-code body implementing all 3 generations (`Gen 0 Base -> Gen 1 App Child A
// -> Gen 2 Grandchildren A1 || A2`) using real CranOS `HC_ZYGOTE_*`, `HC_WINDOW_*_V2`, and
// `VTX_P22_VMCALL_*` hypercalls with Rust-encoded `WindowMetaV2` & `PresentV2` templates.
fn emit_p22_common_guest_body(
    c: &mut Vec<u8>,
    patches: &mut Vec<(usize, usize, usize)>,
    base_label: usize,
) {
    let emit_lea = |c: &mut Vec<u8>,
                    patches: &mut Vec<(usize, usize, usize)>,
                    reg_op: [u8; 3],
                    label: usize| {
        c.extend_from_slice(&reg_op);
        let disp_off = c.len();
        c.extend_from_slice(&0i32.to_le_bytes());
        patches.push((disp_off, c.len(), label));
    };
    const LEA_RDI: [u8; 3] = [0x48, 0x8D, 0x3D];
    const LEA_RSI: [u8; 3] = [0x48, 0x8D, 0x35];
    const LEA_RAX: [u8; 3] = [0x48, 0x8D, 0x05];
    // Labels starting at base_label:
    // +0: win1 WindowMetaV2 (200 B)
    // +1: win2 WindowMetaV2 (200 B)
    // +2: win1 PresentV2 template (80 B)
    // +3: win2 PresentV2 template (80 B)
    // +4: EVT_SPAWNED ZYG1 frame (24 B)

    let l_win1_meta = base_label;
    let l_win2_meta = base_label + 1;
    let l_win1_pres = base_label + 2;
    let l_win2_pres = base_label + 3;
    let l_evt_spawn = base_label + 4;

    // Zero [rbx + 0x38] (verdict bitmask) and [rbx + 0x08] (workspace magic).
    c.extend_from_slice(&[0x48, 0xC7, 0x43, 0x38, 0, 0, 0, 0]);
    c.extend_from_slice(&[0x48, 0xC7, 0x43, 0x08, 0, 0, 0, 0]);

    // 1. HC_ZYGOTE_HELLO(caps, ver=1) -> verify rax == ZYGOTE_MAGIC -> bit 0
    let caps = CAP_WAYLAND | CAP_VENUS | CAP_VFS | CAP_NET | CAP_CGROUP2;
    c.push(0xBF);
    c.extend_from_slice(&caps.to_le_bytes()); // mov edi, caps
    c.extend_from_slice(&[0xBE, 1, 0, 0, 0]); // mov esi, 1
    c.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx
    c.extend_from_slice(&[0x48, 0xB8]);
    c.extend_from_slice(&HC_ZYGOTE_HELLO.to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]); // vmcall
    c.push(0x3D);
    c.extend_from_slice(&ZYGOTE_MAGIC.to_le_bytes()); // cmp eax, ZYGOTE_MAGIC
    c.extend_from_slice(&[0x75, 0x05]); // jne +5
    c.extend_from_slice(&[0x48, 0x83, 0x4B, 0x38, 0x01]); // or qword ptr [rbx+0x38], 1

    // 2. HC_WINDOW_META_V2(WM_V2_PROBE_RBX, WM_V2_PROBE_RCX) -> verify rax == WM_V2_MAGIC -> bit 1
    c.extend_from_slice(&[0x48, 0xBF]);
    c.extend_from_slice(&WM_V2_PROBE_RBX.to_le_bytes());
    c.extend_from_slice(&[0xBE, 1, 0, 0, 0]);
    c.extend_from_slice(&[0x31, 0xD2]);
    c.extend_from_slice(&[0x48, 0xB8]);
    c.extend_from_slice(&HC_WINDOW_META_V2.to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);
    c.push(0x3D);
    c.extend_from_slice(&(WM_V2_MAGIC as u32).to_le_bytes());
    c.extend_from_slice(&[0x75, 0x05]);
    c.extend_from_slice(&[0x48, 0x83, 0x4B, 0x38, 0x02]); // or qword ptr [rbx+0x38], 2

    // 3. VTX_P22_VMCALL_CHECKPOINT_GEN0(rbx, GEN0_SENTINEL, (r13 << 32) | r12)
    c.extend_from_slice(&[0x48, 0x89, 0xDF]); // mov rdi, rbx
    c.extend_from_slice(&[0x48, 0xBE]);
    c.extend_from_slice(&VTX_P22_GEN0_SENTINEL.to_le_bytes());
    c.extend_from_slice(&[0x4C, 0x89, 0xEA]); // mov rdx, r13
    c.extend_from_slice(&[0x48, 0xC1, 0xE2, 32]); // shl rdx, 32
    c.extend_from_slice(&[0x44, 0x89, 0xE0]); // mov eax, r12d
    c.extend_from_slice(&[0x48, 0x09, 0xC2]); // or rdx, rax
    c.push(0xB8);
    c.extend_from_slice(&(VTX_P22_VMCALL_CHECKPOINT_GEN0 as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);

    // === GEN 1 RESUME: APP CHILD A (RAX = VTX_P22_CHILD_A_ID) ===
    // Mutate [rbx] = GEN1_SENTINEL and [rbx+8] = CHILD_A_WORKSPACE_MAGIC.
    c.extend_from_slice(&[0x48, 0xB8]);
    c.extend_from_slice(&VTX_P22_GEN1_SENTINEL.to_le_bytes());
    c.extend_from_slice(&[0x48, 0x89, 0x03]);
    c.extend_from_slice(&[0x48, 0xB8]);
    c.extend_from_slice(&VTX_P22_CHILD_A_WORKSPACE_MAGIC.to_le_bytes());
    c.extend_from_slice(&[0x48, 0x89, 0x43, 0x08]);

    // 4. HC_ZYGOTE_RECV(rbx + 0x500, 512) -> verify rax >= 24 && magic == ZYG1 && op == CMD_SPAWN -> bit 2
    c.extend_from_slice(&[0x48, 0x8D, 0xBB, 0x00, 0x05, 0x00, 0x00]); // lea rdi, [rbx+0x500]
    c.extend_from_slice(&[0xBE, 0x00, 0x02, 0x00, 0x00]); // mov esi, 512
    c.extend_from_slice(&[0x31, 0xD2]);
    c.extend_from_slice(&[0x48, 0xB8]);
    c.extend_from_slice(&HC_ZYGOTE_RECV.to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);
    let mut skip_bit2 = Vec::new();
    c.extend_from_slice(&[0x48, 0x83, 0xF8, 24, 0x0F, 0x82]); // cmp rax,24; jb
    skip_bit2.push(c.len());
    c.extend_from_slice(&0i32.to_le_bytes());
    c.extend_from_slice(&[0x8B, 0x83, 0x00, 0x05, 0x00, 0x00, 0x3D]); // mov eax,[rbx+0x500]; cmp eax,ZYG1
    c.extend_from_slice(&ZYGOTE_MAGIC.to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x85]); // jne
    skip_bit2.push(c.len());
    c.extend_from_slice(&0i32.to_le_bytes());
    c.extend_from_slice(&[
        0x66,
        0x83,
        0xBB,
        0x04,
        0x05,
        0x00,
        0x00,
        CMD_SPAWN as u8,
        0x0F,
        0x85,
    ]);
    skip_bit2.push(c.len());
    c.extend_from_slice(&0i32.to_le_bytes());
    c.extend_from_slice(&[0x48, 0x83, 0x4B, 0x38, 0x04]); // or qword [rbx+0x38], 4 (bit 2)
    let after_bit2 = c.len();
    for j in skip_bit2 {
        let rel = ((after_bit2 as isize) - ((j + 4) as isize)) as i32;
        c[j..j + 4].copy_from_slice(&rel.to_le_bytes());
    }

    // 5. HC_ZYGOTE_EVENT(evt_spawn_va, 24) -> verify rax == 1 -> bit 3
    emit_lea(c, patches, LEA_RDI, l_evt_spawn);
    c.extend_from_slice(&[0xBE, ZYGOTE_HEADER_BYTES as u8, 0, 0, 0]);
    c.extend_from_slice(&[0x31, 0xD2]);
    c.extend_from_slice(&[0x48, 0xB8]);
    c.extend_from_slice(&HC_ZYGOTE_EVENT.to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);
    c.extend_from_slice(&[0x48, 0x83, 0xF8, 1, 0x75, 5]);
    c.extend_from_slice(&[0x48, 0x83, 0x4B, 0x38, 0x08]); // bit 3

    // 6. Map win1 & win2 via HC_WINDOW_META_V2 -> store tokens at [rbx+0x10], [rbx+0x18] -> bit 4
    emit_lea(c, patches, LEA_RDI, l_win1_meta);
    c.push(0xBE);
    c.extend_from_slice(&(WindowMetaV2::WIRE_BYTES as u32).to_le_bytes());
    c.extend_from_slice(&[0x31, 0xD2]);
    c.extend_from_slice(&[0x48, 0xB8]);
    c.extend_from_slice(&HC_WINDOW_META_V2.to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);
    c.extend_from_slice(&[0x48, 0x89, 0x43, 0x10]); // [rbx+0x10] = tok1

    emit_lea(c, patches, LEA_RDI, l_win2_meta);
    c.push(0xBE);
    c.extend_from_slice(&(WindowMetaV2::WIRE_BYTES as u32).to_le_bytes());
    c.extend_from_slice(&[0x31, 0xD2]);
    c.extend_from_slice(&[0x48, 0xB8]);
    c.extend_from_slice(&HC_WINDOW_META_V2.to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);
    c.extend_from_slice(&[0x48, 0x89, 0x43, 0x18]); // [rbx+0x18] = tok2

    let mut skip_bit4 = Vec::new();
    c.extend_from_slice(&[0x48, 0x83, 0x7B, 0x10, 0, 0x0F, 0x84]); // cmp qword [rbx+0x10],0; je
    skip_bit4.push(c.len());
    c.extend_from_slice(&0i32.to_le_bytes());
    c.extend_from_slice(&[0x48, 0x83, 0x7B, 0x18, 0, 0x0F, 0x84]); // cmp qword [rbx+0x18],0; je
    skip_bit4.push(c.len());
    c.extend_from_slice(&0i32.to_le_bytes());
    c.extend_from_slice(&[0x48, 0x83, 0x4B, 0x38, 0x10]); // bit 4
    let after_bit4 = c.len();
    for j in skip_bit4 {
        let rel = ((after_bit4 as isize) - ((j + 4) as isize)) as i32;
        c[j..j + 4].copy_from_slice(&rel.to_le_bytes());
    }

    // Helper: fill win1/win2 buffers and submit HC_WINDOW_PRESENT_V2(commit_seq).
    let emit_present_pair = |c: &mut Vec<u8>,
                             patches: &mut Vec<(usize, usize, usize)>,
                             win1_color: u32,
                             win2_color: u32,
                             commit_seq: u32| {
        // Fill win1: [rbx+0x1000], 512 dwords = win1_color
        c.push(0xFC); // cld
        c.extend_from_slice(&[0x48, 0x8D, 0xBB, 0x00, 0x10, 0x00, 0x00]); // lea rdi,[rbx+0x1000]
        c.push(0xB8);
        c.extend_from_slice(&win1_color.to_le_bytes());
        c.push(0xB9);
        c.extend_from_slice(&(VTX_P22_WIN1_W * VTX_P22_WIN1_H).to_le_bytes());
        c.extend_from_slice(&[0xF3, 0xAB]); // rep stosd

        // Copy 80-byte win1 PresentV2 template to [rbx+0x400] (10 qwords via rep movsq)
        emit_lea(c, patches, LEA_RSI, l_win1_pres);
        c.extend_from_slice(&[0x48, 0x8D, 0xBB, 0x00, 0x04, 0x00, 0x00]); // lea rdi,[rbx+0x400]
        c.extend_from_slice(&[0xB9, 10, 0, 0, 0, 0xF3, 0x48, 0xA5]); // mov ecx,10; rep movsq
        // Patch host_token=[rbx+0x10], commit_seq, pixels_gva=rbx+0x1000
        c.extend_from_slice(&[0x48, 0x8B, 0x43, 0x10]); // mov rax,[rbx+0x10]
        c.extend_from_slice(&[0x48, 0x89, 0x83, 0x08, 0x04, 0x00, 0x00]); // [rbx+0x408]=tok1
        c.extend_from_slice(&[0x48, 0xC7, 0x83, 0x10, 0x04, 0x00, 0x00]);
        c.extend_from_slice(&commit_seq.to_le_bytes());
        c.extend_from_slice(&[0x48, 0x8D, 0x83, 0x00, 0x10, 0x00, 0x00]); // lea rax,[rbx+0x1000]
        c.extend_from_slice(&[0x48, 0x89, 0x83, 0x18, 0x04, 0x00, 0x00]); // [rbx+0x418]=pixels_gva
        c.extend_from_slice(&[0x48, 0x8D, 0xBB, 0x00, 0x04, 0x00, 0x00]); // lea rdi,[rbx+0x400]
        c.push(0xBE);
        c.extend_from_slice(&(PresentV2::WIRE_BYTES as u32).to_le_bytes());
        c.extend_from_slice(&[0x31, 0xD2, 0x48, 0xB8]);
        c.extend_from_slice(&HC_WINDOW_PRESENT_V2.to_le_bytes());
        c.extend_from_slice(&[0x0F, 0x01, 0xC1]);

        // Fill win2: [rbx+0x1800], 256 dwords = win2_color
        c.extend_from_slice(&[0x48, 0x8D, 0xBB, 0x00, 0x18, 0x00, 0x00]);
        c.push(0xB8);
        c.extend_from_slice(&win2_color.to_le_bytes());
        c.push(0xB9);
        c.extend_from_slice(&(VTX_P22_WIN2_W * VTX_P22_WIN2_H).to_le_bytes());
        c.extend_from_slice(&[0xF3, 0xAB]);

        // Copy 80-byte win2 PresentV2 template to [rbx+0x400]
        emit_lea(c, patches, LEA_RSI, l_win2_pres);
        c.extend_from_slice(&[0x48, 0x8D, 0xBB, 0x00, 0x04, 0x00, 0x00]);
        c.extend_from_slice(&[0xB9, 10, 0, 0, 0, 0xF3, 0x48, 0xA5]);
        c.extend_from_slice(&[0x48, 0x8B, 0x43, 0x18]); // mov rax,[rbx+0x18]
        c.extend_from_slice(&[0x48, 0x89, 0x83, 0x08, 0x04, 0x00, 0x00]); // [rbx+0x408]=tok2
        c.extend_from_slice(&[0x48, 0xC7, 0x83, 0x10, 0x04, 0x00, 0x00]);
        c.extend_from_slice(&commit_seq.to_le_bytes());
        c.extend_from_slice(&[0x48, 0x8D, 0x83, 0x00, 0x18, 0x00, 0x00]); // lea rax,[rbx+0x1800]
        c.extend_from_slice(&[0x48, 0x89, 0x83, 0x18, 0x04, 0x00, 0x00]);
        c.extend_from_slice(&[0x48, 0x8D, 0xBB, 0x00, 0x04, 0x00, 0x00]);
        c.push(0xBE);
        c.extend_from_slice(&(PresentV2::WIRE_BYTES as u32).to_le_bytes());
        c.extend_from_slice(&[0x31, 0xD2, 0x48, 0xB8]);
        c.extend_from_slice(&HC_WINDOW_PRESENT_V2.to_le_bytes());
        c.extend_from_slice(&[0x0F, 0x01, 0xC1]);
    };

    // 7. Child A presents win1 & win2 (commit_seq = 1).
    emit_present_pair(
        c,
        patches,
        VTX_P22_CHILD_A_WIN1_COLOR,
        VTX_P22_CHILD_A_WIN2_COLOR,
        1,
    );

    // 8. Child A polls targeted input for win1 then win2 via HC_WINDOW_POLL_V2 -> bit 5.
    let mut skip_bit5 = Vec::new();
    c.extend_from_slice(&[0x31, 0xFF, 0x31, 0xF6, 0x31, 0xD2, 0x48, 0xB8]);
    c.extend_from_slice(&HC_WINDOW_POLL_V2.to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);
    c.extend_from_slice(&[0x48, 0x89, 0x43, 0x20]); // [rbx+0x20] = poll1 rax
    c.extend_from_slice(&[0x48, 0x83, 0xFA, 1, 0x0F, 0x85]); // cmp rdx, 1; jne
    skip_bit5.push(c.len());
    c.extend_from_slice(&0i32.to_le_bytes());
    c.extend_from_slice(&[0x4C, 0x39, 0x43, 0x10, 0x0F, 0x85]); // cmp [rbx+0x10], r8; jne
    skip_bit5.push(c.len());
    c.extend_from_slice(&0i32.to_le_bytes());

    c.extend_from_slice(&[0x31, 0xFF, 0x31, 0xF6, 0x31, 0xD2, 0x48, 0xB8]);
    c.extend_from_slice(&HC_WINDOW_POLL_V2.to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);
    c.extend_from_slice(&[0x48, 0x89, 0x43, 0x28]); // [rbx+0x28] = poll2 rax
    c.extend_from_slice(&[0x48, 0x83, 0xFA, 2, 0x0F, 0x85]); // cmp rdx, 2; jne
    skip_bit5.push(c.len());
    c.extend_from_slice(&0i32.to_le_bytes());
    c.extend_from_slice(&[0x4C, 0x39, 0x43, 0x18, 0x0F, 0x85]); // cmp [rbx+0x18], r8; jne
    skip_bit5.push(c.len());
    c.extend_from_slice(&0i32.to_le_bytes());
    c.extend_from_slice(&[0x48, 0x83, 0x4B, 0x38, 0x20]); // bit 5
    let after_bit5 = c.len();
    for j in skip_bit5 {
        let rel = ((after_bit5 as isize) - ((j + 4) as isize)) as i32;
        c[j..j + 4].copy_from_slice(&rel.to_le_bytes());
    }

    // 9. Child A invokes VTX_P22_VMCALL_VENUS_3D(ctx=1, fence=1, tag=0xA100_0001) -> bit 6.
    c.extend_from_slice(&[0xBF, 1, 0, 0, 0, 0xBE, 1, 0, 0, 0]);
    c.push(0xBA);
    c.extend_from_slice(&0xA100_0001u32.to_le_bytes());
    c.push(0xB8);
    c.extend_from_slice(&(VTX_P22_VMCALL_VENUS_3D as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);
    c.extend_from_slice(&[0x48, 0x83, 0xF8, 1, 0x75, 5]);
    c.extend_from_slice(&[0x48, 0x83, 0x4B, 0x38, 0x40]); // bit 6

    // 10. VTX_P22_VMCALL_CHECKPOINT_GEN1(rbx, GEN1_SENTINEL, [rbx+0x38])
    c.extend_from_slice(&[0x48, 0x89, 0xDF]);
    c.extend_from_slice(&[0x48, 0xBE]);
    c.extend_from_slice(&VTX_P22_GEN1_SENTINEL.to_le_bytes());
    c.extend_from_slice(&[0x48, 0x8B, 0x53, 0x38]); // mov rdx, [rbx+0x38]
    c.push(0xB8);
    c.extend_from_slice(&(VTX_P22_VMCALL_CHECKPOINT_GEN1 as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);

    // === GEN 2 RESUME: GRANDCHILDREN A1 (RAX=1) || A2 (RAX=2) ===
    c.extend_from_slice(&[0x49, 0x89, 0xC7]); // mov r15, rax (gc_id)

    // Verify inherited Child A sentinel + workspace magic + non-zero host_tokens -> bit 7 (0x80)
    let mut skip_bit7 = Vec::new();
    c.extend_from_slice(&[0x48, 0xB8]);
    c.extend_from_slice(&VTX_P22_GEN1_SENTINEL.to_le_bytes());
    c.extend_from_slice(&[0x48, 0x39, 0x03, 0x0F, 0x85]); // cmp [rbx], rax; jne
    skip_bit7.push(c.len());
    c.extend_from_slice(&0i32.to_le_bytes());
    c.extend_from_slice(&[0x48, 0xB8]);
    c.extend_from_slice(&VTX_P22_CHILD_A_WORKSPACE_MAGIC.to_le_bytes());
    c.extend_from_slice(&[0x48, 0x39, 0x43, 0x08, 0x0F, 0x85]); // cmp [rbx+8], rax; jne
    skip_bit7.push(c.len());
    c.extend_from_slice(&0i32.to_le_bytes());
    c.extend_from_slice(&[0x48, 0x83, 0x7B, 0x10, 0, 0x0F, 0x84]);
    skip_bit7.push(c.len());
    c.extend_from_slice(&0i32.to_le_bytes());
    c.extend_from_slice(&[0x48, 0x83, 0x7B, 0x18, 0, 0x0F, 0x84]);
    skip_bit7.push(c.len());
    c.extend_from_slice(&0i32.to_le_bytes());
    c.extend_from_slice(&[0x48, 0x81, 0x4B, 0x38, 0x80, 0x00, 0x00, 0x00]); // bit 7
    let after_bit7 = c.len();
    for j in skip_bit7 {
        let rel = ((after_bit7 as isize) - ((j + 4) as isize)) as i32;
        c[j..j + 4].copy_from_slice(&rel.to_le_bytes());
    }

    // Mutate [rbx] ^= gc_id * VTX_P22_GEN2_MULT; r14 = [rbx].
    c.extend_from_slice(&[0x4C, 0x89, 0xF8]); // mov rax, r15
    c.extend_from_slice(&[0x48, 0x69, 0xC0]);
    c.extend_from_slice(&(VTX_P22_GEN2_MULT as u32).to_le_bytes());
    c.extend_from_slice(&[0x48, 0x31, 0x03]); // xor [rbx], rax
    c.extend_from_slice(&[0x4C, 0x8B, 0x33]); // mov r14, [rbx]

    // Branch on gc_id == 1 for distinct win1 & win2 frames (commit_seq = 2).
    c.extend_from_slice(&[0x49, 0x83, 0xFF, 1, 0x0F, 0x85]); // cmp r15, 1; jne gc_a2
    let jne_a2 = c.len();
    c.extend_from_slice(&0i32.to_le_bytes());

    emit_present_pair(c, patches, VTX_P22_A1_WIN1_COLOR, VTX_P22_A1_WIN2_COLOR, 2);
    c.push(0xE9); // jmp gc_after_present
    let jmp_after_p = c.len();
    c.extend_from_slice(&0i32.to_le_bytes());

    let a2_start = c.len();
    c[jne_a2..jne_a2 + 4]
        .copy_from_slice(&(((a2_start as isize) - ((jne_a2 + 4) as isize)) as i32).to_le_bytes());
    emit_present_pair(c, patches, VTX_P22_A2_WIN1_COLOR, VTX_P22_A2_WIN2_COLOR, 2);

    let after_p = c.len();
    c[jmp_after_p..jmp_after_p + 4].copy_from_slice(
        &(((after_p as isize) - ((jmp_after_p + 4) as isize)) as i32).to_le_bytes(),
    );

    // Grandchild targeted POLL_V2 on win1 -> bit 8 (0x100)
    let mut skip_bit8 = Vec::new();
    c.extend_from_slice(&[0x31, 0xFF, 0x31, 0xF6, 0x31, 0xD2, 0x48, 0xB8]);
    c.extend_from_slice(&HC_WINDOW_POLL_V2.to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);
    c.extend_from_slice(&[0x48, 0x89, 0x43, 0x30]); // [rbx+0x30] = gc poll rax
    c.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x84]); // test rax,rax; je
    skip_bit8.push(c.len());
    c.extend_from_slice(&0i32.to_le_bytes());
    c.extend_from_slice(&[0x48, 0x83, 0xFA, 1, 0x0F, 0x85]); // cmp rdx,1; jne
    skip_bit8.push(c.len());
    c.extend_from_slice(&0i32.to_le_bytes());
    c.extend_from_slice(&[0x4C, 0x39, 0x43, 0x10, 0x0F, 0x85]); // cmp [rbx+0x10], r8; jne
    skip_bit8.push(c.len());
    c.extend_from_slice(&0i32.to_le_bytes());
    c.extend_from_slice(&[0x48, 0x81, 0x4B, 0x38, 0x00, 0x01, 0x00, 0x00]); // bit 8
    let after_bit8 = c.len();
    for j in skip_bit8 {
        let rel = ((after_bit8 as isize) - ((j + 4) as isize)) as i32;
        c[j..j + 4].copy_from_slice(&rel.to_le_bytes());
    }

    // Grandchild Venus 3D submit: ctx=1, fence = gc_id + 1 (A1->2, A2->3), tag = 0xA200_0000 | (gc_id<<8)
    c.extend_from_slice(&[0xBF, 1, 0, 0, 0]); // mov edi, 1
    c.extend_from_slice(&[0x49, 0x8D, 0x77, 0x01]); // lea rsi, [r15 + 1]
    c.extend_from_slice(&[0x4C, 0x89, 0xFA, 0x48, 0xC1, 0xE2, 8]); // mov rdx, r15; shl rdx, 8
    c.extend_from_slice(&[0x48, 0x81, 0xCA]);
    c.extend_from_slice(&0x2200_0000u32.to_le_bytes()); // or rdx, 0x2200_0000
    c.push(0xB8);
    c.extend_from_slice(&(VTX_P22_VMCALL_VENUS_3D as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);
    c.extend_from_slice(&[0x48, 0x39, 0xF0, 0x75, 8]); // cmp rax, rsi; jne +8
    c.extend_from_slice(&[0x48, 0x81, 0x4B, 0x38, 0x00, 0x02, 0x00, 0x00]); // bit 9

    // GEN2_DONE(rdi=gc_id, rsi=mutated_sentinel, rdx=[rbx+0x38])
    c.extend_from_slice(&[0x4C, 0x89, 0xFF, 0x4C, 0x89, 0xF6, 0x48, 0x8B, 0x53, 0x38]);
    c.push(0xB8);
    c.extend_from_slice(&(VTX_P22_VMCALL_GEN2_DONE as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1, 0xEB, 0xFE]);

    let _ = LEA_RAX;
}

struct P22RodataBlobs {
    win1_meta: [u8; 200],
    win2_meta: [u8; 200],
    win1_pres: [u8; 80],
    win2_pres: [u8; 80],
    evt_spawn: [u8; 24],
}

fn build_p22_rodata_blobs() -> P22RodataBlobs {
    let win1_meta = build_p22_window_meta(
        VTX_P22_WIN1_LOCAL_ID,
        0,
        0,
        META_FLAG_RESIZABLE,
        "Venus Canvas",
        "studio.canvas",
    )
    .to_bytes();
    let win2_meta = build_p22_window_meta(
        VTX_P22_WIN2_LOCAL_ID,
        VTX_P22_WIN1_LOCAL_ID,
        1,
        META_FLAG_HAS_FRAME,
        "Shader Inspector",
        "studio.inspector",
    )
    .to_bytes();
    let win1_pres =
        build_p22_present_template(VTX_P22_WIN1_LOCAL_ID, 1, 1, 0x1000, true).to_bytes();
    let win2_pres =
        build_p22_present_template(VTX_P22_WIN2_LOCAL_ID, 2, 1, 0x1800, false).to_bytes();
    let mut evt_spawn = [0u8; ZYGOTE_HEADER_BYTES];
    evt_spawn[0..4].copy_from_slice(&ZYGOTE_MAGIC.to_le_bytes());
    evt_spawn[4..6].copy_from_slice(&EVT_SPAWNED.to_le_bytes());
    evt_spawn[6..8].copy_from_slice(&0u16.to_le_bytes());
    evt_spawn[8..12].copy_from_slice(&VTX_P22_APP_ID.to_le_bytes());
    evt_spawn[12..16].copy_from_slice(&42u32.to_le_bytes()); // spawn_us
    evt_spawn[16..24].copy_from_slice(&u64::from(VTX_P22_APP_PID).to_le_bytes());
    P22RodataBlobs {
        win1_meta,
        win2_meta,
        win1_pres,
        win2_pres,
        evt_spawn,
    }
}

/// Builds the static 64-bit Ring-3 Linux `/init` ELF executed inside real 2-vCPU Linux 6.18.65
/// for Phase 22 (3-generation `Base -> App Child A -> Grandchildren A1 || A2` + authentic
/// `HC_ZYGOTE_*`, `HC_WINDOW_*_V2`, and `VTX_P22_VMCALL_VENUS_3D`).
pub fn build_vtx_venus_v2_init_elf() -> Vec<u8> {
    const BASE_VADDR: u64 = 0x0040_0000;
    const ELF_HDR_LEN: usize = 64;
    const PHDR_LEN: usize = 56;
    const PHDR_COUNT: usize = 2;
    const CODE_OFF: usize = ELF_HDR_LEN + PHDR_COUNT * PHDR_LEN;

    let sys_blobs: [&[u8]; 6] = [
        b"/proc\0",                          // 0
        b"proc\0",                           // 1
        b"/proc/version\0",                  // 2
        b"/sys\0",                           // 3
        b"sysfs\0",                          // 4
        b"/sys/devices/system/cpu/online\0", // 5
    ];
    let P22RodataBlobs {
        win1_meta,
        win2_meta,
        win1_pres,
        win2_pres,
        evt_spawn,
    } = build_p22_rodata_blobs();

    let mut c: Vec<u8> = Vec::with_capacity(2048);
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

    // mov rbx, VTX_P22_RW_BASE_VA; pre-fault stack, Page 0, and Page 1 (win1 + win2 framebuffers!).
    c.extend_from_slice(&[0x48, 0xBB]);
    c.extend_from_slice(&VTX_P22_RW_BASE_VA.to_le_bytes());
    c.extend_from_slice(&[0x50, 0x58]); // push rax; pop rax
    c.extend_from_slice(&[0x48, 0xB8]);
    c.extend_from_slice(&VTX_P22_GEN0_SENTINEL.to_le_bytes());
    c.extend_from_slice(&[0x48, 0x89, 0x03]); // Page 0 pre-fault + GEN0_SENTINEL
    c.extend_from_slice(&[0x48, 0xC7, 0x83, 0x00, 0x10, 0x00, 0x00, 0, 0, 0, 0]); // Page 1 pre-fault!

    // Mount /proc + read /proc/version -> r12
    c.extend_from_slice(&[0xB8, 83, 0, 0, 0]);
    emit_lea(&mut c, LEA_RDI, 0);
    c.extend_from_slice(&[0xBE, 0xED, 0x01, 0x00, 0x00, 0x0F, 0x05]);
    c.extend_from_slice(&[0xB8, 165, 0, 0, 0]);
    emit_lea(&mut c, LEA_RDI, 1);
    emit_lea(&mut c, LEA_RSI, 0);
    emit_lea(&mut c, LEA_RDX, 1);
    c.extend_from_slice(&[0x45, 0x31, 0xD2, 0x45, 0x31, 0xC0, 0x0F, 0x05]);

    c.extend_from_slice(&[
        0xB8, 0x01, 0x01, 0x00, 0x00, 0x48, 0xC7, 0xC7, 0x9C, 0xFF, 0xFF, 0xFF,
    ]);
    emit_lea(&mut c, LEA_RSI, 2);
    c.extend_from_slice(&[0x31, 0xD2, 0x45, 0x31, 0xD2, 0x0F, 0x05, 0x49, 0x89, 0xC7]);
    c.extend_from_slice(&[
        0x31, 0xC0, 0x4C, 0x89, 0xFF, 0x48, 0x8D, 0xB3, 0x00, 0x01, 0x00, 0x00,
    ]);
    c.extend_from_slice(&[0xBA, 96, 0, 0, 0, 0x0F, 0x05, 0x49, 0x89, 0xC4]);
    c.extend_from_slice(&[0xB8, 3, 0, 0, 0, 0x4C, 0x89, 0xFF, 0x0F, 0x05]);

    // Mount /sys + read /sys/devices/system/cpu/online -> r13
    c.extend_from_slice(&[0xB8, 83, 0, 0, 0]);
    emit_lea(&mut c, LEA_RDI, 3);
    c.extend_from_slice(&[0xBE, 0xED, 0x01, 0x00, 0x00, 0x0F, 0x05]);
    c.extend_from_slice(&[0xB8, 165, 0, 0, 0]);
    emit_lea(&mut c, LEA_RDI, 4);
    emit_lea(&mut c, LEA_RSI, 3);
    emit_lea(&mut c, LEA_RDX, 4);
    c.extend_from_slice(&[0x45, 0x31, 0xD2, 0x45, 0x31, 0xC0, 0x0F, 0x05]);

    c.extend_from_slice(&[
        0xB8, 0x01, 0x01, 0x00, 0x00, 0x48, 0xC7, 0xC7, 0x9C, 0xFF, 0xFF, 0xFF,
    ]);
    emit_lea(&mut c, LEA_RSI, 5);
    c.extend_from_slice(&[0x31, 0xD2, 0x45, 0x31, 0xD2, 0x0F, 0x05, 0x49, 0x89, 0xC7]);
    c.extend_from_slice(&[
        0x31, 0xC0, 0x4C, 0x89, 0xFF, 0x48, 0x8D, 0xB3, 0x80, 0x01, 0x00, 0x00,
    ]);
    c.extend_from_slice(&[0xBA, 16, 0, 0, 0, 0x0F, 0x05, 0x49, 0x89, 0xC5]);
    c.extend_from_slice(&[0xB8, 3, 0, 0, 0, 0x4C, 0x89, 0xFF, 0x0F, 0x05]);

    // Pin CPU 0 -> CPU 1 -> CPU 0 so Gen-0 checkpoint resumes cleanly on vCPU 0!
    let emit_pin = |c: &mut Vec<u8>, mask: u32, dst_off: u32| {
        c.extend_from_slice(&[0x48, 0xC7, 0x83, 0x00, 0x02, 0x00, 0x00]);
        c.extend_from_slice(&mask.to_le_bytes());
        c.extend_from_slice(&[0xB8, 203, 0, 0, 0, 0x31, 0xFF, 0xBE, 8, 0, 0, 0]);
        c.extend_from_slice(&[0x48, 0x8D, 0x93, 0x00, 0x02, 0x00, 0x00, 0x0F, 0x05]);
        c.extend_from_slice(&[0xC7, 0x83, 0x10, 0x02, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF]);
        c.extend_from_slice(&[
            0xB8, 0x35, 0x01, 0x00, 0x00, 0x48, 0x8D, 0xBB, 0x10, 0x02, 0x00, 0x00,
        ]);
        c.extend_from_slice(&[
            0x31, 0xF6, 0x31, 0xD2, 0x0F, 0x05, 0x8B, 0x83, 0x10, 0x02, 0x00, 0x00,
        ]);
        c.extend_from_slice(&[0x66, 0x89, 0x83]);
        c.extend_from_slice(&dst_off.to_le_bytes());
    };
    emit_pin(&mut c, 0x1, 0x220);
    emit_pin(&mut c, 0x2, 0x222);
    emit_pin(&mut c, 0x1, 0x224);

    // Emit shared 3-generation Zygote + V2 Multi-Window + Venus 3D body.
    emit_p22_common_guest_body(&mut c, &mut patches, 6);

    let mut label_offs = [0usize; 11];
    for (i, b) in sys_blobs.iter().enumerate() {
        label_offs[i] = c.len();
        c.extend_from_slice(b);
    }
    label_offs[6] = c.len();
    c.extend_from_slice(&win1_meta);
    label_offs[7] = c.len();
    c.extend_from_slice(&win2_meta);
    label_offs[8] = c.len();
    c.extend_from_slice(&win1_pres);
    label_offs[9] = c.len();
    c.extend_from_slice(&win2_pres);
    label_offs[10] = c.len();
    c.extend_from_slice(&evt_spawn);

    for (disp_off, next_ip, label) in patches {
        let rel = ((label_offs[label] as isize) - (next_ip as isize)) as i32;
        c[disp_off..disp_off + 4].copy_from_slice(&rel.to_le_bytes());
    }

    let total_len = (CODE_OFF + c.len()) as u64;
    let mut elf = Vec::with_capacity(total_len as usize);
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

    // PT_LOAD 0: RX code + templates
    elf.extend_from_slice(&1u32.to_le_bytes());
    elf.extend_from_slice(&5u32.to_le_bytes());
    elf.extend_from_slice(&0u64.to_le_bytes());
    elf.extend_from_slice(&BASE_VADDR.to_le_bytes());
    elf.extend_from_slice(&BASE_VADDR.to_le_bytes());
    elf.extend_from_slice(&total_len.to_le_bytes());
    elf.extend_from_slice(&total_len.to_le_bytes());
    elf.extend_from_slice(&PAGE_4K.to_le_bytes());

    // PT_LOAD 1: 8 KiB RW scratch (Page 0 control + Page 1 win1 & win2 framebuffers)
    elf.extend_from_slice(&1u32.to_le_bytes());
    elf.extend_from_slice(&6u32.to_le_bytes());
    elf.extend_from_slice(&0u64.to_le_bytes());
    elf.extend_from_slice(&VTX_P22_RW_BASE_VA.to_le_bytes());
    elf.extend_from_slice(&VTX_P22_RW_BASE_VA.to_le_bytes());
    elf.extend_from_slice(&0u64.to_le_bytes());
    elf.extend_from_slice(&(PAGE_4K * 2).to_le_bytes());
    elf.extend_from_slice(&PAGE_4K.to_le_bytes());

    elf.extend_from_slice(&c);
    elf
}

/// Builds the SVR4 `070701` newc CPIO initramfs containing the Phase 22 `/init` ELF.
pub fn build_vtx_venus_v2_initramfs() -> Vec<u8> {
    let elf = build_vtx_venus_v2_init_elf();
    build_vtx_initramfs_with_init(&elf)
}

const FB_PML4_GPA: u64 = 0x0001_0000;
const FB_PDPT_GPA: u64 = 0x0001_1000;
const FB_PD0_GPA: u64 = 0x0001_2000;
const FB_GDT_GPA: u64 = 0x0001_6000;
const FB_TSS_GPA: u64 = 0x0001_7000;
const FB_BOOT_PARAMS_GPA: u64 = 0x0002_0000;
const FB_CODE_GPA: u64 = 0x0003_0000;
const FB_STACK_GPA: u64 = 0x0004_0000;

/// Populates a 4 MiB fallback guest RAM executing the exact Phase 22 3-generation Zygote + V2 +
/// Venus 3D `VMCALL` flow when built without an embedded Linux `bzImage`.
pub fn populate_vtx_venus_v2_fallback_ram(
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

    wr_u64(ram, FB_PML4_GPA, FB_PDPT_GPA | 0x3);
    wr_u64(ram, FB_PDPT_GPA, FB_PD0_GPA | 0x3);
    for pde in 0..512u64 {
        wr_u64(ram, FB_PD0_GPA + pde * 8, (pde << 21) | 0x83);
    }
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

    let fb_ver = b"CranOS-Fallback-Linux-Protocol 0.0\n";
    let fb_onl = b"0\n";
    let wb = VTX_P22_FALLBACK_WORK_GPA as usize;
    ram[wb + 0x100..wb + 0x100 + fb_ver.len()].copy_from_slice(fb_ver);
    ram[wb + 0x180..wb + 0x180 + fb_onl.len()].copy_from_slice(fb_onl);

    let P22RodataBlobs {
        win1_meta,
        win2_meta,
        win1_pres,
        win2_pres,
        evt_spawn,
    } = build_p22_rodata_blobs();
    let mut c: Vec<u8> = Vec::with_capacity(1536);
    let mut patches: Vec<(usize, usize, usize)> = Vec::new();

    // mov rbx, VTX_P22_FALLBACK_WORK_GPA; [rbx] = GEN0_SENTINEL; r12 = ver_len; r13 = onl_len.
    c.extend_from_slice(&[0x48, 0xBB]);
    c.extend_from_slice(&VTX_P22_FALLBACK_WORK_GPA.to_le_bytes());
    c.extend_from_slice(&[0x48, 0xB8]);
    c.extend_from_slice(&VTX_P22_GEN0_SENTINEL.to_le_bytes());
    c.extend_from_slice(&[0x48, 0x89, 0x03]);
    c.extend_from_slice(&[0x41, 0xBC]);
    c.extend_from_slice(&(fb_ver.len() as u32).to_le_bytes());
    c.extend_from_slice(&[0x41, 0xBD]);
    c.extend_from_slice(&(fb_onl.len() as u32).to_le_bytes());

    emit_p22_common_guest_body(&mut c, &mut patches, 0);

    let mut label_offs = [0usize; 5];
    label_offs[0] = c.len();
    c.extend_from_slice(&win1_meta);
    label_offs[1] = c.len();
    c.extend_from_slice(&win2_meta);
    label_offs[2] = c.len();
    c.extend_from_slice(&win1_pres);
    label_offs[3] = c.len();
    c.extend_from_slice(&win2_pres);
    label_offs[4] = c.len();
    c.extend_from_slice(&evt_spawn);

    for (disp_off, next_ip, label) in patches {
        let rel = ((label_offs[label] as isize) - (next_ip as isize)) as i32;
        c[disp_off..disp_off + 4].copy_from_slice(&rel.to_le_bytes());
    }

    let start = FB_CODE_GPA as usize;
    if start + c.len() > FB_STACK_GPA as usize {
        return Err(VtxLinuxBootError::RamTooSmall);
    }
    ram[start..start + c.len()].copy_from_slice(&c);
    Ok(())
}

/// Builds the validated 64-bit VMCS guest state for the Phase 22 fallback guest.
pub fn vtx_venus_v2_fallback_guest_state(
    caps: &VmxCapabilities,
) -> Result<VmcsGuestState, VmcsValidationError> {
    VmcsGuestState::identity_long_mode_64(
        caps,
        FB_PML4_GPA,
        FB_GDT_GPA,
        FB_TSS_GPA,
        FB_CODE_GPA,
        FB_STACK_GPA - 16,
    )
}

// ============================================================================
// Part 5: Phase 22 Fail-Closed Summary Verifier
// ============================================================================

/// Complete fail-closed verdict summary for Intel VT-x Phase 22 (`POST /vm/vtx_venus_v2_nested_probe`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxVenusV2NestedSummary {
    pub real_linux_present: bool,
    pub zygote_hello_ok: bool,
    pub zygote_spawn_roundtrip_ok: bool,
    pub wmv2_probe_ok: bool,
    pub child_a_win_count: u32,
    pub child_a_win1_crc: u32,
    pub child_a_win2_crc: u32,
    pub child_a_targeted_input_ok: bool,
    pub child_a_venus_capset_ok: bool,
    pub child_a_venus_fence: u64,
    pub child_a_venus_crc: u32,
    pub child_a_venus_msix: u64,
    pub base_sha256: [u8; 32],
    pub child_a_sha256: [u8; 32],
    pub child_a_lineage_gen: u32,
    pub child_a_parent_sha_matches_base: bool,
    pub child_a_crnvtxl2_noalloc_ok: bool,
    pub child_a_crnvtx22_noalloc_ok: bool,
    pub arena_bytes_mid: u64,
    pub a1_ok: bool,
    pub a2_ok: bool,
    pub a1_host_apic: u32,
    pub a2_host_apic: u32,
    pub a1_vpid: u16,
    pub a2_vpid: u16,
    pub a1_eptp: u64,
    pub a2_eptp: u64,
    pub grandchildren_simultaneous: bool,
    pub a1_inherited_child_a: bool,
    pub a2_inherited_child_a: bool,
    pub a1_win1_crc: u32,
    pub a1_win2_crc: u32,
    pub a2_win1_crc: u32,
    pub a2_win2_crc: u32,
    pub a1_venus_fence: u64,
    pub a2_venus_fence: u64,
    pub a1_venus_crc: u32,
    pub a2_venus_crc: u32,
    pub a1_venus_msix: u64,
    pub a2_venus_msix: u64,
    pub base_snapshot_preserved: bool,
    pub child_a_snapshot_preserved: bool,
    pub arena_bytes_after: u64,
}

impl VtxVenusV2NestedSummary {
    /// Returns `true` ONLY when every Venus 3D, `VMCALL` Zygote/V2 multi-window, 3-generation
    /// lineage, concurrent grandchild isolation, preservation, and zero-leak invariant holds.
    pub fn passed(&self) -> bool {
        self.zygote_hello_ok
            && self.zygote_spawn_roundtrip_ok
            && self.wmv2_probe_ok
            && self.child_a_win_count >= 2
            && self.child_a_win1_crc != 0
            && self.child_a_win2_crc != 0
            && self.child_a_win1_crc != self.child_a_win2_crc
            && self.child_a_targeted_input_ok
            && self.child_a_venus_capset_ok
            && self.child_a_venus_fence == 1
            && self.child_a_venus_crc != 0
            && self.child_a_venus_msix >= 1
            && self.base_sha256 != [0u8; 32]
            && self.child_a_sha256 != [0u8; 32]
            && self.base_sha256 != self.child_a_sha256
            && self.child_a_lineage_gen == 1
            && self.child_a_parent_sha_matches_base
            && self.child_a_crnvtxl2_noalloc_ok
            && self.child_a_crnvtx22_noalloc_ok
            && self.arena_bytes_mid == 0
            && self.a1_ok
            && self.a2_ok
            && self.a1_host_apic != self.a2_host_apic
            && self.a1_vpid != 0
            && self.a2_vpid != 0
            && self.a1_vpid != self.a2_vpid
            && self.a1_eptp != 0
            && self.a2_eptp != 0
            && self.a1_eptp != self.a2_eptp
            && self.grandchildren_simultaneous
            && self.a1_inherited_child_a
            && self.a2_inherited_child_a
            && self.a1_win1_crc != 0
            && self.a1_win2_crc != 0
            && self.a2_win1_crc != 0
            && self.a2_win2_crc != 0
            && self.a1_win1_crc != self.a1_win2_crc
            && self.a2_win1_crc != self.a2_win2_crc
            && self.a1_win1_crc != self.a2_win1_crc
            && self.a1_win2_crc != self.a2_win2_crc
            && self.a1_win1_crc != self.child_a_win1_crc
            && self.a2_win1_crc != self.child_a_win1_crc
            && self.a1_venus_fence > self.child_a_venus_fence
            && self.a2_venus_fence > self.child_a_venus_fence
            && self.a1_venus_fence != self.a2_venus_fence
            && self.a1_venus_crc != 0
            && self.a2_venus_crc != 0
            && self.a1_venus_crc != self.a2_venus_crc
            && self.a1_venus_msix >= 1
            && self.a2_venus_msix >= 1
            && self.base_snapshot_preserved
            && self.child_a_snapshot_preserved
            && self.arena_bytes_after == 0
    }
}

/// Targeted Wire ABI v2 input event descriptor routed to a specific guest window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtxTargetedInputEvent {
    pub kind: u16,
    pub a: u32,
    pub b: u32,
    pub state_flags: u64,
}

/// Returns the targeted Child A input events `(win1_key_a, win2_btn_left)` used in Phase 22.
pub const fn p22_child_a_targeted_events() -> [VtxTargetedInputEvent; 2] {
    [
        VtxTargetedInputEvent {
            kind: KEY,
            a: 30,
            b: 1,
            state_flags: STATE_ACTIVATED,
        },
        VtxTargetedInputEvent {
            kind: BUTTON,
            a: 1,
            b: 1,
            state_flags: 0,
        },
    ]
}
