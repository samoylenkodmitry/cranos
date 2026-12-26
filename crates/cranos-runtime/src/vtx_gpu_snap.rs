//! Pure-safe Intel VT-x Phase 13 runtime: modern VirtIO 1.2 `virtio-mmio` v2 GPU device
//! (`VtxVirtioGpu` 2D scanout + VirGL2/Venus capset discovery, `CRNVTXG1`), persistent cold-reload
//! compressed Intel VT-x Zygote bundle (`VtxPersistedZygote`, `CRNVTXP1` with zero-page elision,
//! LZ4 page compression, SHA-256 & IEEE CRC32), and embedded Ring-3 Linux 6.18.65 probe image
//! (`build_vtx_gpu_snap_initramfs`).

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use lz4_flex::block::{
    CompressTable, compress_into_with_table, decompress_into, get_maximum_output_size,
};
use sha2::{Digest, Sha256};

use crate::npt_plan::PAGE_4K;
use crate::vtx_mmio::crc32_ieee;
use crate::vtx_net_fb::{VTX_FB_PROBE_HEIGHT, VTX_FB_PROBE_WIDTH, build_expected_probe_fb_surface};
use crate::vtx_smp::build_vtx_initramfs_with_init;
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

/// VirtIO 1.2 GPU device ID (`VIRTIO_ID_GPU = 16`).
pub const VIRTIO_DEVICE_ID_GPU: u32 = 16;
/// Default `virtio-gpu` MMIO GPA matching Linux guest `virtio-mmio.6` (`4K@0xd0007000`).
pub const VTX_GPU_MMIO_GPA: u64 = 0xD000_7000;
/// Size of the `virtio-gpu` MMIO register window (`4 KiB`).
pub const VTX_GPU_MMIO_SIZE: u64 = VTX_VIRTIO_MMIO_SIZE;
/// Default IOAPIC GSI line for `VtxVirtioGpu`.
pub const VTX_GPU_GSI: u8 = 7;

/// VirtIO-GPU control queue index (`Queue 0`).
pub const VTX_GPU_QUEUE_CONTROL: u32 = 0;
/// VirtIO-GPU cursor queue index (`Queue 1`).
pub const VTX_GPU_QUEUE_CURSOR: u32 = 1;

/// Maximum virtqueue depth supported by [`VtxVirtioGpu`].
pub const VTX_GPU_QUEUE_MAX: u32 = 64;
/// Maximum descriptors traversed per virtqueue chain (cycle/DoS cap).
pub const VTX_GPU_MAX_CHAIN_DESCS: usize = 16;

/// VirtIO-GPU feature bit: VirGL 3D/capset support.
pub const VIRTIO_GPU_F_VIRGL: u64 = 1 << 0;
/// VirtIO-GPU feature bit: context initialization (`CONTEXT_INIT` for Venus).
pub const VIRTIO_GPU_F_CONTEXT_INIT: u64 = 1 << 4;

/// VirtIO-GPU 2D command: query display scanout geometry.
pub const VIRTIO_GPU_CMD_GET_DISPLAY_INFO: u32 = 0x0100;
/// VirtIO-GPU 2D command: create a 2D host resource.
pub const VIRTIO_GPU_CMD_RESOURCE_CREATE_2D: u32 = 0x0101;
/// VirtIO-GPU 2D command: destroy/unref a 2D host resource.
pub const VIRTIO_GPU_CMD_RESOURCE_UNREF: u32 = 0x0102;
/// VirtIO-GPU 2D command: bind a resource to a display scanout.
pub const VIRTIO_GPU_CMD_SET_SCANOUT: u32 = 0x0103;
/// VirtIO-GPU 2D command: flush a dirty rectangle to the display scanout.
pub const VIRTIO_GPU_CMD_RESOURCE_FLUSH: u32 = 0x0104;
/// VirtIO-GPU 2D command: copy guest backing memory into host resource pixels.
pub const VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D: u32 = 0x0105;
/// VirtIO-GPU 2D command: attach guest scatter-gather backing pages to a resource.
pub const VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING: u32 = 0x0106;
/// VirtIO-GPU 2D command: detach guest backing pages from a resource.
pub const VIRTIO_GPU_CMD_RESOURCE_DETACH_BACKING: u32 = 0x0107;
/// VirtIO-GPU capset command: query supported capset metadata.
pub const VIRTIO_GPU_CMD_GET_CAPSET_INFO: u32 = 0x0108;
/// VirtIO-GPU capset command: fetch capability descriptor blob.
pub const VIRTIO_GPU_CMD_GET_CAPSET: u32 = 0x0109;
/// VirtIO-GPU cursor command: update hardware cursor bitmap & position.
pub const VIRTIO_GPU_CMD_UPDATE_CURSOR: u32 = 0x0300;
/// VirtIO-GPU cursor command: move hardware cursor position.
pub const VIRTIO_GPU_CMD_MOVE_CURSOR: u32 = 0x0301;

/// VirtIO-GPU response: success (no extra payload).
pub const VIRTIO_GPU_RESP_OK_NODATA: u32 = 0x1100;
/// VirtIO-GPU response: display info (`virtio_gpu_resp_display_info`).
pub const VIRTIO_GPU_RESP_OK_DISPLAY_INFO: u32 = 0x1101;
/// VirtIO-GPU response: capset info (`virtio_gpu_resp_capset_info`).
pub const VIRTIO_GPU_RESP_OK_CAPSET_INFO: u32 = 0x1102;
/// VirtIO-GPU response: capset payload (`virtio_gpu_resp_capset`).
pub const VIRTIO_GPU_RESP_OK_CAPSET: u32 = 0x1103;
/// VirtIO-GPU error: unspecified error.
pub const VIRTIO_GPU_RESP_ERR_UNSPEC: u32 = 0x1200;
/// VirtIO-GPU error: resource table or pixel budget exhausted.
pub const VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY: u32 = 0x1201;
/// VirtIO-GPU error: invalid scanout ID.
pub const VIRTIO_GPU_RESP_ERR_INVALID_SCANOUT_ID: u32 = 0x1202;
/// VirtIO-GPU error: unknown or duplicate resource ID.
pub const VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID: u32 = 0x1203;
/// VirtIO-GPU error: invalid geometry, rectangle, format, or backing entry.
pub const VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER: u32 = 0x1205;

/// VirtIO-GPU pixel format: `B8G8R8A8_UNORM`.
pub const VIRTIO_GPU_FORMAT_B8G8R8A8_UNORM: u32 = 1;
/// VirtIO-GPU pixel format: `B8G8R8X8_UNORM`.
pub const VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM: u32 = 2;
/// VirtIO-GPU pixel format: `R8G8B8A8_UNORM`.
pub const VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM: u32 = 67;
/// VirtIO-GPU pixel format: `R8G8B8X8_UNORM`.
pub const VIRTIO_GPU_FORMAT_R8G8B8X8_UNORM: u32 = 68;

/// VirtIO-GPU capset ID: VirGL2 (`2`).
pub const VIRTIO_GPU_CAPSET_VIRGL2: u32 = 2;
/// VirtIO-GPU capset ID: Venus Vulkan (`4`).
pub const VIRTIO_GPU_CAPSET_VENUS: u32 = 4;

/// Maximum simultaneous 2D resources tracked by [`VtxVirtioGpu`].
pub const VTX_GPU_MAX_RESOURCES: usize = 4;
/// Maximum scatter-gather backing entries per resource (inline, zero-alloc transfer).
pub const VTX_GPU_MAX_BACKING_ENTRIES: usize = 16;
/// Maximum width or height accepted for a single 2D resource (`256` px -> row <= 1024 B stack).
pub const VTX_GPU_MAX_DIM: u32 = 256;
/// Maximum pixel buffer size per 2D resource (`64 KiB`).
pub const VTX_GPU_MAX_SURFACE_BYTES: usize = 64 * 1024;
/// Number of capsets advertised in VirtIO-GPU config space (`VirGL2` + `Venus`).
pub const VTX_GPU_NUM_CAPSETS: u32 = 2;

/// Snapshot magic header for [`VtxVirtioGpuSnapshot`] (`CRNVTXG1`).
pub const VTX_GPU_SNAPSHOT_MAGIC: [u8; 8] = *b"CRNVTXG1";
/// Snapshot format version for [`VtxVirtioGpuSnapshot`].
pub const VTX_GPU_SNAPSHOT_VERSION: u32 = 1;

/// Snapshot magic header for [`VtxPersistedZygote`] (`CRNVTXP1`).
pub const VTX_PERSISTED_ZYGOTE_MAGIC: [u8; 8] = *b"CRNVTXP1";
/// Snapshot format version for [`VtxPersistedZygote`].
pub const VTX_PERSISTED_ZYGOTE_VERSION: u32 = 1;

/// VirtIO-GPU 2D rectangle (`virtio_gpu_rect`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxGpuRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl VtxGpuRect {
    fn from_le_bytes(b: &[u8]) -> Self {
        Self {
            x: u32::from_le_bytes(b[0..4].try_into().unwrap()),
            y: u32::from_le_bytes(b[4..8].try_into().unwrap()),
            width: u32::from_le_bytes(b[8..12].try_into().unwrap()),
            height: u32::from_le_bytes(b[12..16].try_into().unwrap()),
        }
    }

    fn fits_in(&self, w: u32, h: u32) -> bool {
        self.width > 0
            && self.height > 0
            && self.x.checked_add(self.width).is_some_and(|e| e <= w)
            && self.y.checked_add(self.height).is_some_and(|e| e <= h)
    }
}

/// Guest scatter-gather backing entry (`virtio_gpu_mem_entry`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxGpuBackingEntry {
    pub addr: u64,
    pub length: u32,
}

/// One 2D host GPU resource owned by [`VtxVirtioGpu`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxGpuResource2D {
    pub resource_id: u32,
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub backing: [VtxGpuBackingEntry; VTX_GPU_MAX_BACKING_ENTRIES],
    pub backing_count: usize,
    pub pixels: Vec<u8>,
}

/// Split-virtqueue state for one [`VtxVirtioGpu`] queue.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxVirtioGpuQueue {
    pub num: u32,
    pub ready: bool,
    pub desc_gpa: u64,
    pub driver_gpa: u64,
    pub device_gpa: u64,
    pub last_avail_idx: u16,
    pub used_idx: u16,
}

/// Telemetry counters recorded by [`VtxVirtioGpu`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxVirtioGpuStats {
    pub commands_ok: u64,
    pub commands_err: u64,
    pub transfers_ok: u64,
    pub flushes_ok: u64,
    pub capset_queries_ok: u64,
    pub cursor_updates_ok: u64,
    pub malformed_chains: u64,
}

/// Side effect returned by [`VtxVirtioGpu::mmio_write`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxVirtioGpuMmioEffect {
    pub notify_queue: Option<u32>,
    pub irq_level: bool,
}

/// Outcome of processing pending descriptors on a [`VtxVirtioGpu`] virtqueue.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxVirtioGpuProcessResult {
    pub processed: u32,
    pub malformed: u32,
    pub irq_level: bool,
}

/// Metadata recorded on every validated `RESOURCE_FLUSH`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxGpuFlushInfo {
    pub resource_id: u32,
    pub rect: VtxGpuRect,
    pub crc32: u32,
    pub nonzero_pixels: u32,
    pub flush_seq: u32,
}

fn is_supported_gpu_format(fmt: u32) -> bool {
    matches!(
        fmt,
        VIRTIO_GPU_FORMAT_B8G8R8A8_UNORM
            | VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM
            | VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM
            | VIRTIO_GPU_FORMAT_R8G8B8X8_UNORM
    )
}

/// Pure-safe modern VirtIO 1.2 `virtio-mmio` v2 GPU device supporting full 2D scanout commands,
/// VirGL2/Venus capset discovery, zero-allocation steady-state `TRANSFER_TO_HOST_2D` +
/// `RESOURCE_FLUSH`, and CRC32-authenticated `CRNVTXG1` snapshots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxVirtioGpu {
    mmio_base: u64,
    gsi: u8,
    display_width: u32,
    display_height: u32,
    device_features_sel: u32,
    driver_features_sel: u32,
    driver_features: u64,
    queue_sel: u32,
    queues: [VtxVirtioGpuQueue; 2],
    interrupt_status: u32,
    status: u32,
    config_generation: u32,
    events_read: u32,
    scanout_resource_id: u32,
    scanout_rect: VtxGpuRect,
    cursor_resource_id: u32,
    cursor_x: u32,
    cursor_y: u32,
    resources: [Option<VtxGpuResource2D>; VTX_GPU_MAX_RESOURCES],
    last_flush: Option<VtxGpuFlushInfo>,
    flush_seq: u32,
    stats: VtxVirtioGpuStats,
}

impl VtxVirtioGpu {
    /// Creates a new modern VirtIO 1.2 `virtio-gpu` device at `mmio_base` driving `gsi` with
    /// scanout geometry `display_width x display_height`.
    pub fn new(mmio_base: u64, gsi: u8, display_width: u32, display_height: u32) -> Self {
        Self {
            mmio_base,
            gsi,
            display_width: display_width.clamp(1, VTX_GPU_MAX_DIM),
            display_height: display_height.clamp(1, VTX_GPU_MAX_DIM),
            device_features_sel: 0,
            driver_features_sel: 0,
            driver_features: 0,
            queue_sel: 0,
            queues: [VtxVirtioGpuQueue::default(); 2],
            interrupt_status: 0,
            status: 0,
            config_generation: 0,
            events_read: 0,
            scanout_resource_id: 0,
            scanout_rect: VtxGpuRect::default(),
            cursor_resource_id: 0,
            cursor_x: 0,
            cursor_y: 0,
            resources: [const { None }; VTX_GPU_MAX_RESOURCES],
            last_flush: None,
            flush_seq: 0,
            stats: VtxVirtioGpuStats::default(),
        }
    }

    /// Returns the MMIO base GPA of this `virtio-gpu` device.
    pub const fn mmio_base(&self) -> u64 {
        self.mmio_base
    }

    /// Returns the IOAPIC GSI line asserted by this device.
    pub const fn gsi(&self) -> u8 {
        self.gsi
    }

    /// Returns `true` when `gpa` falls inside this device's 4 KiB MMIO window.
    pub const fn contains_gpa(&self, gpa: u64) -> bool {
        gpa >= self.mmio_base && gpa < self.mmio_base.saturating_add(VTX_GPU_MMIO_SIZE)
    }

    /// Returns `true` when the virtqueue interrupt status bit is currently asserted.
    pub const fn irq_level(&self) -> bool {
        (self.interrupt_status & 0x3) != 0
    }

    /// Returns metadata from the most recent validated `RESOURCE_FLUSH`, if any.
    pub const fn last_flush(&self) -> Option<VtxGpuFlushInfo> {
        self.last_flush
    }

    /// Returns the active scanout 0 resource ID (`0` if disabled).
    pub const fn scanout_resource_id(&self) -> u32 {
        self.scanout_resource_id
    }

    /// Returns accumulated VirtIO-GPU telemetry counters.
    pub const fn stats(&self) -> VtxVirtioGpuStats {
        self.stats
    }

    /// Resets VirtIO transport registers, queues, resources, and active scanout.
    pub fn reset(&mut self) {
        self.device_features_sel = 0;
        self.driver_features_sel = 0;
        self.driver_features = 0;
        self.queue_sel = 0;
        self.queues = [VtxVirtioGpuQueue::default(); 2];
        self.interrupt_status = 0;
        self.status = 0;
        self.events_read = 0;
        self.scanout_resource_id = 0;
        self.scanout_rect = VtxGpuRect::default();
        self.cursor_resource_id = 0;
        self.cursor_x = 0;
        self.cursor_y = 0;
        self.resources = [const { None }; VTX_GPU_MAX_RESOURCES];
        self.last_flush = None;
        self.flush_seq = 0;
    }

    fn find_resource(&self, resource_id: u32) -> Option<&VtxGpuResource2D> {
        if resource_id == 0 {
            return None;
        }
        self.resources
            .iter()
            .flatten()
            .find(|r| r.resource_id == resource_id)
    }

    fn find_resource_mut(&mut self, resource_id: u32) -> Option<&mut VtxGpuResource2D> {
        if resource_id == 0 {
            return None;
        }
        self.resources
            .iter_mut()
            .flatten()
            .find(|r| r.resource_id == resource_id)
    }

    /// Creates a host 2D resource (`RESOURCE_CREATE_2D`), allocating its pixel buffer once.
    pub fn resource_create_2d(
        &mut self,
        resource_id: u32,
        format: u32,
        width: u32,
        height: u32,
    ) -> u32 {
        if resource_id == 0 || self.find_resource(resource_id).is_some() {
            self.stats.commands_err = self.stats.commands_err.saturating_add(1);
            return VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID;
        }
        if !is_supported_gpu_format(format)
            || width == 0
            || height == 0
            || width > VTX_GPU_MAX_DIM
            || height > VTX_GPU_MAX_DIM
        {
            self.stats.commands_err = self.stats.commands_err.saturating_add(1);
            return VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER;
        }
        let byte_len = (width as usize) * (height as usize) * 4;
        if byte_len > VTX_GPU_MAX_SURFACE_BYTES {
            self.stats.commands_err = self.stats.commands_err.saturating_add(1);
            return VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY;
        }
        let Some(slot) = self.resources.iter_mut().find(|s| s.is_none()) else {
            self.stats.commands_err = self.stats.commands_err.saturating_add(1);
            return VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY;
        };
        *slot = Some(VtxGpuResource2D {
            resource_id,
            format,
            width,
            height,
            backing: [VtxGpuBackingEntry::default(); VTX_GPU_MAX_BACKING_ENTRIES],
            backing_count: 0,
            pixels: vec![0u8; byte_len],
        });
        self.stats.commands_ok = self.stats.commands_ok.saturating_add(1);
        VIRTIO_GPU_RESP_OK_NODATA
    }

    /// Destroys a 2D host resource (`RESOURCE_UNREF`) and disables scanout 0 if bound to it.
    pub fn resource_unref(&mut self, resource_id: u32) -> u32 {
        if resource_id == 0 {
            self.stats.commands_err = self.stats.commands_err.saturating_add(1);
            return VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID;
        }
        for slot in &mut self.resources {
            if slot.as_ref().is_some_and(|r| r.resource_id == resource_id) {
                *slot = None;
                if self.scanout_resource_id == resource_id {
                    self.scanout_resource_id = 0;
                    self.scanout_rect = VtxGpuRect::default();
                }
                self.stats.commands_ok = self.stats.commands_ok.saturating_add(1);
                return VIRTIO_GPU_RESP_OK_NODATA;
            }
        }
        self.stats.commands_err = self.stats.commands_err.saturating_add(1);
        VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID
    }

    /// Attaches validated guest scatter-gather backing entries (`RESOURCE_ATTACH_BACKING`).
    pub fn resource_attach_backing(
        &mut self,
        resource_id: u32,
        entries: &[VtxGpuBackingEntry],
    ) -> u32 {
        if entries.is_empty() || entries.len() > VTX_GPU_MAX_BACKING_ENTRIES {
            self.stats.commands_err = self.stats.commands_err.saturating_add(1);
            return VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER;
        }
        let mut total = 0usize;
        for e in entries {
            if e.addr == 0 || e.length == 0 || e.addr.checked_add(u64::from(e.length)).is_none() {
                self.stats.commands_err = self.stats.commands_err.saturating_add(1);
                return VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER;
            }
            total = total.saturating_add(e.length as usize);
        }
        let Some(res) = self.find_resource_mut(resource_id) else {
            self.stats.commands_err = self.stats.commands_err.saturating_add(1);
            return VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID;
        };
        if total < res.pixels.len() {
            self.stats.commands_err = self.stats.commands_err.saturating_add(1);
            return VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER;
        }
        res.backing = [VtxGpuBackingEntry::default(); VTX_GPU_MAX_BACKING_ENTRIES];
        res.backing[..entries.len()].copy_from_slice(entries);
        res.backing_count = entries.len();
        self.stats.commands_ok = self.stats.commands_ok.saturating_add(1);
        VIRTIO_GPU_RESP_OK_NODATA
    }

    /// Detaches guest backing entries from `resource_id` (`RESOURCE_DETACH_BACKING`).
    pub fn resource_detach_backing(&mut self, resource_id: u32) -> u32 {
        let Some(res) = self.find_resource_mut(resource_id) else {
            self.stats.commands_err = self.stats.commands_err.saturating_add(1);
            return VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID;
        };
        res.backing_count = 0;
        self.stats.commands_ok = self.stats.commands_ok.saturating_add(1);
        VIRTIO_GPU_RESP_OK_NODATA
    }

    /// Binds `resource_id` (or `0` to disable) to `scanout_id` (`SET_SCANOUT`).
    pub fn set_scanout(&mut self, scanout_id: u32, resource_id: u32, rect: VtxGpuRect) -> u32 {
        if scanout_id != 0 {
            self.stats.commands_err = self.stats.commands_err.saturating_add(1);
            return VIRTIO_GPU_RESP_ERR_INVALID_SCANOUT_ID;
        }
        if resource_id == 0 {
            self.scanout_resource_id = 0;
            self.scanout_rect = VtxGpuRect::default();
            self.stats.commands_ok = self.stats.commands_ok.saturating_add(1);
            return VIRTIO_GPU_RESP_OK_NODATA;
        }
        let Some(res) = self.find_resource(resource_id) else {
            self.stats.commands_err = self.stats.commands_err.saturating_add(1);
            return VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID;
        };
        if !rect.fits_in(res.width, res.height) {
            self.stats.commands_err = self.stats.commands_err.saturating_add(1);
            return VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER;
        }
        self.scanout_resource_id = resource_id;
        self.scanout_rect = rect;
        self.stats.commands_ok = self.stats.commands_ok.saturating_add(1);
        VIRTIO_GPU_RESP_OK_NODATA
    }

    /// Zero-allocation steady-state `TRANSFER_TO_HOST_2D`: copies pixels from the resource's
    /// attached guest scatter-gather backing into the pre-allocated host pixel surface.
    pub fn transfer_to_host_2d<R>(
        &mut self,
        resource_id: u32,
        rect: VtxGpuRect,
        offset: u64,
        mut read_guest: R,
    ) -> u32
    where
        R: FnMut(u64, &mut [u8]) -> bool,
    {
        let Some(res_idx) = self
            .resources
            .iter()
            .position(|slot| slot.as_ref().is_some_and(|r| r.resource_id == resource_id))
        else {
            self.stats.commands_err = self.stats.commands_err.saturating_add(1);
            return VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID;
        };
        let res = self.resources[res_idx].as_mut().unwrap();
        if res.backing_count == 0 || !rect.fits_in(res.width, res.height) {
            self.stats.commands_err = self.stats.commands_err.saturating_add(1);
            return VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER;
        }
        let stride = (res.width as usize) * 4;
        let row_bytes = (rect.width as usize) * 4;
        let backing = res.backing;
        let backing_count = res.backing_count;

        for row in 0..(rect.height as usize) {
            let dst_off = ((rect.y as usize) + row) * stride + (rect.x as usize) * 4;
            let Some(src_off) = offset.checked_add((row * stride) as u64) else {
                self.stats.commands_err = self.stats.commands_err.saturating_add(1);
                return VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER;
            };
            if !read_from_backing(
                &backing[..backing_count],
                src_off,
                &mut res.pixels[dst_off..dst_off + row_bytes],
                &mut read_guest,
            ) {
                self.stats.commands_err = self.stats.commands_err.saturating_add(1);
                return VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER;
            }
        }
        self.stats.transfers_ok = self.stats.transfers_ok.saturating_add(1);
        self.stats.commands_ok = self.stats.commands_ok.saturating_add(1);
        VIRTIO_GPU_RESP_OK_NODATA
    }

    /// Zero-allocation steady-state `RESOURCE_FLUSH`: validates dirty rect, computes IEEE CRC32
    /// and non-zero pixel count over the host resource surface, and records [`VtxGpuFlushInfo`].
    pub fn resource_flush(&mut self, resource_id: u32, rect: VtxGpuRect) -> u32 {
        let Some(res) = self.find_resource(resource_id) else {
            self.stats.commands_err = self.stats.commands_err.saturating_add(1);
            return VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID;
        };
        if !rect.fits_in(res.width, res.height) {
            self.stats.commands_err = self.stats.commands_err.saturating_add(1);
            return VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER;
        }
        let crc32 = crc32_ieee(&res.pixels);
        let mut nonzero_pixels = 0u32;
        for px in res.pixels.as_chunks::<4>().0 {
            if u32::from_le_bytes(*px) != 0 {
                nonzero_pixels += 1;
            }
        }
        self.flush_seq = self.flush_seq.saturating_add(1);
        self.last_flush = Some(VtxGpuFlushInfo {
            resource_id,
            rect,
            crc32,
            nonzero_pixels,
            flush_seq: self.flush_seq,
        });
        self.stats.flushes_ok = self.stats.flushes_ok.saturating_add(1);
        self.stats.commands_ok = self.stats.commands_ok.saturating_add(1);
        VIRTIO_GPU_RESP_OK_NODATA
    }

    /// Queries capset metadata for `capset_index` (`0` = VirGL2, `1` = Venus).
    pub fn capset_info(&mut self, capset_index: u32) -> Option<(u32, u32, u32)> {
        let res = match capset_index {
            0 => Some((VIRTIO_GPU_CAPSET_VIRGL2, 2, 32)),
            1 => Some((VIRTIO_GPU_CAPSET_VENUS, 1, 32)),
            _ => None,
        };
        if res.is_some() {
            self.stats.capset_queries_ok = self.stats.capset_queries_ok.saturating_add(1);
            self.stats.commands_ok = self.stats.commands_ok.saturating_add(1);
        } else {
            self.stats.commands_err = self.stats.commands_err.saturating_add(1);
        }
        res
    }

    fn selected_queue(&self) -> Option<&VtxVirtioGpuQueue> {
        self.queues.get(self.queue_sel as usize)
    }

    fn selected_queue_mut(&mut self) -> Option<&mut VtxVirtioGpuQueue> {
        self.queues.get_mut(self.queue_sel as usize)
    }

    fn config_read_byte(&self, off: usize) -> u8 {
        // virtio_gpu_config: { events_read, events_clear, num_scanouts=1, num_capsets=2 }
        let mut cfg = [0u8; 16];
        cfg[0..4].copy_from_slice(&self.events_read.to_le_bytes());
        cfg[8..12].copy_from_slice(&1u32.to_le_bytes());
        cfg[12..16].copy_from_slice(&VTX_GPU_NUM_CAPSETS.to_le_bytes());
        cfg.get(off).copied().unwrap_or(0)
    }

    /// Handles a guest MMIO read at `offset` (`0..0x1000`) of `width` bytes (`1`, `2`, or `4`).
    pub fn mmio_read(&self, offset: u64, width: u8) -> u32 {
        if offset >= REG_CONFIG_BASE {
            let base = (offset - REG_CONFIG_BASE) as usize;
            let n = usize::from(width.clamp(1, 4));
            let mut val = 0u32;
            for i in 0..n {
                val |= u32::from(self.config_read_byte(base + i)) << (i * 8);
            }
            return val;
        }
        match offset {
            REG_MAGIC_VALUE => VIRTIO_MMIO_MAGIC,
            REG_VERSION => VIRTIO_MMIO_VERSION_MODERN,
            REG_DEVICE_ID => VIRTIO_DEVICE_ID_GPU,
            REG_VENDOR_ID => VIRTIO_VENDOR_ID_CRANOS,
            REG_DEVICE_FEATURES => {
                let feats = VIRTIO_F_VERSION_1 | VIRTIO_GPU_F_VIRGL | VIRTIO_GPU_F_CONTEXT_INIT;
                match self.device_features_sel {
                    0 => feats as u32,
                    1 => (feats >> 32) as u32,
                    _ => 0,
                }
            }
            REG_QUEUE_NUM_MAX => {
                if self.selected_queue().is_some() {
                    VTX_GPU_QUEUE_MAX
                } else {
                    0
                }
            }
            REG_QUEUE_READY => self.selected_queue().map_or(0, |q| u32::from(q.ready)),
            REG_INTERRUPT_STATUS => self.interrupt_status,
            REG_STATUS => self.status,
            REG_CONFIG_GENERATION => self.config_generation,
            _ => 0,
        }
    }

    /// Handles a guest MMIO write at `offset` (`0..0x1000`), returning any queue notify trigger
    /// and updated IOAPIC IRQ level.
    pub fn mmio_write(&mut self, offset: u64, _width: u8, val: u32) -> VtxVirtioGpuMmioEffect {
        let mut notify_queue = None;
        if offset == REG_CONFIG_BASE + 4 {
            self.events_read &= !val;
            return VtxVirtioGpuMmioEffect {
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
                if let Some(q) = self.selected_queue_mut() {
                    q.num = val.min(VTX_GPU_QUEUE_MAX);
                }
            }
            REG_QUEUE_READY => {
                if let Some(q) = self.selected_queue_mut() {
                    q.ready = (val & 1) != 0;
                    if !q.ready {
                        q.last_avail_idx = 0;
                        q.used_idx = 0;
                    }
                }
            }
            REG_QUEUE_NOTIFY => {
                if val <= VTX_GPU_QUEUE_CURSOR {
                    notify_queue = Some(val);
                }
            }
            REG_INTERRUPT_ACK => {
                self.interrupt_status &= !val;
            }
            REG_STATUS => {
                if val == 0 {
                    self.reset();
                } else {
                    self.status = val;
                }
            }
            REG_QUEUE_DESC_LOW => {
                if let Some(q) = self.selected_queue_mut() {
                    q.desc_gpa = (q.desc_gpa & 0xFFFF_FFFF_0000_0000) | u64::from(val);
                }
            }
            REG_QUEUE_DESC_HIGH => {
                if let Some(q) = self.selected_queue_mut() {
                    q.desc_gpa = (q.desc_gpa & 0x0000_0000_FFFF_FFFF) | (u64::from(val) << 32);
                }
            }
            REG_QUEUE_DRIVER_LOW => {
                if let Some(q) = self.selected_queue_mut() {
                    q.driver_gpa = (q.driver_gpa & 0xFFFF_FFFF_0000_0000) | u64::from(val);
                }
            }
            REG_QUEUE_DRIVER_HIGH => {
                if let Some(q) = self.selected_queue_mut() {
                    q.driver_gpa = (q.driver_gpa & 0x0000_0000_FFFF_FFFF) | (u64::from(val) << 32);
                }
            }
            REG_QUEUE_DEVICE_LOW => {
                if let Some(q) = self.selected_queue_mut() {
                    q.device_gpa = (q.device_gpa & 0xFFFF_FFFF_0000_0000) | u64::from(val);
                }
            }
            REG_QUEUE_DEVICE_HIGH => {
                if let Some(q) = self.selected_queue_mut() {
                    q.device_gpa = (q.device_gpa & 0x0000_0000_FFFF_FFFF) | (u64::from(val) << 32);
                }
            }
            _ => {}
        }
        VtxVirtioGpuMmioEffect {
            notify_queue,
            irq_level: self.irq_level(),
        }
    }

    /// Processes available commands on `VTX_GPU_QUEUE_CONTROL` (`Queue 0`) using stack-only
    /// buffers (zero heap allocations on steady-state `TRANSFER_TO_HOST_2D` + `RESOURCE_FLUSH`).
    pub fn process_control_queue<R, W>(
        &mut self,
        mut read_gpa: R,
        mut write_gpa: W,
    ) -> VtxVirtioGpuProcessResult
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        self.process_queue_inner(VTX_GPU_QUEUE_CONTROL, &mut read_gpa, &mut write_gpa)
    }

    /// Processes available cursor commands on `VTX_GPU_QUEUE_CURSOR` (`Queue 1`).
    pub fn process_cursor_queue<R, W>(
        &mut self,
        mut read_gpa: R,
        mut write_gpa: W,
    ) -> VtxVirtioGpuProcessResult
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        self.process_queue_inner(VTX_GPU_QUEUE_CURSOR, &mut read_gpa, &mut write_gpa)
    }

    fn process_queue_inner<R, W>(
        &mut self,
        queue_idx: u32,
        read_gpa: &mut R,
        write_gpa: &mut W,
    ) -> VtxVirtioGpuProcessResult
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        let mut out = VtxVirtioGpuProcessResult {
            processed: 0,
            malformed: 0,
            irq_level: self.irq_level(),
        };
        if (self.status & VIRTIO_STATUS_DRIVER_OK) == 0 {
            return out;
        }
        let Some(&q_copy) = self.queues.get(queue_idx as usize) else {
            return out;
        };
        if !q_copy.ready
            || q_copy.num == 0
            || q_copy.num > VTX_GPU_QUEUE_MAX
            || !q_copy.num.is_power_of_two()
            || q_copy.desc_gpa == 0
            || q_copy.driver_gpa == 0
            || q_copy.device_gpa == 0
        {
            return out;
        }

        let mut avail_hdr = [0u8; 4];
        if !read_gpa(q_copy.driver_gpa, &mut avail_hdr) {
            self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
            out.malformed += 1;
            return out;
        }
        let avail_idx = u16::from_le_bytes([avail_hdr[2], avail_hdr[3]]);
        let mut last_avail = q_copy.last_avail_idx;
        let mut used_idx = q_copy.used_idx;
        let q_num = q_copy.num as u16;
        let pending = avail_idx.wrapping_sub(last_avail).min(q_num);

        // Stack-only scratch buffers keep steady-state TRANSFER + FLUSH 100% zero-allocation!
        let mut req_buf = [0u8; 512];
        let mut resp_buf = [0u8; 408];

        for _ in 0..pending {
            let avail_slot = u64::from(last_avail % q_num);
            last_avail = last_avail.wrapping_add(1);
            let mut head_bytes = [0u8; 2];
            if !read_gpa(q_copy.driver_gpa + 4 + avail_slot * 2, &mut head_bytes) {
                self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
                out.malformed += 1;
                continue;
            }
            let head = u16::from_le_bytes(head_bytes);
            if head >= q_num {
                self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
                out.malformed += 1;
                continue;
            }

            let mut cur = head;
            let mut visited_mask = 0u64;
            let mut steps = 0usize;
            let mut req_len = 0usize;
            let mut seen_write_desc = false;
            let mut write_descs = [(0u64, 0u32); VTX_GPU_MAX_CHAIN_DESCS];
            let mut write_desc_count = 0usize;
            let mut chain_ok = true;

            loop {
                if steps >= VTX_GPU_MAX_CHAIN_DESCS || cur >= q_num {
                    chain_ok = false;
                    break;
                }
                let bit = 1u64 << cur;
                if (visited_mask & bit) != 0 {
                    chain_ok = false;
                    break;
                }
                visited_mask |= bit;
                steps += 1;

                let mut raw_desc = [0u8; 16];
                if !read_gpa(q_copy.desc_gpa + u64::from(cur) * 16, &mut raw_desc) {
                    chain_ok = false;
                    break;
                }
                let addr = u64::from_le_bytes(raw_desc[0..8].try_into().unwrap());
                let len = u32::from_le_bytes(raw_desc[8..12].try_into().unwrap());
                let flags = u16::from_le_bytes(raw_desc[12..14].try_into().unwrap());
                let next = u16::from_le_bytes(raw_desc[14..16].try_into().unwrap());

                if (flags & VIRTQ_DESC_F_INDIRECT) != 0 || addr == 0 || len == 0 {
                    chain_ok = false;
                    break;
                }
                if (flags & VIRTQ_DESC_F_WRITE) != 0 {
                    seen_write_desc = true;
                    if write_desc_count >= VTX_GPU_MAX_CHAIN_DESCS {
                        chain_ok = false;
                        break;
                    }
                    write_descs[write_desc_count] = (addr, len);
                    write_desc_count += 1;
                } else {
                    if seen_write_desc {
                        chain_ok = false;
                        break;
                    }
                    let dlen = len as usize;
                    if req_len.saturating_add(dlen) > req_buf.len() {
                        chain_ok = false;
                        break;
                    }
                    if !read_gpa(addr, &mut req_buf[req_len..req_len + dlen]) {
                        chain_ok = false;
                        break;
                    }
                    req_len += dlen;
                }

                if (flags & VIRTQ_DESC_F_NEXT) == 0 {
                    break;
                }
                cur = next;
            }

            // Every VirtIO-GPU request starts with a 24-byte `virtio_gpu_ctrl_hdr`.
            if !chain_ok || req_len < 24 {
                self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
                out.malformed += 1;
                continue;
            }

            let resp_total = if queue_idx == VTX_GPU_QUEUE_CONTROL {
                if write_desc_count == 0 {
                    self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
                    out.malformed += 1;
                    continue;
                }
                self.handle_control_cmd(&req_buf[..req_len], &mut resp_buf, read_gpa)
            } else {
                self.handle_cursor_cmd(&req_buf[..req_len], &mut resp_buf)
            };

            let mut written_total = 0usize;
            if write_desc_count > 0 && resp_total > 0 {
                let mut write_ok = true;
                for &(w_addr, w_len) in &write_descs[..write_desc_count] {
                    if written_total >= resp_total {
                        break;
                    }
                    let take = (resp_total - written_total).min(w_len as usize);
                    if !write_gpa(w_addr, &resp_buf[written_total..written_total + take]) {
                        write_ok = false;
                        break;
                    }
                    written_total += take;
                }
                if !write_ok || written_total < 24 {
                    self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
                    out.malformed += 1;
                    continue;
                }
            }

            let used_slot = u64::from(used_idx % q_num);
            let mut used_elem = [0u8; 8];
            used_elem[0..4].copy_from_slice(&u32::from(head).to_le_bytes());
            used_elem[4..8].copy_from_slice(&(written_total as u32).to_le_bytes());
            if !write_gpa(q_copy.device_gpa + 4 + used_slot * 8, &used_elem) {
                self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
                out.malformed += 1;
                continue;
            }
            used_idx = used_idx.wrapping_add(1);
            if !write_gpa(q_copy.device_gpa + 2, &used_idx.to_le_bytes()) {
                self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
                out.malformed += 1;
                continue;
            }
            self.interrupt_status |= 1;
            out.processed += 1;
        }

        self.queues[queue_idx as usize].last_avail_idx = last_avail;
        self.queues[queue_idx as usize].used_idx = used_idx;
        out.irq_level = self.irq_level();
        out
    }

    fn write_resp_hdr(resp: &mut [u8], resp_type: u32, req: &[u8]) {
        resp[0..24].fill(0);
        resp[0..4].copy_from_slice(&resp_type.to_le_bytes());
        // Preserve fence flag & fence_id when VIRTIO_GPU_FLAG_FENCE (bit 0) is set.
        let req_flags = u32::from_le_bytes(req[4..8].try_into().unwrap());
        if (req_flags & 1) != 0 {
            resp[4..8].copy_from_slice(&1u32.to_le_bytes());
            resp[8..16].copy_from_slice(&req[8..16]);
        }
    }

    fn handle_cursor_cmd(&mut self, req: &[u8], resp: &mut [u8; 408]) -> usize {
        let cmd = u32::from_le_bytes(req[0..4].try_into().unwrap());
        // virtio_gpu_update_cursor: hdr(24) + pos{scanout_id,x,y,pad}(16) + res_id(4) + hot_x(4) + hot_y(4) = 56B
        if req.len() < 56
            || !matches!(
                cmd,
                VIRTIO_GPU_CMD_UPDATE_CURSOR | VIRTIO_GPU_CMD_MOVE_CURSOR
            )
        {
            self.stats.commands_err = self.stats.commands_err.saturating_add(1);
            Self::write_resp_hdr(resp, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER, req);
            return 24;
        }
        let scanout_id = u32::from_le_bytes(req[24..28].try_into().unwrap());
        if scanout_id != 0 {
            self.stats.commands_err = self.stats.commands_err.saturating_add(1);
            Self::write_resp_hdr(resp, VIRTIO_GPU_RESP_ERR_INVALID_SCANOUT_ID, req);
            return 24;
        }
        self.cursor_x = u32::from_le_bytes(req[28..32].try_into().unwrap());
        self.cursor_y = u32::from_le_bytes(req[32..36].try_into().unwrap());
        if cmd == VIRTIO_GPU_CMD_UPDATE_CURSOR {
            self.cursor_resource_id = u32::from_le_bytes(req[40..44].try_into().unwrap());
        }
        self.stats.cursor_updates_ok = self.stats.cursor_updates_ok.saturating_add(1);
        self.stats.commands_ok = self.stats.commands_ok.saturating_add(1);
        Self::write_resp_hdr(resp, VIRTIO_GPU_RESP_OK_NODATA, req);
        24
    }

    fn handle_control_cmd<R>(&mut self, req: &[u8], resp: &mut [u8; 408], read_gpa: &mut R) -> usize
    where
        R: FnMut(u64, &mut [u8]) -> bool,
    {
        let cmd = u32::from_le_bytes(req[0..4].try_into().unwrap());
        match cmd {
            VIRTIO_GPU_CMD_GET_DISPLAY_INFO => {
                resp.fill(0);
                Self::write_resp_hdr(resp, VIRTIO_GPU_RESP_OK_DISPLAY_INFO, req);
                // pmodes[0]: rect { x=0, y=0, width, height }, enabled=1, flags=0
                resp[32..36].copy_from_slice(&self.display_width.to_le_bytes());
                resp[36..40].copy_from_slice(&self.display_height.to_le_bytes());
                resp[40..44].copy_from_slice(&1u32.to_le_bytes());
                self.stats.commands_ok = self.stats.commands_ok.saturating_add(1);
                408
            }
            VIRTIO_GPU_CMD_RESOURCE_CREATE_2D => {
                if req.len() < 40 {
                    self.stats.commands_err = self.stats.commands_err.saturating_add(1);
                    Self::write_resp_hdr(resp, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER, req);
                    return 24;
                }
                let res_id = u32::from_le_bytes(req[24..28].try_into().unwrap());
                let fmt = u32::from_le_bytes(req[28..32].try_into().unwrap());
                let w = u32::from_le_bytes(req[32..36].try_into().unwrap());
                let h = u32::from_le_bytes(req[36..40].try_into().unwrap());
                let code = self.resource_create_2d(res_id, fmt, w, h);
                Self::write_resp_hdr(resp, code, req);
                24
            }
            VIRTIO_GPU_CMD_RESOURCE_UNREF => {
                if req.len() < 32 {
                    self.stats.commands_err = self.stats.commands_err.saturating_add(1);
                    Self::write_resp_hdr(resp, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER, req);
                    return 24;
                }
                let res_id = u32::from_le_bytes(req[24..28].try_into().unwrap());
                let code = self.resource_unref(res_id);
                Self::write_resp_hdr(resp, code, req);
                24
            }
            VIRTIO_GPU_CMD_SET_SCANOUT => {
                if req.len() < 48 {
                    self.stats.commands_err = self.stats.commands_err.saturating_add(1);
                    Self::write_resp_hdr(resp, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER, req);
                    return 24;
                }
                let rect = VtxGpuRect::from_le_bytes(&req[24..40]);
                let scanout_id = u32::from_le_bytes(req[40..44].try_into().unwrap());
                let res_id = u32::from_le_bytes(req[44..48].try_into().unwrap());
                let code = self.set_scanout(scanout_id, res_id, rect);
                Self::write_resp_hdr(resp, code, req);
                24
            }
            VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING => {
                if req.len() < 32 {
                    self.stats.commands_err = self.stats.commands_err.saturating_add(1);
                    Self::write_resp_hdr(resp, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER, req);
                    return 24;
                }
                let res_id = u32::from_le_bytes(req[24..28].try_into().unwrap());
                let nr_entries = u32::from_le_bytes(req[28..32].try_into().unwrap()) as usize;
                if nr_entries == 0
                    || nr_entries > VTX_GPU_MAX_BACKING_ENTRIES
                    || 32 + nr_entries * 16 > req.len()
                {
                    self.stats.commands_err = self.stats.commands_err.saturating_add(1);
                    Self::write_resp_hdr(resp, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER, req);
                    return 24;
                }
                let mut entries = [VtxGpuBackingEntry::default(); VTX_GPU_MAX_BACKING_ENTRIES];
                for (i, slot) in entries.iter_mut().take(nr_entries).enumerate() {
                    let base = 32 + i * 16;
                    slot.addr = u64::from_le_bytes(req[base..base + 8].try_into().unwrap());
                    slot.length = u32::from_le_bytes(req[base + 8..base + 12].try_into().unwrap());
                }
                let code = self.resource_attach_backing(res_id, &entries[..nr_entries]);
                Self::write_resp_hdr(resp, code, req);
                24
            }
            VIRTIO_GPU_CMD_RESOURCE_DETACH_BACKING => {
                if req.len() < 32 {
                    self.stats.commands_err = self.stats.commands_err.saturating_add(1);
                    Self::write_resp_hdr(resp, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER, req);
                    return 24;
                }
                let res_id = u32::from_le_bytes(req[24..28].try_into().unwrap());
                let code = self.resource_detach_backing(res_id);
                Self::write_resp_hdr(resp, code, req);
                24
            }
            VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D => {
                // hdr(24) + rect(16) + offset(8) + res_id(4) + pad(4) = 56B
                if req.len() < 56 {
                    self.stats.commands_err = self.stats.commands_err.saturating_add(1);
                    Self::write_resp_hdr(resp, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER, req);
                    return 24;
                }
                let rect = VtxGpuRect::from_le_bytes(&req[24..40]);
                let offset = u64::from_le_bytes(req[40..48].try_into().unwrap());
                let res_id = u32::from_le_bytes(req[48..52].try_into().unwrap());
                let code = self.transfer_to_host_2d(res_id, rect, offset, |g, d| read_gpa(g, d));
                Self::write_resp_hdr(resp, code, req);
                24
            }
            VIRTIO_GPU_CMD_RESOURCE_FLUSH => {
                // hdr(24) + rect(16) + res_id(4) + pad(4) = 48B
                if req.len() < 48 {
                    self.stats.commands_err = self.stats.commands_err.saturating_add(1);
                    Self::write_resp_hdr(resp, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER, req);
                    return 24;
                }
                let rect = VtxGpuRect::from_le_bytes(&req[24..40]);
                let res_id = u32::from_le_bytes(req[40..44].try_into().unwrap());
                let code = self.resource_flush(res_id, rect);
                Self::write_resp_hdr(resp, code, req);
                24
            }
            VIRTIO_GPU_CMD_GET_CAPSET_INFO => {
                if req.len() < 32 {
                    self.stats.commands_err = self.stats.commands_err.saturating_add(1);
                    Self::write_resp_hdr(resp, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER, req);
                    return 24;
                }
                let idx = u32::from_le_bytes(req[24..28].try_into().unwrap());
                if let Some((cap_id, max_ver, max_sz)) = self.capset_info(idx) {
                    Self::write_resp_hdr(resp, VIRTIO_GPU_RESP_OK_CAPSET_INFO, req);
                    resp[24..28].copy_from_slice(&cap_id.to_le_bytes());
                    resp[28..32].copy_from_slice(&max_ver.to_le_bytes());
                    resp[32..36].copy_from_slice(&max_sz.to_le_bytes());
                    resp[36..40].fill(0);
                    40
                } else {
                    Self::write_resp_hdr(resp, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER, req);
                    24
                }
            }
            VIRTIO_GPU_CMD_GET_CAPSET => {
                if req.len() < 32 {
                    self.stats.commands_err = self.stats.commands_err.saturating_add(1);
                    Self::write_resp_hdr(resp, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER, req);
                    return 24;
                }
                let cap_id = u32::from_le_bytes(req[24..28].try_into().unwrap());
                let cap_ver = u32::from_le_bytes(req[28..32].try_into().unwrap());
                let valid = (cap_id == VIRTIO_GPU_CAPSET_VIRGL2 && cap_ver <= 2)
                    || (cap_id == VIRTIO_GPU_CAPSET_VENUS && cap_ver <= 1);
                if valid {
                    self.stats.capset_queries_ok = self.stats.capset_queries_ok.saturating_add(1);
                    self.stats.commands_ok = self.stats.commands_ok.saturating_add(1);
                    Self::write_resp_hdr(resp, VIRTIO_GPU_RESP_OK_CAPSET, req);
                    resp[24..56].fill(0);
                    // Encode structured capability tag & protocol version in the 32-byte capset.
                    resp[24..28].copy_from_slice(&cap_id.to_le_bytes());
                    resp[28..32].copy_from_slice(&cap_ver.to_le_bytes());
                    resp[32..36].copy_from_slice(&1u32.to_le_bytes()); // wire_format_version = 1
                    56
                } else {
                    self.stats.commands_err = self.stats.commands_err.saturating_add(1);
                    Self::write_resp_hdr(resp, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER, req);
                    24
                }
            }
            _ => {
                self.stats.commands_err = self.stats.commands_err.saturating_add(1);
                Self::write_resp_hdr(resp, VIRTIO_GPU_RESP_ERR_UNSPEC, req);
                24
            }
        }
    }

    /// Captures a complete CRC32-authenticated [`VtxVirtioGpuSnapshot`] (`CRNVTXG1`).
    pub fn capture_snapshot(&self) -> VtxVirtioGpuSnapshot {
        let mut resources = Vec::new();
        for res in self.resources.iter().flatten() {
            resources.push(res.clone());
        }
        VtxVirtioGpuSnapshot {
            mmio_base: self.mmio_base,
            gsi: self.gsi,
            display_width: self.display_width,
            display_height: self.display_height,
            device_features_sel: self.device_features_sel,
            driver_features_sel: self.driver_features_sel,
            driver_features: self.driver_features,
            queue_sel: self.queue_sel,
            queues: self.queues,
            interrupt_status: self.interrupt_status,
            status: self.status,
            config_generation: self.config_generation,
            events_read: self.events_read,
            scanout_resource_id: self.scanout_resource_id,
            scanout_rect: self.scanout_rect,
            cursor_resource_id: self.cursor_resource_id,
            cursor_x: self.cursor_x,
            cursor_y: self.cursor_y,
            resources,
            last_flush: self.last_flush,
            flush_seq: self.flush_seq,
            stats: self.stats,
        }
    }

    /// Restores complete GPU device state, resources, scanout, and telemetry from `snap`.
    pub fn restore_snapshot(
        &mut self,
        snap: &VtxVirtioGpuSnapshot,
    ) -> Result<(), VtxVirtioGpuSnapshotError> {
        if snap.resources.len() > VTX_GPU_MAX_RESOURCES {
            return Err(VtxVirtioGpuSnapshotError::InvalidPayload);
        }
        let mut slots = [const { None }; VTX_GPU_MAX_RESOURCES];
        for (idx, res) in snap.resources.iter().enumerate() {
            let expected_len = (res.width as usize)
                .saturating_mul(res.height as usize)
                .saturating_mul(4);
            if res.resource_id == 0
                || res.backing_count > VTX_GPU_MAX_BACKING_ENTRIES
                || res.pixels.len() != expected_len
                || expected_len > VTX_GPU_MAX_SURFACE_BYTES
            {
                return Err(VtxVirtioGpuSnapshotError::InvalidPayload);
            }
            slots[idx] = Some(res.clone());
        }
        self.mmio_base = snap.mmio_base;
        self.gsi = snap.gsi;
        self.display_width = snap.display_width;
        self.display_height = snap.display_height;
        self.device_features_sel = snap.device_features_sel;
        self.driver_features_sel = snap.driver_features_sel;
        self.driver_features = snap.driver_features;
        self.queue_sel = snap.queue_sel;
        self.queues = snap.queues;
        self.interrupt_status = snap.interrupt_status;
        self.status = snap.status;
        self.config_generation = snap.config_generation;
        self.events_read = snap.events_read;
        self.scanout_resource_id = snap.scanout_resource_id;
        self.scanout_rect = snap.scanout_rect;
        self.cursor_resource_id = snap.cursor_resource_id;
        self.cursor_x = snap.cursor_x;
        self.cursor_y = snap.cursor_y;
        self.resources = slots;
        self.last_flush = snap.last_flush;
        self.flush_seq = snap.flush_seq;
        self.stats = snap.stats;
        Ok(())
    }
}

fn read_from_backing<R>(
    entries: &[VtxGpuBackingEntry],
    mut offset: u64,
    dst: &mut [u8],
    read_guest: &mut R,
) -> bool
where
    R: FnMut(u64, &mut [u8]) -> bool,
{
    let mut done = 0usize;
    for e in entries {
        let elen = u64::from(e.length);
        if offset >= elen {
            offset -= elen;
            continue;
        }
        let avail = (elen - offset) as usize;
        let take = (dst.len() - done).min(avail);
        if !read_guest(e.addr + offset, &mut dst[done..done + take]) {
            return false;
        }
        done += take;
        offset = 0;
        if done == dst.len() {
            return true;
        }
    }
    done == dst.len()
}

/// Errors decoding or restoring a [`VtxVirtioGpuSnapshot`] (`CRNVTXG1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VtxVirtioGpuSnapshotError {
    TooShort,
    BadMagic,
    UnsupportedVersion(u32),
    CrcMismatch { expected: u32, actual: u32 },
    InvalidPayload,
}

/// CRC32-authenticated snapshot of a [`VtxVirtioGpu`] device (`CRNVTXG1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxVirtioGpuSnapshot {
    pub mmio_base: u64,
    pub gsi: u8,
    pub display_width: u32,
    pub display_height: u32,
    pub device_features_sel: u32,
    pub driver_features_sel: u32,
    pub driver_features: u64,
    pub queue_sel: u32,
    pub queues: [VtxVirtioGpuQueue; 2],
    pub interrupt_status: u32,
    pub status: u32,
    pub config_generation: u32,
    pub events_read: u32,
    pub scanout_resource_id: u32,
    pub scanout_rect: VtxGpuRect,
    pub cursor_resource_id: u32,
    pub cursor_x: u32,
    pub cursor_y: u32,
    pub resources: Vec<VtxGpuResource2D>,
    pub last_flush: Option<VtxGpuFlushInfo>,
    pub flush_seq: u32,
    pub stats: VtxVirtioGpuStats,
}

fn push_gpu_queue(out: &mut Vec<u8>, q: &VtxVirtioGpuQueue) {
    out.extend_from_slice(&q.num.to_le_bytes());
    out.push(u8::from(q.ready));
    out.extend_from_slice(&q.desc_gpa.to_le_bytes());
    out.extend_from_slice(&q.driver_gpa.to_le_bytes());
    out.extend_from_slice(&q.device_gpa.to_le_bytes());
    out.extend_from_slice(&q.last_avail_idx.to_le_bytes());
    out.extend_from_slice(&q.used_idx.to_le_bytes());
}

fn push_gpu_rect(out: &mut Vec<u8>, r: VtxGpuRect) {
    out.extend_from_slice(&r.x.to_le_bytes());
    out.extend_from_slice(&r.y.to_le_bytes());
    out.extend_from_slice(&r.width.to_le_bytes());
    out.extend_from_slice(&r.height.to_le_bytes());
}

fn take_g<'a>(s: &mut &'a [u8], n: usize) -> Result<&'a [u8], VtxVirtioGpuSnapshotError> {
    if s.len() < n {
        return Err(VtxVirtioGpuSnapshotError::TooShort);
    }
    let (h, rest) = s.split_at(n);
    *s = rest;
    Ok(h)
}

fn take_g_u8(s: &mut &[u8]) -> Result<u8, VtxVirtioGpuSnapshotError> {
    Ok(take_g(s, 1)?[0])
}
fn take_g_u16(s: &mut &[u8]) -> Result<u16, VtxVirtioGpuSnapshotError> {
    Ok(u16::from_le_bytes(take_g(s, 2)?.try_into().unwrap()))
}
fn take_g_u32(s: &mut &[u8]) -> Result<u32, VtxVirtioGpuSnapshotError> {
    Ok(u32::from_le_bytes(take_g(s, 4)?.try_into().unwrap()))
}
fn take_g_u64(s: &mut &[u8]) -> Result<u64, VtxVirtioGpuSnapshotError> {
    Ok(u64::from_le_bytes(take_g(s, 8)?.try_into().unwrap()))
}

fn read_gpu_queue(s: &mut &[u8]) -> Result<VtxVirtioGpuQueue, VtxVirtioGpuSnapshotError> {
    let num = take_g_u32(s)?;
    let ready = match take_g_u8(s)? {
        0 => false,
        1 => true,
        _ => return Err(VtxVirtioGpuSnapshotError::InvalidPayload),
    };
    Ok(VtxVirtioGpuQueue {
        num,
        ready,
        desc_gpa: take_g_u64(s)?,
        driver_gpa: take_g_u64(s)?,
        device_gpa: take_g_u64(s)?,
        last_avail_idx: take_g_u16(s)?,
        used_idx: take_g_u16(s)?,
    })
}

fn read_gpu_rect(s: &mut &[u8]) -> Result<VtxGpuRect, VtxVirtioGpuSnapshotError> {
    Ok(VtxGpuRect {
        x: take_g_u32(s)?,
        y: take_g_u32(s)?,
        width: take_g_u32(s)?,
        height: take_g_u32(s)?,
    })
}

impl VtxVirtioGpuSnapshot {
    /// Serializes this GPU snapshot into the CRC32-authenticated `CRNVTXG1` binary format.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(256 + self.resources.len() * 256);
        out.extend_from_slice(&VTX_GPU_SNAPSHOT_MAGIC);
        out.extend_from_slice(&VTX_GPU_SNAPSHOT_VERSION.to_le_bytes());
        out.extend_from_slice(&self.mmio_base.to_le_bytes());
        out.push(self.gsi);
        out.extend_from_slice(&self.display_width.to_le_bytes());
        out.extend_from_slice(&self.display_height.to_le_bytes());
        out.extend_from_slice(&self.device_features_sel.to_le_bytes());
        out.extend_from_slice(&self.driver_features_sel.to_le_bytes());
        out.extend_from_slice(&self.driver_features.to_le_bytes());
        out.extend_from_slice(&self.queue_sel.to_le_bytes());
        push_gpu_queue(&mut out, &self.queues[0]);
        push_gpu_queue(&mut out, &self.queues[1]);
        out.extend_from_slice(&self.interrupt_status.to_le_bytes());
        out.extend_from_slice(&self.status.to_le_bytes());
        out.extend_from_slice(&self.config_generation.to_le_bytes());
        out.extend_from_slice(&self.events_read.to_le_bytes());
        out.extend_from_slice(&self.scanout_resource_id.to_le_bytes());
        push_gpu_rect(&mut out, self.scanout_rect);
        out.extend_from_slice(&self.cursor_resource_id.to_le_bytes());
        out.extend_from_slice(&self.cursor_x.to_le_bytes());
        out.extend_from_slice(&self.cursor_y.to_le_bytes());

        out.extend_from_slice(&(self.resources.len() as u32).to_le_bytes());
        for res in &self.resources {
            out.extend_from_slice(&res.resource_id.to_le_bytes());
            out.extend_from_slice(&res.format.to_le_bytes());
            out.extend_from_slice(&res.width.to_le_bytes());
            out.extend_from_slice(&res.height.to_le_bytes());
            out.extend_from_slice(&(res.backing_count as u32).to_le_bytes());
            for e in &res.backing[..res.backing_count] {
                out.extend_from_slice(&e.addr.to_le_bytes());
                out.extend_from_slice(&e.length.to_le_bytes());
            }
            out.extend_from_slice(&(res.pixels.len() as u32).to_le_bytes());
            out.extend_from_slice(&res.pixels);
        }

        match self.last_flush {
            None => out.push(0),
            Some(f) => {
                out.push(1);
                out.extend_from_slice(&f.resource_id.to_le_bytes());
                push_gpu_rect(&mut out, f.rect);
                out.extend_from_slice(&f.crc32.to_le_bytes());
                out.extend_from_slice(&f.nonzero_pixels.to_le_bytes());
                out.extend_from_slice(&f.flush_seq.to_le_bytes());
            }
        }
        out.extend_from_slice(&self.flush_seq.to_le_bytes());
        out.extend_from_slice(&self.stats.commands_ok.to_le_bytes());
        out.extend_from_slice(&self.stats.commands_err.to_le_bytes());
        out.extend_from_slice(&self.stats.transfers_ok.to_le_bytes());
        out.extend_from_slice(&self.stats.flushes_ok.to_le_bytes());
        out.extend_from_slice(&self.stats.capset_queries_ok.to_le_bytes());
        out.extend_from_slice(&self.stats.cursor_updates_ok.to_le_bytes());
        out.extend_from_slice(&self.stats.malformed_chains.to_le_bytes());

        let crc = crc32_ieee(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    /// Decodes and verifies a CRC32-authenticated `CRNVTXG1` GPU snapshot blob.
    pub fn decode(bytes: &[u8]) -> Result<Self, VtxVirtioGpuSnapshotError> {
        if bytes.len() < 16 {
            return Err(VtxVirtioGpuSnapshotError::TooShort);
        }
        if bytes[0..8] != VTX_GPU_SNAPSHOT_MAGIC {
            return Err(VtxVirtioGpuSnapshotError::BadMagic);
        }
        let crc_off = bytes.len() - 4;
        let expected = u32::from_le_bytes(bytes[crc_off..].try_into().unwrap());
        let actual = crc32_ieee(&bytes[..crc_off]);
        if expected != actual {
            return Err(VtxVirtioGpuSnapshotError::CrcMismatch { expected, actual });
        }
        let mut s = &bytes[8..crc_off];
        let version = take_g_u32(&mut s)?;
        if version != VTX_GPU_SNAPSHOT_VERSION {
            return Err(VtxVirtioGpuSnapshotError::UnsupportedVersion(version));
        }
        let mmio_base = take_g_u64(&mut s)?;
        let gsi = take_g_u8(&mut s)?;
        let display_width = take_g_u32(&mut s)?;
        let display_height = take_g_u32(&mut s)?;
        let device_features_sel = take_g_u32(&mut s)?;
        let driver_features_sel = take_g_u32(&mut s)?;
        let driver_features = take_g_u64(&mut s)?;
        let queue_sel = take_g_u32(&mut s)?;
        let queues = [read_gpu_queue(&mut s)?, read_gpu_queue(&mut s)?];
        let interrupt_status = take_g_u32(&mut s)?;
        let status = take_g_u32(&mut s)?;
        let config_generation = take_g_u32(&mut s)?;
        let events_read = take_g_u32(&mut s)?;
        let scanout_resource_id = take_g_u32(&mut s)?;
        let scanout_rect = read_gpu_rect(&mut s)?;
        let cursor_resource_id = take_g_u32(&mut s)?;
        let cursor_x = take_g_u32(&mut s)?;
        let cursor_y = take_g_u32(&mut s)?;

        let rcount = take_g_u32(&mut s)? as usize;
        if rcount > VTX_GPU_MAX_RESOURCES {
            return Err(VtxVirtioGpuSnapshotError::InvalidPayload);
        }
        let mut resources = Vec::with_capacity(rcount);
        for _ in 0..rcount {
            let resource_id = take_g_u32(&mut s)?;
            let format = take_g_u32(&mut s)?;
            let width = take_g_u32(&mut s)?;
            let height = take_g_u32(&mut s)?;
            let backing_count = take_g_u32(&mut s)? as usize;
            if backing_count > VTX_GPU_MAX_BACKING_ENTRIES {
                return Err(VtxVirtioGpuSnapshotError::InvalidPayload);
            }
            let mut backing = [VtxGpuBackingEntry::default(); VTX_GPU_MAX_BACKING_ENTRIES];
            for slot in backing.iter_mut().take(backing_count) {
                slot.addr = take_g_u64(&mut s)?;
                slot.length = take_g_u32(&mut s)?;
            }
            let plen = take_g_u32(&mut s)? as usize;
            if plen > VTX_GPU_MAX_SURFACE_BYTES {
                return Err(VtxVirtioGpuSnapshotError::InvalidPayload);
            }
            let pixels = take_g(&mut s, plen)?.to_vec();
            resources.push(VtxGpuResource2D {
                resource_id,
                format,
                width,
                height,
                backing,
                backing_count,
                pixels,
            });
        }

        let last_flush = match take_g_u8(&mut s)? {
            0 => None,
            1 => Some(VtxGpuFlushInfo {
                resource_id: take_g_u32(&mut s)?,
                rect: read_gpu_rect(&mut s)?,
                crc32: take_g_u32(&mut s)?,
                nonzero_pixels: take_g_u32(&mut s)?,
                flush_seq: take_g_u32(&mut s)?,
            }),
            _ => return Err(VtxVirtioGpuSnapshotError::InvalidPayload),
        };
        let flush_seq = take_g_u32(&mut s)?;
        let stats = VtxVirtioGpuStats {
            commands_ok: take_g_u64(&mut s)?,
            commands_err: take_g_u64(&mut s)?,
            transfers_ok: take_g_u64(&mut s)?,
            flushes_ok: take_g_u64(&mut s)?,
            capset_queries_ok: take_g_u64(&mut s)?,
            cursor_updates_ok: take_g_u64(&mut s)?,
            malformed_chains: take_g_u64(&mut s)?,
        };
        if !s.is_empty() {
            return Err(VtxVirtioGpuSnapshotError::InvalidPayload);
        }
        Ok(Self {
            mmio_base,
            gsi,
            display_width,
            display_height,
            device_features_sel,
            driver_features_sel,
            driver_features,
            queue_sel,
            queues,
            interrupt_status,
            status,
            config_generation,
            events_read,
            scanout_resource_id,
            scanout_rect,
            cursor_resource_id,
            cursor_x,
            cursor_y,
            resources,
            last_flush,
            flush_seq,
            stats,
        })
    }
}

// ============================================================================
// Persistent Cold-Reload Compressed Zygote Bundle (`CRNVTXP1`)
// ============================================================================

/// Errors encoding, validating, or restoring a [`VtxPersistedZygote`] (`CRNVTXP1`) bundle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VtxPersistedZygoteError {
    MisalignedRam,
    TooShort,
    BadMagic,
    UnsupportedVersion(u32),
    CrcMismatch { expected: u32, actual: u32 },
    Sha256Mismatch,
    RamSizeMismatch { expected: u64, actual: usize },
    CorruptPageStream,
}

/// Compression and integrity metrics for a [`VtxPersistedZygote`] (`CRNVTXP1`) bundle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtxPersistedZygoteStats {
    pub ram_bytes: u64,
    pub total_pages: u32,
    pub nonzero_pages: u32,
    pub zero_pages_elided: u32,
    pub lz4_pages: u32,
    pub raw_pages: u32,
    pub encoded_bytes: usize,
    pub sha256: [u8; 32],
}

/// Decoded payload returned after restoring guest RAM from a [`VtxPersistedZygote`] bundle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxPersistedZygoteRestored {
    pub zygote_blob: Vec<u8>,
    pub gpu_blob: Vec<u8>,
    pub stats: VtxPersistedZygoteStats,
}

/// Persistent cold-reload bundle codec (`CRNVTXP1`) packing an entire Intel VT-x Zygote (`CRNVTXZ1`
/// + `CRNVTXG1` + sparse LZ4-compressed non-zero 4 KiB guest RAM pages + SHA-256 + IEEE CRC32).
pub struct VtxPersistedZygote;

#[inline]
fn is_zero_page(page: &[u8]) -> bool {
    let (chunks, _) = page.as_chunks::<64>();
    for chunk in chunks {
        let (words, _) = chunk.as_chunks::<8>();
        let a = u64::from_ne_bytes(words[0]) | u64::from_ne_bytes(words[1]);
        let b = u64::from_ne_bytes(words[2]) | u64::from_ne_bytes(words[3]);
        let c = u64::from_ne_bytes(words[4]) | u64::from_ne_bytes(words[5]);
        let d = u64::from_ne_bytes(words[6]) | u64::from_ne_bytes(words[7]);
        if (a | b | c | d) != 0 {
            return false;
        }
    }
    true
}

impl VtxPersistedZygote {
    /// Encodes `ram` + `zygote_blob` (`CRNVTXZ1`) + `gpu_blob` (`CRNVTXG1`) into a flat,
    /// zero-page-elided, LZ4-compressed, SHA-256 + IEEE CRC32 authenticated `CRNVTXP1` bundle.
    pub fn encode_from_ram(
        ram: &[u8],
        zygote_blob: &[u8],
        gpu_blob: &[u8],
    ) -> Result<(Vec<u8>, VtxPersistedZygoteStats), VtxPersistedZygoteError> {
        let page_sz = PAGE_4K as usize;
        if ram.is_empty() || !ram.len().is_multiple_of(page_sz) {
            return Err(VtxPersistedZygoteError::MisalignedRam);
        }
        let total_pages = (ram.len() / page_sz) as u32;
        let mut out = Vec::with_capacity(40 + zygote_blob.len() + gpu_blob.len() + 65536);

        // 40-byte header (`stored_pages` patched once all pages are scanned).
        out.extend_from_slice(&VTX_PERSISTED_ZYGOTE_MAGIC);
        out.extend_from_slice(&VTX_PERSISTED_ZYGOTE_VERSION.to_le_bytes());
        out.extend_from_slice(&(ram.len() as u64).to_le_bytes());
        out.extend_from_slice(&total_pages.to_le_bytes());
        let stored_pages_off = out.len();
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(zygote_blob.len() as u32).to_le_bytes());
        out.extend_from_slice(&(gpu_blob.len() as u32).to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes()); // flags: bit 0 = LZ4 per-page compression
        out.extend_from_slice(zygote_blob);
        out.extend_from_slice(gpu_blob);

        let mut table = CompressTable::small();
        let mut lz4_scratch = [0u8; get_maximum_output_size(PAGE_4K as usize)];
        let mut nonzero_pages = 0u32;
        let mut lz4_pages = 0u32;
        let mut raw_pages = 0u32;

        for page_idx in 0..total_pages {
            let off = (page_idx as usize) * page_sz;
            let page = &ram[off..off + page_sz];
            if is_zero_page(page) {
                continue;
            }
            nonzero_pages += 1;
            out.extend_from_slice(&page_idx.to_le_bytes());
            match compress_into_with_table(page, &mut lz4_scratch, &mut table) {
                Ok(n) if n > 0 && n < page_sz => {
                    out.push(1); // LZ4 compressed
                    out.extend_from_slice(&(n as u16).to_le_bytes());
                    out.extend_from_slice(&lz4_scratch[..n]);
                    lz4_pages += 1;
                }
                _ => {
                    out.push(0); // raw 4096B
                    out.extend_from_slice(&(page_sz as u16).to_le_bytes());
                    out.extend_from_slice(page);
                    raw_pages += 1;
                }
            }
        }

        out[stored_pages_off..stored_pages_off + 4].copy_from_slice(&nonzero_pages.to_le_bytes());

        let mut hasher = Sha256::new();
        hasher.update(&out);
        let sha256: [u8; 32] = hasher.finalize().into();
        out.extend_from_slice(&sha256);
        let crc = crc32_ieee(&out);
        out.extend_from_slice(&crc.to_le_bytes());

        let stats = VtxPersistedZygoteStats {
            ram_bytes: ram.len() as u64,
            total_pages,
            nonzero_pages,
            zero_pages_elided: total_pages - nonzero_pages,
            lz4_pages,
            raw_pages,
            encoded_bytes: out.len(),
            sha256,
        };
        Ok((out, stats))
    }

    /// Authenticates `blob` (magic + IEEE CRC32 + SHA-256), validates every sparse page header,
    /// zeroes all elided zero-pages in `dst_ram`, and decompresses every stored non-zero page.
    pub fn decode_and_restore_ram(
        blob: &[u8],
        dst_ram: &mut [u8],
    ) -> Result<VtxPersistedZygoteRestored, VtxPersistedZygoteError> {
        let page_sz = PAGE_4K as usize;
        if blob.len() < 40 + 36 {
            return Err(VtxPersistedZygoteError::TooShort);
        }
        if blob[0..8] != VTX_PERSISTED_ZYGOTE_MAGIC {
            return Err(VtxPersistedZygoteError::BadMagic);
        }
        let crc_off = blob.len() - 4;
        let expected_crc = u32::from_le_bytes(blob[crc_off..].try_into().unwrap());
        let actual_crc = crc32_ieee(&blob[..crc_off]);
        if expected_crc != actual_crc {
            return Err(VtxPersistedZygoteError::CrcMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }
        let sha_off = blob.len() - 36;
        let expected_sha: [u8; 32] = blob[sha_off..crc_off].try_into().unwrap();
        let mut hasher = Sha256::new();
        hasher.update(&blob[..sha_off]);
        let actual_sha: [u8; 32] = hasher.finalize().into();
        if actual_sha != expected_sha {
            return Err(VtxPersistedZygoteError::Sha256Mismatch);
        }

        let version = u32::from_le_bytes(blob[8..12].try_into().unwrap());
        if version != VTX_PERSISTED_ZYGOTE_VERSION {
            return Err(VtxPersistedZygoteError::UnsupportedVersion(version));
        }
        let ram_bytes = u64::from_le_bytes(blob[12..20].try_into().unwrap());
        let total_pages = u32::from_le_bytes(blob[20..24].try_into().unwrap());
        let stored_pages = u32::from_le_bytes(blob[24..28].try_into().unwrap());
        let zygote_len = u32::from_le_bytes(blob[28..32].try_into().unwrap()) as usize;
        let gpu_len = u32::from_le_bytes(blob[32..36].try_into().unwrap()) as usize;
        let flags = u32::from_le_bytes(blob[36..40].try_into().unwrap());
        if flags != 1
            || ram_bytes == 0
            || !ram_bytes.is_multiple_of(PAGE_4K)
            || (ram_bytes / PAGE_4K) != u64::from(total_pages)
            || stored_pages > total_pages
        {
            return Err(VtxPersistedZygoteError::CorruptPageStream);
        }
        if dst_ram.len() as u64 != ram_bytes {
            return Err(VtxPersistedZygoteError::RamSizeMismatch {
                expected: ram_bytes,
                actual: dst_ram.len(),
            });
        }

        let body = &blob[40..sha_off];
        let Some(sub_end) = zygote_len.checked_add(gpu_len) else {
            return Err(VtxPersistedZygoteError::CorruptPageStream);
        };
        if sub_end > body.len() {
            return Err(VtxPersistedZygoteError::TooShort);
        }
        let zygote_blob = body[..zygote_len].to_vec();
        let gpu_blob = body[zygote_len..sub_end].to_vec();
        let mut stream = &body[sub_end..];

        // First validate structural framing of the sparse stream before mutating `dst_ram`.
        let mut cursor = stream;
        let mut prev_idx: Option<u32> = None;
        for _ in 0..stored_pages {
            if cursor.len() < 7 {
                return Err(VtxPersistedZygoteError::CorruptPageStream);
            }
            let page_idx = u32::from_le_bytes(cursor[0..4].try_into().unwrap());
            let mode = cursor[4];
            let plen = u16::from_le_bytes(cursor[5..7].try_into().unwrap()) as usize;
            if page_idx >= total_pages
                || prev_idx.is_some_and(|p| page_idx <= p)
                || (mode != 0 && mode != 1)
                || plen == 0
                || plen > page_sz
                || (mode == 0 && plen != page_sz)
                || cursor.len() < 7 + plen
            {
                return Err(VtxPersistedZygoteError::CorruptPageStream);
            }
            prev_idx = Some(page_idx);
            cursor = &cursor[7 + plen..];
        }
        if !cursor.is_empty() {
            return Err(VtxPersistedZygoteError::CorruptPageStream);
        }

        // Reconstruct `dst_ram` deterministically: zero elided pages, decompress stored pages.
        let mut next_page_to_zero = 0u32;
        let mut lz4_pages = 0u32;
        let mut raw_pages = 0u32;
        for _ in 0..stored_pages {
            let page_idx = u32::from_le_bytes(stream[0..4].try_into().unwrap());
            let mode = stream[4];
            let plen = u16::from_le_bytes(stream[5..7].try_into().unwrap()) as usize;
            let payload = &stream[7..7 + plen];
            stream = &stream[7 + plen..];

            if next_page_to_zero < page_idx {
                let z_start = (next_page_to_zero as usize) * page_sz;
                let z_end = (page_idx as usize) * page_sz;
                dst_ram[z_start..z_end].fill(0);
            }
            let dst_off = (page_idx as usize) * page_sz;
            let dst_page = &mut dst_ram[dst_off..dst_off + page_sz];
            if mode == 0 {
                dst_page.copy_from_slice(payload);
                raw_pages += 1;
            } else {
                match decompress_into(payload, dst_page) {
                    Ok(n) if n == page_sz => lz4_pages += 1,
                    _ => return Err(VtxPersistedZygoteError::CorruptPageStream),
                }
            }
            next_page_to_zero = page_idx + 1;
        }
        if next_page_to_zero < total_pages {
            let z_start = (next_page_to_zero as usize) * page_sz;
            dst_ram[z_start..].fill(0);
        }

        Ok(VtxPersistedZygoteRestored {
            zygote_blob,
            gpu_blob,
            stats: VtxPersistedZygoteStats {
                ram_bytes,
                total_pages,
                nonzero_pages: stored_pages,
                zero_pages_elided: total_pages - stored_pages,
                lz4_pages,
                raw_pages,
                encoded_bytes: blob.len(),
                sha256: expected_sha,
            },
        })
    }
}

// ============================================================================
// Ring-3 Linux 6.18.65 VirtIO-GPU + Persistent Cold-Reload Probe (`/init`)
// ============================================================================

/// Ring-3 probe `VMCALL`: run VirtIO-GPU 2D pipeline (`rdi = fb_va`, `rsi = h<<16|w`, `rdx = stage`:
/// `1` = full setup + transfer + flush; `2` = post-reload transfer + flush on restored resource 1).
pub const VTX_GS_VMCALL_GPU_FRAME: u64 = 0xC4A0_0500;
/// Ring-3 probe `VMCALL`: checkpoint base Linux Zygote (`rdi = rw_base_va`, `rsi = crc_base`).
pub const VTX_GS_VMCALL_CHECKPOINT: u64 = 0xC4A0_0501;
/// Ring-3 probe `VMCALL`: finish reloaded container (`rdi = mutated`, `rsi = crc_base`, `rdx = crc_reloaded`).
pub const VTX_GS_VMCALL_DONE: u64 = 0xC4A0_0502;

/// Virtual address of the Ring-3 RW state page (`0x0040_1000`).
pub const VTX_GS_RW_BASE_VA: u64 = 0x0040_1000;
/// Virtual address of the Ring-3 `64x32` RGBA8888 surface (`0x0040_2000..0x0040_4000`).
pub const VTX_GS_FB_VA: u64 = 0x0040_2000;
/// Immutable base RAM sentinel written before Zygote checkpoint (`"GPU0"` = `0x4750_5530`).
pub const VTX_GS_BASE_SENTINEL: u64 = 0x4750_5530;
/// Reload identity tag injected into `RAX` when resuming from persisted `CRNVTXP1` bytes.
pub const VTX_GS_RELOAD_TAG: u32 = 0x5245_4C31;
/// Pixel XOR mask applied to Frame 2 after cold-reload from persisted snapshot bytes.
pub const VTX_GS_RELOAD_FB_XOR: u32 = 0x0033_5577;

/// Serial banner emitted by base Linux `/init` before persistent checkpoint.
pub const VTX_GS_BASE_BANNER: &str = "CRANOS_VTX_GPU_BASE_READY\n";
/// Serial banner emitted after cold-reloading from persisted `CRNVTXP1` bytes without Linux boot.
pub const VTX_GS_RELOAD_BANNER: &str = "CRANOS_VTX_GPU_RELOAD_OK\n";

/// Computes expected `(crc_base, crc_reloaded, nonzero_pixels)` for Frame 1 and post-reload Frame 2.
pub fn expected_gpu_snap_frame_crcs() -> (u32, u32, u32) {
    let (mut buf, crc_base, nonzero) = build_expected_probe_fb_surface();
    for px in buf.as_chunks_mut::<4>().0 {
        let v = u32::from_le_bytes(*px) ^ VTX_GS_RELOAD_FB_XOR;
        *px = v.to_le_bytes();
    }
    let crc_reloaded = crc32_ieee(&buf);
    (crc_base, crc_reloaded, nonzero)
}

/// Builds the static 64-bit Ring-3 Linux `/init` ELF exercised by `POST /vm/vtx_gpu_snap_probe`.
pub fn build_vtx_gpu_snap_init_elf() -> Vec<u8> {
    const BASE_VADDR: u64 = 0x0040_0000;
    const ELF_HDR_LEN: usize = 64;
    const PHDR_LEN: usize = 56;
    const PHDR_COUNT: usize = 2;
    const CODE_OFF: usize = ELF_HDR_LEN + PHDR_LEN * PHDR_COUNT; // 0xB0

    let base_msg = VTX_GS_BASE_BANNER.as_bytes();
    let reload_msg = VTX_GS_RELOAD_BANNER.as_bytes();

    // Label IDs: 0=base_msg, 1=reload_msg
    let mut c = Vec::with_capacity(512);
    let mut patches: Vec<(usize, usize, usize)> = Vec::new();
    let emit_lea_rsi = |c: &mut Vec<u8>, patches: &mut Vec<(usize, usize, usize)>, label: usize| {
        c.extend_from_slice(&[0x48, 0x8D, 0x35, 0, 0, 0, 0]);
        patches.push((c.len() - 4, c.len(), label));
    };

    // 1. Pre-touch all 3 RW pages (`0x0040_1000..0x0040_3FFF`) and plant sentinel.
    c.push(0xBB);
    c.extend_from_slice(&(VTX_GS_RW_BASE_VA as u32).to_le_bytes()); // mov ebx, 0x00401000
    c.extend_from_slice(&[0x48, 0xC7, 0x03]); // mov qword ptr [rbx], VTX_GS_BASE_SENTINEL
    c.extend_from_slice(&(VTX_GS_BASE_SENTINEL as u32).to_le_bytes());
    c.extend_from_slice(&[0xC7, 0x83, 0x00, 0x10, 0x00, 0x00, 0, 0, 0, 0]);
    c.extend_from_slice(&[0xC7, 0x83, 0x00, 0x20, 0x00, 0x00, 0, 0, 0, 0]);

    // 2. Render Frame 1 (`64x32` RGBA8888) into `0x0040_2000..0x0040_3FFF`.
    c.push(0xBF);
    c.extend_from_slice(&(VTX_GS_FB_VA as u32).to_le_bytes());
    c.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx (y = 0)
    let y_loop = c.len();
    c.extend_from_slice(&[0x31, 0xC9]); // xor ecx, ecx (x = 0)
    let x_loop = c.len();
    c.extend_from_slice(&[0x89, 0xC8]); // mov eax, ecx
    c.extend_from_slice(&[0x31, 0xD0]); // xor eax, edx
    c.extend_from_slice(&[0xC1, 0xE0, 0x10]); // shl eax, 16
    c.extend_from_slice(&[0x41, 0x89, 0xD0]); // mov r8d, edx
    c.extend_from_slice(&[0x41, 0xC1, 0xE0, 0x0B]); // shl r8d, 11
    c.extend_from_slice(&[0x44, 0x09, 0xC0]); // or eax, r8d
    c.extend_from_slice(&[0x41, 0x89, 0xC8]); // mov r8d, ecx
    c.extend_from_slice(&[0x41, 0xC1, 0xE0, 0x02]); // shl r8d, 2
    c.extend_from_slice(&[0x44, 0x09, 0xC0]); // or eax, r8d
    c.extend_from_slice(&[0x0D, 0x00, 0x00, 0x00, 0xFF]); // or eax, 0xFF000000
    c.extend_from_slice(&[0x89, 0x07]); // mov [rdi], eax
    c.extend_from_slice(&[0x48, 0x83, 0xC7, 0x04]); // add rdi, 4
    c.extend_from_slice(&[0xFF, 0xC1]); // inc ecx
    c.extend_from_slice(&[0x83, 0xF9, VTX_FB_PROBE_WIDTH as u8]);
    let jb_x_rel = ((x_loop as isize) - ((c.len() + 2) as isize)) as i8;
    c.extend_from_slice(&[0x72, jb_x_rel as u8]);
    c.extend_from_slice(&[0xFF, 0xC2]); // inc edx
    c.extend_from_slice(&[0x83, 0xFA, VTX_FB_PROBE_HEIGHT as u8]);
    let jb_y_rel = ((y_loop as isize) - ((c.len() + 2) as isize)) as i8;
    c.extend_from_slice(&[0x72, jb_y_rel as u8]);

    // 3. Submit Frame 1 via VTX_GS_VMCALL_GPU_FRAME(fb_va, 32<<16|64, stage=1) -> r13 = crc_base.
    c.push(0xB8);
    c.extend_from_slice(&(VTX_GS_VMCALL_GPU_FRAME as u32).to_le_bytes());
    c.push(0xBF);
    c.extend_from_slice(&(VTX_GS_FB_VA as u32).to_le_bytes());
    c.push(0xBE);
    c.extend_from_slice(&((VTX_FB_PROBE_HEIGHT << 16) | VTX_FB_PROBE_WIDTH).to_le_bytes());
    c.extend_from_slice(&[0xBA, 0x01, 0x00, 0x00, 0x00]); // mov edx, 1
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]); // vmcall (GPU_FRAME stage 1)
    c.extend_from_slice(&[0x41, 0x89, 0xC5]); // mov r13d, eax (zero-extended crc_base)

    // Print CRANOS_VTX_GPU_BASE_READY\n + TCSBRK, then CHECKPOINT VMCALL.
    c.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00]);
    c.extend_from_slice(&[0xBF, 0x01, 0x00, 0x00, 0x00]);
    emit_lea_rsi(&mut c, &mut patches, 0);
    c.push(0xBA);
    c.extend_from_slice(&(base_msg.len() as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x05]);

    c.extend_from_slice(&[0xB8, 0x10, 0x00, 0x00, 0x00]);
    c.extend_from_slice(&[0xBF, 0x01, 0x00, 0x00, 0x00]);
    c.extend_from_slice(&[0xBE, 0x09, 0x54, 0x00, 0x00]);
    c.extend_from_slice(&[0xBA, 0x01, 0x00, 0x00, 0x00]);
    c.extend_from_slice(&[0x0F, 0x05]);

    c.push(0xB8);
    c.extend_from_slice(&(VTX_GS_VMCALL_CHECKPOINT as u32).to_le_bytes());
    c.extend_from_slice(&[0x48, 0x89, 0xDF]); // mov rdi, rbx
    c.extend_from_slice(&[0x4C, 0x89, 0xEE]); // mov rsi, r13 (crc_base)
    c.extend_from_slice(&[0x31, 0xD2]);
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]); // vmcall (CHECKPOINT)

    // 4. Post-cold-reload execution (`eax = VTX_GS_RELOAD_TAG`), NO Linux boot!
    //    - Mutate `[rbx] = sentinel ^ eax` -> r12 (CoW split on 0x0040_1000)
    //    - XOR all 2048 pixels in `0x0040_2000..0x0040_3FFF` with VTX_GS_RELOAD_FB_XOR (CoW splits!)
    //    - Submit Frame 2 via VTX_GS_VMCALL_GPU_FRAME(stage=2) -> r14 = crc_reloaded
    //    - Print CRANOS_VTX_GPU_RELOAD_OK\n + TCSBRK -> VTX_GS_VMCALL_DONE!
    c.extend_from_slice(&[0x89, 0xC0]); // mov eax, eax (zero-extend 32->64)
    c.extend_from_slice(&[0x4C, 0x8B, 0x23]); // mov r12, [rbx]
    c.extend_from_slice(&[0x49, 0x31, 0xC4]); // xor r12, rax
    c.extend_from_slice(&[0x4C, 0x89, 0x23]); // mov [rbx], r12
    c.extend_from_slice(&[0x4C, 0x8B, 0x23]); // mov r12, [rbx]

    c.push(0xBF);
    c.extend_from_slice(&(VTX_GS_FB_VA as u32).to_le_bytes());
    c.push(0xB9);
    c.extend_from_slice(&(VTX_FB_PROBE_WIDTH * VTX_FB_PROBE_HEIGHT).to_le_bytes());
    let xor_loop = c.len();
    c.extend_from_slice(&[0x81, 0x37]); // xor dword ptr [rdi], imm32
    c.extend_from_slice(&VTX_GS_RELOAD_FB_XOR.to_le_bytes());
    c.extend_from_slice(&[0x48, 0x83, 0xC7, 0x04]); // add rdi, 4
    c.extend_from_slice(&[0xFF, 0xC9]); // dec ecx
    let jnz_xor_rel = ((xor_loop as isize) - ((c.len() + 2) as isize)) as i8;
    c.extend_from_slice(&[0x75, jnz_xor_rel as u8]);

    c.push(0xB8);
    c.extend_from_slice(&(VTX_GS_VMCALL_GPU_FRAME as u32).to_le_bytes());
    c.push(0xBF);
    c.extend_from_slice(&(VTX_GS_FB_VA as u32).to_le_bytes());
    c.push(0xBE);
    c.extend_from_slice(&((VTX_FB_PROBE_HEIGHT << 16) | VTX_FB_PROBE_WIDTH).to_le_bytes());
    c.extend_from_slice(&[0xBA, 0x02, 0x00, 0x00, 0x00]); // mov edx, 2 (post-reload transfer+flush!)
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]); // vmcall (GPU_FRAME stage 2)
    c.extend_from_slice(&[0x41, 0x89, 0xC6]); // mov r14d, eax (zero-extended crc_reloaded)

    c.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00]);
    c.extend_from_slice(&[0xBF, 0x01, 0x00, 0x00, 0x00]);
    emit_lea_rsi(&mut c, &mut patches, 1);
    c.push(0xBA);
    c.extend_from_slice(&(reload_msg.len() as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x05]);

    c.extend_from_slice(&[0xB8, 0x10, 0x00, 0x00, 0x00]);
    c.extend_from_slice(&[0xBF, 0x01, 0x00, 0x00, 0x00]);
    c.extend_from_slice(&[0xBE, 0x09, 0x54, 0x00, 0x00]);
    c.extend_from_slice(&[0xBA, 0x01, 0x00, 0x00, 0x00]);
    c.extend_from_slice(&[0x0F, 0x05]);

    c.push(0xB8);
    c.extend_from_slice(&(VTX_GS_VMCALL_DONE as u32).to_le_bytes());
    c.extend_from_slice(&[0x4C, 0x89, 0xE7]); // mov rdi, r12 (mutated state)
    c.extend_from_slice(&[0x4C, 0x89, 0xEE]); // mov rsi, r13 (crc_base)
    c.extend_from_slice(&[0x4C, 0x89, 0xF2]); // mov rdx, r14 (crc_reloaded)
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]); // vmcall (DONE)
    c.extend_from_slice(&[0xEB, 0xFE]); // jmp short -2

    let mut label_offs = [0usize; 2];
    let blobs: [&[u8]; 2] = [base_msg, reload_msg];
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

    elf.extend_from_slice(&1u32.to_le_bytes());
    elf.extend_from_slice(&5u32.to_le_bytes());
    elf.extend_from_slice(&0u64.to_le_bytes());
    elf.extend_from_slice(&BASE_VADDR.to_le_bytes());
    elf.extend_from_slice(&BASE_VADDR.to_le_bytes());
    elf.extend_from_slice(&total_len.to_le_bytes());
    elf.extend_from_slice(&total_len.to_le_bytes());
    elf.extend_from_slice(&PAGE_4K.to_le_bytes());

    elf.extend_from_slice(&1u32.to_le_bytes());
    elf.extend_from_slice(&6u32.to_le_bytes());
    elf.extend_from_slice(&0u64.to_le_bytes());
    elf.extend_from_slice(&VTX_GS_RW_BASE_VA.to_le_bytes());
    elf.extend_from_slice(&VTX_GS_RW_BASE_VA.to_le_bytes());
    elf.extend_from_slice(&0u64.to_le_bytes());
    elf.extend_from_slice(&(4 * PAGE_4K).to_le_bytes());
    elf.extend_from_slice(&PAGE_4K.to_le_bytes());

    elf.extend_from_slice(&c);
    elf
}

/// Builds the SVR4 `070701` newc CPIO initramfs carrying the Ring-3 VirtIO-GPU cold-reload `/init`.
pub fn build_vtx_gpu_snap_initramfs() -> Vec<u8> {
    let init_elf = build_vtx_gpu_snap_init_elf();
    build_vtx_initramfs_with_init(&init_elf)
}

/// Pure host-testable summary evaluating all Phase 13 VirtIO-GPU + persistent cold-reload invariants.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxGpuSnapProbeSummary {
    pub checkpoint_cpl: u8,
    pub reload_cpl: u8,
    pub virtio_gpu_mmio_probed: bool,
    pub capsets_verified: bool,
    pub crc_base: u32,
    pub crc_reloaded: u32,
    pub gpu_flush_count: u32,
    pub gpu_snapshot_crc_ok: bool,
    pub persisted_bytes: usize,
    pub zero_pages_elided: u32,
    pub lz4_pages: u32,
    pub arena_bytes_mid: usize,
    pub reload_mutated: u64,
    pub reload_cow_pages: usize,
    pub reload_serial: String,
    pub reload_sentinel_preserved: bool,
    pub arena_bytes_after: usize,
}

impl VtxGpuSnapProbeSummary {
    /// Evaluates every VirtIO-GPU 2D, capset, persistent cold-reload, and zero-leak invariant.
    pub fn all_passed(&self) -> bool {
        let (exp_base, exp_reloaded, _) = expected_gpu_snap_frame_crcs();
        self.checkpoint_cpl == 3
            && self.reload_cpl == 3
            && self.virtio_gpu_mmio_probed
            && self.capsets_verified
            && self.crc_base == exp_base
            && self.crc_reloaded == exp_reloaded
            && self.crc_reloaded != self.crc_base
            && self.gpu_flush_count >= 2
            && self.gpu_snapshot_crc_ok
            && self.persisted_bytes > 0
            && self.zero_pages_elided > 0
            && self.lz4_pages > 0
            && self.arena_bytes_mid == 0
            && self.reload_mutated == (VTX_GS_BASE_SENTINEL ^ u64::from(VTX_GS_RELOAD_TAG))
            && self.reload_cow_pages >= 3
            && self.reload_serial.contains(VTX_GS_RELOAD_BANNER.trim_end())
            && self.reload_sentinel_preserved
            && self.arena_bytes_after == 0
    }
}
