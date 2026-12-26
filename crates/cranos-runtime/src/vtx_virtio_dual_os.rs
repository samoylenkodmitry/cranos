//! Pure-safe Intel VT-x Phase 19 runtime (`#![forbid(unsafe_code)]`, `#![no_std]` + `alloc`):
//! - VirtIO-PCI Modern (`1AF4:104x`) transport + PCIe capability chain (`COMMON_CFG`,
//!   `NOTIFY_CFG`, `ISR_CFG`, `DEVICE_CFG`, `MSIX_CAP`) + MSI-X Table/PBA + zero-allocation
//!   cycle-checked split-virtqueue walker.
//! - Three VirtIO-PCI Modern devices on PCIe ECAM (`0xB000_0000`) & BAR4 MMIO:
//!   - [`VtxVirtioPciBlk`] (`1AF4:1042`, `00:06.0`, BAR4 `0xD006_0000`): multi-sector CoW overlay.
//!   - [`VtxVirtioPciNet`] (`1AF4:1041`, `00:07.0`, BAR4 `0xD007_0000`): RX/TX zero-alloc ring.
//!   - [`VtxVirtioPciGpu`] (`1AF4:1050`, `00:08.0`, BAR4 `0xD008_0000`): 2D scanout + CRC32.
//! - IEEE CRC32-authenticated snapshot/restore (`CRNVTXP2`) for active VirtIO-PCI Modern buses.
//! - Embedded verified 64-bit guest images & MMIO-offset verifiers for:
//!   1. Simultaneous 4-vCPU shared-EPT SMP (`INIT-SIPI` + 4-way barrier + `2000` `lock xadd` +
//!      4-vCPU circular IPI ring + remote-AP VirtIO-PCI MSI-X delivery).
//!   2. Live VirtIO-PCI Modern ECAM discovery + MSI-X + sub-ms CoW clone isolation.
//! - Concurrent Dual-OS (`base:@linux` + `base:@windows`) isolation ledger & Phase 19 summary.

#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;

use crate::npt_plan::{PAGE_2M, PAGE_4K};
use crate::vtx_ept::{
    DEFAULT_GUEST_PAT, EFER_LMA, EFER_LME, VmcsGuestState, VmcsValidationError, VmxCapabilities,
};
use crate::vtx_gpu_snap::{
    VIRTIO_GPU_CAPSET_VENUS, VIRTIO_GPU_CAPSET_VIRGL2, VIRTIO_GPU_CMD_GET_CAPSET_INFO,
    VIRTIO_GPU_CMD_GET_DISPLAY_INFO, VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING,
    VIRTIO_GPU_CMD_RESOURCE_CREATE_2D, VIRTIO_GPU_CMD_RESOURCE_DETACH_BACKING,
    VIRTIO_GPU_CMD_RESOURCE_FLUSH, VIRTIO_GPU_CMD_RESOURCE_UNREF, VIRTIO_GPU_CMD_SET_SCANOUT,
    VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D, VIRTIO_GPU_FORMAT_B8G8R8A8_UNORM,
    VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM, VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM,
    VIRTIO_GPU_FORMAT_R8G8B8X8_UNORM, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
    VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID, VIRTIO_GPU_RESP_ERR_INVALID_SCANOUT_ID,
    VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY, VIRTIO_GPU_RESP_OK_CAPSET_INFO,
    VIRTIO_GPU_RESP_OK_DISPLAY_INFO, VIRTIO_GPU_RESP_OK_NODATA, VTX_GPU_NUM_CAPSETS,
};
use crate::vtx_mmio::crc32_ieee;
use crate::vtx_net_fb::{
    VIRTIO_NET_F_MAC, VIRTIO_NET_F_STATUS, VIRTIO_NET_HDR_BYTES, VIRTIO_NET_MAX_ETH_FRAME,
    VIRTIO_NET_MIN_ETH_FRAME, VIRTIO_NET_S_LINK_UP,
};
use crate::vtx_ovmf_platform::{
    build_vtx_e1000_echo_reply, build_vtx_e1000_frame, verify_vtx_e1000_frame,
};
use crate::vtx_pci_smp_linux::VTX_PCIE_ECAM_BASE;
use crate::vtx_smp_huge::VTX_LAPIC_MMIO_BASE;
use crate::vtx_virtio::{
    VIRTIO_BLK_F_BLK_SIZE, VIRTIO_BLK_F_FLUSH, VIRTIO_BLK_F_RO, VIRTIO_BLK_F_SEG_MAX,
    VIRTIO_BLK_F_SIZE_MAX, VIRTIO_BLK_S_IOERR, VIRTIO_BLK_S_OK, VIRTIO_BLK_S_UNSUPP,
    VIRTIO_BLK_SECTOR_BYTES, VIRTIO_BLK_T_FLUSH, VIRTIO_BLK_T_IN, VIRTIO_BLK_T_OUT,
    VIRTIO_F_VERSION_1, VIRTIO_STATUS_DRIVER_OK, VIRTIO_STATUS_FAILED, VIRTIO_STATUS_FEATURES_OK,
    VIRTQ_DESC_F_INDIRECT, VIRTQ_DESC_F_NEXT, VIRTQ_DESC_F_WRITE,
};
use crate::win_snapshot::bin::{BinReader, BinWriter};

// ============================================================================
// VirtIO-PCI Modern (`1AF4:104x`) Architectural Constants
// ============================================================================

/// VirtIO-PCI vendor ID (`0x1AF4`).
pub const VIRTIO_PCI_VENDOR_ID: u16 = 0x1AF4;
/// VirtIO-PCI Modern Network device ID (`0x1041`).
pub const VIRTIO_PCI_DEV_NET: u16 = 0x1041;
/// VirtIO-PCI Modern Block device ID (`0x1042`).
pub const VIRTIO_PCI_DEV_BLK: u16 = 0x1042;
/// VirtIO-PCI Modern GPU device ID (`0x1050`).
pub const VIRTIO_PCI_DEV_GPU: u16 = 0x1050;

/// PCI device number on Bus 0 for Modern VirtIO-Blk (`00:06.0`).
pub const VTX_VMOD_BLK_DEV: u8 = 6;
/// PCI device number on Bus 0 for Modern VirtIO-Net (`00:07.0`).
pub const VTX_VMOD_NET_DEV: u8 = 7;
/// PCI device number on Bus 0 for Modern VirtIO-GPU (`00:08.0`).
pub const VTX_VMOD_GPU_DEV: u8 = 8;

/// Default BAR4 MMIO GPA for Modern VirtIO-Blk (`00:06.0`, 16 KiB).
pub const VTX_VMOD_BLK_BAR4_GPA: u64 = 0xD006_0000;
/// Default BAR4 MMIO GPA for Modern VirtIO-Net (`00:07.0`, 16 KiB).
pub const VTX_VMOD_NET_BAR4_GPA: u64 = 0xD007_0000;
/// Default BAR4 MMIO GPA for Modern VirtIO-GPU (`00:08.0`, 16 KiB).
pub const VTX_VMOD_GPU_BAR4_GPA: u64 = 0xD008_0000;
/// Size of each VirtIO-PCI Modern BAR4 MMIO aperture (`16 KiB`).
pub const VTX_VMOD_BAR4_SIZE: u64 = 0x4000;

/// PCI Vendor-Specific capability ID (`0x09`).
pub const PCI_CAP_ID_VNDR: u8 = 0x09;
/// PCI MSI-X capability ID (`0x11`).
pub const PCI_CAP_ID_MSIX: u8 = 0x11;

/// VirtIO-PCI capability cfg_type: Common configuration (`1`).
pub const VIRTIO_PCI_CAP_COMMON_CFG: u8 = 1;
/// VirtIO-PCI capability cfg_type: Notifications (`2`).
pub const VIRTIO_PCI_CAP_NOTIFY_CFG: u8 = 2;
/// VirtIO-PCI capability cfg_type: ISR status (`3`).
pub const VIRTIO_PCI_CAP_ISR_CFG: u8 = 3;
/// VirtIO-PCI capability cfg_type: Device-specific configuration (`4`).
pub const VIRTIO_PCI_CAP_DEVICE_CFG: u8 = 4;

/// Config space offset of `COMMON_CFG` capability (`0x40`).
pub const VTX_PCI_CAP_COMMON_OFF: u8 = 0x40;
/// Config space offset of `NOTIFY_CFG` capability (`0x50`).
pub const VTX_PCI_CAP_NOTIFY_OFF: u8 = 0x50;
/// Config space offset of `ISR_CFG` capability (`0x64`).
pub const VTX_PCI_CAP_ISR_OFF: u8 = 0x64;
/// Config space offset of `DEVICE_CFG` capability (`0x74`).
pub const VTX_PCI_CAP_DEVICE_OFF: u8 = 0x74;
/// Config space offset of `MSIX_CAP` capability (`0x84`).
pub const VTX_PCI_CAP_MSIX_OFF: u8 = 0x84;

/// BAR4 offset for `virtio_pci_common_cfg` (`0x0000..0x0100`).
pub const VTX_BAR4_COMMON_OFF: u64 = 0x0000;
/// BAR4 offset for `NOTIFY_CFG` doorbells (`0x1000..0x1100`, multiplier `4`).
pub const VTX_BAR4_NOTIFY_OFF: u64 = 0x1000;
/// BAR4 offset for `ISR_CFG` (`0x2000..0x2020`).
pub const VTX_BAR4_ISR_OFF: u64 = 0x2000;
/// BAR4 offset for `DEVICE_CFG` (`0x2100..0x2200`).
pub const VTX_BAR4_DEVICE_OFF: u64 = 0x2100;
/// BAR4 offset for MSI-X Table (`0x3000..0x3040`, 4 entries × 16 B).
pub const VTX_BAR4_MSIX_TABLE_OFF: u64 = 0x3000;
/// BAR4 offset for MSI-X Pending Bit Array (`0x3800..0x3808`).
pub const VTX_BAR4_MSIX_PBA_OFF: u64 = 0x3800;

/// Number of MSI-X table vectors per VirtIO-PCI Modern device (`4`).
pub const VTX_MSIX_VECTORS: usize = 4;
/// Sentinel indicating no MSI-X vector assigned (`0xFFFF`).
pub const VIRTIO_MSI_NO_VECTOR: u16 = 0xFFFF;
/// Maximum split-virtqueue depth supported per Modern queue (`64`).
pub const VTX_VMOD_QUEUE_MAX: u16 = 64;
/// Maximum descriptor chain length per request (`16`, DoS/cycle guard).
pub const VTX_VMOD_MAX_CHAIN: usize = 16;
/// Maximum queues per VirtIO-PCI Modern device (`4`).
pub const VTX_VMOD_MAX_QUEUES: usize = 4;

/// Maximum dirty sectors held inline in [`VtxCowSectorOverlay`] (`16` = 8 KiB).
pub const VTX_VMOD_BLK_OVERLAY_CAP: usize = 16;
/// Default capacity of [`VtxVirtioPciBlk`] in 512-byte sectors (`32` = 16 KiB).
pub const VTX_VMOD_BLK_SECTORS: usize = 32;
/// Fixed inline Net TX/RX ring depth (`8` frames, strictly zero-alloc steady state).
pub const VTX_VMOD_NET_RING_CAP: usize = 8;
/// Fixed VirtIO-PCI GPU scanout width (`64`).
pub const VTX_VMOD_GPU_WIDTH: u32 = 64;
/// Fixed VirtIO-PCI GPU scanout height (`32`).
pub const VTX_VMOD_GPU_HEIGHT: u32 = 32;
/// Fixed VirtIO-PCI GPU scanout pixel buffer size (`64 * 32 * 4 = 8192` B).
pub const VTX_VMOD_GPU_PIXELS_BYTES: usize =
    (VTX_VMOD_GPU_WIDTH * VTX_VMOD_GPU_HEIGHT * 4) as usize;
/// Maximum 2D resources per [`VtxVirtioPciGpu`] (`2`, pre-allocated).
pub const VTX_VMOD_GPU_MAX_RESOURCES: usize = 2;
/// Maximum scatter-gather backing pages per GPU resource (`8`).
pub const VTX_VMOD_GPU_MAX_BACKING: usize = 8;

/// Snapshot magic header for [`VtxVirtioModernBus`] (`CRNVTXP2`).
pub const VTX_VMOD_SNAPSHOT_MAGIC: [u8; 8] = *b"CRNVTXP2";
/// Snapshot schema version for [`VtxVirtioModernBus`].
pub const VTX_VMOD_SNAPSHOT_VERSION: u32 = 1;

// ============================================================================
// Errors & MSI-X Engine (`VtxMsixTable`, `VtxMsixDelivery`)
// ============================================================================

/// Fail-closed errors returned by VirtIO-PCI Modern snapshot codecs and verifiers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VtxVirtioModernError {
    BufferTooShort,
    BadMagic,
    UnsupportedVersion(u32),
    CrcMismatch { expected: u32, actual: u32 },
    InvalidPayload(&'static str),
}

/// Decoded PCIe MSI-X interrupt delivery command ready for [`crate::vtx_smp_huge::VtxVirtualLapic`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtxMsixDelivery {
    pub dest_apic_id: u8,
    pub vector: u8,
    pub table_index: u16,
    pub device_id: u16,
}

/// Single 16-byte PCIe MSI-X Table entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtxMsixEntry {
    pub msg_addr_lo: u32,
    pub msg_addr_hi: u32,
    pub msg_data: u32,
    /// Bit 0 = Masked (`1` at reset per PCIe spec).
    pub vector_ctrl: u32,
}

impl Default for VtxMsixEntry {
    fn default() -> Self {
        Self {
            msg_addr_lo: 0,
            msg_addr_hi: 0,
            msg_data: 0,
            vector_ctrl: 1, // masked at reset
        }
    }
}

/// Pure-safe, zero-allocation 4-vector PCIe MSI-X Table + Pending Bit Array (PBA).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtxMsixTable {
    pub enabled: bool,
    pub function_mask: bool,
    pub entries: [VtxMsixEntry; VTX_MSIX_VECTORS],
    pub pba: u64,
    pub deliveries: u64,
    pub rejected_vectors: u64,
}

impl Default for VtxMsixTable {
    fn default() -> Self {
        Self::new()
    }
}

impl VtxMsixTable {
    /// Creates a reset MSI-X table with all 4 entries masked and disabled.
    pub const fn new() -> Self {
        Self {
            enabled: false,
            function_mask: false,
            entries: [VtxMsixEntry {
                msg_addr_lo: 0,
                msg_addr_hi: 0,
                msg_data: 0,
                vector_ctrl: 1,
            }; VTX_MSIX_VECTORS],
            pba: 0,
            deliveries: 0,
            rejected_vectors: 0,
        }
    }

    /// Returns the 16-bit PCI MSI-X Message Control register (`Table Size = 3`).
    pub const fn msg_ctrl(&self) -> u16 {
        let mut ctrl = (VTX_MSIX_VECTORS as u16) - 1;
        if self.function_mask {
            ctrl |= 1 << 14;
        }
        if self.enabled {
            ctrl |= 1 << 15;
        }
        ctrl
    }

    /// Updates MSI-X enable and function-mask bits from the 16-bit Message Control register.
    pub fn write_msg_ctrl(&mut self, ctrl: u16) {
        self.enabled = (ctrl & (1 << 15)) != 0;
        self.function_mask = (ctrl & (1 << 14)) != 0;
    }

    /// Reads a 32-bit dword from the MSI-X table (`offset < VTX_MSIX_VECTORS * 16`).
    #[inline]
    pub const fn read_table_u32(&self, offset: u64) -> u32 {
        let idx = (offset / 16) as usize;
        if idx >= VTX_MSIX_VECTORS {
            return 0;
        }
        let e = self.entries[idx];
        match offset & 15 {
            0 => e.msg_addr_lo,
            4 => e.msg_addr_hi,
            8 => e.msg_data,
            12 => e.vector_ctrl,
            _ => 0,
        }
    }

    /// Writes a 32-bit dword into the MSI-X table, returning any newly unmasked pending delivery.
    #[inline]
    pub fn write_table_u32(
        &mut self,
        offset: u64,
        val: u32,
        device_id: u16,
    ) -> Option<VtxMsixDelivery> {
        let idx = (offset / 16) as usize;
        if idx >= VTX_MSIX_VECTORS {
            return None;
        }
        match offset & 15 {
            0 => self.entries[idx].msg_addr_lo = val,
            4 => self.entries[idx].msg_addr_hi = val,
            8 => self.entries[idx].msg_data = val,
            12 => {
                self.entries[idx].vector_ctrl = val & 1;
                if (val & 1) == 0 && (self.pba & (1u64 << idx)) != 0 {
                    return self.fire(idx as u16, device_id);
                }
            }
            _ => {}
        }
        None
    }

    /// Fires MSI-X vector `table_index` with zero heap allocations, enforcing x86 LAPIC address
    /// (`0xFEE0_xxxx`) and valid non-exception vector (`>= 0x20`).
    #[inline]
    pub fn fire(&mut self, table_index: u16, device_id: u16) -> Option<VtxMsixDelivery> {
        let idx = usize::from(table_index);
        if idx >= VTX_MSIX_VECTORS || !self.enabled {
            return None;
        }
        let e = self.entries[idx];
        if self.function_mask || (e.vector_ctrl & 1) != 0 {
            self.pba |= 1u64 << idx;
            return None;
        }
        self.pba &= !(1u64 << idx);
        // Validate standard x86 APIC MSI address (`0xFEE0_xxxx`, high 32 bits == 0) & vector >= 0x20.
        if e.msg_addr_hi != 0 || (e.msg_addr_lo & 0xFFF0_0000) != (VTX_LAPIC_MMIO_BASE as u32) {
            self.rejected_vectors = self.rejected_vectors.saturating_add(1);
            return None;
        }
        let vector = (e.msg_data & 0xFF) as u8;
        if vector < 0x20 {
            self.rejected_vectors = self.rejected_vectors.saturating_add(1);
            return None;
        }
        let dest_apic_id = ((e.msg_addr_lo >> 12) & 0xFF) as u8;
        self.deliveries = self.deliveries.saturating_add(1);
        Some(VtxMsixDelivery {
            dest_apic_id,
            vector,
            table_index,
            device_id,
        })
    }

    pub(crate) fn encode(&self, w: &mut BinWriter) {
        w.put_u8(u8::from(self.enabled));
        w.put_u8(u8::from(self.function_mask));
        w.put_u64(self.pba);
        w.put_u64(self.deliveries);
        w.put_u64(self.rejected_vectors);
        for e in &self.entries {
            w.put_u32(e.msg_addr_lo);
            w.put_u32(e.msg_addr_hi);
            w.put_u32(e.msg_data);
            w.put_u32(e.vector_ctrl);
        }
    }

    fn decode(r: &mut BinReader<'_>) -> Result<Self, VtxVirtioModernError> {
        let en = r
            .take_u8()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("msix enabled"))?;
        let fm = r
            .take_u8()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("msix fmask"))?;
        if en > 1 || fm > 1 {
            return Err(VtxVirtioModernError::InvalidPayload("msix bool"));
        }
        let pba = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("msix pba"))?;
        let deliveries = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("msix deliveries"))?;
        let rejected_vectors = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("msix rejected"))?;
        let mut entries = [VtxMsixEntry::default(); VTX_MSIX_VECTORS];
        for e in &mut entries {
            e.msg_addr_lo = r
                .take_u32()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("msix addr_lo"))?;
            e.msg_addr_hi = r
                .take_u32()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("msix addr_hi"))?;
            e.msg_data = r
                .take_u32()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("msix data"))?;
            e.vector_ctrl = r
                .take_u32()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("msix ctrl"))?
                & 1;
        }
        Ok(Self {
            enabled: en == 1,
            function_mask: fm == 1,
            entries,
            pba,
            deliveries,
            rejected_vectors,
        })
    }
}

// ============================================================================
// VirtIO-PCI Modern Transport & Cycle-Checked Split-Virtqueue Engine
// ============================================================================

/// Single split-virtqueue descriptor (`16` bytes in guest RAM).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VirtqDesc {
    pub addr: u64,
    pub len: u32,
    pub flags: u16,
    pub next: u16,
}

/// Split-virtqueue register and index tracking state for one queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtxVirtioPciQueue {
    pub size: u16,
    pub msix_vector: u16,
    pub enable: bool,
    pub desc_addr: u64,
    pub driver_addr: u64,
    pub device_addr: u64,
    pub last_avail_idx: u16,
}

impl Default for VtxVirtioPciQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl VtxVirtioPciQueue {
    /// Creates a disabled queue with `size = VTX_VMOD_QUEUE_MAX` and `VIRTIO_MSI_NO_VECTOR`.
    pub const fn new() -> Self {
        Self {
            size: VTX_VMOD_QUEUE_MAX,
            msix_vector: VIRTIO_MSI_NO_VECTOR,
            enable: false,
            desc_addr: 0,
            driver_addr: 0,
            device_addr: 0,
            last_avail_idx: 0,
        }
    }

    pub(crate) fn is_valid_ready(&self, guest_ram_bytes: u64) -> bool {
        if !self.enable || self.size == 0 || self.size > VTX_VMOD_QUEUE_MAX {
            return false;
        }
        if !self.size.is_power_of_two() {
            return false;
        }
        let n = u64::from(self.size);
        let desc_bytes = n * 16;
        let avail_bytes = 6 + n * 2;
        let used_bytes = 6 + n * 8;
        gpa_range_valid(self.desc_addr, desc_bytes, guest_ram_bytes)
            && gpa_range_valid(self.driver_addr, avail_bytes, guest_ram_bytes)
            && gpa_range_valid(self.device_addr, used_bytes, guest_ram_bytes)
    }

    pub(crate) fn encode(&self, w: &mut BinWriter) {
        w.put_u16(self.size);
        w.put_u16(self.msix_vector);
        w.put_u8(u8::from(self.enable));
        w.put_u64(self.desc_addr);
        w.put_u64(self.driver_addr);
        w.put_u64(self.device_addr);
        w.put_u16(self.last_avail_idx);
    }

    fn decode(r: &mut BinReader<'_>) -> Result<Self, VtxVirtioModernError> {
        let size = r
            .take_u16()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("q size"))?;
        let msix_vector = r
            .take_u16()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("q msix"))?;
        let en = r
            .take_u8()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("q enable"))?;
        if en > 1 || size > VTX_VMOD_QUEUE_MAX {
            return Err(VtxVirtioModernError::InvalidPayload("q bounds"));
        }
        let desc_addr = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("q desc"))?;
        let driver_addr = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("q drv"))?;
        let device_addr = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("q dev"))?;
        let last_avail_idx = r
            .take_u16()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("q avail"))?;
        Ok(Self {
            size,
            msix_vector,
            enable: en == 1,
            desc_addr,
            driver_addr,
            device_addr,
            last_avail_idx,
        })
    }
}

#[inline]
pub(crate) const fn gpa_range_valid(gpa: u64, len: u64, ram_bytes: u64) -> bool {
    if len == 0 {
        return true;
    }
    match gpa.checked_add(len) {
        Some(end) => end <= ram_bytes && gpa >= PAGE_4K,
        None => false,
    }
}

#[inline]
pub(crate) fn read_avail_idx<R>(
    q: &VtxVirtioPciQueue,
    ram_bytes: u64,
    read_gpa: &mut R,
) -> Option<u16>
where
    R: FnMut(u64, &mut [u8]) -> bool,
{
    let addr = q.driver_addr.checked_add(2)?;
    if !gpa_range_valid(addr, 2, ram_bytes) {
        return None;
    }
    let mut b = [0u8; 2];
    if !read_gpa(addr, &mut b) {
        return None;
    }
    Some(u16::from_le_bytes(b))
}

#[inline]
pub(crate) fn read_avail_ring_head<R>(
    q: &VtxVirtioPciQueue,
    avail_idx: u16,
    ram_bytes: u64,
    read_gpa: &mut R,
) -> Option<u16>
where
    R: FnMut(u64, &mut [u8]) -> bool,
{
    let slot = u64::from(avail_idx & (q.size - 1));
    let addr = q.driver_addr.checked_add(4 + slot * 2)?;
    if !gpa_range_valid(addr, 2, ram_bytes) {
        return None;
    }
    let mut b = [0u8; 2];
    if !read_gpa(addr, &mut b) {
        return None;
    }
    let head = u16::from_le_bytes(b);
    if head >= q.size { None } else { Some(head) }
}

pub(crate) fn collect_desc_chain<R>(
    q: &VtxVirtioPciQueue,
    head: u16,
    ram_bytes: u64,
    read_gpa: &mut R,
    out: &mut [VirtqDesc; VTX_VMOD_MAX_CHAIN],
) -> Option<usize>
where
    R: FnMut(u64, &mut [u8]) -> bool,
{
    let mut cur = head;
    let mut count = 0usize;
    let mut visited = 0u64;
    loop {
        if count >= VTX_VMOD_MAX_CHAIN || cur >= q.size {
            return None;
        }
        let bit = 1u64 << cur;
        if (visited & bit) != 0 {
            return None; // cycle detected fail-closed!
        }
        visited |= bit;
        let desc_gpa = q.desc_addr.checked_add(u64::from(cur) * 16)?;
        let mut raw = [0u8; 16];
        if !read_gpa(desc_gpa, &mut raw) {
            return None;
        }
        let d = VirtqDesc {
            addr: u64::from_le_bytes(raw[0..8].try_into().unwrap()),
            len: u32::from_le_bytes(raw[8..12].try_into().unwrap()),
            flags: u16::from_le_bytes(raw[12..14].try_into().unwrap()),
            next: u16::from_le_bytes(raw[14..16].try_into().unwrap()),
        };
        if (d.flags & VIRTQ_DESC_F_INDIRECT) != 0 || d.len == 0 {
            return None;
        }
        if !gpa_range_valid(d.addr, u64::from(d.len), ram_bytes) {
            return None;
        }
        out[count] = d;
        count += 1;
        if (d.flags & VIRTQ_DESC_F_NEXT) == 0 {
            return Some(count);
        }
        cur = d.next;
    }
}

#[inline]
pub(crate) fn push_used_entry<R, W>(
    q: &VtxVirtioPciQueue,
    head: u16,
    written_bytes: u32,
    ram_bytes: u64,
    read_gpa: &mut R,
    write_gpa: &mut W,
) -> bool
where
    R: FnMut(u64, &mut [u8]) -> bool,
    W: FnMut(u64, &[u8]) -> bool,
{
    let idx_gpa = match q.device_addr.checked_add(2) {
        Some(a) if gpa_range_valid(a, 2, ram_bytes) => a,
        _ => return false,
    };
    let mut ib = [0u8; 2];
    if !read_gpa(idx_gpa, &mut ib) {
        return false;
    }
    let used_idx = u16::from_le_bytes(ib);
    let slot = u64::from(used_idx & (q.size - 1));
    let elem_gpa = match q.device_addr.checked_add(4 + slot * 8) {
        Some(a) if gpa_range_valid(a, 8, ram_bytes) => a,
        _ => return false,
    };
    let mut elem = [0u8; 8];
    elem[0..4].copy_from_slice(&u32::from(head).to_le_bytes());
    elem[4..8].copy_from_slice(&written_bytes.to_le_bytes());
    if !write_gpa(elem_gpa, &elem) {
        return false;
    }
    let next_idx = used_idx.wrapping_add(1).to_le_bytes();
    write_gpa(idx_gpa, &next_idx)
}

/// Pure-safe VirtIO 1.2 PCI Modern transport state shared by Blk, Net, and GPU devices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxVirtioPciTransport {
    pub device_id: u16,
    pub subsystem_id: u16,
    pub class_code: [u8; 3],
    pub num_queues: u16,
    pub device_features: u64,
    pub bar4_base: u64,
    bar4_sizing: bool,
    pub pci_command: u16,
    pub device_feature_select: u32,
    pub driver_feature_select: u32,
    pub driver_features: u64,
    pub msix_config: u16,
    pub device_status: u8,
    pub config_generation: u8,
    pub queue_select: u16,
    pub isr_status: u8,
    pub queues: [VtxVirtioPciQueue; VTX_VMOD_MAX_QUEUES],
    pub msix: VtxMsixTable,
    pub notifies: u64,
    pub malformed_chains: u64,
}

impl VtxVirtioPciTransport {
    /// Creates a new Modern VirtIO-PCI function at `bar4_base` with PCIe capability chain & MSI-X.
    pub const fn new(
        device_id: u16,
        subsystem_id: u16,
        class_code: [u8; 3],
        num_queues: u16,
        device_features: u64,
        bar4_base: u64,
    ) -> Self {
        Self {
            device_id,
            subsystem_id,
            class_code,
            num_queues,
            device_features: device_features | VIRTIO_F_VERSION_1,
            bar4_base,
            bar4_sizing: false,
            pci_command: 0x0002, // Memory Space enabled by default
            device_feature_select: 0,
            driver_feature_select: 0,
            driver_features: 0,
            msix_config: VIRTIO_MSI_NO_VECTOR,
            device_status: 0,
            config_generation: 0,
            queue_select: 0,
            isr_status: 0,
            queues: [VtxVirtioPciQueue::new(); VTX_VMOD_MAX_QUEUES],
            msix: VtxMsixTable::new(),
            notifies: 0,
            malformed_chains: 0,
        }
    }

    /// Resets VirtIO transport state (on `device_status = 0`), preserving PCI BAR & MSI-X config.
    pub fn reset_virtio(&mut self) {
        self.device_feature_select = 0;
        self.driver_feature_select = 0;
        self.driver_features = 0;
        self.msix_config = VIRTIO_MSI_NO_VECTOR;
        self.device_status = 0;
        self.queue_select = 0;
        self.isr_status = 0;
        self.queues = [VtxVirtioPciQueue::new(); VTX_VMOD_MAX_QUEUES];
    }

    /// Returns `true` when `gpa` lies inside this device's 16 KiB BAR4 aperture.
    #[inline]
    pub const fn contains_bar4_gpa(&self, gpa: u64) -> bool {
        self.bar4_base != 0 && gpa >= self.bar4_base && gpa < self.bar4_base + VTX_VMOD_BAR4_SIZE
    }

    /// Returns `true` when the driver negotiated `VIRTIO_F_VERSION_1` and set `DRIVER_OK`.
    #[inline]
    pub const fn is_driver_ok(&self) -> bool {
        (self.device_status as u32 & VIRTIO_STATUS_DRIVER_OK) != 0
            && (self.device_status as u32 & VIRTIO_STATUS_FAILED) == 0
            && (self.driver_features & VIRTIO_F_VERSION_1) != 0
    }

    /// Reads a 32-bit dword from this device's 4 KiB PCIe ECAM configuration space (0 allocs).
    #[inline]
    pub const fn read_ecam_u32(&self, offset: u16) -> u32 {
        let reg = offset & !3;
        match reg {
            0x00 => (VIRTIO_PCI_VENDOR_ID as u32) | ((self.device_id as u32) << 16),
            // Status: bit 4 = Capabilities List (`0x0010`).
            0x04 => (self.pci_command as u32) | (0x0010u32 << 16),
            0x08 => {
                1u32 | ((self.class_code[2] as u32) << 8)
                    | ((self.class_code[1] as u32) << 16)
                    | ((self.class_code[0] as u32) << 24)
            }
            0x0C => 0,
            // BAR4 at 0x20 (32-bit non-prefetchable MMIO, 16 KiB).
            0x20 => {
                if self.bar4_sizing {
                    !(VTX_VMOD_BAR4_SIZE as u32 - 1)
                } else {
                    (self.bar4_base as u32) & !0xF
                }
            }
            0x2C => (VIRTIO_PCI_VENDOR_ID as u32) | ((self.subsystem_id as u32) << 16),
            0x34 => VTX_PCI_CAP_COMMON_OFF as u32,
            0x3C => 0x0000_010B, // INTx pin A, line 11
            // Cap 1 @ 0x40: VIRTIO_PCI_CAP_COMMON_CFG (bar=4, off=0x0000, len=0x0100)
            0x40 => {
                (PCI_CAP_ID_VNDR as u32)
                    | ((VTX_PCI_CAP_NOTIFY_OFF as u32) << 8)
                    | (16u32 << 16)
                    | ((VIRTIO_PCI_CAP_COMMON_CFG as u32) << 24)
            }
            0x44 => 4, // bar = 4
            0x48 => VTX_BAR4_COMMON_OFF as u32,
            0x4C => 0x0100,
            // Cap 2 @ 0x50: VIRTIO_PCI_CAP_NOTIFY_CFG (bar=4, off=0x1000, len=0x0100, mult=4)
            0x50 => {
                (PCI_CAP_ID_VNDR as u32)
                    | ((VTX_PCI_CAP_ISR_OFF as u32) << 8)
                    | (20u32 << 16)
                    | ((VIRTIO_PCI_CAP_NOTIFY_CFG as u32) << 24)
            }
            0x54 => 4,
            0x58 => VTX_BAR4_NOTIFY_OFF as u32,
            0x5C => 0x0100,
            0x60 => 4, // notify_off_multiplier = 4
            // Cap 3 @ 0x64: VIRTIO_PCI_CAP_ISR_CFG (bar=4, off=0x2000, len=0x0020)
            0x64 => {
                (PCI_CAP_ID_VNDR as u32)
                    | ((VTX_PCI_CAP_DEVICE_OFF as u32) << 8)
                    | (16u32 << 16)
                    | ((VIRTIO_PCI_CAP_ISR_CFG as u32) << 24)
            }
            0x68 => 4,
            0x6C => VTX_BAR4_ISR_OFF as u32,
            0x70 => 0x0020,
            // Cap 4 @ 0x74: VIRTIO_PCI_CAP_DEVICE_CFG (bar=4, off=0x2100, len=0x0100)
            0x74 => {
                (PCI_CAP_ID_VNDR as u32)
                    | ((VTX_PCI_CAP_MSIX_OFF as u32) << 8)
                    | (16u32 << 16)
                    | ((VIRTIO_PCI_CAP_DEVICE_CFG as u32) << 24)
            }
            0x78 => 4,
            0x7C => VTX_BAR4_DEVICE_OFF as u32,
            0x80 => 0x0100,
            // Cap 5 @ 0x84: PCI_CAP_ID_MSIX (4 vectors, table @ BAR4+0x3000, PBA @ BAR4+0x3800)
            0x84 => (PCI_CAP_ID_MSIX as u32) | ((self.msix.msg_ctrl() as u32) << 16),
            0x88 => (VTX_BAR4_MSIX_TABLE_OFF as u32) | 4,
            0x8C => (VTX_BAR4_MSIX_PBA_OFF as u32) | 4,
            _ => 0,
        }
    }

    /// Writes a 32-bit dword into this device's PCIe ECAM configuration space (0 allocs).
    #[inline]
    pub fn write_ecam_u32(&mut self, offset: u16, val: u32) {
        let reg = offset & !3;
        match reg {
            0x04 => self.pci_command = (val & 0x0407) as u16,
            0x20 => {
                if val == 0xFFFF_FFFF {
                    self.bar4_sizing = true;
                } else {
                    self.bar4_sizing = false;
                    let aligned = u64::from(val & !(VTX_VMOD_BAR4_SIZE as u32 - 1));
                    if aligned != 0 {
                        self.bar4_base = aligned;
                    }
                }
            }
            0x84 => {
                self.msix.write_msg_ctrl((val >> 16) as u16);
            }
            _ => {}
        }
    }

    /// Reads a 32-bit dword from `virtio_pci_common_cfg` (`0x00..0x38`, 0 allocs).
    #[inline]
    pub const fn read_common_u32(&self, off: u64) -> u32 {
        let q = self.selected_queue();
        match off & !3 {
            0x00 => self.device_feature_select,
            0x04 => match self.device_feature_select {
                0 => self.device_features as u32,
                1 => (self.device_features >> 32) as u32,
                _ => 0,
            },
            0x08 => self.driver_feature_select,
            0x0C => match self.driver_feature_select {
                0 => self.driver_features as u32,
                1 => (self.driver_features >> 32) as u32,
                _ => 0,
            },
            0x10 => (self.msix_config as u32) | ((self.num_queues as u32) << 16),
            0x14 => {
                (self.device_status as u32)
                    | ((self.config_generation as u32) << 8)
                    | ((self.queue_select as u32) << 16)
            }
            0x18 => {
                let sz = if (self.queue_select as usize) < (self.num_queues as usize) {
                    q.size
                } else {
                    0
                };
                (sz as u32) | ((q.msix_vector as u32) << 16)
            }
            0x1C => (if q.enable { 1u32 } else { 0u32 }) | ((self.queue_select as u32) << 16),
            0x20 => q.desc_addr as u32,
            0x24 => (q.desc_addr >> 32) as u32,
            0x28 => q.driver_addr as u32,
            0x2C => (q.driver_addr >> 32) as u32,
            0x30 => q.device_addr as u32,
            0x34 => (q.device_addr >> 32) as u32,
            _ => 0,
        }
    }

    /// Writes a 1/2/4-byte value into `virtio_pci_common_cfg` (0 allocs).
    #[inline]
    pub fn write_common(&mut self, off: u64, width: u8, val: u32) {
        let shift = ((off & 3) * 8) as u32;
        let mask: u32 = match width {
            1 => 0xFF << shift,
            2 => 0xFFFF << shift,
            _ => 0xFFFF_FFFF,
        };
        let aligned = off & !3;
        let merged = (self.read_common_u32(aligned) & !mask) | ((val << shift) & mask);
        let qsel = self.queue_select as usize;
        match aligned {
            0x00 => self.device_feature_select = merged,
            0x08 => self.driver_feature_select = merged,
            0x0C => {
                let allowed = match self.driver_feature_select {
                    0 => self.device_features as u32,
                    1 => (self.device_features >> 32) as u32,
                    _ => 0,
                };
                let accepted = merged & allowed;
                if self.driver_feature_select == 0 {
                    self.driver_features =
                        (self.driver_features & 0xFFFF_FFFF_0000_0000) | u64::from(accepted);
                } else if self.driver_feature_select == 1 {
                    self.driver_features = (self.driver_features & 0x0000_0000_FFFF_FFFF)
                        | (u64::from(accepted) << 32);
                }
            }
            0x10 => self.msix_config = merged as u16,
            0x14 => {
                // Handle byte/word/dword writes cleanly (status @ +0x14, queue_select @ +0x16).
                if (mask & 0xFF) != 0 {
                    let st = (merged & 0xFF) as u8;
                    if st == 0 {
                        self.reset_virtio();
                        return;
                    }
                    // Reject FEATURES_OK if driver did not negotiate VIRTIO_F_VERSION_1.
                    if (st as u32 & VIRTIO_STATUS_FEATURES_OK) != 0
                        && (self.driver_features & VIRTIO_F_VERSION_1) == 0
                    {
                        self.device_status = st & !(VIRTIO_STATUS_FEATURES_OK as u8);
                    } else {
                        self.device_status = st;
                    }
                }
                if (mask & 0xFFFF_0000) != 0 {
                    self.queue_select = (merged >> 16) as u16;
                }
            }
            0x18 => {
                if qsel < (self.num_queues as usize) && qsel < VTX_VMOD_MAX_QUEUES {
                    let sz = (merged & 0xFFFF) as u16;
                    if sz > 0 && sz <= VTX_VMOD_QUEUE_MAX && sz.is_power_of_two() {
                        self.queues[qsel].size = sz;
                    }
                    self.queues[qsel].msix_vector = (merged >> 16) as u16;
                }
            }
            0x1C => {
                if qsel < (self.num_queues as usize)
                    && qsel < VTX_VMOD_MAX_QUEUES
                    && (mask & 0xFFFF) != 0
                {
                    let en = (merged & 0xFFFF) != 0;
                    if en && !self.queues[qsel].enable {
                        self.queues[qsel].last_avail_idx = 0;
                    }
                    self.queues[qsel].enable = en;
                }
            }
            0x20 => {
                if qsel < (self.num_queues as usize) && qsel < VTX_VMOD_MAX_QUEUES {
                    self.queues[qsel].desc_addr =
                        (self.queues[qsel].desc_addr & 0xFFFF_FFFF_0000_0000) | u64::from(merged);
                }
            }
            0x24 => {
                if qsel < (self.num_queues as usize) && qsel < VTX_VMOD_MAX_QUEUES {
                    self.queues[qsel].desc_addr = (self.queues[qsel].desc_addr
                        & 0x0000_0000_FFFF_FFFF)
                        | (u64::from(merged) << 32);
                }
            }
            0x28 => {
                if qsel < (self.num_queues as usize) && qsel < VTX_VMOD_MAX_QUEUES {
                    self.queues[qsel].driver_addr =
                        (self.queues[qsel].driver_addr & 0xFFFF_FFFF_0000_0000) | u64::from(merged);
                }
            }
            0x2C => {
                if qsel < (self.num_queues as usize) && qsel < VTX_VMOD_MAX_QUEUES {
                    self.queues[qsel].driver_addr = (self.queues[qsel].driver_addr
                        & 0x0000_0000_FFFF_FFFF)
                        | (u64::from(merged) << 32);
                }
            }
            0x30 => {
                if qsel < (self.num_queues as usize) && qsel < VTX_VMOD_MAX_QUEUES {
                    self.queues[qsel].device_addr =
                        (self.queues[qsel].device_addr & 0xFFFF_FFFF_0000_0000) | u64::from(merged);
                }
            }
            0x34 if qsel < (self.num_queues as usize) && qsel < VTX_VMOD_MAX_QUEUES => {
                self.queues[qsel].device_addr = (self.queues[qsel].device_addr
                    & 0x0000_0000_FFFF_FFFF)
                    | (u64::from(merged) << 32);
            }
            _ => {}
        }
    }

    #[inline]
    const fn selected_queue(&self) -> VtxVirtioPciQueue {
        let idx = self.queue_select as usize;
        if idx < VTX_VMOD_MAX_QUEUES {
            self.queues[idx]
        } else {
            VtxVirtioPciQueue::new()
        }
    }

    /// Raises interrupt for `queue_idx`, delivering MSI-X if enabled or latching `isr_status`.
    #[inline]
    pub fn raise_queue_irq(&mut self, queue_idx: usize) -> Option<VtxMsixDelivery> {
        self.isr_status |= 1;
        if queue_idx < VTX_VMOD_MAX_QUEUES {
            let vec_idx = self.queues[queue_idx].msix_vector;
            if vec_idx != VIRTIO_MSI_NO_VECTOR {
                return self.msix.fire(vec_idx, self.device_id);
            }
        }
        None
    }

    pub(crate) fn encode(&self, w: &mut BinWriter) {
        w.put_u16(self.device_id);
        w.put_u16(self.subsystem_id);
        w.put_u16(self.num_queues);
        w.put_u64(self.device_features);
        w.put_u64(self.bar4_base);
        w.put_u16(self.pci_command);
        w.put_u32(self.device_feature_select);
        w.put_u32(self.driver_feature_select);
        w.put_u64(self.driver_features);
        w.put_u16(self.msix_config);
        w.put_u8(self.device_status);
        w.put_u8(self.config_generation);
        w.put_u16(self.queue_select);
        w.put_u8(self.isr_status);
        w.put_u64(self.notifies);
        w.put_u64(self.malformed_chains);
        for q in &self.queues {
            q.encode(w);
        }
        self.msix.encode(w);
    }

    pub(crate) fn decode(
        r: &mut BinReader<'_>,
        expected_dev_id: u16,
        expected_sub_id: u16,
        class_code: [u8; 3],
    ) -> Result<Self, VtxVirtioModernError> {
        let device_id = r
            .take_u16()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("tr dev_id"))?;
        let subsystem_id = r
            .take_u16()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("tr sub_id"))?;
        if device_id != expected_dev_id || subsystem_id != expected_sub_id {
            return Err(VtxVirtioModernError::InvalidPayload("tr id mismatch"));
        }
        let num_queues = r
            .take_u16()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("tr nq"))?;
        if num_queues == 0 || (num_queues as usize) > VTX_VMOD_MAX_QUEUES {
            return Err(VtxVirtioModernError::InvalidPayload("tr nq range"));
        }
        let device_features = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("tr dev_feat"))?;
        let bar4_base = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("tr bar4"))?;
        let pci_command = r
            .take_u16()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("tr cmd"))?;
        let device_feature_select = r
            .take_u32()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("tr dfsel"))?;
        let driver_feature_select = r
            .take_u32()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("tr drfsel"))?;
        let driver_features = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("tr drv_feat"))?;
        let msix_config = r
            .take_u16()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("tr msix_cfg"))?;
        let device_status = r
            .take_u8()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("tr status"))?;
        let config_generation = r
            .take_u8()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("tr cgen"))?;
        let queue_select = r
            .take_u16()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("tr qsel"))?;
        let isr_status = r
            .take_u8()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("tr isr"))?;
        let notifies = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("tr notifies"))?;
        let malformed_chains = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("tr malformed"))?;
        let mut queues = [VtxVirtioPciQueue::new(); VTX_VMOD_MAX_QUEUES];
        for q in &mut queues {
            *q = VtxVirtioPciQueue::decode(r)?;
        }
        let msix = VtxMsixTable::decode(r)?;
        Ok(Self {
            device_id,
            subsystem_id,
            class_code,
            num_queues,
            device_features,
            bar4_base,
            bar4_sizing: false,
            pci_command,
            device_feature_select,
            driver_feature_select,
            driver_features,
            msix_config,
            device_status,
            config_generation,
            queue_select,
            isr_status,
            queues,
            msix,
            notifies,
            malformed_chains,
        })
    }
}

// ============================================================================
// Device 1: Modern VirtIO-PCI Block (`1AF4:1042`) with Inline CoW Overlay
// ============================================================================

/// Inline dirty-sector CoW overlay supporting zero-alloc steady-state reads and writes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxCowSectorOverlay {
    sectors: Vec<[u8; VIRTIO_BLK_SECTOR_BYTES]>,
    lbas: [u64; VTX_VMOD_BLK_OVERLAY_CAP],
    count: usize,
}

impl Default for VtxCowSectorOverlay {
    fn default() -> Self {
        Self::new()
    }
}

impl VtxCowSectorOverlay {
    /// Allocates fixed inline capacity (`16` sectors) once so steady-state writes do 0 allocs.
    pub fn new() -> Self {
        Self {
            sectors: vec![[0u8; VIRTIO_BLK_SECTOR_BYTES]; VTX_VMOD_BLK_OVERLAY_CAP],
            lbas: [u64::MAX; VTX_VMOD_BLK_OVERLAY_CAP],
            count: 0,
        }
    }

    /// Returns number of dirty CoW sectors currently stored in this overlay.
    pub const fn len(&self) -> usize {
        self.count
    }

    /// Returns `true` when no sectors have been written into this overlay.
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Looks up a dirty sector in the overlay with zero heap allocations.
    #[inline]
    pub fn get(&self, lba: u64) -> Option<&[u8; VIRTIO_BLK_SECTOR_BYTES]> {
        let mut i = 0;
        while i < self.count {
            if self.lbas[i] == lba {
                return Some(&self.sectors[i]);
            }
            i += 1;
        }
        None
    }

    /// Inserts or updates a dirty sector in-place with zero heap allocations (returns `false` if full).
    #[inline]
    pub fn put(&mut self, lba: u64, data: &[u8; VIRTIO_BLK_SECTOR_BYTES]) -> bool {
        let mut i = 0;
        while i < self.count {
            if self.lbas[i] == lba {
                self.sectors[i].copy_from_slice(data);
                return true;
            }
            i += 1;
        }
        if self.count >= VTX_VMOD_BLK_OVERLAY_CAP {
            return false;
        }
        self.lbas[self.count] = lba;
        self.sectors[self.count].copy_from_slice(data);
        self.count += 1;
        true
    }
}

/// Modern VirtIO-PCI Block device (`1AF4:1042`, `00:06.0`, BAR4 `0xD006_0000`, MSI-X).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxVirtioPciBlk {
    pub transport: VtxVirtioPciTransport,
    pub read_only: bool,
    pub capacity_sectors: u64,
    base_sectors: Vec<[u8; VIRTIO_BLK_SECTOR_BYTES]>,
    pub cow_overlay: VtxCowSectorOverlay,
    pub reads_ok: u64,
    pub writes_ok: u64,
    pub flushes_ok: u64,
    pub io_errors: u64,
}

impl VtxVirtioPciBlk {
    /// Creates a new Modern VirtIO-PCI Block device with deterministic base sector 0 magic.
    pub fn new(bar4_base: u64, read_only: bool) -> Self {
        let mut features = VIRTIO_F_VERSION_1
            | VIRTIO_BLK_F_SIZE_MAX
            | VIRTIO_BLK_F_SEG_MAX
            | VIRTIO_BLK_F_BLK_SIZE
            | VIRTIO_BLK_F_FLUSH;
        if read_only {
            features |= VIRTIO_BLK_F_RO;
        }
        let mut base = vec![[0u8; VIRTIO_BLK_SECTOR_BYTES]; VTX_VMOD_BLK_SECTORS];
        base[0][0..8].copy_from_slice(b"CRANVMOD");
        base[0][8..16].copy_from_slice(&0x1AF4_1042_0000_0019u64.to_le_bytes());
        Self {
            transport: VtxVirtioPciTransport::new(
                VIRTIO_PCI_DEV_BLK,
                2,
                [0x01, 0x00, 0x00],
                1,
                features,
                bar4_base,
            ),
            read_only,
            capacity_sectors: VTX_VMOD_BLK_SECTORS as u64,
            base_sectors: base,
            cow_overlay: VtxCowSectorOverlay::new(),
            reads_ok: 0,
            writes_ok: 0,
            flushes_ok: 0,
            io_errors: 0,
        }
    }

    /// Reads one 512-byte sector (CoW overlay first, then immutable base) with zero allocations.
    #[inline]
    pub fn read_sector(&self, lba: u64, dst: &mut [u8; VIRTIO_BLK_SECTOR_BYTES]) -> bool {
        if lba >= self.capacity_sectors {
            return false;
        }
        if let Some(ov) = self.cow_overlay.get(lba) {
            dst.copy_from_slice(ov);
        } else {
            dst.copy_from_slice(&self.base_sectors[lba as usize]);
        }
        true
    }

    /// Reads the first `u64` of `lba` (convenience helper for probe verification).
    #[inline]
    pub fn read_sector_u64(&self, lba: u64) -> Option<u64> {
        let mut buf = [0u8; VIRTIO_BLK_SECTOR_BYTES];
        if !self.read_sector(lba, &mut buf) {
            return None;
        }
        Some(u64::from_le_bytes(buf[0..8].try_into().unwrap()))
    }

    /// Reads a 32-bit dword from BAR4 (`COMMON`/`ISR`/`DEVICE`/`MSIX_TABLE`/`MSIX_PBA`).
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
                0x00 => self.capacity_sectors as u32,
                0x04 => (self.capacity_sectors >> 32) as u32,
                0x08 => 4096, // size_max
                0x0C => 8,    // seg_max
                0x14 => VIRTIO_BLK_SECTOR_BYTES as u32,
                _ => 0,
            }
        } else if (VTX_BAR4_MSIX_TABLE_OFF..VTX_BAR4_MSIX_TABLE_OFF + 0x40).contains(&offset) {
            self.transport
                .msix
                .read_table_u32(offset - VTX_BAR4_MSIX_TABLE_OFF)
        } else if (VTX_BAR4_MSIX_PBA_OFF..VTX_BAR4_MSIX_PBA_OFF + 8).contains(&offset) {
            let rel = offset - VTX_BAR4_MSIX_PBA_OFF;
            if rel < 4 {
                self.transport.msix.pba as u32
            } else {
                (self.transport.msix.pba >> 32) as u32
            }
        } else {
            0
        }
    }

    /// Writes to BAR4, processing Queue 0 on `NOTIFY_CFG` with strictly zero heap allocations.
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
            self.transport.write_common(offset, width, val);
            None
        } else if (VTX_BAR4_NOTIFY_OFF..VTX_BAR4_NOTIFY_OFF + 0x100).contains(&offset) {
            self.transport.notifies = self.transport.notifies.saturating_add(1);
            let q_idx = ((offset - VTX_BAR4_NOTIFY_OFF) / 4) as usize;
            if q_idx == 0 {
                self.process_queue0(ram_bytes, read_gpa, write_gpa)
            } else {
                None
            }
        } else if (VTX_BAR4_MSIX_TABLE_OFF..VTX_BAR4_MSIX_TABLE_OFF + 0x40).contains(&offset) {
            let dev_id = self.transport.device_id;
            self.transport
                .msix
                .write_table_u32(offset - VTX_BAR4_MSIX_TABLE_OFF, val, dev_id)
        } else {
            None
        }
    }

    fn process_queue0<R, W>(
        &mut self,
        ram_bytes: u64,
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
        let q = self.transport.queues[0];
        if !q.is_valid_ready(ram_bytes) {
            return None;
        }
        let avail_idx = read_avail_idx(&q, ram_bytes, read_gpa)?;
        let mut completed = 0u32;
        let mut chain = [VirtqDesc::default(); VTX_VMOD_MAX_CHAIN];
        let mut sec_buf = [0u8; VIRTIO_BLK_SECTOR_BYTES];

        while self.transport.queues[0].last_avail_idx != avail_idx && completed < u32::from(q.size)
        {
            let cur_avail = self.transport.queues[0].last_avail_idx;
            self.transport.queues[0].last_avail_idx = cur_avail.wrapping_add(1);

            let Some(head) = read_avail_ring_head(&q, cur_avail, ram_bytes, read_gpa) else {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                break;
            };
            let Some(n_desc) = collect_desc_chain(&q, head, ram_bytes, read_gpa, &mut chain) else {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                continue;
            };
            let mut written_bytes = 0u32;
            let status_desc = chain[n_desc - 1];
            let status_valid =
                (status_desc.flags & VIRTQ_DESC_F_WRITE) != 0 && status_desc.len >= 1;

            let mut hdr_raw = [0u8; 16];
            let status = if n_desc < 2
                || !status_valid
                || (chain[0].flags & VIRTQ_DESC_F_WRITE) != 0
                || chain[0].len != 16
                || !read_gpa(chain[0].addr, &mut hdr_raw)
            {
                self.io_errors = self.io_errors.saturating_add(1);
                VIRTIO_BLK_S_IOERR
            } else {
                let req_type = u32::from_le_bytes(hdr_raw[0..4].try_into().unwrap());
                let start_lba = u64::from_le_bytes(hdr_raw[8..16].try_into().unwrap());
                match req_type {
                    VIRTIO_BLK_T_FLUSH => {
                        self.flushes_ok = self.flushes_ok.saturating_add(1);
                        VIRTIO_BLK_S_OK
                    }
                    VIRTIO_BLK_T_IN => {
                        let mut lba = start_lba;
                        let mut ok = n_desc >= 3;
                        let mut di = 1;
                        while ok && di < n_desc - 1 {
                            let d = chain[di];
                            if (d.flags & VIRTQ_DESC_F_WRITE) == 0
                                || d.len == 0
                                || !d.len.is_multiple_of(VIRTIO_BLK_SECTOR_BYTES as u32)
                            {
                                ok = false;
                                break;
                            }
                            let nsec = (d.len as usize) / VIRTIO_BLK_SECTOR_BYTES;
                            let mut s = 0;
                            while s < nsec {
                                if !self.read_sector(lba, &mut sec_buf)
                                    || !write_gpa(
                                        d.addr + (s * VIRTIO_BLK_SECTOR_BYTES) as u64,
                                        &sec_buf,
                                    )
                                {
                                    ok = false;
                                    break;
                                }
                                lba = lba.saturating_add(1);
                                written_bytes =
                                    written_bytes.saturating_add(VIRTIO_BLK_SECTOR_BYTES as u32);
                                s += 1;
                            }
                            di += 1;
                        }
                        if ok {
                            self.reads_ok = self.reads_ok.saturating_add(1);
                            VIRTIO_BLK_S_OK
                        } else {
                            self.io_errors = self.io_errors.saturating_add(1);
                            VIRTIO_BLK_S_IOERR
                        }
                    }
                    VIRTIO_BLK_T_OUT => {
                        if self.read_only {
                            self.io_errors = self.io_errors.saturating_add(1);
                            VIRTIO_BLK_S_UNSUPP
                        } else {
                            let mut lba = start_lba;
                            let mut ok = n_desc >= 3;
                            let mut di = 1;
                            while ok && di < n_desc - 1 {
                                let d = chain[di];
                                if (d.flags & VIRTQ_DESC_F_WRITE) != 0
                                    || d.len == 0
                                    || !d.len.is_multiple_of(VIRTIO_BLK_SECTOR_BYTES as u32)
                                {
                                    ok = false;
                                    break;
                                }
                                let nsec = (d.len as usize) / VIRTIO_BLK_SECTOR_BYTES;
                                let mut s = 0;
                                while s < nsec {
                                    if lba >= self.capacity_sectors
                                        || !read_gpa(
                                            d.addr + (s * VIRTIO_BLK_SECTOR_BYTES) as u64,
                                            &mut sec_buf,
                                        )
                                        || !self.cow_overlay.put(lba, &sec_buf)
                                    {
                                        ok = false;
                                        break;
                                    }
                                    lba = lba.saturating_add(1);
                                    s += 1;
                                }
                                di += 1;
                            }
                            if ok {
                                self.writes_ok = self.writes_ok.saturating_add(1);
                                VIRTIO_BLK_S_OK
                            } else {
                                self.io_errors = self.io_errors.saturating_add(1);
                                VIRTIO_BLK_S_IOERR
                            }
                        }
                    }
                    _ => {
                        self.io_errors = self.io_errors.saturating_add(1);
                        VIRTIO_BLK_S_UNSUPP
                    }
                }
            };

            if status_valid {
                let _ = write_gpa(status_desc.addr, &[status]);
                written_bytes = written_bytes.saturating_add(1);
            }
            if push_used_entry(&q, head, written_bytes, ram_bytes, read_gpa, write_gpa) {
                completed += 1;
            }
        }

        if completed > 0 {
            self.transport.raise_queue_irq(0)
        } else {
            None
        }
    }

    pub(crate) fn encode(&self, w: &mut BinWriter) {
        self.transport.encode(w);
        w.put_u8(u8::from(self.read_only));
        w.put_u64(self.capacity_sectors);
        w.put_u64(self.reads_ok);
        w.put_u64(self.writes_ok);
        w.put_u64(self.flushes_ok);
        w.put_u64(self.io_errors);
        w.put_u32(self.cow_overlay.count as u32);
        for i in 0..self.cow_overlay.count {
            w.put_u64(self.cow_overlay.lbas[i]);
            w.put_raw(&self.cow_overlay.sectors[i]);
        }
    }

    fn decode(r: &mut BinReader<'_>) -> Result<Self, VtxVirtioModernError> {
        let transport =
            VtxVirtioPciTransport::decode(r, VIRTIO_PCI_DEV_BLK, 2, [0x01, 0x00, 0x00])?;
        let ro = r
            .take_u8()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("blk ro"))?;
        if ro > 1 {
            return Err(VtxVirtioModernError::InvalidPayload("blk ro bool"));
        }
        let capacity_sectors = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("blk cap"))?;
        if capacity_sectors != VTX_VMOD_BLK_SECTORS as u64 {
            return Err(VtxVirtioModernError::InvalidPayload("blk cap mismatch"));
        }
        let reads_ok = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("blk reads"))?;
        let writes_ok = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("blk writes"))?;
        let flushes_ok = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("blk flushes"))?;
        let io_errors = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("blk errs"))?;
        let ov_count = r
            .take_u32()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("blk ov_n"))?
            as usize;
        if ov_count > VTX_VMOD_BLK_OVERLAY_CAP {
            return Err(VtxVirtioModernError::InvalidPayload("blk ov_n cap"));
        }
        let mut dev = Self::new(transport.bar4_base, ro == 1);
        dev.transport = transport;
        dev.reads_ok = reads_ok;
        dev.writes_ok = writes_ok;
        dev.flushes_ok = flushes_ok;
        dev.io_errors = io_errors;
        for _ in 0..ov_count {
            let lba = r
                .take_u64()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("blk ov_lba"))?;
            if lba >= capacity_sectors {
                return Err(VtxVirtioModernError::InvalidPayload("blk ov_lba range"));
            }
            let bytes = r
                .take_slice(VIRTIO_BLK_SECTOR_BYTES)
                .map_err(|_| VtxVirtioModernError::InvalidPayload("blk ov_data"))?;
            if bytes.len() != VIRTIO_BLK_SECTOR_BYTES {
                return Err(VtxVirtioModernError::InvalidPayload("blk ov_len"));
            }
            let mut sec = [0u8; VIRTIO_BLK_SECTOR_BYTES];
            sec.copy_from_slice(bytes);
            let _ = dev.cow_overlay.put(lba, &sec);
        }
        Ok(dev)
    }
}

// ============================================================================
// Device 2: Modern VirtIO-PCI Network (`1AF4:1041`) with Zero-Alloc Ring
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
struct NetFrameSlot {
    len: usize,
    data: [u8; VIRTIO_NET_MAX_ETH_FRAME],
}

impl Default for NetFrameSlot {
    fn default() -> Self {
        Self {
            len: 0,
            data: [0u8; VIRTIO_NET_MAX_ETH_FRAME],
        }
    }
}

/// Modern VirtIO-PCI Network device (`1AF4:1041`, `00:07.0`, BAR4 `0xD007_0000`, RX Q0 + TX Q1, MSI-X).
#[derive(Clone, Debug)]
pub struct VtxVirtioPciNet {
    pub transport: VtxVirtioPciTransport,
    pub mac: [u8; 6],
    tx_ring: Vec<NetFrameSlot>,
    tx_head: usize,
    tx_len: usize,
    pub tx_frames_ok: u64,
    pub tx_bytes: u64,
    pub rx_frames_ok: u64,
    pub rx_bytes: u64,
    pub tx_dropped: u64,
    pub rx_dropped: u64,
}

impl PartialEq for VtxVirtioPciNet {
    fn eq(&self, other: &Self) -> bool {
        self.transport == other.transport
            && self.mac == other.mac
            && self.tx_frames_ok == other.tx_frames_ok
            && self.tx_bytes == other.tx_bytes
            && self.rx_frames_ok == other.rx_frames_ok
            && self.rx_bytes == other.rx_bytes
            && self.tx_dropped == other.tx_dropped
            && self.rx_dropped == other.rx_dropped
    }
}

impl Eq for VtxVirtioPciNet {}

impl VtxVirtioPciNet {
    /// Creates a new Modern VirtIO-PCI Network device with pre-allocated inline TX ring (0 allocs steady state).
    pub fn new(bar4_base: u64, mac: [u8; 6]) -> Self {
        let features = VIRTIO_F_VERSION_1 | VIRTIO_NET_F_MAC | VIRTIO_NET_F_STATUS;
        Self {
            transport: VtxVirtioPciTransport::new(
                VIRTIO_PCI_DEV_NET,
                1,
                [0x02, 0x00, 0x00],
                2,
                features,
                bar4_base,
            ),
            mac,
            tx_ring: vec![NetFrameSlot::default(); VTX_VMOD_NET_RING_CAP],
            tx_head: 0,
            tx_len: 0,
            tx_frames_ok: 0,
            tx_bytes: 0,
            rx_frames_ok: 0,
            rx_bytes: 0,
            tx_dropped: 0,
            rx_dropped: 0,
        }
    }

    /// Pops the oldest transmitted guest Ethernet frame into `dst` with zero heap allocations.
    #[inline]
    pub fn pop_tx_frame_into(&mut self, dst: &mut [u8]) -> Option<usize> {
        if self.tx_len == 0 {
            return None;
        }
        let slot = &self.tx_ring[self.tx_head];
        let n = slot.len;
        if dst.len() < n {
            return None;
        }
        dst[..n].copy_from_slice(&slot.data[..n]);
        self.tx_head = (self.tx_head + 1) % VTX_VMOD_NET_RING_CAP;
        self.tx_len -= 1;
        Some(n)
    }

    /// Reads a 32-bit dword from BAR4 (`COMMON`/`ISR`/`DEVICE`/`MSIX_TABLE`/`MSIX_PBA`).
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
                0x00 => u32::from_le_bytes([self.mac[0], self.mac[1], self.mac[2], self.mac[3]]),
                0x04 => {
                    u32::from(self.mac[4])
                        | (u32::from(self.mac[5]) << 8)
                        | (u32::from(VIRTIO_NET_S_LINK_UP) << 16)
                }
                _ => 0,
            }
        } else if (VTX_BAR4_MSIX_TABLE_OFF..VTX_BAR4_MSIX_TABLE_OFF + 0x40).contains(&offset) {
            self.transport
                .msix
                .read_table_u32(offset - VTX_BAR4_MSIX_TABLE_OFF)
        } else if (VTX_BAR4_MSIX_PBA_OFF..VTX_BAR4_MSIX_PBA_OFF + 8).contains(&offset) {
            let rel = offset - VTX_BAR4_MSIX_PBA_OFF;
            if rel < 4 {
                self.transport.msix.pba as u32
            } else {
                (self.transport.msix.pba >> 32) as u32
            }
        } else {
            0
        }
    }

    /// Writes to BAR4, draining TX Queue 1 on notify with strictly zero heap allocations.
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
            self.transport.write_common(offset, width, val);
            None
        } else if (VTX_BAR4_NOTIFY_OFF..VTX_BAR4_NOTIFY_OFF + 0x100).contains(&offset) {
            self.transport.notifies = self.transport.notifies.saturating_add(1);
            let q_idx = ((offset - VTX_BAR4_NOTIFY_OFF) / 4) as usize;
            if q_idx == 1 {
                self.process_tx_queue(ram_bytes, read_gpa, write_gpa)
            } else {
                None
            }
        } else if (VTX_BAR4_MSIX_TABLE_OFF..VTX_BAR4_MSIX_TABLE_OFF + 0x40).contains(&offset) {
            let dev_id = self.transport.device_id;
            self.transport
                .msix
                .write_table_u32(offset - VTX_BAR4_MSIX_TABLE_OFF, val, dev_id)
        } else {
            None
        }
    }

    fn process_tx_queue<R, W>(
        &mut self,
        ram_bytes: u64,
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
        if !q.is_valid_ready(ram_bytes) {
            return None;
        }
        let avail_idx = read_avail_idx(&q, ram_bytes, read_gpa)?;
        let mut completed = 0u32;
        let mut chain = [VirtqDesc::default(); VTX_VMOD_MAX_CHAIN];
        let mut staging = [0u8; VIRTIO_NET_HDR_BYTES + VIRTIO_NET_MAX_ETH_FRAME];

        while self.transport.queues[1].last_avail_idx != avail_idx && completed < u32::from(q.size)
        {
            let cur_avail = self.transport.queues[1].last_avail_idx;
            self.transport.queues[1].last_avail_idx = cur_avail.wrapping_add(1);

            let Some(head) = read_avail_ring_head(&q, cur_avail, ram_bytes, read_gpa) else {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                break;
            };
            let Some(n_desc) = collect_desc_chain(&q, head, ram_bytes, read_gpa, &mut chain) else {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                continue;
            };
            let mut total = 0usize;
            let mut ok = true;
            let mut di = 0;
            while di < n_desc {
                let d = chain[di];
                if (d.flags & VIRTQ_DESC_F_WRITE) != 0 {
                    ok = false;
                    break;
                }
                let dlen = d.len as usize;
                if total.saturating_add(dlen) > staging.len() {
                    ok = false;
                    break;
                }
                if !read_gpa(d.addr, &mut staging[total..total + dlen]) {
                    ok = false;
                    break;
                }
                total += dlen;
                di += 1;
            }
            if ok
                && (VIRTIO_NET_HDR_BYTES + VIRTIO_NET_MIN_ETH_FRAME
                    ..=VIRTIO_NET_HDR_BYTES + VIRTIO_NET_MAX_ETH_FRAME)
                    .contains(&total)
            {
                let eth_len = total - VIRTIO_NET_HDR_BYTES;
                if self.tx_len < VTX_VMOD_NET_RING_CAP {
                    let tail = (self.tx_head + self.tx_len) % VTX_VMOD_NET_RING_CAP;
                    self.tx_ring[tail].len = eth_len;
                    self.tx_ring[tail].data[..eth_len]
                        .copy_from_slice(&staging[VIRTIO_NET_HDR_BYTES..total]);
                    self.tx_len += 1;
                    self.tx_frames_ok = self.tx_frames_ok.saturating_add(1);
                    self.tx_bytes = self.tx_bytes.saturating_add(eth_len as u64);
                } else {
                    self.tx_dropped = self.tx_dropped.saturating_add(1);
                }
            } else {
                self.tx_dropped = self.tx_dropped.saturating_add(1);
            }
            if push_used_entry(&q, head, 0, ram_bytes, read_gpa, write_gpa) {
                completed += 1;
            }
        }
        if completed > 0 {
            self.transport.raise_queue_irq(1)
        } else {
            None
        }
    }

    /// Injects an inbound Ethernet frame into guest RX Queue 0 (0 allocs) and returns MSI-X delivery.
    pub fn inject_rx_frame<R, W>(
        &mut self,
        eth_frame: &[u8],
        ram_bytes: u64,
        read_gpa: &mut R,
        write_gpa: &mut W,
    ) -> Option<VtxMsixDelivery>
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        if !self.transport.is_driver_ok()
            || eth_frame.len() < VIRTIO_NET_MIN_ETH_FRAME
            || eth_frame.len() > VIRTIO_NET_MAX_ETH_FRAME
        {
            self.rx_dropped = self.rx_dropped.saturating_add(1);
            return None;
        }
        let q = self.transport.queues[0];
        if !q.is_valid_ready(ram_bytes) {
            self.rx_dropped = self.rx_dropped.saturating_add(1);
            return None;
        }
        let Some(avail_idx) = read_avail_idx(&q, ram_bytes, read_gpa) else {
            self.rx_dropped = self.rx_dropped.saturating_add(1);
            return None;
        };
        if self.transport.queues[0].last_avail_idx == avail_idx {
            self.rx_dropped = self.rx_dropped.saturating_add(1);
            return None;
        }
        let cur_avail = self.transport.queues[0].last_avail_idx;
        let Some(head) = read_avail_ring_head(&q, cur_avail, ram_bytes, read_gpa) else {
            self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
            return None;
        };
        let mut chain = [VirtqDesc::default(); VTX_VMOD_MAX_CHAIN];
        let Some(n_desc) = collect_desc_chain(&q, head, ram_bytes, read_gpa, &mut chain) else {
            self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
            return None;
        };

        let mut payload = [0u8; VIRTIO_NET_HDR_BYTES + VIRTIO_NET_MAX_ETH_FRAME];
        let total_need = VIRTIO_NET_HDR_BYTES + eth_frame.len();
        payload[VIRTIO_NET_HDR_BYTES..total_need].copy_from_slice(eth_frame);

        let mut cap = 0usize;
        let mut di = 0;
        while di < n_desc {
            if (chain[di].flags & VIRTQ_DESC_F_WRITE) == 0 {
                self.rx_dropped = self.rx_dropped.saturating_add(1);
                return None;
            }
            cap = cap.saturating_add(chain[di].len as usize);
            di += 1;
        }
        if cap < total_need {
            self.rx_dropped = self.rx_dropped.saturating_add(1);
            return None;
        }

        let mut off = 0usize;
        di = 0;
        while off < total_need && di < n_desc {
            let take = (total_need - off).min(chain[di].len as usize);
            if !write_gpa(chain[di].addr, &payload[off..off + take]) {
                self.rx_dropped = self.rx_dropped.saturating_add(1);
                return None;
            }
            off += take;
            di += 1;
        }
        self.transport.queues[0].last_avail_idx = cur_avail.wrapping_add(1);
        if !push_used_entry(&q, head, total_need as u32, ram_bytes, read_gpa, write_gpa) {
            return None;
        }
        self.rx_frames_ok = self.rx_frames_ok.saturating_add(1);
        self.rx_bytes = self.rx_bytes.saturating_add(eth_frame.len() as u64);
        self.transport.raise_queue_irq(0)
    }

    pub(crate) fn encode(&self, w: &mut BinWriter) {
        self.transport.encode(w);
        w.put_raw(&self.mac);
        w.put_u64(self.tx_frames_ok);
        w.put_u64(self.tx_bytes);
        w.put_u64(self.rx_frames_ok);
        w.put_u64(self.rx_bytes);
        w.put_u64(self.tx_dropped);
        w.put_u64(self.rx_dropped);
    }

    fn decode(r: &mut BinReader<'_>) -> Result<Self, VtxVirtioModernError> {
        let transport =
            VtxVirtioPciTransport::decode(r, VIRTIO_PCI_DEV_NET, 1, [0x02, 0x00, 0x00])?;
        let mac_b = r
            .take_slice(6)
            .map_err(|_| VtxVirtioModernError::InvalidPayload("net mac"))?;
        if mac_b.len() != 6 {
            return Err(VtxVirtioModernError::InvalidPayload("net mac len"));
        }
        let mut mac = [0u8; 6];
        mac.copy_from_slice(mac_b);
        let mut dev = Self::new(transport.bar4_base, mac);
        dev.transport = transport;
        dev.tx_frames_ok = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("net tx_ok"))?;
        dev.tx_bytes = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("net tx_b"))?;
        dev.rx_frames_ok = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("net rx_ok"))?;
        dev.rx_bytes = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("net rx_b"))?;
        dev.tx_dropped = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("net tx_d"))?;
        dev.rx_dropped = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("net rx_d"))?;
        Ok(dev)
    }
}

// ============================================================================
// Device 3: Modern VirtIO-PCI GPU (`1AF4:1050`) 2D Scanout + CRC32 + MSI-X
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
struct Gpu2dResource {
    active: bool,
    resource_id: u32,
    width: u32,
    height: u32,
    format: u32,
    backing_count: usize,
    backing_addrs: [u64; VTX_VMOD_GPU_MAX_BACKING],
    backing_lens: [u32; VTX_VMOD_GPU_MAX_BACKING],
    pixels: Vec<u8>,
}

impl Default for Gpu2dResource {
    fn default() -> Self {
        Self {
            active: false,
            resource_id: 0,
            width: 0,
            height: 0,
            format: 0,
            backing_count: 0,
            backing_addrs: [0u64; VTX_VMOD_GPU_MAX_BACKING],
            backing_lens: [0u32; VTX_VMOD_GPU_MAX_BACKING],
            pixels: vec![0u8; VTX_VMOD_GPU_PIXELS_BYTES],
        }
    }
}

/// Modern VirtIO-PCI GPU device (`1AF4:1050`, `00:08.0`, BAR4 `0xD008_0000`, 2D scanout, MSI-X).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxVirtioPciGpu {
    pub transport: VtxVirtioPciTransport,
    resources: [Gpu2dResource; VTX_VMOD_GPU_MAX_RESOURCES],
    pub scanout0_resource_id: u32,
    pub scanout0_crc32: u32,
    pub scanout0_nonzero_px: u32,
    pub cmds_ok: u64,
    pub cmds_err: u64,
    pub flushes_ok: u64,
}

impl VtxVirtioPciGpu {
    /// Creates a Modern VirtIO-PCI GPU with pre-allocated 2D resource buffers (0 allocs steady state).
    pub fn new(bar4_base: u64) -> Self {
        Self {
            transport: VtxVirtioPciTransport::new(
                VIRTIO_PCI_DEV_GPU,
                16,
                [0x03, 0x80, 0x00],
                2,
                VIRTIO_F_VERSION_1,
                bar4_base,
            ),
            resources: [Gpu2dResource::default(), Gpu2dResource::default()],
            scanout0_resource_id: 0,
            scanout0_crc32: 0,
            scanout0_nonzero_px: 0,
            cmds_ok: 0,
            cmds_err: 0,
            flushes_ok: 0,
        }
    }

    /// Reads a 32-bit dword from BAR4 (`COMMON`/`ISR`/`DEVICE`/`MSIX_TABLE`/`MSIX_PBA`).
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
                0x00 => 0, // events_read
                0x04 => 0, // events_clear
                0x08 => 1, // num_scanouts
                0x0C => VTX_GPU_NUM_CAPSETS,
                _ => 0,
            }
        } else if (VTX_BAR4_MSIX_TABLE_OFF..VTX_BAR4_MSIX_TABLE_OFF + 0x40).contains(&offset) {
            self.transport
                .msix
                .read_table_u32(offset - VTX_BAR4_MSIX_TABLE_OFF)
        } else if (VTX_BAR4_MSIX_PBA_OFF..VTX_BAR4_MSIX_PBA_OFF + 8).contains(&offset) {
            let rel = offset - VTX_BAR4_MSIX_PBA_OFF;
            if rel < 4 {
                self.transport.msix.pba as u32
            } else {
                (self.transport.msix.pba >> 32) as u32
            }
        } else {
            0
        }
    }

    /// Writes to BAR4, draining Control Queue 0 on notify with strictly zero heap allocations.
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
            self.transport.write_common(offset, width, val);
            None
        } else if (VTX_BAR4_NOTIFY_OFF..VTX_BAR4_NOTIFY_OFF + 0x100).contains(&offset) {
            self.transport.notifies = self.transport.notifies.saturating_add(1);
            let q_idx = ((offset - VTX_BAR4_NOTIFY_OFF) / 4) as usize;
            if q_idx == 0 {
                self.process_control_queue(ram_bytes, read_gpa, write_gpa)
            } else {
                None
            }
        } else if (VTX_BAR4_MSIX_TABLE_OFF..VTX_BAR4_MSIX_TABLE_OFF + 0x40).contains(&offset) {
            let dev_id = self.transport.device_id;
            self.transport
                .msix
                .write_table_u32(offset - VTX_BAR4_MSIX_TABLE_OFF, val, dev_id)
        } else {
            None
        }
    }

    fn find_res_mut(&mut self, id: u32) -> Option<&mut Gpu2dResource> {
        self.resources
            .iter_mut()
            .find(|r| r.active && r.resource_id == id)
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
        if !self.transport.is_driver_ok() {
            return None;
        }
        let q = self.transport.queues[0];
        if !q.is_valid_ready(ram_bytes) {
            return None;
        }
        let avail_idx = read_avail_idx(&q, ram_bytes, read_gpa)?;
        let mut completed = 0u32;
        let mut chain = [VirtqDesc::default(); VTX_VMOD_MAX_CHAIN];
        let mut cmd_buf = [0u8; 512];
        let mut resp_buf = [0u8; 416];

        while self.transport.queues[0].last_avail_idx != avail_idx && completed < u32::from(q.size)
        {
            let cur_avail = self.transport.queues[0].last_avail_idx;
            self.transport.queues[0].last_avail_idx = cur_avail.wrapping_add(1);

            let Some(head) = read_avail_ring_head(&q, cur_avail, ram_bytes, read_gpa) else {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                break;
            };
            let Some(n_desc) = collect_desc_chain(&q, head, ram_bytes, read_gpa, &mut chain) else {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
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

            let resp_len = if valid && cmd_len >= 24 {
                self.exec_gpu_cmd(&cmd_buf[..cmd_len], &mut resp_buf, ram_bytes, read_gpa)
            } else {
                self.cmds_err = self.cmds_err.saturating_add(1);
                resp_buf[..24].fill(0);
                resp_buf[0..4]
                    .copy_from_slice(&VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER.to_le_bytes());
                24
            };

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
            self.transport.raise_queue_irq(0)
        } else {
            None
        }
    }

    pub(crate) fn exec_gpu_cmd<R>(
        &mut self,
        cmd: &[u8],
        resp: &mut [u8; 416],
        ram_bytes: u64,
        read_gpa: &mut R,
    ) -> usize
    where
        R: FnMut(u64, &mut [u8]) -> bool,
    {
        resp[..24].fill(0);
        let cmd_type = u32::from_le_bytes(cmd[0..4].try_into().unwrap());
        let fence_id = u64::from_le_bytes(cmd[8..16].try_into().unwrap());
        resp[8..16].copy_from_slice(&fence_id.to_le_bytes());

        let write_code = |resp: &mut [u8; 416], code: u32| {
            resp[0..4].copy_from_slice(&code.to_le_bytes());
        };

        match cmd_type {
            VIRTIO_GPU_CMD_GET_DISPLAY_INFO => {
                resp.fill(0);
                write_code(resp, VIRTIO_GPU_RESP_OK_DISPLAY_INFO);
                resp[8..16].copy_from_slice(&fence_id.to_le_bytes());
                // pmodes[0] at offset 24: rect(0, 0, 64, 32), enabled=1, flags=0.
                resp[32..36].copy_from_slice(&VTX_VMOD_GPU_WIDTH.to_le_bytes());
                resp[36..40].copy_from_slice(&VTX_VMOD_GPU_HEIGHT.to_le_bytes());
                resp[40..44].copy_from_slice(&1u32.to_le_bytes());
                self.cmds_ok = self.cmds_ok.saturating_add(1);
                408 // 24 + 16 * 24
            }
            VIRTIO_GPU_CMD_GET_CAPSET_INFO if cmd.len() >= 32 => {
                let idx = u32::from_le_bytes(cmd[24..28].try_into().unwrap());
                resp[24..40].fill(0);
                match idx {
                    0 => {
                        write_code(resp, VIRTIO_GPU_RESP_OK_CAPSET_INFO);
                        resp[24..28].copy_from_slice(&VIRTIO_GPU_CAPSET_VIRGL2.to_le_bytes());
                        resp[28..32].copy_from_slice(&2u32.to_le_bytes());
                        resp[32..36].copy_from_slice(&64u32.to_le_bytes());
                        self.cmds_ok = self.cmds_ok.saturating_add(1);
                        40
                    }
                    1 => {
                        write_code(resp, VIRTIO_GPU_RESP_OK_CAPSET_INFO);
                        resp[24..28].copy_from_slice(&VIRTIO_GPU_CAPSET_VENUS.to_le_bytes());
                        resp[28..32].copy_from_slice(&1u32.to_le_bytes());
                        resp[32..36].copy_from_slice(&64u32.to_le_bytes());
                        self.cmds_ok = self.cmds_ok.saturating_add(1);
                        40
                    }
                    _ => {
                        write_code(resp, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER);
                        self.cmds_err = self.cmds_err.saturating_add(1);
                        24
                    }
                }
            }
            VIRTIO_GPU_CMD_RESOURCE_CREATE_2D if cmd.len() >= 40 => {
                let res_id = u32::from_le_bytes(cmd[24..28].try_into().unwrap());
                let format = u32::from_le_bytes(cmd[28..32].try_into().unwrap());
                let width = u32::from_le_bytes(cmd[32..36].try_into().unwrap());
                let height = u32::from_le_bytes(cmd[36..40].try_into().unwrap());
                let fmt_ok = matches!(
                    format,
                    VIRTIO_GPU_FORMAT_B8G8R8A8_UNORM
                        | VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM
                        | VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM
                        | VIRTIO_GPU_FORMAT_R8G8B8X8_UNORM
                );
                let byte_len = (width as usize)
                    .checked_mul(height as usize)
                    .and_then(|p| p.checked_mul(4));
                if res_id == 0
                    || !fmt_ok
                    || width == 0
                    || height == 0
                    || width > VTX_VMOD_GPU_WIDTH
                    || height > VTX_VMOD_GPU_HEIGHT
                    || byte_len.is_none_or(|b| b > VTX_VMOD_GPU_PIXELS_BYTES)
                {
                    write_code(resp, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER);
                    self.cmds_err = self.cmds_err.saturating_add(1);
                    return 24;
                }
                if self.find_res_mut(res_id).is_some() {
                    write_code(resp, VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID);
                    self.cmds_err = self.cmds_err.saturating_add(1);
                    return 24;
                }
                if let Some(slot) = self.resources.iter_mut().find(|r| !r.active) {
                    slot.active = true;
                    slot.resource_id = res_id;
                    slot.width = width;
                    slot.height = height;
                    slot.format = format;
                    slot.backing_count = 0;
                    slot.pixels[..byte_len.unwrap()].fill(0);
                    write_code(resp, VIRTIO_GPU_RESP_OK_NODATA);
                    self.cmds_ok = self.cmds_ok.saturating_add(1);
                } else {
                    write_code(resp, VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY);
                    self.cmds_err = self.cmds_err.saturating_add(1);
                }
                24
            }
            VIRTIO_GPU_CMD_RESOURCE_UNREF if cmd.len() >= 32 => {
                let res_id = u32::from_le_bytes(cmd[24..28].try_into().unwrap());
                if let Some(slot) = self.find_res_mut(res_id) {
                    slot.active = false;
                    slot.backing_count = 0;
                    if self.scanout0_resource_id == res_id {
                        self.scanout0_resource_id = 0;
                    }
                    write_code(resp, VIRTIO_GPU_RESP_OK_NODATA);
                    self.cmds_ok = self.cmds_ok.saturating_add(1);
                } else {
                    write_code(resp, VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID);
                    self.cmds_err = self.cmds_err.saturating_add(1);
                }
                24
            }
            VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING if cmd.len() >= 32 => {
                let res_id = u32::from_le_bytes(cmd[24..28].try_into().unwrap());
                let nr_entries = u32::from_le_bytes(cmd[28..32].try_into().unwrap()) as usize;
                let need_bytes = 32 + nr_entries.saturating_mul(16);
                if nr_entries == 0
                    || nr_entries > VTX_VMOD_GPU_MAX_BACKING
                    || cmd.len() < need_bytes
                {
                    write_code(resp, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER);
                    self.cmds_err = self.cmds_err.saturating_add(1);
                    return 24;
                }
                let mut addrs = [0u64; VTX_VMOD_GPU_MAX_BACKING];
                let mut lens = [0u32; VTX_VMOD_GPU_MAX_BACKING];
                for i in 0..nr_entries {
                    let off = 32 + i * 16;
                    let addr = u64::from_le_bytes(cmd[off..off + 8].try_into().unwrap());
                    let len = u32::from_le_bytes(cmd[off + 8..off + 12].try_into().unwrap());
                    if len == 0 || !gpa_range_valid(addr, u64::from(len), ram_bytes) {
                        write_code(resp, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER);
                        self.cmds_err = self.cmds_err.saturating_add(1);
                        return 24;
                    }
                    addrs[i] = addr;
                    lens[i] = len;
                }
                if let Some(slot) = self.find_res_mut(res_id) {
                    slot.backing_count = nr_entries;
                    slot.backing_addrs = addrs;
                    slot.backing_lens = lens;
                    write_code(resp, VIRTIO_GPU_RESP_OK_NODATA);
                    self.cmds_ok = self.cmds_ok.saturating_add(1);
                } else {
                    write_code(resp, VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID);
                    self.cmds_err = self.cmds_err.saturating_add(1);
                }
                24
            }
            VIRTIO_GPU_CMD_RESOURCE_DETACH_BACKING if cmd.len() >= 32 => {
                let res_id = u32::from_le_bytes(cmd[24..28].try_into().unwrap());
                if let Some(slot) = self.find_res_mut(res_id) {
                    slot.backing_count = 0;
                    write_code(resp, VIRTIO_GPU_RESP_OK_NODATA);
                    self.cmds_ok = self.cmds_ok.saturating_add(1);
                } else {
                    write_code(resp, VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID);
                    self.cmds_err = self.cmds_err.saturating_add(1);
                }
                24
            }
            VIRTIO_GPU_CMD_SET_SCANOUT if cmd.len() >= 48 => {
                let scanout_id = u32::from_le_bytes(cmd[40..44].try_into().unwrap());
                let res_id = u32::from_le_bytes(cmd[44..48].try_into().unwrap());
                if scanout_id != 0 {
                    write_code(resp, VIRTIO_GPU_RESP_ERR_INVALID_SCANOUT_ID);
                    self.cmds_err = self.cmds_err.saturating_add(1);
                    return 24;
                }
                if res_id != 0 && self.find_res_mut(res_id).is_none() {
                    write_code(resp, VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID);
                    self.cmds_err = self.cmds_err.saturating_add(1);
                    return 24;
                }
                self.scanout0_resource_id = res_id;
                write_code(resp, VIRTIO_GPU_RESP_OK_NODATA);
                self.cmds_ok = self.cmds_ok.saturating_add(1);
                24
            }
            VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D if cmd.len() >= 56 => {
                let rx = u32::from_le_bytes(cmd[24..28].try_into().unwrap());
                let ry = u32::from_le_bytes(cmd[28..32].try_into().unwrap());
                let rw = u32::from_le_bytes(cmd[32..36].try_into().unwrap());
                let rh = u32::from_le_bytes(cmd[36..40].try_into().unwrap());
                let src_off = u64::from_le_bytes(cmd[40..48].try_into().unwrap());
                let res_id = u32::from_le_bytes(cmd[48..52].try_into().unwrap());
                let Some(slot) = self.find_res_mut(res_id) else {
                    write_code(resp, VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID);
                    self.cmds_err = self.cmds_err.saturating_add(1);
                    return 24;
                };
                if slot.backing_count == 0
                    || rw == 0
                    || rh == 0
                    || rx.checked_add(rw).is_none_or(|e| e > slot.width)
                    || ry.checked_add(rh).is_none_or(|e| e > slot.height)
                {
                    write_code(resp, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER);
                    self.cmds_err = self.cmds_err.saturating_add(1);
                    return 24;
                }
                let stride = (slot.width as usize) * 4;
                let row_bytes = (rw as usize) * 4;
                let mut ok = true;
                for row in 0..(rh as usize) {
                    let dst_off = ((ry as usize) + row) * stride + (rx as usize) * 4;
                    let sg_off = src_off.saturating_add((row * stride) as u64);
                    if !read_sg_slice(
                        &slot.backing_addrs[..slot.backing_count],
                        &slot.backing_lens[..slot.backing_count],
                        sg_off,
                        &mut slot.pixels[dst_off..dst_off + row_bytes],
                        ram_bytes,
                        read_gpa,
                    ) {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    write_code(resp, VIRTIO_GPU_RESP_OK_NODATA);
                    self.cmds_ok = self.cmds_ok.saturating_add(1);
                } else {
                    write_code(resp, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER);
                    self.cmds_err = self.cmds_err.saturating_add(1);
                }
                24
            }
            VIRTIO_GPU_CMD_RESOURCE_FLUSH if cmd.len() >= 48 => {
                let rx = u32::from_le_bytes(cmd[24..28].try_into().unwrap());
                let ry = u32::from_le_bytes(cmd[28..32].try_into().unwrap());
                let rw = u32::from_le_bytes(cmd[32..36].try_into().unwrap());
                let rh = u32::from_le_bytes(cmd[36..40].try_into().unwrap());
                let res_id = u32::from_le_bytes(cmd[40..44].try_into().unwrap());
                let Some(idx) = self
                    .resources
                    .iter()
                    .position(|r| r.active && r.resource_id == res_id)
                else {
                    write_code(resp, VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID);
                    self.cmds_err = self.cmds_err.saturating_add(1);
                    return 24;
                };
                let slot = &self.resources[idx];
                if rw == 0
                    || rh == 0
                    || rx.checked_add(rw).is_none_or(|e| e > slot.width)
                    || ry.checked_add(rh).is_none_or(|e| e > slot.height)
                {
                    write_code(resp, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER);
                    self.cmds_err = self.cmds_err.saturating_add(1);
                    return 24;
                }
                let nbytes = (slot.width as usize) * (slot.height as usize) * 4;
                let px = &slot.pixels[..nbytes];
                let crc = crc32_ieee(px);
                let mut nz = 0u32;
                for c in px.as_chunks::<4>().0 {
                    if (c[0] | c[1] | c[2]) != 0 {
                        nz += 1;
                    }
                }
                self.scanout0_crc32 = crc;
                self.scanout0_nonzero_px = nz;
                self.flushes_ok = self.flushes_ok.saturating_add(1);
                self.cmds_ok = self.cmds_ok.saturating_add(1);
                write_code(resp, VIRTIO_GPU_RESP_OK_NODATA);
                24
            }
            _ => {
                write_code(resp, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER);
                self.cmds_err = self.cmds_err.saturating_add(1);
                24
            }
        }
    }

    pub(crate) fn encode(&self, w: &mut BinWriter) {
        self.transport.encode(w);
        w.put_u32(self.scanout0_resource_id);
        w.put_u32(self.scanout0_crc32);
        w.put_u32(self.scanout0_nonzero_px);
        w.put_u64(self.cmds_ok);
        w.put_u64(self.cmds_err);
        w.put_u64(self.flushes_ok);
        for r in &self.resources {
            w.put_u8(u8::from(r.active));
            w.put_u32(r.resource_id);
            w.put_u32(r.width);
            w.put_u32(r.height);
            w.put_u32(r.format);
            w.put_u8(r.backing_count as u8);
            for i in 0..r.backing_count {
                w.put_u64(r.backing_addrs[i]);
                w.put_u32(r.backing_lens[i]);
            }
            if r.active {
                let n = (r.width as usize) * (r.height as usize) * 4;
                w.put_u32(n as u32);
                w.put_raw(&r.pixels[..n]);
            }
        }
    }

    pub(crate) fn decode(r: &mut BinReader<'_>) -> Result<Self, VtxVirtioModernError> {
        let transport =
            VtxVirtioPciTransport::decode(r, VIRTIO_PCI_DEV_GPU, 16, [0x03, 0x80, 0x00])?;
        let mut dev = Self::new(transport.bar4_base);
        dev.transport = transport;
        dev.scanout0_resource_id = r
            .take_u32()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("gpu scan_id"))?;
        dev.scanout0_crc32 = r
            .take_u32()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("gpu crc"))?;
        dev.scanout0_nonzero_px = r
            .take_u32()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("gpu nz"))?;
        dev.cmds_ok = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("gpu ok"))?;
        dev.cmds_err = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("gpu err"))?;
        dev.flushes_ok = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("gpu flushes"))?;
        for slot in &mut dev.resources {
            let act = r
                .take_u8()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("gpu r act"))?;
            if act > 1 {
                return Err(VtxVirtioModernError::InvalidPayload("gpu r act bool"));
            }
            slot.active = act == 1;
            slot.resource_id = r
                .take_u32()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("gpu r id"))?;
            slot.width = r
                .take_u32()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("gpu r w"))?;
            slot.height = r
                .take_u32()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("gpu r h"))?;
            slot.format = r
                .take_u32()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("gpu r fmt"))?;
            let bc = r
                .take_u8()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("gpu r bc"))?
                as usize;
            if bc > VTX_VMOD_GPU_MAX_BACKING {
                return Err(VtxVirtioModernError::InvalidPayload("gpu r bc max"));
            }
            slot.backing_count = bc;
            for i in 0..bc {
                slot.backing_addrs[i] = r
                    .take_u64()
                    .map_err(|_| VtxVirtioModernError::InvalidPayload("gpu r ba"))?;
                slot.backing_lens[i] = r
                    .take_u32()
                    .map_err(|_| VtxVirtioModernError::InvalidPayload("gpu r bl"))?;
            }
            if slot.active {
                let n = r
                    .take_u32()
                    .map_err(|_| VtxVirtioModernError::InvalidPayload("gpu r n"))?
                    as usize;
                let expected_n = (slot.width as usize)
                    .checked_mul(slot.height as usize)
                    .and_then(|p| p.checked_mul(4))
                    .ok_or(VtxVirtioModernError::InvalidPayload("gpu r dims"))?;
                if n != expected_n || n > VTX_VMOD_GPU_PIXELS_BYTES {
                    return Err(VtxVirtioModernError::InvalidPayload("gpu r px len"));
                }
                let px = r
                    .take_slice(n)
                    .map_err(|_| VtxVirtioModernError::InvalidPayload("gpu r px"))?;
                if px.len() != n {
                    return Err(VtxVirtioModernError::InvalidPayload("gpu r px trunc"));
                }
                slot.pixels[..n].copy_from_slice(px);
            }
        }
        Ok(dev)
    }
}

fn read_sg_slice<R>(
    addrs: &[u64],
    lens: &[u32],
    mut sg_off: u64,
    dst: &mut [u8],
    ram_bytes: u64,
    read_gpa: &mut R,
) -> bool
where
    R: FnMut(u64, &mut [u8]) -> bool,
{
    let mut written = 0usize;
    for (&addr, &len) in addrs.iter().zip(lens.iter()) {
        let len64 = u64::from(len);
        if sg_off >= len64 {
            sg_off -= len64;
            continue;
        }
        let avail = (len64 - sg_off) as usize;
        let take = avail.min(dst.len() - written);
        let Some(src_gpa) = addr.checked_add(sg_off) else {
            return false;
        };
        if !gpa_range_valid(src_gpa, take as u64, ram_bytes)
            || !read_gpa(src_gpa, &mut dst[written..written + take])
        {
            return false;
        }
        written += take;
        sg_off = 0;
        if written == dst.len() {
            return true;
        }
    }
    written == dst.len()
}

// ============================================================================
// Unified VirtIO-PCI Modern Bus (`00:06.0` Blk, `00:07.0` Net, `00:08.0` GPU)
// ============================================================================

/// Cohesive PCIe ECAM + BAR4 bus hosting Modern VirtIO-Blk, VirtIO-Net, and VirtIO-GPU.
#[derive(Clone, Debug)]
pub struct VtxVirtioModernBus {
    pub blk: VtxVirtioPciBlk,
    pub net: VtxVirtioPciNet,
    pub gpu: VtxVirtioPciGpu,
    pub guest_ram_bytes: u64,
    tx_scratch: [u8; VIRTIO_NET_MAX_ETH_FRAME],
}

impl PartialEq for VtxVirtioModernBus {
    fn eq(&self, other: &Self) -> bool {
        self.blk == other.blk
            && self.net == other.net
            && self.gpu == other.gpu
            && self.guest_ram_bytes == other.guest_ram_bytes
    }
}

impl Eq for VtxVirtioModernBus {}

impl VtxVirtioModernBus {
    /// Creates a new bus with Blk (`00:06.0`), Net (`00:07.0`), and GPU (`00:08.0`) bounded to `guest_ram_bytes`.
    pub fn new(guest_ram_bytes: u64, net_mac: [u8; 6]) -> Self {
        Self {
            blk: VtxVirtioPciBlk::new(VTX_VMOD_BLK_BAR4_GPA, false),
            net: VtxVirtioPciNet::new(VTX_VMOD_NET_BAR4_GPA, net_mac),
            gpu: VtxVirtioPciGpu::new(VTX_VMOD_GPU_BAR4_GPA),
            guest_ram_bytes,
            tx_scratch: [0u8; VIRTIO_NET_MAX_ETH_FRAME],
        }
    }

    /// Returns `true` when `gpa` targets PCIe ECAM (`00:06..=08.0`) or any Modern device BAR4.
    #[inline]
    pub const fn contains_gpa(&self, gpa: u64) -> bool {
        if gpa >= VTX_PCIE_ECAM_BASE && gpa < VTX_PCIE_ECAM_BASE + (16 * 8 * PAGE_4K) {
            let dev = ((gpa - VTX_PCIE_ECAM_BASE) >> 15) as u8;
            let func = (((gpa - VTX_PCIE_ECAM_BASE) >> 12) & 0x7) as u8;
            if func == 0
                && (dev == VTX_VMOD_BLK_DEV || dev == VTX_VMOD_NET_DEV || dev == VTX_VMOD_GPU_DEV)
            {
                return true;
            }
        }
        self.blk.transport.contains_bar4_gpa(gpa)
            || self.net.transport.contains_bar4_gpa(gpa)
            || self.gpu.transport.contains_bar4_gpa(gpa)
    }

    /// Reads 1/2/4 bytes from ECAM or BAR4 MMIO with strictly zero heap allocations.
    #[inline]
    pub fn mmio_read(&mut self, gpa: u64) -> u32 {
        if (VTX_PCIE_ECAM_BASE..VTX_PCIE_ECAM_BASE + (16 * 8 * PAGE_4K)).contains(&gpa) {
            let off = gpa - VTX_PCIE_ECAM_BASE;
            let dev = (off >> 15) as u8;
            let func = ((off >> 12) & 0x7) as u8;
            let reg = (off & 0xFFF) as u16;
            if func != 0 {
                return 0xFFFF_FFFF;
            }
            let d = match dev {
                VTX_VMOD_BLK_DEV => self.blk.transport.read_ecam_u32(reg),
                VTX_VMOD_NET_DEV => self.net.transport.read_ecam_u32(reg),
                VTX_VMOD_GPU_DEV => self.gpu.transport.read_ecam_u32(reg),
                _ => 0xFFFF_FFFF,
            };
            let shift = ((reg & 3) * 8) as u32;
            return d >> shift;
        }
        if self.blk.transport.contains_bar4_gpa(gpa) {
            let off = gpa - self.blk.transport.bar4_base;
            let shift = ((off & 3) * 8) as u32;
            return self.blk.bar4_read(off & !3) >> shift;
        }
        if self.net.transport.contains_bar4_gpa(gpa) {
            let off = gpa - self.net.transport.bar4_base;
            let shift = ((off & 3) * 8) as u32;
            return self.net.bar4_read(off & !3) >> shift;
        }
        if self.gpu.transport.contains_bar4_gpa(gpa) {
            let off = gpa - self.gpu.transport.bar4_base;
            let shift = ((off & 3) * 8) as u32;
            return self.gpu.bar4_read(off & !3) >> shift;
        }
        0xFFFF_FFFF
    }

    /// Writes 1/2/4 bytes to ECAM or BAR4 MMIO with strictly zero heap allocations; automatically
    /// loops back authenticated CranOS echo frames when Net TX fires, returning up to 2 MSI-X events.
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
                    VTX_VMOD_BLK_DEV => Some(&mut self.blk.transport),
                    VTX_VMOD_NET_DEV => Some(&mut self.net.transport),
                    VTX_VMOD_GPU_DEV => Some(&mut self.gpu.transport),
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
        let ram = self.guest_ram_bytes;
        if self.blk.transport.contains_bar4_gpa(gpa) {
            let off = gpa - self.blk.transport.bar4_base;
            let d = self
                .blk
                .bar4_write(off, width, val, ram, read_gpa, write_gpa);
            return [d, None];
        }
        if self.net.transport.contains_bar4_gpa(gpa) {
            let off = gpa - self.net.transport.bar4_base;
            let d0 = self
                .net
                .bar4_write(off, width, val, ram, read_gpa, write_gpa);
            let mut d1 = None;
            if auto_net_echo
                && let Some(n) = self.net.pop_tx_frame_into(&mut self.tx_scratch)
                && (14..=256).contains(&n)
            {
                // Build zero-alloc authenticated echo reply in-place on stack.
                let mut reply = [0u8; 256];
                if let Some(rlen) = build_echo_reply_noalloc(&self.tx_scratch[..n], &mut reply) {
                    d1 = self
                        .net
                        .inject_rx_frame(&reply[..rlen], ram, read_gpa, write_gpa);
                }
            }
            return [d0, d1];
        }
        if self.gpu.transport.contains_bar4_gpa(gpa) {
            let off = gpa - self.gpu.transport.bar4_base;
            let d = self
                .gpu
                .bar4_write(off, width, val, ram, read_gpa, write_gpa);
            return [d, None];
        }
        [None, None]
    }

    /// Serializes the entire VirtIO-PCI Modern bus into a CRC32-authenticated `CRNVTXP2` blob.
    pub fn encode_snapshot(&self) -> Vec<u8> {
        let mut w = BinWriter::with_capacity(2048);
        w.put_raw(&VTX_VMOD_SNAPSHOT_MAGIC);
        w.put_u32(VTX_VMOD_SNAPSHOT_VERSION);
        w.put_u64(self.guest_ram_bytes);
        self.blk.encode(&mut w);
        self.net.encode(&mut w);
        self.gpu.encode(&mut w);
        let mut out = w.into_vec();
        let crc = crc32_ieee(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    /// Decodes and CRC32-verifies a `CRNVTXP2` snapshot fail-closed.
    pub fn decode_snapshot(bytes: &[u8]) -> Result<Self, VtxVirtioModernError> {
        if bytes.len() < 24 {
            return Err(VtxVirtioModernError::BufferTooShort);
        }
        if bytes[0..8] != VTX_VMOD_SNAPSHOT_MAGIC {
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
            .map_err(|_| VtxVirtioModernError::InvalidPayload("ver"))?;
        if ver != VTX_VMOD_SNAPSHOT_VERSION {
            return Err(VtxVirtioModernError::UnsupportedVersion(ver));
        }
        let guest_ram_bytes = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("ram_bytes"))?;
        if guest_ram_bytes < PAGE_2M {
            return Err(VtxVirtioModernError::InvalidPayload("ram_bytes min"));
        }
        let blk = VtxVirtioPciBlk::decode(&mut r)?;
        let net = VtxVirtioPciNet::decode(&mut r)?;
        let gpu = VtxVirtioPciGpu::decode(&mut r)?;
        if r.remaining() != 0 {
            return Err(VtxVirtioModernError::InvalidPayload("trailing bytes"));
        }
        Ok(Self {
            blk,
            net,
            gpu,
            guest_ram_bytes,
            tx_scratch: [0u8; VIRTIO_NET_MAX_ETH_FRAME],
        })
    }

    /// Zero-allocation header + IEEE CRC32 check of a `CRNVTXP2` snapshot blob.
    pub fn verify_snapshot_noalloc(bytes: &[u8]) -> Result<(), VtxVirtioModernError> {
        if bytes.len() < 24 {
            return Err(VtxVirtioModernError::BufferTooShort);
        }
        if bytes[0..8] != VTX_VMOD_SNAPSHOT_MAGIC {
            return Err(VtxVirtioModernError::BadMagic);
        }
        let ver = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if ver != VTX_VMOD_SNAPSHOT_VERSION {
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
fn build_echo_reply_noalloc(tx: &[u8], out: &mut [u8; 256]) -> Option<usize> {
    let tag = verify_vtx_e1000_frame(tx)?;
    let mut dst_mac = [0u8; 6];
    let mut src_mac = [0u8; 6];
    dst_mac.copy_from_slice(&tx[6..12]);
    src_mac.copy_from_slice(&tx[0..6]);
    let reply = build_vtx_e1000_frame(dst_mac, src_mac, tag ^ VTX_VMOD_NET_ECHO_XOR);
    out[..reply.len()].copy_from_slice(&reply);
    Some(reply.len())
}

/// XOR mask applied to authenticated VirtIO-PCI Modern Net echo replies (`0x5A19_A519`).
pub const VTX_VMOD_NET_ECHO_XOR: u32 = 0x5A19_A519;

// ============================================================================
// Stage 1: Embedded 4-vCPU Simultaneous SMP + Remote MSI-X Guest (`2 MiB`)
// ============================================================================

/// Guest RAM size for the 4-vCPU simultaneous Intel VT-x SMP probe (`2 MiB`, 1 hugepage).
pub const VTX_4VCPU_RAM_BYTES: usize = PAGE_2M as usize;
/// Number of vCPUs executing simultaneously in Stage 1 (`4`).
pub const VTX_4VCPU_COUNT: usize = 4;
/// SIPI vector waking APs 1, 2, 3 at `0x8000` (`0x08`).
pub const VTX_4VCPU_SIPI_VECTOR: u8 = 0x08;
/// Shared mailbox GPA in Stage 1 guest RAM (`0xB000`).
pub const VTX_4VCPU_MAILBOX_GPA: u64 = 0x0000_B000;
/// Atomic increments performed per vCPU (`500` × 4 = `2000`).
pub const VTX_4VCPU_ATOMIC_PER_CPU: u64 = 500;
/// Expected exact sum across all 4 simultaneous physical cores (`2000`).
pub const VTX_4VCPU_EXPECTED_ATOMIC: u64 = VTX_4VCPU_ATOMIC_PER_CPU * (VTX_4VCPU_COUNT as u64);
/// Circular IPI ring rounds (`2` rounds × 4 vCPUs = 8 cross-core IPIs).
pub const VTX_4VCPU_RING_ROUNDS: u64 = 2;
/// Ring IPI vector sent `vcpu0 -> vcpu1`.
pub const VTX_4VCPU_VEC_TO_1: u8 = 0x61;
/// Ring IPI vector sent `vcpu1 -> vcpu2`.
pub const VTX_4VCPU_VEC_TO_2: u8 = 0x62;
/// Ring IPI vector sent `vcpu2 -> vcpu3`.
pub const VTX_4VCPU_VEC_TO_3: u8 = 0x63;
/// Ring IPI vector sent `vcpu3 -> vcpu0`.
pub const VTX_4VCPU_VEC_TO_0: u8 = 0x64;
/// Remote PCIe VirtIO-Blk MSI-X vector targeted at `vcpu2` (`dest_apic_id = 2`).
pub const VTX_4VCPU_VEC_REMOTE_MSIX: u8 = 0x65;
/// `VMCALL` issued by each vCPU upon completing Stage 1 (`RDI = vcpu_id`).
pub const VTX_4VCPU_VMCALL_DONE: u64 = 0xC4A0_1900;

const V4_PML4: u64 = 0x0000_1000;
const V4_PDPT: u64 = 0x0000_2000;
const V4_PD0: u64 = 0x0000_3000;
const V4_GDT: u64 = 0x0000_7000;
const V4_GDTR: u64 = 0x0000_7040;
const V4_IDTR: u64 = 0x0000_7060;
const V4_AP_REAL16: u64 = 0x0000_8000;
const V4_AP_LONG64: u64 = 0x0000_8050;
const V4_TSS: u64 = 0x0000_9000;
const V4_IDT: u64 = 0x0000_A000;
const V4_BSP_CODE: u64 = 0x0001_0000;
const V4_ISR_BASE: u64 = 0x0001_0400;
const V4_BSP_STACK: u64 = 0x0002_0000;

/// Decoded Stage 1 4-vCPU shared mailbox snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Vtx4VcpuMailbox {
    pub start_barrier: u64,
    pub atomic_counter: u64,
    pub done_barrier: u64,
    pub ring_ipis: [u64; 4],
    pub remote_msix_vcpu2: u64,
    pub alive_mask: u32,
}

impl Vtx4VcpuMailbox {
    /// Decodes the Stage 1 mailbox from guest RAM at [`VTX_4VCPU_MAILBOX_GPA`].
    pub fn decode(bytes: &[u8]) -> Self {
        let rd64 = |o: usize| -> u64 {
            if o + 8 <= bytes.len() {
                u64::from_le_bytes(bytes[o..o + 8].try_into().unwrap())
            } else {
                0
            }
        };
        let rd32 = |o: usize| -> u32 {
            if o + 4 <= bytes.len() {
                u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap())
            } else {
                0
            }
        };
        Self {
            start_barrier: rd64(0x00),
            atomic_counter: rd64(0x08),
            done_barrier: rd64(0x10),
            ring_ipis: [rd64(0x20), rd64(0x28), rd64(0x30), rd64(0x38)],
            remote_msix_vcpu2: rd64(0x40),
            alive_mask: rd32(0x48),
        }
    }
}

fn write_4gib_identity_tables(ram: &mut [u8], pml4: usize, pdpt: usize, pd0: usize) {
    // PML4[0] -> PDPT
    ram[pml4..pml4 + 8].copy_from_slice(&((pdpt as u64) | 0x3).to_le_bytes());
    // 4 × 1 GiB via 4 × 512 × 2 MiB PDEs (identity maps 0x0..0x1_0000_0000).
    for gb in 0..4usize {
        let pd_gpa = (pd0 + gb * 4096) as u64;
        ram[pdpt + gb * 8..pdpt + gb * 8 + 8].copy_from_slice(&(pd_gpa | 0x3).to_le_bytes());
        let pd_off = pd0 + gb * 4096;
        for i in 0..512usize {
            let addr = ((gb as u64) << 30) | ((i as u64) << 21);
            let flags = if addr >= 0xB000_0000 { 0x9B } else { 0x83 }; // UC/PCD for MMIO
            ram[pd_off + i * 8..pd_off + i * 8 + 8].copy_from_slice(&(addr | flags).to_le_bytes());
        }
    }
}

fn write_common_gdt_and_idtr(
    ram: &mut [u8],
    gdt: usize,
    gdtr: usize,
    idtr: usize,
    idt: u64,
    tss: u64,
) {
    let tss_lo =
        0x67u64 | ((tss & 0x00FF_FFFF) << 16) | (0x89u64 << 40) | (((tss >> 24) & 0xFF) << 56);
    let tss_hi = tss >> 32;
    let entries: [u64; 5] = [
        0,
        0x00AF_9A00_0000_FFFF, // 0x08: 64-bit code
        0x00CF_9200_0000_FFFF, // 0x10: 64-bit data
        tss_lo,                // 0x18: 64-bit TSS low
        tss_hi,                // 0x20: 64-bit TSS high
    ];
    for (i, e) in entries.iter().enumerate() {
        ram[gdt + i * 8..gdt + i * 8 + 8].copy_from_slice(&e.to_le_bytes());
    }
    ram[gdtr..gdtr + 2].copy_from_slice(&0x27u16.to_le_bytes());
    ram[gdtr + 2..gdtr + 10].copy_from_slice(&(gdt as u64).to_le_bytes());
    ram[idtr..idtr + 2].copy_from_slice(&0x0FFFu16.to_le_bytes());
    ram[idtr + 2..idtr + 10].copy_from_slice(&idt.to_le_bytes());
}

fn write_idt64_gate(ram: &mut [u8], idt_base: usize, vector: u8, handler_rip: u64) {
    let off = idt_base + usize::from(vector) * 16;
    ram[off..off + 2].copy_from_slice(&(handler_rip as u16).to_le_bytes());
    ram[off + 2..off + 4].copy_from_slice(&0x0008u16.to_le_bytes());
    ram[off + 4] = 0;
    ram[off + 5] = 0x8E; // present, DPL=0, 64-bit interrupt gate
    ram[off + 6..off + 8].copy_from_slice(&((handler_rip >> 16) as u16).to_le_bytes());
    ram[off + 8..off + 12].copy_from_slice(&((handler_rip >> 32) as u32).to_le_bytes());
    ram[off + 12..off + 16].fill(0);
}

#[derive(Default)]
struct MiniAsm {
    code: Vec<u8>,
    mmio_offsets: Vec<usize>,
}

impl MiniAsm {
    fn emit(&mut self, b: &[u8]) {
        self.code.extend_from_slice(b);
    }

    fn mov_rbx_imm64(&mut self, v: u64) {
        self.emit(&[0x48, 0xBB]);
        self.emit(&v.to_le_bytes());
    }

    fn mov_rax_imm64(&mut self, v: u64) {
        self.emit(&[0x48, 0xB8]);
        self.emit(&v.to_le_bytes());
    }

    fn mov_eax_imm32(&mut self, v: u32) {
        self.emit(&[0xB8]);
        self.emit(&v.to_le_bytes());
    }

    fn mmio_write_u32(&mut self, addr: u64, val: u32) {
        self.mov_rbx_imm64(addr);
        self.mov_eax_imm32(val);
        self.mmio_offsets.push(self.code.len());
        self.emit(&[0x89, 0x03]); // mov [rbx], eax
    }

    fn mmio_read_u32(&mut self, addr: u64) {
        self.mov_rbx_imm64(addr);
        self.mmio_offsets.push(self.code.len());
        self.emit(&[0x8B, 0x03]); // mov eax, [rbx]
    }

    fn mmio_write_u8(&mut self, addr: u64, val: u8) {
        self.mov_rbx_imm64(addr);
        self.emit(&[0xB0, val]); // mov al, val
        self.mmio_offsets.push(self.code.len());
        self.emit(&[0x88, 0x03]); // mov [rbx], al
    }

    fn mmio_write_u16(&mut self, addr: u64, val: u16) {
        self.mov_rbx_imm64(addr);
        self.emit(&[0x66, 0xB8]);
        self.emit(&val.to_le_bytes());
        self.mmio_offsets.push(self.code.len());
        self.emit(&[0x66, 0x89, 0x03]); // mov word ptr [rbx], ax
    }

    fn send_ipi(&mut self, dest_apic: u8, icr_lo: u32) {
        self.mmio_write_u32(VTX_LAPIC_MMIO_BASE + 0x310, u32::from(dest_apic) << 24);
        self.mmio_write_u32(VTX_LAPIC_MMIO_BASE + 0x300, icr_lo);
    }

    fn emit_eoi(&mut self) {
        self.mmio_write_u32(VTX_LAPIC_MMIO_BASE + 0x0B0, 0);
    }

    fn store_u32_mem(&mut self, addr: u64, val: u32) {
        self.mov_rbx_imm64(addr);
        self.mov_eax_imm32(val);
        self.emit(&[0x89, 0x03]);
    }

    fn store_u64_mem(&mut self, addr: u64, val: u64) {
        self.mov_rbx_imm64(addr);
        self.mov_rax_imm64(val);
        self.emit(&[0x48, 0x89, 0x03]);
    }

    fn store_u16_mem(&mut self, addr: u64, val: u16) {
        self.mov_rbx_imm64(addr);
        self.emit(&[0x66, 0xB8]);
        self.emit(&val.to_le_bytes());
        self.emit(&[0x66, 0x89, 0x03]);
    }

    fn store_bytes_mem(&mut self, addr: u64, bytes: &[u8]) {
        let mut off = 0usize;
        while off + 8 <= bytes.len() {
            let v = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
            self.store_u64_mem(addr + off as u64, v);
            off += 8;
        }
        while off + 4 <= bytes.len() {
            let v = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
            self.store_u32_mem(addr + off as u64, v);
            off += 4;
        }
        while off < bytes.len() {
            self.mov_rbx_imm64(addr + off as u64);
            self.emit(&[0xC6, 0x03, bytes[off]]);
            off += 1;
        }
    }
}

fn build_4vcpu_isr(counter_gpa: u64, forward: Option<(u8, u8)>) -> MiniAsm {
    let mut a = MiniAsm::default();
    a.emit(&[0x50, 0x53]); // push rax; push rbx
    a.mov_rbx_imm64(counter_gpa);
    a.emit(&[0xF0, 0x48, 0xFF, 0x03]); // lock inc qword ptr [rbx]
    a.emit_eoi();
    if let Some((dest, vec)) = forward {
        a.send_ipi(dest, 0x0000_4000 | u32::from(vec));
    }
    a.emit(&[0x5B, 0x58, 0x48, 0xCF]); // pop rbx; pop rax; iretq
    a
}

fn build_4vcpu_ap_long64() -> MiniAsm {
    let mut a = MiniAsm::default();
    // Load data segs 0x10 and shared 64-bit IDT at 0x7060.
    a.emit(&[0xB8, 0x10, 0x00, 0x00, 0x00]); // mov eax, 0x10
    a.emit(&[0x8E, 0xD8, 0x8E, 0xC0, 0x8E, 0xD0]); // mov ds/es/ss, ax
    a.emit(&[0x0F, 0x01, 0x1C, 0x25]); // lidt [disp32]
    a.emit(&(V4_IDTR as u32).to_le_bytes());

    // Read own LAPIC ID from 0xFEE0_0020 -> r12 = 1 | 2 | 3.
    a.mmio_read_u32(VTX_LAPIC_MMIO_BASE + 0x020);
    a.emit(&[0xC1, 0xE8, 0x18]); // shr eax, 24
    a.emit(&[0x49, 0x89, 0xC4]); // mov r12, rax

    // Per-AP stack: rsp = 0x20000 + (r12 << 13).
    a.emit(&[0x4C, 0x89, 0xE4]); // mov rsp, r12
    a.emit(&[0x48, 0xC1, 0xE4, 0x0D]); // shl rsp, 13
    a.emit(&[0x48, 0x81, 0xC4, 0x00, 0x00, 0x02, 0x00]); // add rsp, 0x20000

    // r13 = VTX_4VCPU_MAILBOX_GPA
    a.emit(&[0x49, 0xBD]);
    a.emit(&VTX_4VCPU_MAILBOX_GPA.to_le_bytes());

    // Mark alive bit: lock or dword ptr [r13 + 0x48], (1 << r12).
    a.emit(&[0x4C, 0x89, 0xE1]); // mov rcx, r12
    a.emit(&[0xB8, 0x01, 0x00, 0x00, 0x00]); // mov eax, 1
    a.emit(&[0xD3, 0xE0]); // shl eax, cl
    a.emit(&[0xF0, 0x41, 0x09, 0x45, 0x48]); // lock or [r13 + 0x48], eax

    // 4-way simultaneous non-root barrier: lock inc [r13 + 0x00]; spin until == 4.
    a.emit(&[0xF0, 0x49, 0xFF, 0x45, 0x00]); // lock inc qword ptr [r13 + 0x00]
    let spin1 = a.code.len();
    a.emit(&[0xF3, 0x90]); // pause
    a.emit(&[0x49, 0x83, 0x7D, 0x00, 0x04]); // cmp qword ptr [r13 + 0x00], 4
    let rel1 = (spin1 as i8).wrapping_sub((a.code.len() + 2) as i8);
    a.emit(&[0x75, rel1 as u8]); // jne spin1

    // 500 atomic `lock xadd [r13 + 0x08], 1`.
    a.emit(&[0xB9]);
    a.emit(&(VTX_4VCPU_ATOMIC_PER_CPU as u32).to_le_bytes());
    let loop_xadd = a.code.len();
    a.emit(&[0xB8, 0x01, 0x00, 0x00, 0x00]); // mov eax, 1
    a.emit(&[0xF0, 0x49, 0x0F, 0xC1, 0x45, 0x08]); // lock xadd [r13 + 0x08], rax
    a.emit(&[0xFF, 0xC9]); // dec ecx
    let rel_x = (loop_xadd as i8).wrapping_sub((a.code.len() + 2) as i8);
    a.emit(&[0x75, rel_x as u8]); // jnz loop_xadd

    // 4-way atomic-done barrier: lock inc [r13 + 0x10]; spin until == 4.
    a.emit(&[0xF0, 0x49, 0xFF, 0x45, 0x10]);
    let spin2 = a.code.len();
    a.emit(&[0xF3, 0x90]);
    a.emit(&[0x49, 0x83, 0x7D, 0x10, 0x04]);
    let rel2 = (spin2 as i8).wrapping_sub((a.code.len() + 2) as i8);
    a.emit(&[0x75, rel2 as u8]);

    // Check-before-HLT loop: wait for 2 ring IPIs (`[r13 + r12*8 + 0x20] >= 2`), and for vcpu2
    // also `[r13 + 0x40] >= 1` (remote VirtIO-PCI Modern MSI-X), never sleeping if already satisfied!
    let check_loop = a.code.len();
    // cmp qword ptr [r13 + r12*8 + 0x20], 2  => REX.W|X|B (0x4B) 83 7C E5 20 02
    a.emit(&[0x4B, 0x83, 0x7C, 0xE5, 0x20, VTX_4VCPU_RING_ROUNDS as u8]);
    let jb_sleep1 = a.code.len();
    a.emit(&[0x72, 0x00]); // jb sleep
    a.emit(&[0x49, 0x83, 0xFC, 0x02]); // cmp r12, 2
    let jne_done = a.code.len();
    a.emit(&[0x75, 0x00]); // jne done
    a.emit(&[0x49, 0x83, 0x7D, 0x40, 0x01]); // cmp qword ptr [r13 + 0x40], 1
    let jae_done = a.code.len();
    a.emit(&[0x73, 0x00]); // jae done
    let sleep_pos = a.code.len();
    a.code[jb_sleep1 + 1] = (sleep_pos - (jb_sleep1 + 2)) as u8;
    a.emit(&[0xFB, 0xF4, 0xFA]); // sti; hlt; cli
    let rel_back = (check_loop as i8).wrapping_sub((a.code.len() + 2) as i8);
    a.emit(&[0xEB, rel_back as u8]); // jmp check_loop

    let done_pos = a.code.len();
    a.code[jne_done + 1] = (done_pos - (jne_done + 2)) as u8;
    a.code[jae_done + 1] = (done_pos - (jae_done + 2)) as u8;
    a.emit(&[0x4C, 0x89, 0xE7]); // mov rdi, r12
    a.mov_rax_imm64(VTX_4VCPU_VMCALL_DONE);
    a.emit(&[0x0F, 0x01, 0xC1, 0xF4]); // vmcall; hlt
    a
}

fn build_4vcpu_bsp_code() -> MiniAsm {
    let mut a = MiniAsm::default();
    a.emit(&[0xFA]); // cli
    a.emit(&[0x0F, 0x01, 0x1C, 0x25]); // lidt [V4_IDTR]
    a.emit(&(V4_IDTR as u32).to_le_bytes());

    // r13 = VTX_4VCPU_MAILBOX_GPA
    a.emit(&[0x49, 0xBD]);
    a.emit(&VTX_4VCPU_MAILBOX_GPA.to_le_bytes());
    // Mark BSP alive bit 0.
    a.emit(&[0xF0, 0x41, 0x83, 0x4D, 0x48, 0x01]); // lock or dword ptr [r13 + 0x48], 1

    // Wake APs 1, 2, 3 via LAPIC INIT + SIPI(0x08).
    for dest in 1u8..=3 {
        a.send_ipi(dest, 0x0000_4500); // INIT
        a.send_ipi(dest, 0x0000_4600 | u32::from(VTX_4VCPU_SIPI_VECTOR)); // SIPI
    }

    // 4-way simultaneous non-root barrier.
    a.emit(&[0xF0, 0x49, 0xFF, 0x45, 0x00]);
    let spin1 = a.code.len();
    a.emit(&[0xF3, 0x90]);
    a.emit(&[0x49, 0x83, 0x7D, 0x00, 0x04]);
    let rel1 = (spin1 as i8).wrapping_sub((a.code.len() + 2) as i8);
    a.emit(&[0x75, rel1 as u8]);

    // 500 atomic `lock xadd [r13 + 0x08], 1`.
    a.emit(&[0xB9]);
    a.emit(&(VTX_4VCPU_ATOMIC_PER_CPU as u32).to_le_bytes());
    let loop_xadd = a.code.len();
    a.emit(&[0xB8, 0x01, 0x00, 0x00, 0x00]);
    a.emit(&[0xF0, 0x49, 0x0F, 0xC1, 0x45, 0x08]);
    a.emit(&[0xFF, 0xC9]);
    let rel_x = (loop_xadd as i8).wrapping_sub((a.code.len() + 2) as i8);
    a.emit(&[0x75, rel_x as u8]);

    // 4-way atomic-done barrier.
    a.emit(&[0xF0, 0x49, 0xFF, 0x45, 0x10]);
    let spin2 = a.code.len();
    a.emit(&[0xF3, 0x90]);
    a.emit(&[0x49, 0x83, 0x7D, 0x10, 0x04]);
    let rel2 = (spin2 as i8).wrapping_sub((a.code.len() + 2) as i8);
    a.emit(&[0x75, rel2 as u8]);

    // 2 rounds of 4-vCPU circular IPI ring: 0 -> 1 -> 2 -> 3 -> 0 (check-before-HLT!).
    for round in 1u8..=(VTX_4VCPU_RING_ROUNDS as u8) {
        a.send_ipi(1, 0x0000_4000 | u32::from(VTX_4VCPU_VEC_TO_1));
        let wait_r = a.code.len();
        a.emit(&[0x49, 0x83, 0x7D, 0x20, round]); // cmp qword ptr [r13 + 0x20], round
        let jae_next = a.code.len();
        a.emit(&[0x73, 0x00]); // jae next_round
        a.emit(&[0xFB, 0xF4, 0xFA]); // sti; hlt; cli
        let rel_r = (wait_r as i8).wrapping_sub((a.code.len() + 2) as i8);
        a.emit(&[0xEB, rel_r as u8]); // jmp wait_r
        let next_pos = a.code.len();
        a.code[jae_next + 1] = (next_pos - (jae_next + 2)) as u8;
    }

    // Kick VirtIO-PCI Modern Blk notify doorbell (`0xD006_1000`, pre-configured MSI-X -> APIC 2 vec 0x65)
    // and verify remote vcpu2 incremented `[r13 + 0x40] == 1`!
    a.mmio_write_u32(VTX_VMOD_BLK_BAR4_GPA + VTX_BAR4_NOTIFY_OFF, 0);
    let wait_msix = a.code.len();
    a.emit(&[0xF3, 0x90]); // pause
    a.emit(&[0x49, 0x83, 0x7D, 0x40, 0x01]); // cmp qword ptr [r13 + 0x40], 1
    let rel_m = (wait_msix as i8).wrapping_sub((a.code.len() + 2) as i8);
    a.emit(&[0x72, rel_m as u8]);

    a.emit(&[0x31, 0xFF]); // xor edi, edi (vcpu 0)
    a.mov_rax_imm64(VTX_4VCPU_VMCALL_DONE);
    a.emit(&[0x0F, 0x01, 0xC1, 0xF4]); // vmcall; hlt
    a
}

/// Populates the 2 MiB guest RAM image for Stage 1 (4-vCPU simultaneous SMP + remote MSI-X).
pub fn populate_vtx_4vcpu_smp_ram(ram: &mut [u8]) -> Result<(), VtxVirtioModernError> {
    if ram.len() < VTX_4VCPU_RAM_BYTES {
        return Err(VtxVirtioModernError::BufferTooShort);
    }
    ram[..VTX_4VCPU_RAM_BYTES].fill(0);
    write_4gib_identity_tables(ram, V4_PML4 as usize, V4_PDPT as usize, V4_PD0 as usize);
    write_common_gdt_and_idtr(
        ram,
        V4_GDT as usize,
        V4_GDTR as usize,
        V4_IDTR as usize,
        V4_IDT,
        V4_TSS,
    );

    // 16-bit Real-Mode AP trampoline @ 0x8000 -> jumps to 64-bit long mode @ 0x8050.
    let real16: [u8; 56] = [
        0xFA, 0xFC, // cli; cld
        0x31, 0xC0, // xor ax, ax
        0x8E, 0xD8, // mov ds, ax
        0x0F, 0x01, 0x16, 0x40, 0x70, // lgdt [0x7040]
        0x0F, 0x20, 0xE0, // mov eax, cr4
        0x66, 0x83, 0xC8, 0x20, // or eax, 0x20 (PAE)
        0x0F, 0x22, 0xE0, // mov cr4, eax
        0x66, 0xB8, 0x00, 0x10, 0x00, 0x00, // mov eax, 0x1000
        0x0F, 0x22, 0xD8, // mov cr3, eax
        0x66, 0xB9, 0x80, 0x00, 0x00, 0xC0, // mov ecx, 0xC0000080 (EFER)
        0x0F, 0x32, // rdmsr
        0x66, 0x0D, 0x00, 0x01, 0x00, 0x00, // or eax, 0x100 (LME)
        0x0F, 0x30, // wrmsr
        0x0F, 0x20, 0xC0, // mov eax, cr0
        0x66, 0x0D, 0x01, 0x00, 0x00, 0x80, // or eax, 0x80000001 (PE|PG)
        0x0F, // (split below)
    ];
    let r = V4_AP_REAL16 as usize;
    ram[r..r + 55].copy_from_slice(&real16[..55]);
    // Finish `mov cr0, eax` (0F 22 C0) + far jump `66 EA 50 80 00 00 08 00`!
    let tail: [u8; 11] = [
        0x0F, 0x22, 0xC0, // mov cr0, eax
        0x66, 0xEA, 0x50, 0x80, 0x00, 0x00, 0x08, 0x00, // jmp far 0x08:0x00008050
    ];
    ram[r + 55..r + 66].copy_from_slice(&tail);

    let ap64 = build_4vcpu_ap_long64();
    ram[V4_AP_LONG64 as usize..V4_AP_LONG64 as usize + ap64.code.len()].copy_from_slice(&ap64.code);

    let bsp = build_4vcpu_bsp_code();
    ram[V4_BSP_CODE as usize..V4_BSP_CODE as usize + bsp.code.len()].copy_from_slice(&bsp.code);

    // Install 5 64-bit IDT handlers at V4_ISR_BASE + i*0x80.
    type IsrSpec = (u8, u64, Option<(u8, u8)>);
    let isrs: [IsrSpec; 5] = [
        (
            VTX_4VCPU_VEC_TO_1,
            VTX_4VCPU_MAILBOX_GPA + 0x28,
            Some((2, VTX_4VCPU_VEC_TO_2)),
        ),
        (
            VTX_4VCPU_VEC_TO_2,
            VTX_4VCPU_MAILBOX_GPA + 0x30,
            Some((3, VTX_4VCPU_VEC_TO_3)),
        ),
        (
            VTX_4VCPU_VEC_TO_3,
            VTX_4VCPU_MAILBOX_GPA + 0x38,
            Some((0, VTX_4VCPU_VEC_TO_0)),
        ),
        (VTX_4VCPU_VEC_TO_0, VTX_4VCPU_MAILBOX_GPA + 0x20, None),
        (
            VTX_4VCPU_VEC_REMOTE_MSIX,
            VTX_4VCPU_MAILBOX_GPA + 0x40,
            None,
        ),
    ];
    for (idx, &(vec, cnt_gpa, fwd)) in isrs.iter().enumerate() {
        let isr_gpa = V4_ISR_BASE + (idx as u64) * 0x80;
        let asm = build_4vcpu_isr(cnt_gpa, fwd);
        ram[isr_gpa as usize..isr_gpa as usize + asm.code.len()].copy_from_slice(&asm.code);
        write_idt64_gate(ram, V4_IDT as usize, vec, isr_gpa);
    }

    // Pre-populate a valid VirtIO-Blk FLUSH request at 0x30000 for BSP's remote-MSI-X kick!
    // Descriptor table @ 0x30000, Avail @ 0x31000, Used @ 0x32000, Header @ 0x33000, Status @ 0x33100.
    // Desc 0: FLUSH header (16 B, readable, NEXT -> 1)
    let d0 = 0x30000usize;
    ram[d0..d0 + 8].copy_from_slice(&0x33000u64.to_le_bytes());
    ram[d0 + 8..d0 + 12].copy_from_slice(&16u32.to_le_bytes());
    ram[d0 + 12..d0 + 14].copy_from_slice(&VIRTQ_DESC_F_NEXT.to_le_bytes());
    ram[d0 + 14..d0 + 16].copy_from_slice(&1u16.to_le_bytes());
    // Desc 1: status byte (1 B, writable)
    let d1 = 0x30010usize;
    ram[d1..d1 + 8].copy_from_slice(&0x33100u64.to_le_bytes());
    ram[d1 + 8..d1 + 12].copy_from_slice(&1u32.to_le_bytes());
    ram[d1 + 12..d1 + 14].copy_from_slice(&VIRTQ_DESC_F_WRITE.to_le_bytes());
    // Avail ring: idx = 1, ring[0] = 0
    ram[0x31002..0x31004].copy_from_slice(&1u16.to_le_bytes());
    ram[0x31004..0x31006].copy_from_slice(&0u16.to_le_bytes());
    // Header: VIRTIO_BLK_T_FLUSH = 4
    ram[0x33000..0x33004].copy_from_slice(&VIRTIO_BLK_T_FLUSH.to_le_bytes());
    ram[0x33100] = 0xFF;

    Ok(())
}

/// Returns a validated 64-bit VMCS guest state for Stage 1 BSP (`vcpu0`).
pub fn vtx_4vcpu_bsp_guest_state(
    caps: &VmxCapabilities,
) -> Result<VmcsGuestState, VmcsValidationError> {
    let mut g = VmcsGuestState::identity_long_mode_64(
        caps,
        V4_PML4,
        V4_GDT,
        V4_TSS,
        V4_BSP_CODE,
        V4_BSP_STACK,
    )?;
    g.idtr_base = V4_IDT;
    g.idtr_limit = 0x0FFF;
    g.ia32_efer = EFER_LME | EFER_LMA;
    g.ia32_pat = DEFAULT_GUEST_PAT;
    Ok(g)
}

/// Returns every MMIO instruction GPA embedded in Stage 1's 4-vCPU SMP guest (for host decode checks).
pub fn vtx_4vcpu_mmio_instruction_gpas() -> Vec<u64> {
    let mut out = Vec::new();
    let ap64 = build_4vcpu_ap_long64();
    for off in ap64.mmio_offsets {
        out.push(V4_AP_LONG64 + off as u64);
    }
    let bsp = build_4vcpu_bsp_code();
    for off in bsp.mmio_offsets {
        out.push(V4_BSP_CODE + off as u64);
    }
    for (idx, &(cnt, fwd)) in [
        (VTX_4VCPU_MAILBOX_GPA + 0x28, Some((2, VTX_4VCPU_VEC_TO_2))),
        (VTX_4VCPU_MAILBOX_GPA + 0x30, Some((3, VTX_4VCPU_VEC_TO_3))),
        (VTX_4VCPU_MAILBOX_GPA + 0x38, Some((0, VTX_4VCPU_VEC_TO_0))),
        (VTX_4VCPU_MAILBOX_GPA + 0x20, None),
        (VTX_4VCPU_MAILBOX_GPA + 0x40, None),
    ]
    .iter()
    .enumerate()
    {
        let asm = build_4vcpu_isr(cnt, fwd);
        let base = V4_ISR_BASE + (idx as u64) * 0x80;
        for off in asm.mmio_offsets {
            out.push(base + off as u64);
        }
    }
    out
}

// ============================================================================
// Stage 2: Embedded VirtIO-PCI Modern (`1AF4:104x`) + MSI-X + CoW Probe (`4 MiB`)
// ============================================================================

/// Guest RAM size for Stage 2 VirtIO-PCI Modern probe (`4 MiB`, 2 hugepages).
pub const VTX_VMOD_RAM_BYTES: usize = (2 * PAGE_2M) as usize;
/// Stage 2 mailbox GPA (`0xB000`).
pub const VTX_VMOD_MAILBOX_GPA: u64 = 0x0000_B000;
/// Stage 2 MSI-X vector for Modern VirtIO-Blk (`0x51`).
pub const VTX_VMOD_VEC_BLK: u8 = 0x51;
/// Stage 2 MSI-X vector for Modern VirtIO-Net (`0x52`).
pub const VTX_VMOD_VEC_NET: u8 = 0x52;
/// Stage 2 MSI-X vector for Modern VirtIO-GPU (`0x53`).
pub const VTX_VMOD_VEC_GPU: u8 = 0x53;

/// Stage 2 Base sector 4 magic written before checkpoint.
pub const VTX_VMOD_BLK_BASE_MAGIC: u64 = 0xBA5E_1900_CAFE_0000;
/// Stage 2 Clone A private sector 4 magic.
pub const VTX_VMOD_BLK_CLONE_A_MAGIC: u64 = 0xC10A_1901_AAAA_1111;
/// Stage 2 Clone B private sector 4 magic.
pub const VTX_VMOD_BLK_CLONE_B_MAGIC: u64 = 0xC10B_1902_BBBB_2222;
/// Stage 2 test sector LBA (`4`).
pub const VTX_VMOD_BLK_TEST_LBA: u64 = 4;

/// Stage 2 Base Net frame tag.
pub const VTX_VMOD_NET_BASE_TAG: u32 = 0xB119_0001;
/// Stage 2 Clone A Net frame tag.
pub const VTX_VMOD_NET_CLONE_A_TAG: u32 = 0xC10A_0001;
/// Stage 2 Clone B Net frame tag.
pub const VTX_VMOD_NET_CLONE_B_TAG: u32 = 0xC10B_0002;

/// Stage 2 Base GPU pixel color (`0xFF33_66AA`).
pub const VTX_VMOD_GPU_BASE_COLOR: u32 = 0xFF33_66AA;
/// Stage 2 Clone A GPU pixel color (`0xFF10_B981`).
pub const VTX_VMOD_GPU_CLONE_A_COLOR: u32 = 0xFF10_B981;
/// Stage 2 Clone B GPU pixel color (`0xFF8B_5CF6`).
pub const VTX_VMOD_GPU_CLONE_B_COLOR: u32 = 0xFF8B_5CF6;

/// Stage 2 `VMCALL` signaling Base VirtIO-PCI Modern checkpoint.
pub const VTX_VMOD_VMCALL_CHECKPOINT: u64 = 0xC4A0_1910;
/// Stage 2 `VMCALL` signaling Clone completion (`RDI = clone_id`).
pub const VTX_VMOD_VMCALL_DONE: u64 = 0xC4A0_1911;

const VM_CODE_GPA: u64 = 0x0001_0000;
const VM_ISR_BASE: u64 = 0x0001_4000;
const VM_STACK_TOP: u64 = 0x0001_F000;

const VM_BLK_DESC: u64 = 0x0002_0000;
const VM_BLK_AVAIL: u64 = 0x0002_1000;
const VM_BLK_USED: u64 = 0x0002_2000;
const VM_BLK_HDR: u64 = 0x0002_3000;
const VM_BLK_DATA: u64 = 0x0002_3100;
const VM_BLK_STATUS: u64 = 0x0002_3400;

const VM_NET_RX_DESC: u64 = 0x0002_4000;
const VM_NET_RX_AVAIL: u64 = 0x0002_5000;
const VM_NET_RX_USED: u64 = 0x0002_6000;
const VM_NET_RX_BUF: u64 = 0x0002_7000;

const VM_NET_TX_DESC: u64 = 0x0002_8000;
const VM_NET_TX_AVAIL: u64 = 0x0002_9000;
const VM_NET_TX_USED: u64 = 0x0002_A000;
const VM_NET_TX_BUF: u64 = 0x0002_B000;

const VM_GPU_DESC: u64 = 0x0002_C000;
const VM_GPU_AVAIL: u64 = 0x0002_D000;
const VM_GPU_USED: u64 = 0x0002_E000;
const VM_GPU_CMD: u64 = 0x0002_F000;
const VM_GPU_RESP: u64 = 0x0002_F400;
const VM_GPU_PIXELS: u64 = 0x0003_0000;

/// Decoded Stage 2 VirtIO-PCI Modern guest mailbox.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxVirtioModernMailbox {
    pub blk_pci_id: u32,
    pub net_pci_id: u32,
    pub gpu_pci_id: u32,
    pub blk_msix_cap: u32,
    pub net_msix_cap: u32,
    pub gpu_msix_cap: u32,
    pub blk_msix_irqs: u64,
    pub net_msix_irqs: u64,
    pub gpu_msix_irqs: u64,
    pub blk_readback: u64,
    pub net_rx_tag: u32,
    pub gpu_resp_code: u32,
    pub clone_id: u64,
}

impl VtxVirtioModernMailbox {
    /// Decodes Stage 2 mailbox fields from guest RAM at [`VTX_VMOD_MAILBOX_GPA`].
    pub fn decode(bytes: &[u8]) -> Self {
        let rd32 = |o: usize| -> u32 {
            if o + 4 <= bytes.len() {
                u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap())
            } else {
                0
            }
        };
        let rd64 = |o: usize| -> u64 {
            if o + 8 <= bytes.len() {
                u64::from_le_bytes(bytes[o..o + 8].try_into().unwrap())
            } else {
                0
            }
        };
        Self {
            blk_pci_id: rd32(0x00),
            net_pci_id: rd32(0x04),
            gpu_pci_id: rd32(0x08),
            blk_msix_cap: rd32(0x0C),
            net_msix_cap: rd32(0x10),
            gpu_msix_cap: rd32(0x14),
            blk_msix_irqs: rd64(0x40),
            net_msix_irqs: rd64(0x48),
            gpu_msix_irqs: rd64(0x50),
            blk_readback: rd64(0x60),
            net_rx_tag: rd32(0x68),
            gpu_resp_code: rd32(0x6C),
            clone_id: rd64(0x70),
        }
    }
}

fn emit_init_modern_pci_dev(
    a: &mut MiniAsm,
    pci_dev: u8,
    bar4: u64,
    msix_vec: u8,
    queues: &[(u16, u64, u64, u64)],
) {
    let ecam = VTX_PCIE_ECAM_BASE + (u64::from(pci_dev) << 15);
    // Enable PCI Memory Space + Bus Master (`0x0006`) and MSI-X Enable (`0x8003_0011` @ 0x84).
    a.mmio_write_u32(ecam + 0x04, 0x0006);
    a.mmio_write_u32(ecam + u64::from(VTX_PCI_CAP_MSIX_OFF), 0x8003_0011);

    // Program BAR4 MSI-X Table Entry 1 (`bar4 + 0x3010`) -> LAPIC 0 (`0xFEE0_0000`), vector, unmasked!
    let e1 = bar4 + VTX_BAR4_MSIX_TABLE_OFF + 16;
    a.mmio_write_u32(e1, VTX_LAPIC_MMIO_BASE as u32);
    a.mmio_write_u32(e1 + 4, 0);
    a.mmio_write_u32(e1 + 8, u32::from(msix_vec));
    a.mmio_write_u32(e1 + 12, 0); // unmasked!

    // VirtIO 1.2 Common Cfg reset + feature negotiation (`VIRTIO_F_VERSION_1`).
    a.mmio_write_u8(bar4 + 0x14, 0); // reset
    a.mmio_write_u8(bar4 + 0x14, 0x03); // ACKNOWLEDGE | DRIVER
    a.mmio_write_u32(bar4 + 0x08, 1); // driver_feature_select = 1 (bits 32..63)
    a.mmio_write_u32(bar4 + 0x0C, 1); // VIRTIO_F_VERSION_1 (bit 32)
    a.mmio_write_u8(bar4 + 0x14, 0x0B); // + FEATURES_OK

    for &(qidx, desc, avail, used) in queues {
        a.mmio_write_u16(bar4 + 0x16, qidx); // queue_select
        a.mmio_write_u16(bar4 + 0x18, 16); // queue_size = 16
        a.mmio_write_u16(bar4 + 0x1A, 1); // queue_msix_vector = 1
        a.mmio_write_u32(bar4 + 0x20, desc as u32);
        a.mmio_write_u32(bar4 + 0x24, (desc >> 32) as u32);
        a.mmio_write_u32(bar4 + 0x28, avail as u32);
        a.mmio_write_u32(bar4 + 0x2C, (avail >> 32) as u32);
        a.mmio_write_u32(bar4 + 0x30, used as u32);
        a.mmio_write_u32(bar4 + 0x34, (used >> 32) as u32);
        a.mmio_write_u16(bar4 + 0x1C, 1); // queue_enable = 1
    }
    a.mmio_write_u8(bar4 + 0x14, 0x0F); // + DRIVER_OK
}

fn emit_blk_op(
    a: &mut MiniAsm,
    req_type: u32,
    lba: u64,
    write_magic: Option<u64>,
    avail_next: u16,
) {
    a.store_u32_mem(VM_BLK_HDR, req_type);
    a.store_u32_mem(VM_BLK_HDR + 4, 0);
    a.store_u64_mem(VM_BLK_HDR + 8, lba);
    if let Some(m) = write_magic {
        a.store_u64_mem(VM_BLK_DATA, m);
    }
    a.store_u32_mem(VM_BLK_STATUS, 0xFF);

    // Desc 0: header (16B, RO, NEXT->1)
    a.store_u64_mem(VM_BLK_DESC, VM_BLK_HDR);
    a.store_u32_mem(VM_BLK_DESC + 8, 16);
    a.store_u16_mem(VM_BLK_DESC + 12, VIRTQ_DESC_F_NEXT);
    a.store_u16_mem(VM_BLK_DESC + 14, 1);
    // Desc 1: 512B sector buffer (RO for OUT, RW for IN, NEXT->2)
    let data_flags = if req_type == VIRTIO_BLK_T_IN {
        VIRTQ_DESC_F_WRITE | VIRTQ_DESC_F_NEXT
    } else {
        VIRTQ_DESC_F_NEXT
    };
    a.store_u64_mem(VM_BLK_DESC + 16, VM_BLK_DATA);
    a.store_u32_mem(VM_BLK_DESC + 24, 512);
    a.store_u16_mem(VM_BLK_DESC + 28, data_flags);
    a.store_u16_mem(VM_BLK_DESC + 30, 2);
    // Desc 2: status byte (1B, RW)
    a.store_u64_mem(VM_BLK_DESC + 32, VM_BLK_STATUS);
    a.store_u32_mem(VM_BLK_DESC + 40, 1);
    a.store_u16_mem(VM_BLK_DESC + 44, VIRTQ_DESC_F_WRITE);
    a.store_u16_mem(VM_BLK_DESC + 46, 0);

    // Avail ring slot & idx
    let slot = u64::from((avail_next - 1) & 15);
    a.store_u16_mem(VM_BLK_AVAIL + 4 + slot * 2, 0);
    a.store_u16_mem(VM_BLK_AVAIL + 2, avail_next);

    // Kick Blk Q0 & await MSI-X 0x51!
    a.mmio_write_u32(VTX_VMOD_BLK_BAR4_GPA + VTX_BAR4_NOTIFY_OFF, 0);
    a.emit(&[0xFB, 0xF4, 0xFA]); // sti; hlt; cli
}

fn emit_net_tx_echo(
    a: &mut MiniAsm,
    src_mac: [u8; 6],
    tag: u32,
    rx_avail_next: u16,
    tx_avail_next: u16,
) {
    let host_mac = [0x02, 0x43, 0x52, 0x41, 0x4E, 0x19];
    let frame = build_vtx_e1000_frame(host_mac, src_mac, tag);
    // Zero 12-byte virtio_net_hdr_v1 + 64-byte Ethernet frame at VM_NET_TX_BUF
    a.store_u64_mem(VM_NET_TX_BUF, 0);
    a.store_u32_mem(VM_NET_TX_BUF + 8, 0);
    a.store_bytes_mem(VM_NET_TX_BUF + 12, &frame);

    // Post RX buffer (256B RW) on Q0
    a.store_u64_mem(VM_NET_RX_DESC, VM_NET_RX_BUF);
    a.store_u32_mem(VM_NET_RX_DESC + 8, 256);
    a.store_u16_mem(VM_NET_RX_DESC + 12, VIRTQ_DESC_F_WRITE);
    a.store_u16_mem(VM_NET_RX_DESC + 14, 0);
    let rx_slot = u64::from((rx_avail_next - 1) & 15);
    a.store_u16_mem(VM_NET_RX_AVAIL + 4 + rx_slot * 2, 0);
    a.store_u16_mem(VM_NET_RX_AVAIL + 2, rx_avail_next);

    // Post TX buffer (12 + 64 = 76B RO) on Q1
    a.store_u64_mem(VM_NET_TX_DESC, VM_NET_TX_BUF);
    a.store_u32_mem(
        VM_NET_TX_DESC + 8,
        (VIRTIO_NET_HDR_BYTES + frame.len()) as u32,
    );
    a.store_u16_mem(VM_NET_TX_DESC + 12, 0);
    a.store_u16_mem(VM_NET_TX_DESC + 14, 0);
    let tx_slot = u64::from((tx_avail_next - 1) & 15);
    a.store_u16_mem(VM_NET_TX_AVAIL + 4 + tx_slot * 2, 0);
    a.store_u16_mem(VM_NET_TX_AVAIL + 2, tx_avail_next);

    // Kick Net TX Q1 (`+0x1004`), which synchronously loops back echo into RX Q0 raising MSI-X 0x52!
    a.mmio_write_u32(VTX_VMOD_NET_BAR4_GPA + VTX_BAR4_NOTIFY_OFF + 4, 1);
    a.emit(&[0xFB, 0xF4, 0xFA]); // sti; hlt; cli
}

fn emit_gpu_cmd(a: &mut MiniAsm, cmd: &[u8], avail_next: u16) {
    a.store_bytes_mem(VM_GPU_CMD, cmd);
    a.store_u32_mem(VM_GPU_RESP, 0);

    a.store_u64_mem(VM_GPU_DESC, VM_GPU_CMD);
    a.store_u32_mem(VM_GPU_DESC + 8, cmd.len() as u32);
    a.store_u16_mem(VM_GPU_DESC + 12, VIRTQ_DESC_F_NEXT);
    a.store_u16_mem(VM_GPU_DESC + 14, 1);

    a.store_u64_mem(VM_GPU_DESC + 16, VM_GPU_RESP);
    a.store_u32_mem(VM_GPU_DESC + 24, 64);
    a.store_u16_mem(VM_GPU_DESC + 28, VIRTQ_DESC_F_WRITE);
    a.store_u16_mem(VM_GPU_DESC + 30, 0);

    let slot = u64::from((avail_next - 1) & 15);
    a.store_u16_mem(VM_GPU_AVAIL + 4 + slot * 2, 0);
    a.store_u16_mem(VM_GPU_AVAIL + 2, avail_next);

    a.mmio_write_u32(VTX_VMOD_GPU_BAR4_GPA + VTX_BAR4_NOTIFY_OFF, 0);
    a.emit(&[0xFB, 0xF4, 0xFA]); // sti; hlt; cli
}

fn emit_fill_gpu_pixels(a: &mut MiniAsm, color: u32) {
    a.emit(&[0x48, 0xBF]); // mov rdi, VM_GPU_PIXELS
    a.emit(&VM_GPU_PIXELS.to_le_bytes());
    a.emit(&[0xB9]); // mov ecx, 64*32
    a.emit(&(VTX_VMOD_GPU_WIDTH * VTX_VMOD_GPU_HEIGHT).to_le_bytes());
    a.mov_eax_imm32(color);
    a.emit(&[0xFC, 0xF3, 0xAB]); // cld; rep stosd
}

fn gpu_cmd_create_2d(res_id: u32) -> [u8; 40] {
    let mut b = [0u8; 40];
    b[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_CREATE_2D.to_le_bytes());
    b[24..28].copy_from_slice(&res_id.to_le_bytes());
    b[28..32].copy_from_slice(&VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM.to_le_bytes());
    b[32..36].copy_from_slice(&VTX_VMOD_GPU_WIDTH.to_le_bytes());
    b[36..40].copy_from_slice(&VTX_VMOD_GPU_HEIGHT.to_le_bytes());
    b
}

fn gpu_cmd_attach_backing(res_id: u32) -> [u8; 48] {
    let mut b = [0u8; 48];
    b[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING.to_le_bytes());
    b[24..28].copy_from_slice(&res_id.to_le_bytes());
    b[28..32].copy_from_slice(&1u32.to_le_bytes());
    b[32..40].copy_from_slice(&VM_GPU_PIXELS.to_le_bytes());
    b[40..44].copy_from_slice(&(VTX_VMOD_GPU_PIXELS_BYTES as u32).to_le_bytes());
    b
}

fn gpu_cmd_set_scanout(res_id: u32) -> [u8; 48] {
    let mut b = [0u8; 48];
    b[0..4].copy_from_slice(&VIRTIO_GPU_CMD_SET_SCANOUT.to_le_bytes());
    b[32..36].copy_from_slice(&VTX_VMOD_GPU_WIDTH.to_le_bytes());
    b[36..40].copy_from_slice(&VTX_VMOD_GPU_HEIGHT.to_le_bytes());
    b[40..44].copy_from_slice(&0u32.to_le_bytes());
    b[44..48].copy_from_slice(&res_id.to_le_bytes());
    b
}

fn gpu_cmd_transfer_2d(res_id: u32) -> [u8; 56] {
    let mut b = [0u8; 56];
    b[0..4].copy_from_slice(&VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D.to_le_bytes());
    b[32..36].copy_from_slice(&VTX_VMOD_GPU_WIDTH.to_le_bytes());
    b[36..40].copy_from_slice(&VTX_VMOD_GPU_HEIGHT.to_le_bytes());
    b[48..52].copy_from_slice(&res_id.to_le_bytes());
    b
}

fn gpu_cmd_flush(res_id: u32) -> [u8; 48] {
    let mut b = [0u8; 48];
    b[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_FLUSH.to_le_bytes());
    b[32..36].copy_from_slice(&VTX_VMOD_GPU_WIDTH.to_le_bytes());
    b[36..40].copy_from_slice(&VTX_VMOD_GPU_HEIGHT.to_le_bytes());
    b[40..44].copy_from_slice(&res_id.to_le_bytes());
    b
}

fn build_virtio_modern_probe_code() -> MiniAsm {
    let mut a = MiniAsm::default();
    a.emit(&[0xFA]); // cli
    a.emit(&[0x0F, 0x01, 0x1C, 0x25]); // lidt [V4_IDTR]
    a.emit(&(V4_IDTR as u32).to_le_bytes());

    // 1. Discover Blk (00:06.0), Net (00:07.0), GPU (00:08.0) via PCIe ECAM + read MSI-X cap!
    let devs: [(u8, u64, u64); 3] = [
        (
            VTX_VMOD_BLK_DEV,
            VTX_VMOD_MAILBOX_GPA,
            VTX_VMOD_MAILBOX_GPA + 0x0C,
        ),
        (
            VTX_VMOD_NET_DEV,
            VTX_VMOD_MAILBOX_GPA + 0x04,
            VTX_VMOD_MAILBOX_GPA + 0x10,
        ),
        (
            VTX_VMOD_GPU_DEV,
            VTX_VMOD_MAILBOX_GPA + 0x08,
            VTX_VMOD_MAILBOX_GPA + 0x14,
        ),
    ];
    for &(dev, id_mb, cap_mb) in &devs {
        let ecam = VTX_PCIE_ECAM_BASE + (u64::from(dev) << 15);
        a.mmio_read_u32(ecam);
        a.mov_rbx_imm64(id_mb);
        a.emit(&[0x89, 0x03]); // store vendor|device
        a.mmio_read_u32(ecam + u64::from(VTX_PCI_CAP_MSIX_OFF));
        a.mov_rbx_imm64(cap_mb);
        a.emit(&[0x89, 0x03]); // store MSI-X cap header
    }

    // 2. Initialize PCIe Modern VirtIO-Blk, VirtIO-Net, and VirtIO-GPU with MSI-X vectors.
    emit_init_modern_pci_dev(
        &mut a,
        VTX_VMOD_BLK_DEV,
        VTX_VMOD_BLK_BAR4_GPA,
        VTX_VMOD_VEC_BLK,
        &[(0, VM_BLK_DESC, VM_BLK_AVAIL, VM_BLK_USED)],
    );
    emit_init_modern_pci_dev(
        &mut a,
        VTX_VMOD_NET_DEV,
        VTX_VMOD_NET_BAR4_GPA,
        VTX_VMOD_VEC_NET,
        &[
            (0, VM_NET_RX_DESC, VM_NET_RX_AVAIL, VM_NET_RX_USED),
            (1, VM_NET_TX_DESC, VM_NET_TX_AVAIL, VM_NET_TX_USED),
        ],
    );
    emit_init_modern_pci_dev(
        &mut a,
        VTX_VMOD_GPU_DEV,
        VTX_VMOD_GPU_BAR4_GPA,
        VTX_VMOD_VEC_GPU,
        &[(0, VM_GPU_DESC, VM_GPU_AVAIL, VM_GPU_USED)],
    );

    // 3. Base pass: Blk write sector 4, Net TX/RX echo, GPU 2D create/attach/scanout/transfer/flush!
    emit_blk_op(
        &mut a,
        VIRTIO_BLK_T_OUT,
        VTX_VMOD_BLK_TEST_LBA,
        Some(VTX_VMOD_BLK_BASE_MAGIC),
        1,
    );
    emit_net_tx_echo(
        &mut a,
        [0x52, 0x54, 0x00, 0xC4, 0x19, 0x00],
        VTX_VMOD_NET_BASE_TAG,
        1,
        1,
    );
    emit_fill_gpu_pixels(&mut a, VTX_VMOD_GPU_BASE_COLOR);
    emit_gpu_cmd(&mut a, &gpu_cmd_create_2d(1), 1);
    emit_gpu_cmd(&mut a, &gpu_cmd_attach_backing(1), 2);
    emit_gpu_cmd(&mut a, &gpu_cmd_set_scanout(1), 3);
    emit_gpu_cmd(&mut a, &gpu_cmd_transfer_2d(1), 4);
    emit_gpu_cmd(&mut a, &gpu_cmd_flush(1), 5);

    // 4. Checkpoint trap!
    a.mov_rax_imm64(VTX_VMOD_VMCALL_CHECKPOINT);
    a.emit(&[0x0F, 0x01, 0xC1]); // vmcall -> resumes in Clone A (RAX=1) or Clone B (RAX=2)!

    // 5. Post-CoW-Fork Clone Path (R13 = clone_id).
    a.emit(&[0x49, 0x89, 0xC5]); // mov r13, rax
    a.mov_rbx_imm64(VTX_VMOD_MAILBOX_GPA + 0x70);
    a.emit(&[0x4C, 0x89, 0x2B]); // mov [rbx], r13

    a.emit(&[0x49, 0x83, 0xFD, 0x01]); // cmp r13, 1
    let jne_b_pos = a.code.len();
    a.emit(&[0x0F, 0x85, 0, 0, 0, 0]); // jne clone_b

    // --- Clone A: Blk OUT+IN sector 4, Net TX/RX echo, GPU transfer+flush ---
    emit_blk_op(
        &mut a,
        VIRTIO_BLK_T_OUT,
        VTX_VMOD_BLK_TEST_LBA,
        Some(VTX_VMOD_BLK_CLONE_A_MAGIC),
        2,
    );
    emit_blk_op(&mut a, VIRTIO_BLK_T_IN, VTX_VMOD_BLK_TEST_LBA, Some(0), 3);
    emit_net_tx_echo(
        &mut a,
        [0x52, 0x54, 0x00, 0xC4, 0x19, 0x0A],
        VTX_VMOD_NET_CLONE_A_TAG,
        2,
        2,
    );
    emit_fill_gpu_pixels(&mut a, VTX_VMOD_GPU_CLONE_A_COLOR);
    emit_gpu_cmd(&mut a, &gpu_cmd_transfer_2d(1), 6);
    emit_gpu_cmd(&mut a, &gpu_cmd_flush(1), 7);
    let jmp_done_pos = a.code.len();
    a.emit(&[0xE9, 0, 0, 0, 0]); // jmp finish

    // --- Clone B: Blk OUT+IN sector 4, Net TX/RX echo, GPU transfer+flush ---
    let clone_b_target = a.code.len();
    let rel_b = (clone_b_target as i32) - ((jne_b_pos + 6) as i32);
    a.code[jne_b_pos + 2..jne_b_pos + 6].copy_from_slice(&rel_b.to_le_bytes());

    emit_blk_op(
        &mut a,
        VIRTIO_BLK_T_OUT,
        VTX_VMOD_BLK_TEST_LBA,
        Some(VTX_VMOD_BLK_CLONE_B_MAGIC),
        2,
    );
    emit_blk_op(&mut a, VIRTIO_BLK_T_IN, VTX_VMOD_BLK_TEST_LBA, Some(0), 3);
    emit_net_tx_echo(
        &mut a,
        [0x52, 0x54, 0x00, 0xC4, 0x19, 0x0B],
        VTX_VMOD_NET_CLONE_B_TAG,
        2,
        2,
    );
    emit_fill_gpu_pixels(&mut a, VTX_VMOD_GPU_CLONE_B_COLOR);
    emit_gpu_cmd(&mut a, &gpu_cmd_transfer_2d(1), 6);
    emit_gpu_cmd(&mut a, &gpu_cmd_flush(1), 7);

    // --- Common Clone Finish: record Blk readback, Net RX echo tag, GPU resp code -> VMCALL DONE ---
    let finish_target = a.code.len();
    let rel_d = (finish_target as i32) - ((jmp_done_pos + 5) as i32);
    a.code[jmp_done_pos + 1..jmp_done_pos + 5].copy_from_slice(&rel_d.to_le_bytes());

    // [MAILBOX + 0x60] = *(u64*)VM_BLK_DATA
    a.mov_rbx_imm64(VM_BLK_DATA);
    a.emit(&[0x48, 0x8B, 0x03]); // mov rax, [rbx]
    a.mov_rbx_imm64(VTX_VMOD_MAILBOX_GPA + 0x60);
    a.emit(&[0x48, 0x89, 0x03]);

    // [MAILBOX + 0x68] = *(u32*)(VM_NET_RX_BUF + 12 + 14) (received echo tag at Ethernet offset 14)
    a.mov_rbx_imm64(VM_NET_RX_BUF + 12 + 14);
    a.emit(&[0x8B, 0x03]); // mov eax, [rbx]
    a.mov_rbx_imm64(VTX_VMOD_MAILBOX_GPA + 0x68);
    a.emit(&[0x89, 0x03]);

    // [MAILBOX + 0x6C] = *(u32*)VM_GPU_RESP
    a.mov_rbx_imm64(VM_GPU_RESP);
    a.emit(&[0x8B, 0x03]);
    a.mov_rbx_imm64(VTX_VMOD_MAILBOX_GPA + 0x6C);
    a.emit(&[0x89, 0x03]);

    a.emit(&[0x4C, 0x89, 0xEF]); // mov rdi, r13
    a.mov_rax_imm64(VTX_VMOD_VMCALL_DONE);
    a.emit(&[0x0F, 0x01, 0xC1, 0xF4]); // vmcall; hlt
    a
}

/// Populates the 4 MiB guest RAM image for Stage 2 (VirtIO-PCI Modern Blk/Net/GPU + MSI-X + CoW).
pub fn populate_vtx_virtio_modern_probe_ram(ram: &mut [u8]) -> Result<(), VtxVirtioModernError> {
    if ram.len() < VTX_VMOD_RAM_BYTES {
        return Err(VtxVirtioModernError::BufferTooShort);
    }
    ram[..VTX_VMOD_RAM_BYTES].fill(0);
    write_4gib_identity_tables(ram, V4_PML4 as usize, V4_PDPT as usize, V4_PD0 as usize);
    write_common_gdt_and_idtr(
        ram,
        V4_GDT as usize,
        V4_GDTR as usize,
        V4_IDTR as usize,
        V4_IDT,
        V4_TSS,
    );

    let probe = build_virtio_modern_probe_code();
    assert!(
        probe.code.len() <= 0x3F00,
        "Stage 2 probe exceeded 16 KiB ({} B)",
        probe.code.len()
    );
    ram[VM_CODE_GPA as usize..VM_CODE_GPA as usize + probe.code.len()].copy_from_slice(&probe.code);

    for (idx, &(vec, cnt_gpa)) in [
        (VTX_VMOD_VEC_BLK, VTX_VMOD_MAILBOX_GPA + 0x40),
        (VTX_VMOD_VEC_NET, VTX_VMOD_MAILBOX_GPA + 0x48),
        (VTX_VMOD_VEC_GPU, VTX_VMOD_MAILBOX_GPA + 0x50),
    ]
    .iter()
    .enumerate()
    {
        let isr_gpa = VM_ISR_BASE + (idx as u64) * 0x80;
        let isr = build_4vcpu_isr(cnt_gpa, None);
        ram[isr_gpa as usize..isr_gpa as usize + isr.code.len()].copy_from_slice(&isr.code);
        write_idt64_gate(ram, V4_IDT as usize, vec, isr_gpa);
    }
    Ok(())
}

/// Returns a validated 64-bit VMCS guest state for Stage 2 VirtIO-PCI Modern probe.
pub fn vtx_virtio_modern_guest_state(
    caps: &VmxCapabilities,
) -> Result<VmcsGuestState, VmcsValidationError> {
    let mut g = VmcsGuestState::identity_long_mode_64(
        caps,
        V4_PML4,
        V4_GDT,
        V4_TSS,
        VM_CODE_GPA,
        VM_STACK_TOP,
    )?;
    g.idtr_base = V4_IDT;
    g.idtr_limit = 0x0FFF;
    g.ia32_efer = EFER_LME | EFER_LMA;
    g.ia32_pat = DEFAULT_GUEST_PAT;
    Ok(g)
}

/// Returns every MMIO instruction GPA embedded in Stage 2's VirtIO-PCI Modern guest.
pub fn vtx_virtio_modern_mmio_instruction_gpas() -> Vec<u64> {
    let mut out = Vec::new();
    let probe = build_virtio_modern_probe_code();
    for off in probe.mmio_offsets {
        out.push(VM_CODE_GPA + off as u64);
    }
    for (idx, &cnt) in [
        VTX_VMOD_MAILBOX_GPA + 0x40,
        VTX_VMOD_MAILBOX_GPA + 0x48,
        VTX_VMOD_MAILBOX_GPA + 0x50,
    ]
    .iter()
    .enumerate()
    {
        let isr = build_4vcpu_isr(cnt, None);
        let base = VM_ISR_BASE + (idx as u64) * 0x80;
        for off in isr.mmio_offsets {
            out.push(base + off as u64);
        }
    }
    out
}

// ============================================================================
// Dual-OS Coexistence Isolation Ledger & Phase 19 Pass/Fail Summary
// ============================================================================

/// Isolation & coexistence record for concurrent `base:@linux` + `base:@windows` execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtxDualOsLedger {
    pub linux_host_apic: u32,
    pub windows_host_apic: u32,
    pub linux_vpid: u16,
    pub windows_vpid: u16,
    pub linux_eptp: u64,
    pub windows_eptp: u64,
    pub dual_os_simultaneous: bool,
    pub linux_clone_ok: bool,
    pub windows_clone_ok: bool,
    pub linux_base_preserved: bool,
    pub windows_base_preserved: bool,
    pub linux_fb_crc32: u32,
    pub windows_fb_crc32: u32,
    pub linux_blk_magic: u64,
    pub windows_blk_magic: u64,
    pub linux_net_echo_tag: u32,
    pub windows_net_echo_tag: u32,
}

impl VtxDualOsLedger {
    /// Returns `true` iff Linux & Windows clones ran concurrently on disjoint physical cores,
    /// EPTs, VPIDs, and VirtIO states with zero cross-guest bleed and preserved bases.
    pub const fn is_strictly_isolated(&self) -> bool {
        self.dual_os_simultaneous
            && self.linux_host_apic != self.windows_host_apic
            && self.linux_vpid != 0
            && self.windows_vpid != 0
            && self.linux_vpid != self.windows_vpid
            && self.linux_eptp != 0
            && self.windows_eptp != 0
            && self.linux_eptp != self.windows_eptp
            && self.linux_clone_ok
            && self.windows_clone_ok
            && self.linux_base_preserved
            && self.windows_base_preserved
            && self.linux_fb_crc32 != 0
            && self.windows_fb_crc32 != 0
            && self.linux_fb_crc32 != self.windows_fb_crc32
            && self.linux_blk_magic != self.windows_blk_magic
            && self.linux_net_echo_tag != self.windows_net_echo_tag
    }
}

/// Complete verification summary for `POST /vm/vtx_virtio_dual_os_probe`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtxVirtioDualOsSummary {
    // Stage 1: 4-vCPU simultaneous SMP + remote MSI-X
    pub smp4_host_apics: [u32; 4],
    pub smp4_all_in_vmx_simultaneously: bool,
    pub smp4_alive_mask: u32,
    pub smp4_atomic_counter: u64,
    pub smp4_ring_ipis: [u64; 4],
    pub smp4_remote_msix_vcpu2: u64,
    // Stage 2: VirtIO-PCI Modern (`1AF4:1042`/`1041`/`1050`) + MSI-X + CoW fork
    pub vmod_ecam_discovered: bool,
    pub vmod_msix_deliveries_base: u64,
    pub vmod_snapshot_bytes: usize,
    pub vmod_snapshot_crc_ok: bool,
    pub vmod_cow_fork_a_us: u64,
    pub vmod_cow_fork_b_us: u64,
    pub vmod_blk_isolated: bool,
    pub vmod_net_isolated: bool,
    pub vmod_gpu_crc_base: u32,
    pub vmod_gpu_crc_a: u32,
    pub vmod_gpu_crc_b: u32,
    pub vmod_base_preserved: bool,
    // Stage 3: Concurrent Dual-OS (`base:@linux` + `base:@windows`) coexistence
    pub dual_os: VtxDualOsLedger,
    pub arena_bytes_after: usize,
}

impl VtxVirtioDualOsSummary {
    /// Returns `true` iff all 4 physical host APIC IDs in `smp4_host_apics` are pairwise distinct.
    pub const fn smp4_apics_distinct(&self) -> bool {
        let a = self.smp4_host_apics;
        a[0] != a[1] && a[0] != a[2] && a[0] != a[3] && a[1] != a[2] && a[1] != a[3] && a[2] != a[3]
    }

    /// Returns `true` iff every Intel VT-x Phase 19 invariant passed with zero leaked arena bytes.
    pub const fn all_passed(&self) -> bool {
        let smp4_ok = self.smp4_all_in_vmx_simultaneously
            && self.smp4_apics_distinct()
            && self.smp4_alive_mask == 0xF
            && self.smp4_atomic_counter == VTX_4VCPU_EXPECTED_ATOMIC
            && self.smp4_ring_ipis[0] == VTX_4VCPU_RING_ROUNDS
            && self.smp4_ring_ipis[1] == VTX_4VCPU_RING_ROUNDS
            && self.smp4_ring_ipis[2] == VTX_4VCPU_RING_ROUNDS
            && self.smp4_ring_ipis[3] == VTX_4VCPU_RING_ROUNDS
            && self.smp4_remote_msix_vcpu2 == 1;

        let vmod_ok = self.vmod_ecam_discovered
            && self.vmod_msix_deliveries_base >= 7
            && self.vmod_snapshot_bytes > 0
            && self.vmod_snapshot_crc_ok
            && self.vmod_cow_fork_a_us < 1000
            && self.vmod_cow_fork_b_us < 1000
            && self.vmod_blk_isolated
            && self.vmod_net_isolated
            && self.vmod_gpu_crc_base != 0
            && self.vmod_gpu_crc_a != 0
            && self.vmod_gpu_crc_b != 0
            && self.vmod_gpu_crc_base != self.vmod_gpu_crc_a
            && self.vmod_gpu_crc_base != self.vmod_gpu_crc_b
            && self.vmod_gpu_crc_a != self.vmod_gpu_crc_b
            && self.vmod_base_preserved;

        smp4_ok && vmod_ok && self.dual_os.is_strictly_isolated() && self.arena_bytes_after == 0
    }
}

/// Computes an authenticated echo reply using `build_vtx_e1000_echo_reply` (convenience wrapper
/// for Stage 3 dual-OS host verification).
pub fn verify_dual_os_net_echo(mac: [u8; 6], tag: u32) -> Option<u32> {
    let host_mac = [0x02, 0x43, 0x52, 0x41, 0x4E, 0x19];
    let tx = build_vtx_e1000_frame(host_mac, mac, tag);
    let reply = build_vtx_e1000_echo_reply(&tx)?;
    verify_vtx_e1000_frame(&reply)
}
