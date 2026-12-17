//! Isolated Ring-3 Modern VirtIO 1.0 PCIe Block Storage driver (`1af4:1042`)
//! (Track F Stage 4j, extends #2 and #173).
//!
//! Operates strictly inside Ring-3 using mediated `SYS_DRV_OP` capabilities (`DRV_OP_PCI_CFG_READ`
//! for VirtIO PCI capability discovery with BAR/ROM HPAs masked, `PciMmio` on BAR4, 4 KiB-isolated
//! `PciDma` 64 KiB IOVA space, and kernel-managed physical `PciIrq` MSI-X vector 0).

use core::arch::asm;

use cranos_runtime::driver_sdk::{DRV_OP_IRQ_POLL, GrantInfoEntry, PciDmaInfo};
use cranos_runtime::driver_service::{
    SVC_IPC_HDR_LEN, SVC_MAX_PAYLOAD_LEN, decode_hex_bytes,
};

use crate::{
    pci_dma_info, pci_dma_read, pci_dma_write, pci_mmio_read, pci_mmio_write, svc_poll_next_bytes,
    svc_send_reply, sys,
};

// VirtIO 1.0 PCI capability constants.
const PCI_CAP_ID_VNDR: u8 = 0x09;
const VIRTIO_PCI_CAP_COMMON_CFG: u8 = 1;
const VIRTIO_PCI_CAP_NOTIFY_CFG: u8 = 2;
const VIRTIO_PCI_CAP_ISR_CFG: u8 = 3;
const VIRTIO_PCI_CAP_DEVICE_CFG: u8 = 4;

// VirtIO 1.0 Common Config field offsets.
const COMMON_DEV_FEAT_SEL: u32 = 0x00;
const COMMON_DEV_FEAT: u32 = 0x04;
const COMMON_DRV_FEAT_SEL: u32 = 0x08;
const COMMON_DRV_FEAT: u32 = 0x0C;
const COMMON_MSIX_CONFIG: u32 = 0x10;
const COMMON_DEV_STATUS: u32 = 0x14;
const COMMON_Q_SELECT: u32 = 0x16;
const COMMON_Q_SIZE: u32 = 0x18;
const COMMON_Q_MSIX_VEC: u32 = 0x1A;
const COMMON_Q_ENABLE: u32 = 0x1C;
const COMMON_Q_NOTIFY_OFF: u32 = 0x1E;
const COMMON_Q_DESC_LO: u32 = 0x20;
const COMMON_Q_DESC_HI: u32 = 0x24;
const COMMON_Q_AVAIL_LO: u32 = 0x28;
const COMMON_Q_AVAIL_HI: u32 = 0x2C;
const COMMON_Q_USED_LO: u32 = 0x30;
const COMMON_Q_USED_HI: u32 = 0x34;

// VirtIO device status bits & features.
const STATUS_ACK: u64 = 1;
const STATUS_DRIVER: u64 = 2;
const STATUS_DRIVER_OK: u64 = 4;
const STATUS_FEATURES_OK: u64 = 8;
const VIRTIO_F_VERSION_1_HI: u64 = 1 << 0; // feature bit 32 (word 1 bit 0)
const VIRTIO_F_ACCESS_PLATFORM_HI: u64 = 1 << 1; // feature bit 33 (word 1 bit 1, IOMMU DMA)
const VIRTIO_BLK_F_RO_LO: u64 = 1 << 5; // feature bit 5 (word 0 bit 5, read-only block device)
const VIRTIO_BLK_F_FLUSH_LO: u64 = 1 << 9; // feature bit 9 (word 0 bit 9)
const VIRTIO_MSI_NO_VECTOR: u64 = 0xFFFF;

// VirtIO split virtqueue descriptor flags & block request types/status.
const VIRTQ_DESC_F_NEXT: u16 = 1;
const VIRTQ_DESC_F_WRITE: u16 = 2;
const VIRTIO_BLK_T_IN: u32 = 0;
const VIRTIO_BLK_T_OUT: u32 = 1;
const VIRTIO_BLK_T_FLUSH: u32 = 4;
const VIRTIO_BLK_S_OK: u8 = 0;
const VIRTIO_BLK_S_IOERR: u8 = 1;
const VIRTIO_BLK_S_UNSUPP: u8 = 2;

// 4 KiB-isolated 64 KiB DMA buffer layout (zero HPAs ever exposed to Ring-3).
const MIN_VBLK_DMA_BYTES: u64 = 65_536;
const SECTOR_BYTES: usize = 512;
const Q_SIZE: u16 = 16;
const DESC_RING_OFF: u32 = 0x0000; // 16 * 16 B = 256 B
const AVAIL_RING_OFF: u32 = 0x1000; // 6 + 16 * 2 B = 38 B
const USED_RING_OFF: u32 = 0x2000; // 6 + 16 * 8 B = 134 B
const REQ_HDR_OFF: u32 = 0x3000; // 16 B VirtioBlkReqHeader
const REQ_DATA_OFF: u32 = 0x4000; // 512 B sector buffer
const REQ_STATUS_OFF: u32 = 0x5000; // 1 B VirtIO status writeback

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BlkError {
    /// Virtqueue ring ownership is verified consistent; caller may return an IPC error and keep
    /// serving subsequent requests on the same instance.
    Recoverable(i32),
    /// Hardware or virtqueue ownership is uncertain (e.g., stuck reset, doorbell failure, used
    /// ring timeout, missing MSI-X, mismatched used descriptor id, or DMA error); caller must exit
    /// immediately so the kernel supervisor tears down grants and performs PCIe FLR.
    Fatal(i32),
}

impl BlkError {
    const fn code(self) -> i32 {
        match self {
            Self::Recoverable(c) | Self::Fatal(c) => c,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct VirtioPciLayout {
    common_off: u32,
    notify_off: u32,
    notify_len: u32,
    notify_mul: u32,
    device_off: u32,
}

fn cfg_read32(mmio_h: u64, offset: u32) -> Result<u32, i32> {
    let v = sys::drv_pci_cfg_read(mmio_h, offset);
    if v < 0 {
        return Err(205);
    }
    Ok(v as u32)
}

fn discover_virtio_layout(mmio: GrantInfoEntry) -> Result<VirtioPciLayout, i32> {
    let mmio_h = mmio.handle.0;
    let granted_bar = mmio.param1 as u8;
    let granted_len = mmio.param2;

    let id = cfg_read32(mmio_h, 0x00)?;
    let vendor = (id & 0xFFFF) as u16;
    let device = ((id >> 16) & 0xFFFF) as u16;
    if vendor != 0x1AF4 || device != 0x1042 {
        eprintln!("vblk unexpected PCI ID {vendor:#06x}:{device:#06x}");
        return Err(206);
    }
    let cmd_st = cfg_read32(mmio_h, 0x04)?;
    if (cmd_st & (1 << 20)) == 0 {
        eprintln!("vblk missing PCI capabilities list");
        return Err(207);
    }
    let mut ptr = (cfg_read32(mmio_h, 0x34)? & 0xFC) as u32;
    let mut visited = [false; 64];

    let mut common_off = None;
    let mut notify_cfg = None;
    let mut isr_seen = false;
    let mut device_off = None;

    for _ in 0..48 {
        if ptr == 0 {
            break;
        }
        if !(0x40..=0xF0).contains(&ptr) || (ptr & 3) != 0 {
            return Err(208);
        }
        let slot = (ptr >> 2) as usize;
        if visited[slot] {
            return Err(208);
        }
        visited[slot] = true;

        let w0 = cfg_read32(mmio_h, ptr)?;
        let cap_id = (w0 & 0xFF) as u8;
        let next = ((w0 >> 8) & 0xFC) as u32;
        let cap_len = ((w0 >> 16) & 0xFF) as u8;
        let cfg_type = ((w0 >> 24) & 0xFF) as u8;

        if cap_id == PCI_CAP_ID_VNDR && cap_len >= 16 && ptr + 16 <= 256 {
            let bar = (cfg_read32(mmio_h, ptr + 4)? & 0xFF) as u8;
            let off = cfg_read32(mmio_h, ptr + 8)?;
            let len = cfg_read32(mmio_h, ptr + 12)?;
            if bar == granted_bar
                && u64::from(off)
                    .checked_add(u64::from(len))
                    .is_some_and(|end| end <= granted_len)
            {
                match cfg_type {
                    VIRTIO_PCI_CAP_COMMON_CFG if len >= 56 => common_off = Some(off),
                    VIRTIO_PCI_CAP_NOTIFY_CFG if cap_len >= 20 && ptr + 20 <= 256 && len >= 2 => {
                        let mul = cfg_read32(mmio_h, ptr + 16)?;
                        notify_cfg = Some((off, len, mul));
                    }
                    VIRTIO_PCI_CAP_ISR_CFG if len >= 1 => isr_seen = true,
                    VIRTIO_PCI_CAP_DEVICE_CFG if len >= 8 => device_off = Some(off),
                    _ => {}
                }
            }
        }
        ptr = next;
    }

    let (Some(common_off), Some((notify_off, notify_len, notify_mul)), true, Some(device_off)) =
        (common_off, notify_cfg, isr_seen, device_off)
    else {
        eprintln!("vblk incomplete VirtIO 1.0 PCI capability set on BAR{granted_bar}");
        return Err(209);
    };
    Ok(VirtioPciLayout {
        common_off,
        notify_off,
        notify_len,
        notify_mul,
        device_off,
    })
}

struct VirtioBlk {
    mmio_h: u64,
    dma_h: u64,
    irq_h: u64,
    info: PciDmaInfo,
    common_off: u32,
    doorbell_off: u32,
    capacity_sectors: u64,
    read_only: bool,
    flush_supported: bool,
    avail_idx: u16,
    used_idx: u16,
    reads: u64,
    writes: u64,
    flushes: u64,
    total_irqs: u64,
}

impl VirtioBlk {
    fn init(mmio: GrantInfoEntry, dma: GrantInfoEntry, irq: GrantInfoEntry) -> Result<Self, i32> {
        let mmio_h = mmio.handle.0;
        let dma_h = dma.handle.0;
        let irq_h = irq.handle.0;

        let layout = discover_virtio_layout(mmio)?;
        let info = pci_dma_info(dma_h).map_err(|_| 210)?;
        if info.mapped_bytes < MIN_VBLK_DMA_BYTES {
            eprintln!("vblk DMA window {} B < {MIN_VBLK_DMA_BYTES} B", info.mapped_bytes);
            return Err(210);
        }

        // 1. Reset VirtIO device and wait strictly for status == 0 BEFORE touching any DMA rings.
        let status_reg = layout.common_off + COMMON_DEV_STATUS;
        if pci_mmio_write(mmio_h, status_reg, 1, 0) != 0 {
            return Err(211);
        }
        let mut reset_ok = false;
        let rst_start = sys::clock_nanos();
        while sys::clock_nanos().saturating_sub(rst_start) < 100_000_000 {
            match pci_mmio_read(mmio_h, status_reg, 1) {
                Ok(0) => {
                    reset_ok = true;
                    break;
                }
                Ok(_) => core::hint::spin_loop(),
                Err(_) => return Err(211),
            }
        }
        if !reset_ok {
            eprintln!("vblk device reset did not clear device_status within 100 ms");
            return Err(211);
        }

        // 2. ACKNOWLEDGE | DRIVER and feature negotiation (VIRTIO_F_VERSION_1 + optional FLUSH).
        if pci_mmio_write(mmio_h, status_reg, 1, STATUS_ACK) != 0
            || pci_mmio_write(mmio_h, status_reg, 1, STATUS_ACK | STATUS_DRIVER) != 0
        {
            return Err(212);
        }
        if pci_mmio_write(mmio_h, layout.common_off + COMMON_DEV_FEAT_SEL, 4, 0) != 0 {
            return Err(212);
        }
        let dev_feat_lo = pci_mmio_read(mmio_h, layout.common_off + COMMON_DEV_FEAT, 4)
            .map_err(|_| 212)?;
        if pci_mmio_write(mmio_h, layout.common_off + COMMON_DEV_FEAT_SEL, 4, 1) != 0 {
            return Err(212);
        }
        let dev_feat_hi = pci_mmio_read(mmio_h, layout.common_off + COMMON_DEV_FEAT, 4)
            .map_err(|_| 212)?;
        let required_hi = VIRTIO_F_VERSION_1_HI | VIRTIO_F_ACCESS_PLATFORM_HI;
        if (dev_feat_hi & required_hi) != required_hi {
            eprintln!(
                "vblk missing required VirtIO 1.0 + IOMMU features (hi={dev_feat_hi:#x}, need={required_hi:#x})"
            );
            return Err(212);
        }
        let read_only = (dev_feat_lo & VIRTIO_BLK_F_RO_LO) != 0;
        let flush_supported = (dev_feat_lo & VIRTIO_BLK_F_FLUSH_LO) != 0;
        let drv_feat_lo =
            (if read_only { VIRTIO_BLK_F_RO_LO } else { 0 })
                | (if flush_supported { VIRTIO_BLK_F_FLUSH_LO } else { 0 });
        if pci_mmio_write(mmio_h, layout.common_off + COMMON_DRV_FEAT_SEL, 4, 0) != 0
            || pci_mmio_write(mmio_h, layout.common_off + COMMON_DRV_FEAT, 4, drv_feat_lo) != 0
            || pci_mmio_write(mmio_h, layout.common_off + COMMON_DRV_FEAT_SEL, 4, 1) != 0
            || pci_mmio_write(mmio_h, layout.common_off + COMMON_DRV_FEAT, 4, required_hi) != 0
        {
            return Err(212);
        }
        if pci_mmio_write(
            mmio_h,
            status_reg,
            1,
            STATUS_ACK | STATUS_DRIVER | STATUS_FEATURES_OK,
        ) != 0
        {
            return Err(212);
        }
        let rb_status = pci_mmio_read(mmio_h, status_reg, 1).map_err(|_| 212)?;
        if (rb_status & STATUS_FEATURES_OK) == 0 {
            eprintln!("vblk device rejected negotiated features (status={rb_status:#x})");
            return Err(212);
        }

        // 3. Read block device capacity (512-byte sectors).
        let cap_lo = pci_mmio_read(mmio_h, layout.device_off, 4).map_err(|_| 213)?;
        let cap_hi = pci_mmio_read(mmio_h, layout.device_off + 4, 4).map_err(|_| 213)?;
        let capacity_sectors = cap_lo | (cap_hi << 32);
        if capacity_sectors < 8 {
            eprintln!("vblk capacity too small: {capacity_sectors} sectors");
            return Err(213);
        }

        // 4. Configure Virtqueue 0 over 4 KiB-isolated IOVAs + physical MSI-X vector 0.
        if pci_mmio_write(mmio_h, layout.common_off + COMMON_MSIX_CONFIG, 2, VIRTIO_MSI_NO_VECTOR)
            != 0
            || pci_mmio_write(mmio_h, layout.common_off + COMMON_Q_SELECT, 2, 0) != 0
        {
            return Err(213);
        }
        let max_q = pci_mmio_read(mmio_h, layout.common_off + COMMON_Q_SIZE, 2)
            .map_err(|_| 213)? as u16;
        if max_q < Q_SIZE {
            eprintln!("vblk queue 0 size {max_q} < {Q_SIZE}");
            return Err(213);
        }
        if pci_mmio_write(mmio_h, layout.common_off + COMMON_Q_SIZE, 2, u64::from(Q_SIZE)) != 0
            || pci_mmio_write(mmio_h, layout.common_off + COMMON_Q_MSIX_VEC, 2, 0) != 0
        {
            return Err(213);
        }
        let rb_vec = pci_mmio_read(mmio_h, layout.common_off + COMMON_Q_MSIX_VEC, 2)
            .map_err(|_| 213)?;
        if rb_vec != 0 {
            eprintln!("vblk queue 0 MSI-X vector rejected (got {rb_vec:#x}, expected 0)");
            return Err(213);
        }
        let q_notify_off = pci_mmio_read(mmio_h, layout.common_off + COMMON_Q_NOTIFY_OFF, 2)
            .map_err(|_| 213)? as u32;
        let notify_rel = q_notify_off.checked_mul(layout.notify_mul).ok_or(213)?;
        if notify_rel
            .checked_add(2)
            .is_none_or(|end| end > layout.notify_len)
        {
            eprintln!(
                "vblk doorbell relative offset {notify_rel:#x}+2 exceeds notify cap len {:#x}",
                layout.notify_len
            );
            return Err(213);
        }
        let doorbell_off = layout.notify_off.checked_add(notify_rel).ok_or(213)?;
        if u64::from(doorbell_off)
            .checked_add(2)
            .is_none_or(|end| end > mmio.param2)
        {
            eprintln!("vblk doorbell offset {doorbell_off:#x}+2 exceeds granted BAR len");
            return Err(213);
        }

        // Zero descriptor, avail, and used rings inside our 4 KiB-isolated DMA window.
        let zero_page = [0u8; 256];
        if pci_dma_write(dma_h, DESC_RING_OFF, &zero_page) != 256
            || pci_dma_write(dma_h, AVAIL_RING_OFF, &zero_page) != 256
            || pci_dma_write(dma_h, USED_RING_OFF, &zero_page) != 256
        {
            return Err(213);
        }
        let desc_iova = info.iova_base + u64::from(DESC_RING_OFF);
        let avail_iova = info.iova_base + u64::from(AVAIL_RING_OFF);
        let used_iova = info.iova_base + u64::from(USED_RING_OFF);
        if pci_mmio_write(mmio_h, layout.common_off + COMMON_Q_DESC_LO, 4, desc_iova & 0xFFFF_FFFF) != 0
            || pci_mmio_write(mmio_h, layout.common_off + COMMON_Q_DESC_HI, 4, desc_iova >> 32) != 0
            || pci_mmio_write(mmio_h, layout.common_off + COMMON_Q_AVAIL_LO, 4, avail_iova & 0xFFFF_FFFF) != 0
            || pci_mmio_write(mmio_h, layout.common_off + COMMON_Q_AVAIL_HI, 4, avail_iova >> 32) != 0
            || pci_mmio_write(mmio_h, layout.common_off + COMMON_Q_USED_LO, 4, used_iova & 0xFFFF_FFFF) != 0
            || pci_mmio_write(mmio_h, layout.common_off + COMMON_Q_USED_HI, 4, used_iova >> 32) != 0
            || pci_mmio_write(mmio_h, layout.common_off + COMMON_Q_ENABLE, 2, 1) != 0
        {
            return Err(213);
        }
        if pci_mmio_read(mmio_h, layout.common_off + COMMON_Q_ENABLE, 2) != Ok(1) {
            eprintln!("vblk queue 0 enable did not latch");
            return Err(213);
        }

        // 5. Set DRIVER_OK, verify device did not raise DEVICE_NEEDS_RESET/FAILED, and drain stale MSI-X.
        if pci_mmio_write(
            mmio_h,
            status_reg,
            1,
            STATUS_ACK | STATUS_DRIVER | STATUS_FEATURES_OK | STATUS_DRIVER_OK,
        ) != 0
        {
            return Err(213);
        }
        let rb_live = pci_mmio_read(mmio_h, status_reg, 1).map_err(|_| 213)?;
        if (rb_live & STATUS_DRIVER_OK) == 0 || (rb_live & 0xC0) != 0 {
            eprintln!("vblk device rejected DRIVER_OK (status={rb_live:#x})");
            return Err(213);
        }
        let _ = sys::drv_op(irq_h, DRV_OP_IRQ_POLL, 0, 0);

        Ok(Self {
            mmio_h,
            dma_h,
            irq_h,
            info,
            common_off: layout.common_off,
            doorbell_off,
            capacity_sectors,
            read_only,
            flush_supported,
            avail_idx: 0,
            used_idx: 0,
            reads: 0,
            writes: 0,
            flushes: 0,
            total_irqs: 0,
        })
    }

    fn drain_msix(&mut self) -> u32 {
        let rc = sys::drv_op(self.irq_h, DRV_OP_IRQ_POLL, 0, 0);
        if rc > 0 {
            self.total_irqs = self.total_irqs.saturating_add(rc as u64);
            rc as u32
        } else {
            0
        }
    }

    fn encode_desc(addr: u64, len: u32, flags: u16, next: u16) -> [u8; 16] {
        let mut d = [0u8; 16];
        d[0..8].copy_from_slice(&addr.to_le_bytes());
        d[8..12].copy_from_slice(&len.to_le_bytes());
        d[12..14].copy_from_slice(&flags.to_le_bytes());
        d[14..16].copy_from_slice(&next.to_le_bytes());
        d
    }

    fn submit_request(
        &mut self,
        req_type: u32,
        sector: u64,
        write_data: Option<&[u8; SECTOR_BYTES]>,
    ) -> Result<u32, BlkError> {
        let has_data = req_type == VIRTIO_BLK_T_IN || req_type == VIRTIO_BLK_T_OUT;
        if has_data && sector >= self.capacity_sectors {
            return Err(BlkError::Recoverable(214));
        }
        if req_type == VIRTIO_BLK_T_OUT && self.read_only {
            return Err(BlkError::Recoverable(214));
        }
        if req_type == VIRTIO_BLK_T_FLUSH && !self.flush_supported {
            return Err(BlkError::Recoverable(214));
        }

        let mut hdr = [0u8; 16];
        hdr[0..4].copy_from_slice(&req_type.to_le_bytes());
        hdr[8..16].copy_from_slice(&sector.to_le_bytes());
        if pci_dma_write(self.dma_h, REQ_HDR_OFF, &hdr) != 16 {
            return Err(BlkError::Fatal(215));
        }
        if let Some(data) = write_data {
            if pci_dma_write(self.dma_h, REQ_DATA_OFF, data) != SECTOR_BYTES as i64 {
                return Err(BlkError::Fatal(215));
            }
        } else if req_type == VIRTIO_BLK_T_IN {
            // Clear the shared sector DMA buffer before a read so stale bytes from a previous
            // request can never leak into a short or malformed completion.
            let zero_sector = [0u8; SECTOR_BYTES];
            if pci_dma_write(self.dma_h, REQ_DATA_OFF, &zero_sector) != SECTOR_BYTES as i64 {
                return Err(BlkError::Fatal(215));
            }
        }
        // Sentinel status byte 0xFF so we can prove hardware wrote VIRTIO_BLK_S_OK (0).
        if pci_dma_write(self.dma_h, REQ_STATUS_OFF, &[0xFF]) != 1 {
            return Err(BlkError::Fatal(215));
        }

        let hdr_iova = self.info.iova_base + u64::from(REQ_HDR_OFF);
        let data_iova = self.info.iova_base + u64::from(REQ_DATA_OFF);
        let st_iova = self.info.iova_base + u64::from(REQ_STATUS_OFF);

        let mut chain = [0u8; 48];
        if has_data {
            let data_flags = if req_type == VIRTIO_BLK_T_IN {
                VIRTQ_DESC_F_NEXT | VIRTQ_DESC_F_WRITE
            } else {
                VIRTQ_DESC_F_NEXT
            };
            chain[0..16].copy_from_slice(&Self::encode_desc(hdr_iova, 16, VIRTQ_DESC_F_NEXT, 1));
            chain[16..32].copy_from_slice(&Self::encode_desc(
                data_iova,
                SECTOR_BYTES as u32,
                data_flags,
                2,
            ));
            chain[32..48].copy_from_slice(&Self::encode_desc(st_iova, 1, VIRTQ_DESC_F_WRITE, 0));
            if pci_dma_write(self.dma_h, DESC_RING_OFF, &chain) != 48 {
                return Err(BlkError::Fatal(215));
            }
        } else {
            chain[0..16].copy_from_slice(&Self::encode_desc(hdr_iova, 16, VIRTQ_DESC_F_NEXT, 1));
            chain[16..32].copy_from_slice(&Self::encode_desc(st_iova, 1, VIRTQ_DESC_F_WRITE, 0));
            if pci_dma_write(self.dma_h, DESC_RING_OFF, &chain[..32]) != 32 {
                return Err(BlkError::Fatal(215));
            }
        }

        // Publish head descriptor 0 in avail ring, then notify doorbell BEFORE advancing avail_idx.
        let avail_slot = u32::from(self.avail_idx % Q_SIZE);
        let next_avail = self.avail_idx.wrapping_add(1);
        if pci_dma_write(self.dma_h, AVAIL_RING_OFF + 4 + avail_slot * 2, &0u16.to_le_bytes()) != 2
            || pci_dma_write(self.dma_h, AVAIL_RING_OFF + 2, &next_avail.to_le_bytes()) != 2
        {
            return Err(BlkError::Fatal(215));
        }
        if pci_mmio_write(self.mmio_h, self.doorbell_off, 2, 0) != 0 {
            return Err(BlkError::Fatal(215));
        }
        self.avail_idx = next_avail;

        let expected_used = self.used_idx.wrapping_add(1);
        let start = sys::clock_nanos();
        let mut used_seen = false;
        let mut irqs = 0u32;
        while sys::clock_nanos().saturating_sub(start) < 2_000_000_000 {
            irqs = irqs.saturating_add(self.drain_msix());
            if !used_seen {
                let mut hdr_used = [0u8; 4];
                if pci_dma_read(self.dma_h, USED_RING_OFF, &mut hdr_used) != 4 {
                    return Err(BlkError::Fatal(216));
                }
                let cur_used = u16::from_le_bytes([hdr_used[2], hdr_used[3]]);
                if cur_used == expected_used {
                    used_seen = true;
                } else if cur_used != self.used_idx {
                    eprintln!(
                        "vblk unexpected used.idx jump: got={cur_used} expected={expected_used}; forcing FLR"
                    );
                    return Err(BlkError::Fatal(217));
                }
            }
            if used_seen && irqs > 0 {
                break;
            }
            core::hint::spin_loop();
        }
        if !used_seen {
            eprintln!("vblk used ring timed out (expected={expected_used} irqs={irqs}); forcing FLR");
            return Err(BlkError::Fatal(217));
        }
        let used_slot = u32::from(self.used_idx % Q_SIZE);
        let mut elem = [0u8; 8];
        if pci_dma_read(self.dma_h, USED_RING_OFF + 4 + used_slot * 8, &mut elem) != 8 {
            return Err(BlkError::Fatal(216));
        }
        let used_id = u32::from_le_bytes([elem[0], elem[1], elem[2], elem[3]]);
        let used_len = u32::from_le_bytes([elem[4], elem[5], elem[6], elem[7]]);
        self.used_idx = expected_used;
        if used_id != 0 {
            eprintln!("vblk unexpected used descriptor id={used_id}; forcing FLR");
            return Err(BlkError::Fatal(217));
        }
        if irqs == 0 {
            eprintln!("vblk I/O completed (used={expected_used}) but MSI-X missing; forcing FLR");
            return Err(BlkError::Fatal(219));
        }

        let mut st = [0xFFu8; 1];
        if pci_dma_read(self.dma_h, REQ_STATUS_OFF, &mut st) != 1 {
            return Err(BlkError::Fatal(216));
        }
        let max_written = if req_type == VIRTIO_BLK_T_IN {
            (SECTOR_BYTES as u32) + 1
        } else {
            1
        };
        match st[0] {
            VIRTIO_BLK_S_OK => {
                if used_len != max_written {
                    eprintln!(
                        "vblk malformed OK completion used_len={used_len} (expected {max_written}); forcing FLR"
                    );
                    return Err(BlkError::Fatal(217));
                }
            }
            VIRTIO_BLK_S_IOERR | VIRTIO_BLK_S_UNSUPP => {
                if !(1..=max_written).contains(&used_len) {
                    eprintln!(
                        "vblk malformed error completion status={:#x} used_len={used_len}; forcing FLR",
                        st[0]
                    );
                    return Err(BlkError::Fatal(217));
                }
                eprintln!("vblk device returned status={:#x}", st[0]);
                return Err(BlkError::Recoverable(218));
            }
            other => {
                eprintln!(
                    "vblk untouched or invalid status={other:#x} used_len={used_len}; forcing FLR"
                );
                return Err(BlkError::Fatal(217));
            }
        }
        Ok(irqs)
    }

    fn read_sector(&mut self, sector: u64) -> Result<([u8; SECTOR_BYTES], u32), BlkError> {
        let irqs = self.submit_request(VIRTIO_BLK_T_IN, sector, None)?;
        let mut out = [0u8; SECTOR_BYTES];
        if pci_dma_read(self.dma_h, REQ_DATA_OFF, &mut out) != SECTOR_BYTES as i64 {
            return Err(BlkError::Fatal(216));
        }
        self.reads = self.reads.saturating_add(1);
        Ok((out, irqs))
    }

    fn write_sector(&mut self, sector: u64, data: &[u8; SECTOR_BYTES]) -> Result<u32, BlkError> {
        let irqs = self.submit_request(VIRTIO_BLK_T_OUT, sector, Some(data))?;
        self.writes = self.writes.saturating_add(1);
        Ok(irqs)
    }

    fn flush(&mut self) -> Result<u32, BlkError> {
        let irqs = self.submit_request(VIRTIO_BLK_T_FLUSH, 0, None)?;
        self.flushes = self.flushes.saturating_add(1);
        Ok(irqs)
    }

    fn trigger_oob_dma_and_spin(&mut self) -> ! {
        let mut hdr = [0u8; 16];
        hdr[0..4].copy_from_slice(&VIRTIO_BLK_T_IN.to_le_bytes());
        let _ = pci_dma_write(self.dma_h, REQ_HDR_OFF, &hdr);
        let hdr_iova = self.info.iova_base + u64::from(REQ_HDR_OFF);
        let unmapped_iova = self.info.iova_base + self.info.mapped_bytes;
        let st_iova = self.info.iova_base + u64::from(REQ_STATUS_OFF);

        let mut chain = [0u8; 48];
        chain[0..16].copy_from_slice(&Self::encode_desc(hdr_iova, 16, VIRTQ_DESC_F_NEXT, 1));
        chain[16..32].copy_from_slice(&Self::encode_desc(
            unmapped_iova,
            SECTOR_BYTES as u32,
            VIRTQ_DESC_F_NEXT | VIRTQ_DESC_F_WRITE,
            2,
        ));
        chain[32..48].copy_from_slice(&Self::encode_desc(st_iova, 1, VIRTQ_DESC_F_WRITE, 0));
        let _ = pci_dma_write(self.dma_h, DESC_RING_OFF, &chain);
        let avail_slot = u32::from(self.avail_idx % Q_SIZE);
        let next_avail = self.avail_idx.wrapping_add(1);
        let _ = pci_dma_write(self.dma_h, AVAIL_RING_OFF + 4 + avail_slot * 2, &0u16.to_le_bytes());
        let _ = pci_dma_write(self.dma_h, AVAIL_RING_OFF + 2, &next_avail.to_le_bytes());
        let _ = pci_mmio_write(self.mmio_h, self.doorbell_off, 2, 0);

        let mut acc = 0u64;
        loop {
            acc = acc.wrapping_add(1);
            core::hint::black_box(acc);
        }
    }

    fn shutdown(&self) {
        let _ = pci_mmio_write(self.mmio_h, self.common_off + COMMON_DEV_STATUS, 1, 0);
    }
}

/// One-shot trial probe for VirtIO 1.0 PCIe Block Storage (`1af4:1042`): verifies PCI config HPA
/// masking & capability bounds, reads sector 0 over 4 KiB hardware IOMMU + physical MSI-X, and
/// resets cleanly so the kernel verifies hardware PCIe FLR teardown before installation.
pub(crate) fn run_pci_vblk_probe(
    mmio: GrantInfoEntry,
    dma: GrantInfoEntry,
    irq: GrantInfoEntry,
) -> i32 {
    let mmio_h = mmio.handle.0;
    let dma_h = dma.handle.0;
    let irq_h = irq.handle.0;

    let Ok(info) = pci_dma_info(dma_h) else {
        return 210;
    };
    // Negative capability & HPA-masking checks from Ring-3.
    if sys::drv_pci_cfg_read(mmio_h, 0x10) != sys::EACCES
        || sys::drv_pci_cfg_read(mmio_h, 0x14) != sys::EACCES
        || sys::drv_pci_cfg_read(mmio_h, 0x20) != sys::EACCES
        || sys::drv_pci_cfg_read(mmio_h, 0x30) != sys::EACCES
        || sys::drv_pci_cfg_read(mmio_h, 0x02) != sys::EINVAL
        || sys::drv_pci_cfg_read(mmio_h, 0x100) != sys::EINVAL
        || sys::drv_pci_cfg_read(dma_h, 0x00) != sys::EACCES
        || sys::drv_pci_cfg_read(irq_h, 0x00) != sys::EACCES
        || pci_mmio_read(0, 0, 4) != Err(sys::EACCES)
        || pci_mmio_read(dma_h, 0, 4) != Err(sys::EACCES)
        || pci_mmio_read(mmio_h, mmio.param2 as u32, 4) != Err(sys::EACCES)
        || sys::drv_op(mmio_h, DRV_OP_IRQ_POLL, 0, 0) != sys::EACCES
        || pci_dma_write(dma_h, (info.mapped_bytes - 8) as u32, &[0u8; 16]) != sys::EACCES
    {
        eprintln!("vblk negative capability or HPA-masking guard failed");
        return 204;
    }

    let mut blk = match VirtioBlk::init(mmio, dma, irq) {
        Ok(b) => b,
        Err(rc) => return rc,
    };
    let (sec0, irqs) = match blk.read_sector(0) {
        Ok(v) => v,
        Err(err) => {
            blk.shutdown();
            return err.code();
        }
    };
    let head_hex = cranos_runtime::driver_service::encode_hex_bytes(&sec0[..16]);
    blk.shutdown();
    println!(
        "DRV_PCI_VBLK_OK devid={:#06x} cap_sectors={} iova={:#x} mapped={} irqs={irqs} sec0={head_hex}",
        blk.info.bdf_devid, blk.capacity_sectors, blk.info.iova_base, blk.info.mapped_bytes
    );
    0
}

/// Persistent long-lived Ring-3 VirtIO 1.0 PCIe Block Storage daemon serving binary sector
/// read/write/flush operations over kernel-mediated IPC (`DRV_OP_SVC_POLL_REQ`/`DRV_OP_SVC_REPLY`).
pub(crate) fn run_service_vblk(
    mmio: GrantInfoEntry,
    dma: GrantInfoEntry,
    irq: GrantInfoEntry,
) -> i32 {
    let mut blk = match VirtioBlk::init(mmio, dma, irq) {
        Ok(b) => b,
        Err(rc) => return rc,
    };

    let mut buf = vec![0u8; SVC_IPC_HDR_LEN + SVC_MAX_PAYLOAD_LEN];
    loop {
        let (req_id, raw) = match svc_poll_next_bytes(&mut buf) {
            Ok(v) => v,
            Err(rc) => return rc,
        };
        let cmd = String::from_utf8_lossy(&raw);
        if cmd == "info" {
            let reply = format!(
                "VBLK_INFO devid={:#06x} cap_sectors={} iova={:#x} mapped={} reads={} writes={} flushes={} irqs={}",
                blk.info.bdf_devid,
                blk.capacity_sectors,
                blk.info.iova_base,
                blk.info.mapped_bytes,
                blk.reads,
                blk.writes,
                blk.flushes,
                blk.total_irqs
            );
            if let Err(rc) = svc_send_reply(req_id, 0, reply.as_bytes()) {
                return rc;
            }
        } else if let Some(lba_str) = cmd.strip_prefix("read:") {
            let Ok(lba) = lba_str.parse::<u64>() else {
                if let Err(rc) = svc_send_reply(req_id, -1, b"VBLK_BAD_LBA") {
                    return rc;
                }
                continue;
            };
            match blk.read_sector(lba) {
                Ok((sec, _irqs)) => {
                    if let Err(rc) = svc_send_reply(req_id, 0, &sec) {
                        return rc;
                    }
                }
                Err(BlkError::Recoverable(rc)) => {
                    let msg = format!("VBLK_IO_ERR rc={rc}");
                    if let Err(r) = svc_send_reply(req_id, -1, msg.as_bytes()) {
                        return r;
                    }
                }
                Err(BlkError::Fatal(rc)) => {
                    let msg = format!("VBLK_FATAL_ERR rc={rc}");
                    let _ = svc_send_reply(req_id, -1, msg.as_bytes());
                    return rc;
                }
            }
        } else if let Some(rest) = cmd.strip_prefix("write:") {
            let Some((lba_str, hex_data)) = rest.split_once(':') else {
                if let Err(rc) = svc_send_reply(req_id, -1, b"VBLK_BAD_WRITE") {
                    return rc;
                }
                continue;
            };
            let Ok(lba) = lba_str.parse::<u64>() else {
                if let Err(rc) = svc_send_reply(req_id, -1, b"VBLK_BAD_LBA") {
                    return rc;
                }
                continue;
            };
            let Ok(decoded) = decode_hex_bytes(hex_data, SECTOR_BYTES) else {
                if let Err(rc) = svc_send_reply(req_id, -1, b"VBLK_BAD_HEX") {
                    return rc;
                }
                continue;
            };
            if decoded.len() != SECTOR_BYTES {
                if let Err(rc) = svc_send_reply(req_id, -1, b"VBLK_BAD_LEN") {
                    return rc;
                }
                continue;
            }
            let mut sector = [0u8; SECTOR_BYTES];
            sector.copy_from_slice(&decoded);
            match blk.write_sector(lba, &sector) {
                Ok(irqs) => {
                    let msg = format!("VBLK_WRITE_OK lba={lba} bytes={SECTOR_BYTES} irqs={irqs}");
                    if let Err(rc) = svc_send_reply(req_id, 0, msg.as_bytes()) {
                        return rc;
                    }
                }
                Err(BlkError::Recoverable(rc)) => {
                    let msg = format!("VBLK_IO_ERR rc={rc}");
                    if let Err(r) = svc_send_reply(req_id, -1, msg.as_bytes()) {
                        return r;
                    }
                }
                Err(BlkError::Fatal(rc)) => {
                    let msg = format!("VBLK_FATAL_ERR rc={rc}");
                    let _ = svc_send_reply(req_id, -1, msg.as_bytes());
                    return rc;
                }
            }
        } else if cmd == "flush" {
            match blk.flush() {
                Ok(irqs) => {
                    let msg = format!("VBLK_FLUSH_OK irqs={irqs}");
                    if let Err(rc) = svc_send_reply(req_id, 0, msg.as_bytes()) {
                        return rc;
                    }
                }
                Err(BlkError::Recoverable(rc)) => {
                    let msg = format!("VBLK_IO_ERR rc={rc}");
                    if let Err(r) = svc_send_reply(req_id, -1, msg.as_bytes()) {
                        return r;
                    }
                }
                Err(BlkError::Fatal(rc)) => {
                    let msg = format!("VBLK_FATAL_ERR rc={rc}");
                    let _ = svc_send_reply(req_id, -1, msg.as_bytes());
                    return rc;
                }
            }
        } else if cmd == "wait" {
            let deadline = sys::clock_nanos().saturating_add(400_000_000);
            while sys::clock_nanos() < deadline {
                let _ = blk.drain_msix();
                core::hint::spin_loop();
            }
            if let Err(rc) = svc_send_reply(req_id, 0, b"VBLK_WAIT_DONE") {
                return rc;
            }
        } else if cmd == "crash" {
            unsafe {
                asm!("ud2", options(noreturn));
            }
        } else if cmd == "oob" {
            blk.trigger_oob_dma_and_spin();
        } else if let Err(rc) = svc_send_reply(req_id, -1, b"VBLK_UNKNOWN_CMD") {
            return rc;
        }
    }
}
