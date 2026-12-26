//! Shared isolated Ring-3 Modern VirtIO 1.0 PCI transport helper (`virtio-blk`, `virtio-gpu`)
//! and zero-allocation Ring-3 DMA / service-IPC syscall framing helpers.
//!
//! Mediates PCI capability scanning (`DRV_OP_PCI_CFG_READ`), strict reset and feature negotiation
//! (`VIRTIO_F_VERSION_1 | VIRTIO_F_ACCESS_PLATFORM`), checked doorbell bounds, 4 KiB-isolated split
//! virtqueue ring setup, and MSI-X completion waits without exposing any host physical addresses.

use cranos_runtime::driver_sdk::{
    DRV_OP_IRQ_POLL, GrantInfoEntry, MAX_PCI_DMA_COPY_LEN, PCI_DMA_BUF_HDR_LEN, PciDmaBufHeader,
    PciDmaInfo, VIRTQ_DESC_WIRE_LEN, VirtioDesc, VirtioPciCapError, VirtioPciLayout,
    VirtioUsedElem,
};
use cranos_runtime::driver_service::{SVC_IPC_HDR_LEN, SVC_MAX_PAYLOAD_LEN, ServiceIpcHeader};

use crate::{pci_dma_info, pci_mmio_read, pci_mmio_write, sys};

pub(crate) const COMMON_DEV_FEAT_SEL: u32 = 0x00;
pub(crate) const COMMON_DEV_FEAT: u32 = 0x04;
pub(crate) const COMMON_DRV_FEAT_SEL: u32 = 0x08;
pub(crate) const COMMON_DRV_FEAT: u32 = 0x0C;
pub(crate) const COMMON_MSIX_CONFIG: u32 = 0x10;
pub(crate) const COMMON_DEV_STATUS: u32 = 0x14;
pub(crate) const COMMON_Q_SELECT: u32 = 0x16;
pub(crate) const COMMON_Q_SIZE: u32 = 0x18;
pub(crate) const COMMON_Q_MSIX_VEC: u32 = 0x1A;
pub(crate) const COMMON_Q_ENABLE: u32 = 0x1C;
pub(crate) const COMMON_Q_NOTIFY_OFF: u32 = 0x1E;
pub(crate) const COMMON_Q_DESC_LO: u32 = 0x20;
pub(crate) const COMMON_Q_DESC_HI: u32 = 0x24;
pub(crate) const COMMON_Q_AVAIL_LO: u32 = 0x28;
pub(crate) const COMMON_Q_AVAIL_HI: u32 = 0x2C;
pub(crate) const COMMON_Q_USED_LO: u32 = 0x30;
pub(crate) const COMMON_Q_USED_HI: u32 = 0x34;

const STATUS_ACK: u64 = 1;
const STATUS_DRIVER: u64 = 2;
const STATUS_DRIVER_OK: u64 = 4;
const STATUS_FEATURES_OK: u64 = 8;
const VIRTIO_F_VERSION_1_HI: u64 = 1 << 0;
const VIRTIO_F_ACCESS_PLATFORM_HI: u64 = 1 << 1;
const VIRTIO_MSI_NO_VECTOR: u64 = 0xFFFF;

pub(crate) const VIRTQ_DESC_F_NEXT: u16 = 1;
pub(crate) const VIRTQ_DESC_F_WRITE: u16 = 2;

pub(crate) const MIN_VIRTIO_DMA_BYTES: u64 = 65_536;
pub(crate) const Q_SIZE: u16 = 16;
pub(crate) const DESC_RING_OFF: u32 = 0x0000;
pub(crate) const AVAIL_RING_OFF: u32 = 0x1000;
pub(crate) const USED_RING_OFF: u32 = 0x2000;

// Zero-allocation Ring-3 PCI DMA write helper using a tight stack scratch buffer
// (fast path avoids touching a full 4 KiB frame for small descriptor/ring updates).
pub(crate) fn dma_write_inline(handle: u64, offset: u32, payload: &[u8]) -> i64 {
    if payload.is_empty() || payload.len() > MAX_PCI_DMA_COPY_LEN {
        return sys::EINVAL;
    }
    if payload.len() <= 64 {
        let mut frame = [0u8; PCI_DMA_BUF_HDR_LEN + 64];
        let Some(total) = PciDmaBufHeader::encode_write_frame_into(offset, payload, &mut frame)
        else {
            return sys::EINVAL;
        };
        return sys::drv_pci_dma_write(handle, &frame[..total]);
    }
    if payload.len() <= 512 {
        let mut frame = [0u8; PCI_DMA_BUF_HDR_LEN + 512];
        let Some(total) = PciDmaBufHeader::encode_write_frame_into(offset, payload, &mut frame)
        else {
            return sys::EINVAL;
        };
        return sys::drv_pci_dma_write(handle, &frame[..total]);
    }
    let mut frame = [0u8; PCI_DMA_BUF_HDR_LEN + MAX_PCI_DMA_COPY_LEN];
    let Some(total) = PciDmaBufHeader::encode_write_frame_into(offset, payload, &mut frame) else {
        return sys::EINVAL;
    };
    sys::drv_pci_dma_write(handle, &frame[..total])
}

// Zero-allocation Ring-3 PCI DMA read helper using a tight stack scratch buffer
// (64-byte fast path keeps inner virtqueue/NIC descriptor polling on a single cache line).
pub(crate) fn dma_read_inline(handle: u64, offset: u32, out: &mut [u8]) -> i64 {
    if out.is_empty() || out.len() > MAX_PCI_DMA_COPY_LEN {
        return sys::EINVAL;
    }
    let hdr = PciDmaBufHeader {
        offset,
        len: out.len() as u32,
    }
    .encode();
    let total = PCI_DMA_BUF_HDR_LEN + out.len();
    if out.len() <= 64 {
        let mut frame = [0u8; PCI_DMA_BUF_HDR_LEN + 64];
        frame[..PCI_DMA_BUF_HDR_LEN].copy_from_slice(&hdr);
        let ret = sys::drv_pci_dma_read(handle, &mut frame[..total]);
        if ret > 0 {
            let n = (ret as usize).min(out.len());
            out[..n].copy_from_slice(&frame[PCI_DMA_BUF_HDR_LEN..PCI_DMA_BUF_HDR_LEN + n]);
        }
        return ret;
    }
    if out.len() <= 512 {
        let mut frame = [0u8; PCI_DMA_BUF_HDR_LEN + 512];
        frame[..PCI_DMA_BUF_HDR_LEN].copy_from_slice(&hdr);
        let ret = sys::drv_pci_dma_read(handle, &mut frame[..total]);
        if ret > 0 {
            let n = (ret as usize).min(out.len());
            out[..n].copy_from_slice(&frame[PCI_DMA_BUF_HDR_LEN..PCI_DMA_BUF_HDR_LEN + n]);
        }
        return ret;
    }
    let mut frame = [0u8; PCI_DMA_BUF_HDR_LEN + MAX_PCI_DMA_COPY_LEN];
    frame[..PCI_DMA_BUF_HDR_LEN].copy_from_slice(&hdr);
    let ret = sys::drv_pci_dma_read(handle, &mut frame[..total]);
    if ret > 0 {
        let n = (ret as usize).min(out.len());
        out[..n].copy_from_slice(&frame[PCI_DMA_BUF_HDR_LEN..PCI_DMA_BUF_HDR_LEN + n]);
    }
    ret
}

// Zero-allocation Ring-3 service IPC poll returning `(req_id, payload_len)` with payload stored
// in-place at `&buf[SVC_IPC_HDR_LEN..SVC_IPC_HDR_LEN + payload_len]`.
pub(crate) fn svc_poll_into(buf: &mut [u8]) -> Result<(u64, usize), i32> {
    loop {
        let got = sys::drv_svc_poll_req(buf);
        if got == sys::EAGAIN {
            continue;
        }
        if got < SVC_IPC_HDR_LEN as i64 {
            eprintln!("drv_svc_poll_req failed: {got}");
            return Err(151);
        }
        let n = got as usize;
        let Some(hdr) = ServiceIpcHeader::decode(&buf[..SVC_IPC_HDR_LEN]) else {
            return Err(152);
        };
        let payload_len = hdr.payload_len as usize;
        let end = SVC_IPC_HDR_LEN.saturating_add(payload_len);
        if end != n || end > buf.len() {
            return Err(153);
        }
        return Ok((hdr.req_id, payload_len));
    }
}

// Zero-allocation Ring-3 service IPC reply framer using a stack scratch buffer.
pub(crate) fn svc_reply_inline(req_id: u64, status: i32, payload: &[u8]) -> Result<(), i32> {
    if payload.len() > SVC_MAX_PAYLOAD_LEN {
        return Err(150);
    }
    let hdr = ServiceIpcHeader {
        req_id,
        status,
        payload_len: payload.len() as u32,
    }
    .encode();
    let total = SVC_IPC_HDR_LEN + payload.len();
    let rc = if payload.len() <= 256 {
        let mut frame = [0u8; SVC_IPC_HDR_LEN + 256];
        frame[..SVC_IPC_HDR_LEN].copy_from_slice(&hdr);
        frame[SVC_IPC_HDR_LEN..total].copy_from_slice(payload);
        sys::drv_svc_reply(&frame[..total])
    } else {
        let mut frame = [0u8; SVC_IPC_HDR_LEN + SVC_MAX_PAYLOAD_LEN];
        frame[..SVC_IPC_HDR_LEN].copy_from_slice(&hdr);
        frame[SVC_IPC_HDR_LEN..total].copy_from_slice(payload);
        sys::drv_svc_reply(&frame[..total])
    };
    if rc != 0 {
        eprintln!("drv_svc_reply failed: {rc}");
        return Err(150);
    }
    Ok(())
}

fn cfg_read32(mmio_h: u64, offset: u32) -> Result<u32, i32> {
    let v = sys::drv_pci_cfg_read(mmio_h, offset);
    if v < 0 {
        return Err(205);
    }
    Ok(v as u32)
}

pub(crate) fn discover_virtio_layout(
    mmio: GrantInfoEntry,
    expected_device_id: u16,
    min_device_cfg_len: u32,
    tag: &str,
) -> Result<VirtioPciLayout, i32> {
    let mmio_h = mmio.handle.0;
    let granted_bar = mmio.param1 as u8;
    let granted_len = mmio.param2;

    VirtioPciLayout::discover(
        granted_bar,
        granted_len,
        expected_device_id,
        min_device_cfg_len,
        |offset| cfg_read32(mmio_h, offset),
    )
    .map_err(|err| match err {
        VirtioPciCapError::CfgRead(code) => code,
        VirtioPciCapError::UnexpectedPciId { vendor, device } => {
            eprintln!("{tag} unexpected PCI ID {vendor:#06x}:{device:#06x}");
            206
        }
        VirtioPciCapError::MissingCapabilitiesList => {
            eprintln!("{tag} missing PCI capabilities list");
            207
        }
        VirtioPciCapError::MalformedCapList => 208,
        VirtioPciCapError::IncompleteCapabilities => {
            eprintln!("{tag} incomplete VirtIO 1.0 PCI capability set on BAR{granted_bar}");
            209
        }
    })
}

pub(crate) fn encode_desc(addr: u64, len: u32, flags: u16, next: u16) -> [u8; VIRTQ_DESC_WIRE_LEN] {
    VirtioDesc::encode(addr, len, flags, next)
}

pub(crate) struct VirtioModernQueue {
    pub(crate) mmio_h: u64,
    pub(crate) dma_h: u64,
    pub(crate) irq_h: u64,
    pub(crate) info: PciDmaInfo,
    pub(crate) common_off: u32,
    pub(crate) doorbell_off: u32,
    pub(crate) avail_idx: u16,
    pub(crate) used_idx: u16,
    pub(crate) total_irqs: u64,
}

impl VirtioModernQueue {
    pub(crate) fn init<T>(
        mmio: GrantInfoEntry,
        dma: GrantInfoEntry,
        irq: GrantInfoEntry,
        expected_device_id: u16,
        min_device_cfg_len: u32,
        tag: &str,
        select_lo_features: impl FnOnce(u64) -> u64,
        read_device_cfg: impl FnOnce(u64, u32) -> Result<T, i32>,
    ) -> Result<(Self, u64, T), i32> {
        let mmio_h = mmio.handle.0;
        let dma_h = dma.handle.0;
        let irq_h = irq.handle.0;

        let layout = discover_virtio_layout(mmio, expected_device_id, min_device_cfg_len, tag)?;
        let info = pci_dma_info(dma_h).map_err(|_| 210)?;
        if info.mapped_bytes < MIN_VIRTIO_DMA_BYTES
            || info.iova_base.checked_add(info.mapped_bytes).is_none()
        {
            eprintln!(
                "{tag} invalid DMA window iova={:#x} bytes={}",
                info.iova_base, info.mapped_bytes
            );
            return Err(210);
        }

        // 1. Reset VirtIO device and wait strictly for status == 0 before touching DMA rings.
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
            eprintln!("{tag} device reset did not clear device_status within 100 ms");
            return Err(211);
        }

        // 2. ACKNOWLEDGE | DRIVER and negotiate VIRTIO_F_VERSION_1 | VIRTIO_F_ACCESS_PLATFORM.
        if pci_mmio_write(mmio_h, status_reg, 1, STATUS_ACK) != 0
            || pci_mmio_write(mmio_h, status_reg, 1, STATUS_ACK | STATUS_DRIVER) != 0
        {
            return Err(212);
        }
        if pci_mmio_write(mmio_h, layout.common_off + COMMON_DEV_FEAT_SEL, 4, 0) != 0 {
            return Err(212);
        }
        let dev_feat_lo =
            pci_mmio_read(mmio_h, layout.common_off + COMMON_DEV_FEAT, 4).map_err(|_| 212)?;
        if pci_mmio_write(mmio_h, layout.common_off + COMMON_DEV_FEAT_SEL, 4, 1) != 0 {
            return Err(212);
        }
        let dev_feat_hi =
            pci_mmio_read(mmio_h, layout.common_off + COMMON_DEV_FEAT, 4).map_err(|_| 212)?;
        let required_hi = VIRTIO_F_VERSION_1_HI | VIRTIO_F_ACCESS_PLATFORM_HI;
        if (dev_feat_hi & required_hi) != required_hi {
            eprintln!(
                "{tag} missing required VirtIO 1.0 + IOMMU features (hi={dev_feat_hi:#x}, need={required_hi:#x})"
            );
            return Err(212);
        }
        let drv_feat_lo = select_lo_features(dev_feat_lo);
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
            eprintln!("{tag} device rejected negotiated features (status={rb_status:#x})");
            return Err(212);
        }

        // 3. Device-specific configuration read before enabling queue 0.
        let cfg = read_device_cfg(mmio_h, layout.device_off)?;

        // 4. Configure Virtqueue 0 over 4 KiB-isolated IOVAs + physical MSI-X vector 0.
        if pci_mmio_write(
            mmio_h,
            layout.common_off + COMMON_MSIX_CONFIG,
            2,
            VIRTIO_MSI_NO_VECTOR,
        ) != 0
            || pci_mmio_write(mmio_h, layout.common_off + COMMON_Q_SELECT, 2, 0) != 0
        {
            return Err(213);
        }
        let max_q = pci_mmio_read(mmio_h, layout.common_off + COMMON_Q_SIZE, 2).map_err(|_| 213)?
            as u16;
        if max_q < Q_SIZE {
            eprintln!("{tag} queue 0 size {max_q} < {Q_SIZE}");
            return Err(213);
        }
        if pci_mmio_write(mmio_h, layout.common_off + COMMON_Q_SIZE, 2, u64::from(Q_SIZE)) != 0
            || pci_mmio_write(mmio_h, layout.common_off + COMMON_Q_MSIX_VEC, 2, 0) != 0
        {
            return Err(213);
        }
        let rb_vec =
            pci_mmio_read(mmio_h, layout.common_off + COMMON_Q_MSIX_VEC, 2).map_err(|_| 213)?;
        if rb_vec != 0 {
            eprintln!("{tag} queue 0 MSI-X vector rejected (got {rb_vec:#x}, expected 0)");
            return Err(213);
        }
        let q_notify_off =
            pci_mmio_read(mmio_h, layout.common_off + COMMON_Q_NOTIFY_OFF, 2).map_err(|_| 213)?
                as u16;
        let Some(doorbell_off) = layout.doorbell_offset(q_notify_off, mmio.param2) else {
            eprintln!(
                "{tag} doorbell offset out of bounds (q_notify_off={q_notify_off} notify_len={:#x})",
                layout.notify_len
            );
            return Err(213);
        };

        let zero_page = [0u8; 256];
        if dma_write_inline(dma_h, DESC_RING_OFF, &zero_page) != 256
            || dma_write_inline(dma_h, AVAIL_RING_OFF, &zero_page) != 256
            || dma_write_inline(dma_h, USED_RING_OFF, &zero_page) != 256
        {
            return Err(213);
        }
        let desc_iova = info.iova_base + u64::from(DESC_RING_OFF);
        let avail_iova = info.iova_base + u64::from(AVAIL_RING_OFF);
        let used_iova = info.iova_base + u64::from(USED_RING_OFF);
        if pci_mmio_write(
            mmio_h,
            layout.common_off + COMMON_Q_DESC_LO,
            4,
            desc_iova & 0xFFFF_FFFF,
        ) != 0
            || pci_mmio_write(mmio_h, layout.common_off + COMMON_Q_DESC_HI, 4, desc_iova >> 32)
                != 0
            || pci_mmio_write(
                mmio_h,
                layout.common_off + COMMON_Q_AVAIL_LO,
                4,
                avail_iova & 0xFFFF_FFFF,
            ) != 0
            || pci_mmio_write(
                mmio_h,
                layout.common_off + COMMON_Q_AVAIL_HI,
                4,
                avail_iova >> 32,
            ) != 0
            || pci_mmio_write(
                mmio_h,
                layout.common_off + COMMON_Q_USED_LO,
                4,
                used_iova & 0xFFFF_FFFF,
            ) != 0
            || pci_mmio_write(mmio_h, layout.common_off + COMMON_Q_USED_HI, 4, used_iova >> 32)
                != 0
            || pci_mmio_write(mmio_h, layout.common_off + COMMON_Q_ENABLE, 2, 1) != 0
        {
            return Err(213);
        }
        if pci_mmio_read(mmio_h, layout.common_off + COMMON_Q_ENABLE, 2) != Ok(1) {
            eprintln!("{tag} queue 0 enable did not latch");
            return Err(213);
        }

        // 5. Set DRIVER_OK, verify device did not raise DEVICE_NEEDS_RESET/FAILED, drain stale MSI-X.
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
            eprintln!("{tag} device rejected DRIVER_OK (status={rb_live:#x})");
            return Err(213);
        }
        let _ = sys::drv_op(irq_h, DRV_OP_IRQ_POLL, 0, 0);

        Ok((
            Self {
                mmio_h,
                dma_h,
                irq_h,
                info,
                common_off: layout.common_off,
                doorbell_off,
                avail_idx: 0,
                used_idx: 0,
                total_irqs: 0,
            },
            dev_feat_lo,
            cfg,
        ))
    }

    pub(crate) fn drain_msix(&mut self) -> u32 {
        let rc = sys::drv_op(self.irq_h, DRV_OP_IRQ_POLL, 0, 0);
        if rc > 0 {
            self.total_irqs = self.total_irqs.saturating_add(rc as u64);
            rc as u32
        } else {
            0
        }
    }

    /// Publishes descriptor chain `chain_bytes` at head 0, rings doorbell, waits for used ring
    /// advancement + physical MSI-X delivery, verifies `used.id == 0`, and returns `(used_len, irqs)`.
    pub(crate) fn submit_and_wait(
        &mut self,
        chain_bytes: &[u8],
        timeout_ns: u64,
        tag: &str,
    ) -> Result<(u32, u32), i32> {
        let max_chain = usize::from(Q_SIZE) * VIRTQ_DESC_WIRE_LEN;
        if chain_bytes.is_empty()
            || chain_bytes.len() > max_chain
            || !chain_bytes.len().is_multiple_of(VIRTQ_DESC_WIRE_LEN)
        {
            return Err(215);
        }
        if dma_write_inline(self.dma_h, DESC_RING_OFF, chain_bytes) != chain_bytes.len() as i64 {
            return Err(215);
        }
        let avail_slot = u32::from(self.avail_idx % Q_SIZE);
        let next_avail = self.avail_idx.wrapping_add(1);
        if dma_write_inline(
            self.dma_h,
            AVAIL_RING_OFF + 4 + avail_slot * 2,
            &0u16.to_le_bytes(),
        ) != 2
            || dma_write_inline(self.dma_h, AVAIL_RING_OFF + 2, &next_avail.to_le_bytes()) != 2
        {
            return Err(215);
        }
        if pci_mmio_write(self.mmio_h, self.doorbell_off, 2, 0) != 0 {
            return Err(215);
        }
        self.avail_idx = next_avail;

        let expected_used = self.used_idx.wrapping_add(1);
        let start = sys::clock_nanos();
        let mut used_seen = false;
        let mut irqs = 0u32;
        while sys::clock_nanos().saturating_sub(start) < timeout_ns {
            irqs = irqs.saturating_add(self.drain_msix());
            if !used_seen {
                let mut hdr_used = [0u8; 4];
                if dma_read_inline(self.dma_h, USED_RING_OFF, &mut hdr_used) != 4 {
                    return Err(216);
                }
                let cur_used = u16::from_le_bytes([hdr_used[2], hdr_used[3]]);
                if cur_used == expected_used {
                    used_seen = true;
                } else if cur_used != self.used_idx {
                    eprintln!(
                        "{tag} unexpected used.idx jump: got={cur_used} expected={expected_used}; forcing FLR"
                    );
                    return Err(217);
                }
            }
            if used_seen && irqs > 0 {
                break;
            }
            core::hint::spin_loop();
        }
        if !used_seen {
            eprintln!(
                "{tag} used ring timed out (expected={expected_used} irqs={irqs}); forcing FLR"
            );
            return Err(217);
        }
        let used_slot = u32::from(self.used_idx % Q_SIZE);
        let mut elem_raw = [0u8; 8];
        if dma_read_inline(self.dma_h, USED_RING_OFF + 4 + used_slot * 8, &mut elem_raw) != 8 {
            return Err(216);
        }
        let Some(elem) = VirtioUsedElem::decode(&elem_raw) else {
            return Err(216);
        };
        self.used_idx = expected_used;
        if elem.id != 0 {
            eprintln!("{tag} unexpected used descriptor id={}; forcing FLR", elem.id);
            return Err(217);
        }
        if irqs == 0 {
            eprintln!("{tag} I/O completed (used={expected_used}) but MSI-X missing; forcing FLR");
            return Err(219);
        }
        Ok((elem.len, irqs))
    }

    pub(crate) fn kick_raw_chain_and_spin(&mut self, chain_bytes: &[u8]) -> ! {
        let _ = dma_write_inline(self.dma_h, DESC_RING_OFF, chain_bytes);
        let avail_slot = u32::from(self.avail_idx % Q_SIZE);
        let next_avail = self.avail_idx.wrapping_add(1);
        let _ = dma_write_inline(
            self.dma_h,
            AVAIL_RING_OFF + 4 + avail_slot * 2,
            &0u16.to_le_bytes(),
        );
        let _ = dma_write_inline(self.dma_h, AVAIL_RING_OFF + 2, &next_avail.to_le_bytes());
        let _ = pci_mmio_write(self.mmio_h, self.doorbell_off, 2, 0);
        let mut acc = 0u64;
        loop {
            acc = acc.wrapping_add(1);
            core::hint::black_box(acc);
        }
    }

    pub(crate) fn shutdown(&self) {
        let _ = pci_mmio_write(self.mmio_h, self.common_off + COMMON_DEV_STATUS, 1, 0);
    }
}
