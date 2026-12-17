//! Shared isolated Ring-3 Modern VirtIO 1.0 PCI transport helper (`virtio-blk`, `virtio-gpu`).
//!
//! Mediates PCI capability scanning (`DRV_OP_PCI_CFG_READ`), strict reset and feature negotiation
//! (`VIRTIO_F_VERSION_1 | VIRTIO_F_ACCESS_PLATFORM`), checked doorbell bounds, 4 KiB-isolated split
//! virtqueue ring setup, and MSI-X completion waits without exposing any host physical addresses.

use cranos_runtime::driver_sdk::{DRV_OP_IRQ_POLL, GrantInfoEntry, PciDmaInfo};

use crate::{pci_dma_info, pci_dma_read, pci_dma_write, pci_mmio_read, pci_mmio_write, sys};

const PCI_CAP_ID_VNDR: u8 = 0x09;
const VIRTIO_PCI_CAP_COMMON_CFG: u8 = 1;
const VIRTIO_PCI_CAP_NOTIFY_CFG: u8 = 2;
const VIRTIO_PCI_CAP_ISR_CFG: u8 = 3;
const VIRTIO_PCI_CAP_DEVICE_CFG: u8 = 4;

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

#[derive(Clone, Copy, Debug)]
pub(crate) struct VirtioPciLayout {
    pub(crate) common_off: u32,
    pub(crate) notify_off: u32,
    pub(crate) notify_len: u32,
    pub(crate) notify_mul: u32,
    pub(crate) device_off: u32,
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

    let id = cfg_read32(mmio_h, 0x00)?;
    let vendor = (id & 0xFFFF) as u16;
    let device = ((id >> 16) & 0xFFFF) as u16;
    if vendor != 0x1AF4 || device != expected_device_id {
        eprintln!("{tag} unexpected PCI ID {vendor:#06x}:{device:#06x}");
        return Err(206);
    }
    let cmd_st = cfg_read32(mmio_h, 0x04)?;
    if (cmd_st & (1 << 20)) == 0 {
        eprintln!("{tag} missing PCI capabilities list");
        return Err(207);
    }
    let mut ptr = cfg_read32(mmio_h, 0x34)? & 0xFC;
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
        let next = (w0 >> 8) & 0xFC;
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
        eprintln!("{tag} incomplete VirtIO 1.0 PCI capability set on BAR{granted_bar}");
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

pub(crate) fn encode_desc(addr: u64, len: u32, flags: u16, next: u16) -> [u8; 16] {
    let mut d = [0u8; 16];
    d[0..8].copy_from_slice(&addr.to_le_bytes());
    d[8..12].copy_from_slice(&len.to_le_bytes());
    d[12..14].copy_from_slice(&flags.to_le_bytes());
    d[14..16].copy_from_slice(&next.to_le_bytes());
    d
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
        if info.mapped_bytes < MIN_VIRTIO_DMA_BYTES {
            eprintln!("{tag} DMA window {} B < {MIN_VIRTIO_DMA_BYTES} B", info.mapped_bytes);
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
        if pci_mmio_write(mmio_h, layout.common_off + COMMON_MSIX_CONFIG, 2, VIRTIO_MSI_NO_VECTOR)
            != 0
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
                as u32;
        let notify_rel = q_notify_off.checked_mul(layout.notify_mul).ok_or(213)?;
        if notify_rel
            .checked_add(2)
            .is_none_or(|end| end > layout.notify_len)
        {
            eprintln!(
                "{tag} doorbell relative offset {notify_rel:#x}+2 exceeds notify cap len {:#x}",
                layout.notify_len
            );
            return Err(213);
        }
        let doorbell_off = layout.notify_off.checked_add(notify_rel).ok_or(213)?;
        if u64::from(doorbell_off)
            .checked_add(2)
            .is_none_or(|end| end > mmio.param2)
        {
            eprintln!("{tag} doorbell offset {doorbell_off:#x}+2 exceeds granted BAR len");
            return Err(213);
        }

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
        if pci_mmio_write(mmio_h, layout.common_off + COMMON_Q_DESC_LO, 4, desc_iova & 0xFFFF_FFFF)
            != 0
            || pci_mmio_write(mmio_h, layout.common_off + COMMON_Q_DESC_HI, 4, desc_iova >> 32)
                != 0
            || pci_mmio_write(
                mmio_h,
                layout.common_off + COMMON_Q_AVAIL_LO,
                4,
                avail_iova & 0xFFFF_FFFF,
            ) != 0
            || pci_mmio_write(mmio_h, layout.common_off + COMMON_Q_AVAIL_HI, 4, avail_iova >> 32)
                != 0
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
        if pci_dma_write(self.dma_h, DESC_RING_OFF, chain_bytes) != chain_bytes.len() as i64 {
            return Err(215);
        }
        let avail_slot = u32::from(self.avail_idx % Q_SIZE);
        let next_avail = self.avail_idx.wrapping_add(1);
        if pci_dma_write(
            self.dma_h,
            AVAIL_RING_OFF + 4 + avail_slot * 2,
            &0u16.to_le_bytes(),
        ) != 2
            || pci_dma_write(self.dma_h, AVAIL_RING_OFF + 2, &next_avail.to_le_bytes()) != 2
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
                if pci_dma_read(self.dma_h, USED_RING_OFF, &mut hdr_used) != 4 {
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
            eprintln!("{tag} used ring timed out (expected={expected_used} irqs={irqs}); forcing FLR");
            return Err(217);
        }
        let used_slot = u32::from(self.used_idx % Q_SIZE);
        let mut elem = [0u8; 8];
        if pci_dma_read(self.dma_h, USED_RING_OFF + 4 + used_slot * 8, &mut elem) != 8 {
            return Err(216);
        }
        let used_id = u32::from_le_bytes([elem[0], elem[1], elem[2], elem[3]]);
        let used_len = u32::from_le_bytes([elem[4], elem[5], elem[6], elem[7]]);
        self.used_idx = expected_used;
        if used_id != 0 {
            eprintln!("{tag} unexpected used descriptor id={used_id}; forcing FLR");
            return Err(217);
        }
        if irqs == 0 {
            eprintln!("{tag} I/O completed (used={expected_used}) but MSI-X missing; forcing FLR");
            return Err(219);
        }
        Ok((used_len, irqs))
    }

    pub(crate) fn kick_raw_chain_and_spin(&mut self, chain_bytes: &[u8]) -> ! {
        let _ = pci_dma_write(self.dma_h, DESC_RING_OFF, chain_bytes);
        let avail_slot = u32::from(self.avail_idx % Q_SIZE);
        let next_avail = self.avail_idx.wrapping_add(1);
        let _ = pci_dma_write(
            self.dma_h,
            AVAIL_RING_OFF + 4 + avail_slot * 2,
            &0u16.to_le_bytes(),
        );
        let _ = pci_dma_write(self.dma_h, AVAIL_RING_OFF + 2, &next_avail.to_le_bytes());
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
