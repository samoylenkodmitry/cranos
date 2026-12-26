//! Isolated Ring-3 Modern VirtIO 1.0 PCIe Block Storage driver (`1af4:1042`)
//! (Track F Stage 4j, extends #2 and #173).
//!
//! Operates strictly inside Ring-3 using mediated `SYS_DRV_OP` capabilities (`DRV_OP_PCI_CFG_READ`
//! for VirtIO PCI capability discovery with BAR/ROM HPAs masked, `PciMmio` on BAR4, 4 KiB-isolated
//! `PciDma` 64 KiB IOVA space, and kernel-managed physical `PciIrq` MSI-X vector 0).

use core::arch::asm;

use cranos_runtime::driver_sdk::{DRV_OP_IRQ_POLL, GrantInfoEntry, hex_decode_into, hex_encode_into};
use cranos_runtime::driver_service::{SVC_IPC_HDR_LEN, SVC_MAX_PAYLOAD_LEN};
use cranos_runtime::ld_userdrv_zygote_hotpath::{
    VblkInfoView, write_drv_rc_err_into, write_vblk_flush_ok_into, write_vblk_info_into,
    write_vblk_write_ok_into,
};

use crate::virtio_pci::{
    VIRTQ_DESC_F_NEXT, VIRTQ_DESC_F_WRITE, VirtioModernQueue, dma_read_inline, dma_write_inline,
    encode_desc, svc_poll_into, svc_reply_inline,
};
use crate::{pci_dma_info, pci_mmio_read, sys};

const VIRTIO_BLK_DEVICE_ID: u16 = 0x1042;
const VIRTIO_BLK_F_RO_LO: u64 = 1 << 5; // feature bit 5 (word 0 bit 5, read-only block device)
const VIRTIO_BLK_F_FLUSH_LO: u64 = 1 << 9; // feature bit 9 (word 0 bit 9)

const VIRTIO_BLK_T_IN: u32 = 0;
const VIRTIO_BLK_T_OUT: u32 = 1;
const VIRTIO_BLK_T_FLUSH: u32 = 4;
const VIRTIO_BLK_S_OK: u8 = 0;
const VIRTIO_BLK_S_IOERR: u8 = 1;
const VIRTIO_BLK_S_UNSUPP: u8 = 2;

const SECTOR_BYTES: usize = 512;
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

struct VirtioBlk {
    queue: VirtioModernQueue,
    capacity_sectors: u64,
    read_only: bool,
    flush_supported: bool,
    reads: u64,
    writes: u64,
    flushes: u64,
}

impl VirtioBlk {
    fn init(mmio: GrantInfoEntry, dma: GrantInfoEntry, irq: GrantInfoEntry) -> Result<Self, i32> {
        let (queue, dev_feat_lo, capacity_sectors) = VirtioModernQueue::init(
            mmio,
            dma,
            irq,
            VIRTIO_BLK_DEVICE_ID,
            8,
            "vblk",
            |dev_feat_lo| {
                let ro = (dev_feat_lo & VIRTIO_BLK_F_RO_LO) != 0;
                let fl = (dev_feat_lo & VIRTIO_BLK_F_FLUSH_LO) != 0;
                (if ro { VIRTIO_BLK_F_RO_LO } else { 0 })
                    | (if fl { VIRTIO_BLK_F_FLUSH_LO } else { 0 })
            },
            |mmio_h, device_off| {
                let cap_lo = pci_mmio_read(mmio_h, device_off, 4).map_err(|_| 213)?;
                let cap_hi = pci_mmio_read(mmio_h, device_off + 4, 4).map_err(|_| 213)?;
                let capacity = cap_lo | (cap_hi << 32);
                if capacity < 8 {
                    eprintln!("vblk capacity too small: {capacity} sectors");
                    return Err(213);
                }
                Ok(capacity)
            },
        )?;
        Ok(Self {
            queue,
            capacity_sectors,
            read_only: (dev_feat_lo & VIRTIO_BLK_F_RO_LO) != 0,
            flush_supported: (dev_feat_lo & VIRTIO_BLK_F_FLUSH_LO) != 0,
            reads: 0,
            writes: 0,
            flushes: 0,
        })
    }

    fn drain_msix(&mut self) -> u32 {
        self.queue.drain_msix()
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
        if dma_write_inline(self.queue.dma_h, REQ_HDR_OFF, &hdr) != 16 {
            return Err(BlkError::Fatal(215));
        }
        if let Some(data) = write_data {
            if dma_write_inline(self.queue.dma_h, REQ_DATA_OFF, data) != SECTOR_BYTES as i64 {
                return Err(BlkError::Fatal(215));
            }
        } else if req_type == VIRTIO_BLK_T_IN {
            let zero_sector = [0u8; SECTOR_BYTES];
            if dma_write_inline(self.queue.dma_h, REQ_DATA_OFF, &zero_sector) != SECTOR_BYTES as i64
            {
                return Err(BlkError::Fatal(215));
            }
        }
        if dma_write_inline(self.queue.dma_h, REQ_STATUS_OFF, &[0xFF]) != 1 {
            return Err(BlkError::Fatal(215));
        }

        let hdr_iova = self.queue.info.iova_base + u64::from(REQ_HDR_OFF);
        let data_iova = self.queue.info.iova_base + u64::from(REQ_DATA_OFF);
        let st_iova = self.queue.info.iova_base + u64::from(REQ_STATUS_OFF);

        let mut chain = [0u8; 48];
        let chain_len = if has_data {
            let data_flags = if req_type == VIRTIO_BLK_T_IN {
                VIRTQ_DESC_F_NEXT | VIRTQ_DESC_F_WRITE
            } else {
                VIRTQ_DESC_F_NEXT
            };
            chain[0..16].copy_from_slice(&encode_desc(hdr_iova, 16, VIRTQ_DESC_F_NEXT, 1));
            chain[16..32].copy_from_slice(&encode_desc(
                data_iova,
                SECTOR_BYTES as u32,
                data_flags,
                2,
            ));
            chain[32..48].copy_from_slice(&encode_desc(st_iova, 1, VIRTQ_DESC_F_WRITE, 0));
            48
        } else {
            chain[0..16].copy_from_slice(&encode_desc(hdr_iova, 16, VIRTQ_DESC_F_NEXT, 1));
            chain[16..32].copy_from_slice(&encode_desc(st_iova, 1, VIRTQ_DESC_F_WRITE, 0));
            32
        };

        let (used_len, irqs) = self
            .queue
            .submit_and_wait(&chain[..chain_len], 2_000_000_000, "vblk")
            .map_err(BlkError::Fatal)?;

        let mut st = [0xFFu8; 1];
        if dma_read_inline(self.queue.dma_h, REQ_STATUS_OFF, &mut st) != 1 {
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
        if dma_read_inline(self.queue.dma_h, REQ_DATA_OFF, &mut out) != SECTOR_BYTES as i64 {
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
        let _ = dma_write_inline(self.queue.dma_h, REQ_HDR_OFF, &hdr);
        let hdr_iova = self.queue.info.iova_base + u64::from(REQ_HDR_OFF);
        let unmapped_iova = self.queue.info.iova_base + self.queue.info.mapped_bytes;
        let st_iova = self.queue.info.iova_base + u64::from(REQ_STATUS_OFF);

        let mut chain = [0u8; 48];
        chain[0..16].copy_from_slice(&encode_desc(hdr_iova, 16, VIRTQ_DESC_F_NEXT, 1));
        chain[16..32].copy_from_slice(&encode_desc(
            unmapped_iova,
            SECTOR_BYTES as u32,
            VIRTQ_DESC_F_NEXT | VIRTQ_DESC_F_WRITE,
            2,
        ));
        chain[32..48].copy_from_slice(&encode_desc(st_iova, 1, VIRTQ_DESC_F_WRITE, 0));
        self.queue.kick_raw_chain_and_spin(&chain)
    }

    fn shutdown(&self) {
        self.queue.shutdown();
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
        || dma_write_inline(dma_h, (info.mapped_bytes - 8) as u32, &[0u8; 16]) != sys::EACCES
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
    let mut head_hex_buf = [0u8; 32];
    let _ = hex_encode_into(&sec0[..16], &mut head_hex_buf);
    let head_hex = core::str::from_utf8(&head_hex_buf).unwrap_or("");
    blk.shutdown();
    println!(
        "DRV_PCI_VBLK_OK devid={:#06x} cap_sectors={} iova={:#x} mapped={} irqs={irqs} sec0={head_hex}",
        blk.queue.info.bdf_devid,
        blk.capacity_sectors,
        blk.queue.info.iova_base,
        blk.queue.info.mapped_bytes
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

    let mut buf = [0u8; SVC_IPC_HDR_LEN + SVC_MAX_PAYLOAD_LEN];
    let mut reply_buf = String::with_capacity(192);
    loop {
        let (req_id, payload_len) = match svc_poll_into(&mut buf) {
            Ok(v) => v,
            Err(rc) => {
                blk.shutdown();
                return rc;
            }
        };
        let Ok(cmd) = core::str::from_utf8(&buf[SVC_IPC_HDR_LEN..SVC_IPC_HDR_LEN + payload_len])
        else {
            if let Err(rc) = svc_reply_inline(req_id, -1, b"VBLK_UNKNOWN_CMD") {
                blk.shutdown();
                return rc;
            }
            continue;
        };
        if cmd == "info" {
            let view = VblkInfoView {
                bdf_devid: blk.queue.info.bdf_devid,
                capacity_sectors: blk.capacity_sectors,
                iova_base: blk.queue.info.iova_base,
                mapped_bytes: blk.queue.info.mapped_bytes,
                reads: blk.reads,
                writes: blk.writes,
                flushes: blk.flushes,
                total_irqs: blk.queue.total_irqs,
            };
            write_vblk_info_into(&mut reply_buf, &view);
            if let Err(rc) = svc_reply_inline(req_id, 0, reply_buf.as_bytes()) {
                blk.shutdown();
                return rc;
            }
        } else if let Some(lba_str) = cmd.strip_prefix("read:") {
            let Ok(lba) = lba_str.parse::<u64>() else {
                if let Err(rc) = svc_reply_inline(req_id, -1, b"VBLK_BAD_LBA") {
                    blk.shutdown();
                    return rc;
                }
                continue;
            };
            match blk.read_sector(lba) {
                Ok((sec, _irqs)) => {
                    if let Err(rc) = svc_reply_inline(req_id, 0, &sec) {
                        blk.shutdown();
                        return rc;
                    }
                }
                Err(BlkError::Recoverable(rc)) => {
                    write_drv_rc_err_into(&mut reply_buf, "VBLK_IO_ERR", rc);
                    if let Err(r) = svc_reply_inline(req_id, -1, reply_buf.as_bytes()) {
                        blk.shutdown();
                        return r;
                    }
                }
                Err(BlkError::Fatal(rc)) => {
                    write_drv_rc_err_into(&mut reply_buf, "VBLK_FATAL_ERR", rc);
                    let _ = svc_reply_inline(req_id, -1, reply_buf.as_bytes());
                    blk.shutdown();
                    return rc;
                }
            }
        } else if let Some(rest) = cmd.strip_prefix("write:") {
            let Some((lba_str, hex_data)) = rest.split_once(':') else {
                if let Err(rc) = svc_reply_inline(req_id, -1, b"VBLK_BAD_WRITE") {
                    blk.shutdown();
                    return rc;
                }
                continue;
            };
            let Ok(lba) = lba_str.parse::<u64>() else {
                if let Err(rc) = svc_reply_inline(req_id, -1, b"VBLK_BAD_LBA") {
                    blk.shutdown();
                    return rc;
                }
                continue;
            };
            let mut sector = [0u8; SECTOR_BYTES];
            let Some(decoded_len) = hex_decode_into(hex_data, &mut sector) else {
                if let Err(rc) = svc_reply_inline(req_id, -1, b"VBLK_BAD_HEX") {
                    blk.shutdown();
                    return rc;
                }
                continue;
            };
            if decoded_len != SECTOR_BYTES {
                if let Err(rc) = svc_reply_inline(req_id, -1, b"VBLK_BAD_LEN") {
                    blk.shutdown();
                    return rc;
                }
                continue;
            }
            match blk.write_sector(lba, &sector) {
                Ok(irqs) => {
                    write_vblk_write_ok_into(&mut reply_buf, lba, SECTOR_BYTES, irqs);
                    if let Err(rc) = svc_reply_inline(req_id, 0, reply_buf.as_bytes()) {
                        blk.shutdown();
                        return rc;
                    }
                }
                Err(BlkError::Recoverable(rc)) => {
                    write_drv_rc_err_into(&mut reply_buf, "VBLK_IO_ERR", rc);
                    if let Err(r) = svc_reply_inline(req_id, -1, reply_buf.as_bytes()) {
                        blk.shutdown();
                        return r;
                    }
                }
                Err(BlkError::Fatal(rc)) => {
                    write_drv_rc_err_into(&mut reply_buf, "VBLK_FATAL_ERR", rc);
                    let _ = svc_reply_inline(req_id, -1, reply_buf.as_bytes());
                    blk.shutdown();
                    return rc;
                }
            }
        } else if cmd == "flush" {
            match blk.flush() {
                Ok(irqs) => {
                    write_vblk_flush_ok_into(&mut reply_buf, irqs);
                    if let Err(rc) = svc_reply_inline(req_id, 0, reply_buf.as_bytes()) {
                        blk.shutdown();
                        return rc;
                    }
                }
                Err(BlkError::Recoverable(rc)) => {
                    write_drv_rc_err_into(&mut reply_buf, "VBLK_IO_ERR", rc);
                    if let Err(r) = svc_reply_inline(req_id, -1, reply_buf.as_bytes()) {
                        blk.shutdown();
                        return r;
                    }
                }
                Err(BlkError::Fatal(rc)) => {
                    write_drv_rc_err_into(&mut reply_buf, "VBLK_FATAL_ERR", rc);
                    let _ = svc_reply_inline(req_id, -1, reply_buf.as_bytes());
                    blk.shutdown();
                    return rc;
                }
            }
        } else if cmd == "wait" {
            let deadline = sys::clock_nanos().saturating_add(400_000_000);
            while sys::clock_nanos() < deadline {
                let _ = blk.drain_msix();
                core::hint::spin_loop();
            }
            if let Err(rc) = svc_reply_inline(req_id, 0, b"VBLK_WAIT_DONE") {
                blk.shutdown();
                return rc;
            }
        } else if cmd == "crash" {
            unsafe {
                asm!("ud2", options(noreturn));
            }
        } else if cmd == "oob" {
            blk.trigger_oob_dma_and_spin();
        } else if let Err(rc) = svc_reply_inline(req_id, -1, b"VBLK_UNKNOWN_CMD") {
            blk.shutdown();
            return rc;
        }
    }
}
