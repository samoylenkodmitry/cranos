use alloc::string::String;

use cranos_runtime::kernel_io_drivers_hotpath::{
    AhciPortReportView, AhciSmartSummary, parse_ata_smart_sector,
};

use super::dma::issue_fis_read;
use super::regs::{
    ATA_CMD_READ_DMA, ATA_CMD_READ_DMA_EXT, ATA_CMD_SMART, ATA_SMART_READ_DATA, BOUNCE_BYTES,
    MAX_PRDT_ENTRIES,
};

#[derive(Clone, Debug)]
pub struct AhciDiskInfo {
    pub pci_loc: (u8, u8, u8),
    pub port_num: u8,
    pub serial: String,
    pub sector_size: usize,
    pub total_sectors: u64,
}

pub(super) struct AhciPort {
    pub(super) pci_loc: (u8, u8, u8),
    pub(super) port_num: u8,
    pub(super) port_base: u64,
    pub(super) s64a: bool,
    pub(super) lba48: bool,
    pub(super) smart_enabled: bool,
    pub(super) is_ssd: bool,
    pub(super) serial: String,
    pub(super) model: String,
    pub(super) firmware: String,
    pub(super) sector_size: usize,
    pub(super) total_sectors: u64,
    pub(super) clb_phys: u64,
    pub(super) ctba_phys: u64,
    pub(super) bounce_phys: u64,
}

impl AhciPort {
    fn read_sectors_phys(
        &self,
        mut lba: u64,
        mut remaining: usize,
        mut dst_phys: u64,
    ) -> Result<(), &'static str> {
        let ss = self.sector_size;
        let max_per_cmd = if self.lba48 {
            (MAX_PRDT_ENTRIES * 64 * 1024 / ss).min(2048)
        } else {
            256
        };
        while remaining > 0 {
            let n = remaining.min(max_per_cmd);
            let bytes = n * ss;
            let mut fis = [0u8; 20];
            fis[0] = 0x27; // Register H2D FIS
            fis[1] = 0x80; // Command
            if self.lba48 {
                fis[2] = ATA_CMD_READ_DMA_EXT;
                fis[4] = (lba & 0xFF) as u8;
                fis[5] = ((lba >> 8) & 0xFF) as u8;
                fis[6] = ((lba >> 16) & 0xFF) as u8;
                fis[7] = 0x40; // LBA mode
                fis[8] = ((lba >> 24) & 0xFF) as u8;
                fis[9] = ((lba >> 32) & 0xFF) as u8;
                fis[10] = ((lba >> 40) & 0xFF) as u8;
                fis[12] = (n & 0xFF) as u8;
                fis[13] = ((n >> 8) & 0xFF) as u8;
            } else {
                if lba + n as u64 > (1u64 << 28) {
                    return Err("SATA drive lacks LBA48");
                }
                fis[2] = ATA_CMD_READ_DMA;
                fis[4] = (lba & 0xFF) as u8;
                fis[5] = ((lba >> 8) & 0xFF) as u8;
                fis[6] = ((lba >> 16) & 0xFF) as u8;
                fis[7] = 0xE0 | (((lba >> 24) & 0x0F) as u8);
                fis[12] = if n == 256 { 0 } else { n as u8 };
            }
            issue_fis_read(
                self.port_base,
                self.clb_phys,
                self.ctba_phys,
                &fis,
                dst_phys,
                bytes,
                8000,
            )?;
            lba += n as u64;
            remaining -= n;
            dst_phys += bytes as u64;
        }
        Ok(())
    }

    fn read_bytes_bounce(
        &self,
        byte_off: u64,
        dst_phys: u64,
        len: usize,
    ) -> Result<(), &'static str> {
        let ss = self.sector_size as u64;
        let bounce_secs = (BOUNCE_BYTES / self.sector_size).max(1);
        let mut done = 0usize;
        while done < len {
            let cur_off = byte_off + done as u64;
            let start_lba = cur_off / ss;
            let lead = (cur_off % ss) as usize;
            let want = len - done;
            let need_secs = (lead + want).div_ceil(self.sector_size).min(bounce_secs);
            self.read_sectors_phys(start_lba, need_secs, self.bounce_phys)?;
            let avail = need_secs * self.sector_size - lead;
            let take = want.min(avail);
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (self.bounce_phys + lead as u64) as *const u8,
                    (dst_phys + done as u64) as *mut u8,
                    take,
                );
            }
            done += take;
        }
        Ok(())
    }

    pub(super) fn read_bytes_phys(
        &self,
        byte_off: u64,
        dst_phys: u64,
        len: usize,
    ) -> Result<(), &'static str> {
        if len == 0 {
            return Ok(());
        }
        let ss = self.sector_size as u64;
        let total_bytes = self.total_sectors.saturating_mul(ss);
        if byte_off.saturating_add(len as u64) > total_bytes {
            return Err("AHCI read past end of disk");
        }
        // Direct DMA for aligned interiors whenever identity-mapped target is reachable & 4B-aligned;
        // only unaligned head/tail edge sectors bounce through the low 128 KiB DMA buffer.
        let dst_end = dst_phys.saturating_add(len as u64);
        let dma_reachable = dst_end < 0x80_0000_0000 && (self.s64a || dst_end <= 0x1_0000_0000);
        let plan = cranos_runtime::fs_hotpath::plan_sector_dma_transfer(
            byte_off,
            len,
            self.sector_size,
            dst_phys,
            dma_reachable,
        );
        if plan.head_bytes > 0 {
            self.read_bytes_bounce(byte_off, dst_phys, plan.head_bytes)?;
        }
        if plan.aligned_sectors > 0 {
            self.read_sectors_phys(
                plan.aligned_lba,
                plan.aligned_sectors,
                dst_phys + plan.aligned_dst_off as u64,
            )?;
        }
        if plan.tail_bytes > 0 {
            let tail_off = plan.head_bytes + plan.aligned_sectors * self.sector_size;
            self.read_bytes_bounce(
                byte_off + tail_off as u64,
                dst_phys + tail_off as u64,
                plan.tail_bytes,
            )?;
        }
        Ok(())
    }

    pub(super) fn read_smart_attrs(&self) -> Option<AhciSmartSummary> {
        if !self.smart_enabled {
            return None;
        }
        let mut fis = [0u8; 20];
        fis[0] = 0x27;
        fis[1] = 0x80;
        fis[2] = ATA_CMD_SMART;
        fis[3] = ATA_SMART_READ_DATA;
        fis[5] = 0x4F;
        fis[6] = 0xC2;
        issue_fis_read(
            self.port_base,
            self.clb_phys,
            self.ctba_phys,
            &fis,
            self.bounce_phys,
            512,
            2000,
        )
        .ok()?;
        let mut buf = [0u8; 512];
        unsafe {
            core::ptr::copy_nonoverlapping(self.bounce_phys as *const u8, buf.as_mut_ptr(), 512);
        }
        parse_ata_smart_sector(&buf)
    }

    pub(super) fn report_view(&self, index: usize) -> AhciPortReportView<'_> {
        AhciPortReportView {
            index,
            model: &self.model,
            firmware: &self.firmware,
            gib: self.total_sectors.saturating_mul(self.sector_size as u64) / (1024 * 1024 * 1024),
            is_ssd: self.is_ssd,
            pci_loc: self.pci_loc,
            port_num: self.port_num,
            smart: self.read_smart_attrs(),
        }
    }
}
