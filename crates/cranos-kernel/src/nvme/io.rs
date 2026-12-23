//! Synchronous and cooperative transfers share one bounded DMA region.
use super::controller::NvmeController;
use super::queue::NvmeCmd;
use super::{background, cpu};

impl NvmeController {
    /// Waits for one command. The wait ends early when the controller stops or leaves the bus.
    /// The next request starts the recovery after an error.
    fn run(&mut self, cmd: NvmeCmd, timeout_ms: u64) -> Result<(), &'static str> {
        let cid = self.io_q.submit(cmd);
        let start = cpu::now_nanos();
        self.command_started(start);
        loop {
            if let Some(result) = self.io_q.completion(cid) {
                if self.io_q.fault().is_none() {
                    self.recovery.answered();
                }
                return result.map(|_| ());
            }
            let now = cpu::now_nanos();
            if self.stopped_during_command(now) {
                self.io_q.retire();
                background::wake();
                return Err("the NVMe controller stopped");
            }
            if now >= start + timeout_ms * 1_000_000 {
                self.io_q.abandon(cid);
                background::wake();
                return Err("NVMe command timeout");
            }
            core::hint::spin_loop();
        }
    }

    // The queue must be available before we touch the PRP list. No caller
    // supplies a physical address to the controller.
    pub(super) fn transfer_command(
        &mut self,
        nsid: u32,
        sector: usize,
        lba: u64,
        count: usize,
        write: bool,
    ) -> Result<NvmeCmd, &'static str> {
        let bytes = count.checked_mul(sector).ok_or("invalid NVMe transfer")?;
        if bytes == 0 || bytes > self.max_xfer_bytes {
            return Err("invalid NVMe transfer");
        }
        let mut cmd = NvmeCmd::ZERO;
        cmd.cdw0 = if write { 1 } else { 2 };
        cmd.nsid = nsid;
        cmd.cdw10 = lba as u32;
        cmd.cdw11 = (lba >> 32) as u32;
        cmd.cdw12 = (count - 1) as u32;
        cmd.prp1 = self.bounce_phys;
        let pages = bytes.div_ceil(4096);
        if pages == 2 {
            cmd.prp2 = cmd.prp1 + 4096;
        } else if pages > 2 {
            let list = self.prp_list_phys as *mut u64;
            for i in 1..pages {
                unsafe { list.add(i - 1).write_volatile(cmd.prp1 + (i * 4096) as u64) };
            }
            cmd.prp2 = self.prp_list_phys;
        }
        Ok(cmd)
    }

    pub(super) fn flush_ns(&mut self, nsid: u32) -> Result<(), &'static str> {
        let mut cmd = NvmeCmd::ZERO;
        cmd.cdw0 = 0x00; // NVM Flush
        cmd.nsid = nsid;
        self.run(cmd, 3_000)
    }

    pub(super) fn write_bytes_bounce_noflush(
        &mut self,
        nsid: u32,
        sector_size: usize,
        mut byte_off: u64,
        mut src: &[u8],
    ) -> Result<(), &'static str> {
        self.prepare_sync()?;
        if !matches!(sector_size, 512 | 1024 | 2048 | 4096) || self.max_xfer_bytes < sector_size {
            return Err("invalid NVMe sector size or transfer limit");
        }
        let ss = sector_size as u64;
        let max_bounce_sectors = self.max_xfer_bytes / sector_size;
        while !src.is_empty() {
            let lba = byte_off / ss;
            let in_sec = (byte_off % ss) as usize;
            let need_sectors = (in_sec + src.len())
                .div_ceil(sector_size)
                .min(max_bounce_sectors);
            let total_span = need_sectors * sector_size;
            let take = src.len().min(total_span - in_sec);
            // Read-modify-write whenever the write doesn't cover whole sectors cleanly
            if in_sec != 0 || take != total_span {
                let cmd = self.transfer_command(nsid, sector_size, lba, need_sectors, false)?;
                self.run(cmd, 5_000)?;
            }
            unsafe {
                core::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    (self.bounce_phys as *mut u8).add(in_sec),
                    take,
                );
            }
            let cmd = self.transfer_command(nsid, sector_size, lba, need_sectors, true)?;
            self.run(cmd, 5_000)?;
            byte_off += take as u64;
            src = &src[take..];
        }
        Ok(())
    }

    pub(super) fn write_bytes_bounce(
        &mut self,
        nsid: u32,
        sector_size: usize,
        byte_off: u64,
        src: &[u8],
    ) -> Result<(), &'static str> {
        self.write_bytes_bounce_noflush(nsid, sector_size, byte_off, src)?;
        self.flush_ns(nsid)
    }

    pub(super) fn read_bytes_phys(
        &mut self,
        nsid: u32,
        sector_size: usize,
        mut byte_off: u64,
        mut dst_phys: u64,
        mut remaining: usize,
    ) -> Result<(), &'static str> {
        self.prepare_sync()?;
        if !matches!(sector_size, 512 | 1024 | 2048 | 4096) || self.max_xfer_bytes < sector_size {
            return Err("invalid NVMe sector size or transfer limit");
        }
        let ss = sector_size as u64;
        let max_bounce_sectors = self.max_xfer_bytes / sector_size;
        // A caller may free its destination as soon as a read times out.
        // DMA must stay inside the controller-owned buffer even for aligned
        // requests. Copy into the destination only after a matching completion.
        while remaining > 0 {
            let lba = byte_off / ss;
            let in_sec = (byte_off % ss) as usize;

            let need_sectors = (in_sec + remaining)
                .div_ceil(sector_size)
                .min(max_bounce_sectors);
            let cmd = self.transfer_command(nsid, sector_size, lba, need_sectors, false)?;
            self.run(cmd, 5_000)?;
            let avail = need_sectors * sector_size - in_sec;
            let take = remaining.min(avail);
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (self.bounce_phys as *const u8).add(in_sec),
                    dst_phys as *mut u8,
                    take,
                );
            }
            byte_off += take as u64;
            dst_phys += take as u64;
            remaining -= take;
        }
        Ok(())
    }
}
