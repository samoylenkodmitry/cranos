//! Synchronous and cooperative transfers share one bounded DMA region.
use super::controller::NvmeController;
use super::queue::NvmeCmd;
use super::{background, cpu, pass_time};
use cranos_runtime::kernel_queues_rpc_svc_hotpath::{
    nvme_transfer_prp_pages, plan_nvme_bounce_step, validate_nvme_bounce_geometry,
};

impl NvmeController {
    /// Waits for one command. The wait ends early when the controller stops or leaves the bus.
    /// The next request starts the recovery after an error.
    fn run(&mut self, cmd: NvmeCmd) -> Result<(), &'static str> {
        let _wait = pass_time::disk_wait();
        let cid = self.io_q.submit(cmd);
        let start = cpu::now_nanos();
        self.command_started(start);
        loop {
            if let Some(result) = self.io_q.completion(cid) {
                if self.io_q.fault().is_none() {
                    self.answered();
                }
                return result.map(|_| ());
            }
            let now = cpu::now_nanos();
            if self.stopped_during_command(now) {
                self.io_q.retire();
                background::wake();
                return Err("the NVMe controller stopped");
            }
            if now >= start + background::COMMAND_LIMIT {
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
        let pages = nvme_transfer_prp_pages(count, sector, self.max_xfer_bytes)?;
        let mut cmd = NvmeCmd::ZERO;
        cmd.cdw0 = if write { 1 } else { 2 };
        cmd.nsid = nsid;
        cmd.cdw10 = lba as u32;
        cmd.cdw11 = (lba >> 32) as u32;
        cmd.cdw12 = (count - 1) as u32;
        cmd.prp1 = self.bounce_phys;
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
        self.run(cmd)
    }

    pub(super) fn write_bytes_bounce(
        &mut self,
        nsid: u32,
        sector_size: usize,
        mut byte_off: u64,
        mut src: &[u8],
    ) -> Result<(), &'static str> {
        self.prepare_sync()?;
        let max_bounce_sectors = validate_nvme_bounce_geometry(sector_size, self.max_xfer_bytes)?;
        while let Some(step) =
            plan_nvme_bounce_step(byte_off, src.len(), sector_size, max_bounce_sectors)
        {
            // Read-modify-write whenever the write doesn't cover whole sectors cleanly
            if step.needs_rmw {
                let cmd = self.transfer_command(nsid, sector_size, step.lba, step.sectors, false)?;
                self.run(cmd)?;
            }
            unsafe {
                core::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    (self.bounce_phys as *mut u8).add(step.in_sector),
                    step.take,
                );
            }
            let cmd = self.transfer_command(nsid, sector_size, step.lba, step.sectors, true)?;
            self.run(cmd)?;
            byte_off += step.take as u64;
            src = &src[step.take..];
        }
        Ok(())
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
        let max_bounce_sectors = validate_nvme_bounce_geometry(sector_size, self.max_xfer_bytes)?;
        // A caller may free its destination as soon as a read times out.
        // DMA must stay inside the controller-owned buffer even for aligned
        // requests. Copy into the destination only after a matching completion.
        while let Some(step) =
            plan_nvme_bounce_step(byte_off, remaining, sector_size, max_bounce_sectors)
        {
            let cmd = self.transfer_command(nsid, sector_size, step.lba, step.sectors, false)?;
            self.run(cmd)?;
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (self.bounce_phys as *const u8).add(step.in_sector),
                    dst_phys as *mut u8,
                    step.take,
                );
            }
            byte_off += step.take as u64;
            dst_phys += step.take as u64;
            remaining -= step.take;
        }
        Ok(())
    }
}
