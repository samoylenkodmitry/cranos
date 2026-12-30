use core::sync::atomic::Ordering;
use cranos_runtime::kernel_wregs_gsp_nvbg_vrb_hotpath::{
    nvme_admin_get_log_cdw10, validate_nvme_admin_log_len,
};

use super::super::controller::NvmeController;
use super::super::queue::NvmeCmd;
use super::super::{cpu, pass_time};
use super::state::{
    ADMIN_LIMIT, AdminCommand, BUSY, COMMAND_LIMIT, Command, FLUSH_LIMIT, MAX_ADMIN_BYTES,
    Operation, Reply, Request, Result, flush_command, wake,
};

impl NvmeController {
    pub(super) fn begin_io(
        &mut self,
        nsid: u32,
        sector: usize,
        request: &Request,
        reply: Reply,
    ) -> Result<()> {
        let lba = |offset: u64| offset / sector as u64;
        let (cmd, op, limit) = match *request {
            Request::Read { offset, len } => {
                let cmd = self.transfer_command(nsid, sector, lba(offset), len / sector, false)?;
                (cmd, Operation::Read(len), COMMAND_LIMIT)
            }
            Request::Write {
                offset,
                data,
                flush,
            } => {
                let count = data.len() / sector;
                let cmd = self.transfer_command(nsid, sector, lba(offset), count, true)?;
                unsafe {
                    core::ptr::copy_nonoverlapping(data.as_ptr(), cmd.prp1 as *mut u8, data.len())
                };
                (cmd, Operation::Write { flush }, COMMAND_LIMIT)
            }
            Request::Flush => (flush_command(nsid), Operation::Flush, FLUSH_LIMIT),
        };
        let now = cpu::now_nanos();
        self.command_started(now);
        self.background.command = Some(Command {
            cid: self.io_q.submit(cmd),
            nsid,
            op,
            reply,
            started: now,
            deadline: now + limit,
        });
        BUSY.store(true, Ordering::Release);
        Ok(())
    }

    pub(super) fn begin_admin_log(&mut self, lid: u8, len: usize, reply: Reply) -> Result<()> {
        validate_nvme_admin_log_len(len, MAX_ADMIN_BYTES)?;
        let Some(cdw10) = nvme_admin_get_log_cdw10(lid, len, MAX_ADMIN_BYTES) else {
            return Err("invalid NVMe admin log length");
        };
        if !self.admin_ready() {
            return Err("the NVMe controller accepts no admin command");
        }
        unsafe { core::ptr::write_bytes(self.admin_buf_phys as *mut u8, 0, len) };
        let mut cmd = NvmeCmd::ZERO;
        cmd.cdw0 = 0x02; // Admin Get Log Page
        cmd.nsid = 0xFFFF_FFFF;
        cmd.prp1 = self.admin_buf_phys;
        cmd.cdw10 = cdw10;
        let now = cpu::now_nanos();
        self.command_started_beside(now);
        self.background.admin = Some(AdminCommand {
            cid: self.admin_q.submit(cmd),
            len,
            started: now,
            deadline: now + ADMIN_LIMIT,
            reply,
        });
        BUSY.store(true, Ordering::Release);
        Ok(())
    }

    pub(in super::super) fn prepare_sync(&mut self) -> Result<()> {
        let _wait = pass_time::disk_wait();
        while self.progress_io() {
            let command = self.background.command.as_ref();
            if command.is_some_and(|c| cpu::now_nanos() >= c.started + COMMAND_LIMIT) {
                return Err("the NVMe disk is busy");
            }
            core::hint::spin_loop();
        }
        if self.progress_admin() {
            if self.recovery.is_ready() && !self.has_fault() && self.is_working() {
                return Ok(());
            }
            while self.progress_admin() {
                if self
                    .background
                    .admin
                    .as_ref()
                    .is_some_and(|c| cpu::now_nanos() >= c.started + ADMIN_LIMIT)
                {
                    return Err("the NVMe controller is busy");
                }
                core::hint::spin_loop();
            }
        }
        self.recover()
    }

    #[allow(dead_code)] // Used by synchronous kernel admin callers outside host unit tests.
    pub(in super::super) fn prepare_sync_admin(&mut self) -> Result<()> {
        let _wait = pass_time::disk_wait();
        while self.progress_admin() {
            if self
                .background
                .admin
                .as_ref()
                .is_some_and(|c| cpu::now_nanos() >= c.started + ADMIN_LIMIT)
            {
                return Err("the NVMe admin queue is busy");
            }
            core::hint::spin_loop();
        }
        if !self.admin_ready() {
            return Err("the NVMe controller accepts no admin command");
        }
        Ok(())
    }

    pub(super) fn progress_admin(&mut self) -> bool {
        let Some(command) = self.background.admin.take() else {
            return false;
        };
        let now = cpu::now_nanos();
        let result = match self.admin_q.completion(command.cid) {
            None if self.stopped_during_command(now) => {
                self.admin_q.retire();
                self.check_now();
                wake();
                Err("the NVMe controller stopped")
            }
            None if now < command.deadline => {
                self.background.admin = Some(command);
                return true;
            }
            None => {
                self.admin_q.abandon(command.cid);
                Err("NVMe command timeout")
            }
            Some(Err(error)) => Err(error),
            Some(Ok(_)) => {
                let bytes = unsafe {
                    core::slice::from_raw_parts(self.admin_buf_phys as *const u8, command.len)
                };
                Ok(bytes.to_vec())
            }
        };
        let _ = command.reply.set(result);
        false
    }

    pub(super) fn progress_io(&mut self) -> bool {
        let Some(mut command) = self.background.command.take() else {
            return false;
        };
        let now = cpu::now_nanos();
        let result = match self.io_q.completion(command.cid) {
            None if self.stopped_during_command(now) => {
                self.io_q.retire();
                Err("the NVMe controller stopped")
            }
            None if now < command.deadline => {
                self.background.command = Some(command);
                return true;
            }
            None => {
                self.io_q.abandon(command.cid);
                Err("NVMe command timeout")
            }
            // A matching error status completes the DMA. The queue itself
            // retires on a mismatched command ID.
            Some(Err(error)) => Err(error),
            Some(Ok(_)) => match command.op {
                Operation::Read(len) => {
                    let bytes =
                        unsafe { core::slice::from_raw_parts(self.bounce_phys as *const u8, len) };
                    Ok(bytes.to_vec())
                }
                Operation::Write { flush: true } => {
                    // The controller finishes a submitted write even if the
                    // application has already stopped and dropped its reply.
                    command.cid = self.io_q.submit(flush_command(command.nsid));
                    command.op = Operation::Flush;
                    command.deadline = now + FLUSH_LIMIT;
                    self.background.command = Some(command);
                    return true;
                }
                Operation::Write { flush: false } | Operation::Flush => Ok(Vec::new()),
            },
        };
        if !self.has_fault() {
            self.answered();
        }
        let _ = command.reply.set(result);
        false
    }
}
