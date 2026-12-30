use super::super::bulk;
use super::super::queue::{NvmeCmd, Q_DEPTH};
use super::super::{rd32, wr32, wr64};
use super::setup::{BULK_COMPLETIONS, NAMESPACES};
use super::state::{BAR, COMMAND, NvmeController, SetupProgress};
use cranos_runtime::nvme_recovery::{Controller, Fault, Lost, READY, Setup};

const CC: u64 = 0x14;
const CSTS: u64 = 0x1C;
const MEMORY_SPACE: u32 = 0x0002;
const BUS_MASTER: u32 = 0x0004;

impl Controller for NvmeController {
    fn status(&mut self) -> Option<u32> {
        let status = rd32(self.bar0 + CSTS);
        // A read without a device returns all ones on hardware. Some hosts return zero. A new
        // device in the slot has no address yet.
        if status & READY != 0 && status != u32::MAX {
            return Some(status);
        }
        let present = self.config(0) == self.pci.id
            && self.config(COMMAND) & MEMORY_SPACE != 0
            && self.config(BAR) == self.pci.bar[0];
        (present && status != u32::MAX).then_some(status)
    }

    fn abort(&mut self, cid: u16) -> bool {
        if self.background.has_admin() || self.admin_q.prepare().is_err() {
            return false;
        }
        let mut cmd = NvmeCmd::ZERO;
        let queue = if self.io_q.fault().is_some() {
            1
        } else {
            bulk::QUEUE as u32
        };
        (cmd.cdw0, cmd.cdw10) = (0x08, (cid as u32) << 16 | queue);
        // Nobody waits for the reply. The queue drops it.
        let abort = self.admin_q.submit(cmd);
        self.admin_q.abandon(abort);
        true
    }

    fn lost_command(&mut self) -> Lost {
        // `reap` has already looked at the second queue.
        let _ = self.io_q.prepare();
        match (self.io_q.fault(), self.bulk.queue.fault()) {
            (None, None) => Lost::Finished,
            (Some(Fault::Broken), _) | (_, Some(Fault::Broken)) => Lost::Unknown,
            _ => Lost::Pending,
        }
    }

    fn disable(&mut self) {
        wr32(self.bar0 + CC, rd32(self.bar0 + CC) & !1);
    }

    fn isolate(&mut self) {
        self.set_config(COMMAND, self.pci.command & !BUS_MASTER);
        // The write has reached the device when this read returns.
        self.config(COMMAND);
    }

    fn enable(&mut self) {
        self.admin_q.reset();
        self.io_q.reset();
        self.bulk.drive_stopped();
        self.setup = SetupProgress::default();
        self.set_config(COMMAND, self.pci.command | BUS_MASTER);
        let (submissions, completions) = self.admin_q.rings();
        wr32(
            self.bar0 + 0x24,
            (((Q_DEPTH - 1) as u32) << 16) | (Q_DEPTH - 1) as u32,
        );
        wr64(self.bar0 + 0x28, submissions);
        wr64(self.bar0 + 0x30, completions);
        // Pages of 4 KiB, submission entries of 64 bytes, completion entries of 16 bytes.
        wr32(self.bar0 + CC, (4 << 20) | (6 << 16) | 1);
    }

    fn setup(&mut self) -> Setup {
        if let Some(cid) = self.setup.cid {
            let Some(result) = self.admin_q.completion(cid) else {
                return Setup::Pending;
            };
            if let Err(reason) = self.check_setup(self.setup.step, result) {
                return Setup::Refused(reason);
            }
            self.setup.cid = None;
            self.setup.step += 1;
        }
        if self.setup.step == BULK_COMPLETIONS && !self.bulk.works {
            self.setup.step = NAMESPACES;
        }
        if self.setup.step == NAMESPACES + self.namespaces.len() {
            return Setup::Done;
        }
        if self.admin_q.prepare().is_err() {
            return Setup::Refused("the admin queue broke during the setup");
        }
        self.setup.cid = Some(self.admin_q.submit(self.setup_command(self.setup.step)));
        Setup::Pending
    }

    fn restore(&mut self) -> bool {
        if self.config(0) != self.pci.id {
            return false;
        }
        // The device decodes no address while its address changes.
        self.set_config(COMMAND, self.pci.command & !(MEMORY_SPACE | BUS_MASTER));
        self.set_config(BAR, self.pci.bar[0]);
        if self.pci.bar[0] & 4 != 0 {
            self.set_config(BAR + 4, self.pci.bar[1]);
        }
        if let Some((at, value)) = self.pci.device_control {
            self.set_config(at, value);
        }
        self.set_config(COMMAND, self.pci.command & !BUS_MASTER);
        self.status().is_some()
    }
}
