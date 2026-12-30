use std::sync::Arc;

use cranos_runtime::kernel_client_tasks_tray_hotpath::{
    nvme_bulk_find_cid_index, nvme_bulk_lba_nlb, nvme_bulk_prp2,
};
use cranos_runtime::kernel_policy_endpoints_hotpath::{nvme_bulk_piece_bytes, nvme_bulk_share};

use super::super::background::{self, COMMAND_LIMIT};
use super::super::controller::NvmeController;
use super::super::cpu;
use super::super::disk::{OpenDisk, locate};
use super::super::queue::NvmeCmd;
use super::state::{
    Buffer, Bulk, Command, Data, OTHERS_NS, PAGE, PIECE, PLACES, PLACES_LATER, Piece, QUEUE, Reply,
    Result,
};

impl NvmeController {
    pub(super) fn piece(&self) -> usize {
        nvme_bulk_piece_bytes(self.max_xfer_bytes, PIECE, PAGE)
    }

    pub(super) fn send(
        &mut self,
        nsid: u32,
        sector: usize,
        at: u64,
        len: usize,
        buffer: Arc<Buffer>,
        writes: bool,
    ) -> Reply {
        let (cdw10, cdw11, cdw12) = nvme_bulk_lba_nlb(at, len, sector).unwrap_or_else(|| {
            let lba = at / sector as u64;
            (lba as u32, (lba >> 32) as u32, (len / sector - 1) as u32)
        });
        let mut cmd = NvmeCmd::ZERO;
        (cmd.cdw0, cmd.nsid) = (if writes { 1 } else { 2 }, nsid);
        (cmd.cdw10, cmd.cdw11, cmd.cdw12) = (cdw10, cdw11, cdw12);
        cmd.prp1 = buffer.data;
        cmd.prp2 = nvme_bulk_prp2(buffer.data, buffer.list, len, PAGE);
        let now = cpu::now_nanos();
        let Bulk {
            queue,
            commands,
            command_cids,
            oldest_since,
            ..
        } = &mut self.bulk;
        if commands.is_empty() {
            *oldest_since = now;
        }
        let reply = Reply::default();
        let cid = queue.submit_beside(cmd, |cid| {
            let active = commands.len();
            if active <= PLACES {
                nvme_bulk_find_cid_index(&command_cids[..active], cid).is_some()
            } else {
                commands.iter().any(|command| command.cid == cid)
            }
        });
        if commands.len() < PLACES {
            command_cids[commands.len()] = cid;
        }
        commands.push(Command {
            cid,
            buffer,
            len,
            writes,
            reply: Some(reply.clone()),
        });
        self.command_started_beside(now);
        background::set_busy();
        reply
    }

    pub(in super::super) fn reap(&mut self) -> bool {
        let now = cpu::now_nanos();
        let mut answered = false;
        while self.bulk.is_busy() {
            let Some(done) = self.bulk.queue.next_completion() else {
                break;
            };
            let active = self.bulk.commands.len();
            let at = if active <= PLACES {
                nvme_bulk_find_cid_index(&self.bulk.command_cids[..active], done.cid)
            } else {
                self.bulk
                    .commands
                    .iter()
                    .position(|command| command.cid == done.cid)
            };
            let Some(at) = at.filter(|_| done.queue == QUEUE) else {
                self.bulk.breaks += 1;
                self.bulk.queue.retire();
                self.bulk.end_all("unexpected NVMe completion");
                break;
            };
            if at == 0 {
                self.bulk.oldest_since = now;
            }
            answered = true;
            if active <= PLACES && at + 1 < active {
                self.bulk.command_cids.copy_within(at + 1..active, at);
            }
            let Command {
                buffer, len, reply, ..
            } = self.bulk.commands.remove(at);
            if let Some(reply) = reply {
                let _ = reply.set(done.result.map(|_| Piece(Data::Place(buffer, len))));
            }
        }
        if !self.bulk.is_busy() {
            self.bulk.queue.settle();
        } else if self.bulk.queue.fault().is_none() {
            if self.stopped_during_command(now) {
                self.bulk.queue.retire();
                self.bulk.end_all("the NVMe controller stopped");
            } else if now >= self.bulk.oldest_since + COMMAND_LIMIT {
                self.bulk.queue.abandon(self.bulk.commands[0].cid);
                self.bulk.end_all("NVMe command timeout");
            }
        }
        if answered && !self.has_fault() {
            self.recovery.answered();
        }
        answered
    }

    pub(super) fn has_lost_write(&self) -> Result<bool> {
        let lost = self.bulk.commands.iter().any(Command::is_lost_write);
        if lost && !self.is_recovering() {
            self.accepts()?;
        }
        Ok(lost)
    }

    pub(super) fn share(&self, urgent: bool) -> usize {
        nvme_bulk_share(urgent, self.others_work(OTHERS_NS), PLACES, PLACES_LATER)
    }
}

/// Returns true while the drive can still do a write of the second queue that nobody waits for.
pub fn has_lost_write(disk: OpenDisk) -> Result<bool> {
    locate(disk.index, 0, 0)?.0.has_lost_write()
}
