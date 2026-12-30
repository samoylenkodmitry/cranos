use super::super::bulk;
use super::super::kprintln;
use super::super::queue::{NO_NAMESPACE, NvmeCmd, Q_DEPTH};
use super::state::{NvmeController, Result};
use cranos_runtime::kernel_policy_endpoints_hotpath::{
    nvme_identity_matches, nvme_identity_slices, nvme_namespace_geometry,
};

pub(in super::super) const IDENTIFY: usize = 0;
pub(in super::super) const QUEUE_COUNT: usize = 1;
pub(in super::super) const COMPLETION_QUEUE: usize = 2;
pub(in super::super) const SUBMISSION_QUEUE: usize = 3;
pub(in super::super) const BULK_COMPLETIONS: usize = 4;
pub(in super::super) const BULK_SUBMISSIONS: usize = 5;
pub(super) const NAMESPACES: usize = 6;

pub(in super::super) fn identity(reply: &[u8]) -> (String, String) {
    let (serial, model) = nvme_identity_slices(reply);
    (String::from(serial), String::from(model))
}

fn geometry(reply: &[u8]) -> Option<(usize, u64)> {
    nvme_namespace_geometry(reply)
}

pub(in super::super) fn namespace(
    answer: Result<u32>,
    reply: &[u8],
) -> Result<Option<(usize, u64)>> {
    match answer {
        Err(NO_NAMESPACE) => Ok(None),
        Err(why) => Err(why),
        Ok(_) if reply[..8] == [0; 8] => Ok(None),
        Ok(_) => geometry(reply)
            .map(Some)
            .ok_or("a namespace has a sector size without support"),
    }
}

impl NvmeController {
    pub(in super::super) fn setup_command(&self, step: usize) -> NvmeCmd {
        const SIZE: u32 = ((Q_DEPTH - 1) as u32) << 16;
        let mut cmd = NvmeCmd::ZERO;
        match step {
            IDENTIFY => (cmd.cdw0, cmd.prp1, cmd.cdw10) = (0x06, self.admin_buf_phys, 1),
            // Strict controllers need the number of queues before the first queue. This asks for two
            // submission queues and two completion queues. The numbers start at zero.
            QUEUE_COUNT => (cmd.cdw0, cmd.cdw10, cmd.cdw11) = (0x09, 0x07, 1 << 16 | 1),
            COMPLETION_QUEUE | SUBMISSION_QUEUE | BULK_COMPLETIONS | BULK_SUBMISSIONS => {
                let (rings, number) = match step {
                    COMPLETION_QUEUE | SUBMISSION_QUEUE => (self.io_q.rings(), 1),
                    _ => (self.bulk.queue.rings(), bulk::QUEUE as u32),
                };
                cmd.cdw10 = SIZE | number;
                // The queue memory is contiguous. The queue sends no interrupt.
                (cmd.cdw0, cmd.prp1, cmd.cdw11) = match step {
                    COMPLETION_QUEUE | BULK_COMPLETIONS => (0x05, rings.1, 1),
                    _ => (0x01, rings.0, number << 16 | 1),
                };
            }
            _ => cmd = self.identify_namespace(self.namespaces[step - NAMESPACES].0),
        }
        cmd
    }

    pub(in super::super) fn identify_namespace(&self, nsid: u32) -> NvmeCmd {
        let mut cmd = NvmeCmd::ZERO;
        (cmd.cdw0, cmd.nsid, cmd.prp1) = (0x06, nsid, self.admin_buf_phys);
        cmd
    }

    pub(in super::super) fn check_second_queue(&mut self, step: usize, result: Result<u32>) {
        // Each half of the answer holds the last number of its queues, from zero.
        let granted = match step {
            QUEUE_COUNT => result.is_ok_and(|count| count as u16 != 0 && count >> 16 != 0),
            _ => result.is_ok(),
        };
        if self.bulk.works && !granted {
            let (bus, dev, func) = self.pci_loc;
            kprintln!(
                "[nvme] {bus:02x}:{dev:02x}.{func} has no second queue, so the store reads one piece at a time"
            );
            self.bulk.works = false;
        }
    }

    pub(super) fn check_setup(&mut self, step: usize, result: Result<u32>) -> Result<()> {
        match step {
            QUEUE_COUNT | BULK_COMPLETIONS | BULK_SUBMISSIONS => {
                self.check_second_queue(step, result);
                return Ok(());
            }
            _ => result?,
        };
        let same = match step {
            IDENTIFY => nvme_identity_matches(self.admin_reply(), &self.serial, &self.model),
            COMPLETION_QUEUE | SUBMISSION_QUEUE => true,
            _ => {
                let (_, sector, count) = self.namespaces[step - NAMESPACES];
                geometry(self.admin_reply()) == Some((sector, count))
            }
        };
        if same {
            Ok(())
        } else {
            Err("another disk is in the slot")
        }
    }
}
