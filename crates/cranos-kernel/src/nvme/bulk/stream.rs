use std::sync::Arc;

use cranos_runtime::kernel_policy_endpoints_hotpath::nvme_bulk_transfer_valid;
use cranos_runtime::kernel_prep_bulk_worker_tls_hotpath::{
    nvme_bulk_has_queue_room, nvme_bulk_should_use_first_queue,
};

use super::super::background::WAIT;
use super::super::controller::NvmeController;
use super::super::cpu;
use super::super::disk::{OpenDisk, locate};
use super::super::job::Job;
use super::state::{Blank, Data, PLACES, Piece, Reply, Result};

/// One user of the second queue. A controller with one queue does its requests one after the other.
///
/// Only the desktop core uses it. A [`Piece`] can go to another core.
pub struct Stream {
    disk: OpenDisk,
    limit: Option<u64>,
    turn: Arc<()>,
    most: usize,
}

/// The answer comes in later. The drop of the ticket ends the interest in it.
pub struct Ticket(Way);

enum Way {
    Second(Reply),
    First(Job, #[allow(dead_code)] Arc<()>),
}

impl Ticket {
    pub fn poll(&mut self) -> Option<Result<Piece>> {
        match &mut self.0 {
            Way::Second(reply) => Arc::get_mut(reply)?.take(),
            Way::First(job, _) => job
                .poll()
                .map(|(_, data)| data.map(|data| Piece(Data::Own(data)))),
        }
    }
}

impl Stream {
    pub fn new(disk: OpenDisk) -> Self {
        Self {
            disk,
            limit: None,
            turn: Arc::new(()),
            most: 0,
        }
    }

    /// The largest number of requests at one time.
    pub fn most(&self) -> usize {
        self.most
    }

    /// The largest request.
    pub fn piece(&self) -> Result<usize> {
        match locate(self.disk.index, 0, 0)?.0.piece() {
            0 => Err("invalid NVMe transfer limit"),
            piece => Ok(piece),
        }
    }

    /// Asks for whole sectors, at most for one [`Self::piece`]. `None`: no place is free now. A person waits
    /// for an `urgent` request. The other ones leave the drive to its other users.
    pub fn read(&mut self, at: u64, len: usize, urgent: bool) -> Result<Option<Ticket>> {
        self.start(at, len, urgent, None)
    }

    /// Writes whole sectors. The data can stay in the write cache of the drive until [`Self::flush`]. `None`:
    /// not now, see [`Self::read`].
    pub fn write(&mut self, at: u64, piece: &Piece, urgent: bool) -> Result<Option<Ticket>> {
        self.start(at, piece.bytes().len(), urgent, Some(piece))
    }

    /// Memory for a write. `None`: the loads need the rest, or no buffer is free.
    pub fn blank(&mut self) -> Result<Option<Blank>> {
        let (controller, ..) = locate(self.disk.index, 0, 0)?;
        if !controller.bulk.works {
            return Ok(Some(Blank(Data::Own(Vec::new()))));
        }
        let piece = controller.piece();
        if let Some(buffer) = controller.bulk.free_write_buffer(piece, PLACES / 2) {
            return Ok(Some(Blank(Data::Place(buffer, piece))));
        }
        if !controller.has_lost_write()? {
            let _ = self.check_controller(controller)?;
        }
        Ok(None)
    }

    fn check_controller(&mut self, controller: &NvmeController) -> Result<bool> {
        if let Err(error) = controller.accepts() {
            let now = cpu::now_nanos();
            let waits = controller.is_recovering() && now < *self.limit.get_or_insert(now + WAIT);
            return if waits { Ok(false) } else { Err(error) };
        }
        self.limit = None;
        self.disk.check_at(controller.epoch())?;
        Ok(true)
    }

    /// Brings all writes with an answer from the cache of the drive to the disk.
    pub async fn flush(&mut self) -> Result<()> {
        self.disk.flush_later().await
    }

    fn start(
        &mut self,
        at: u64,
        len: usize,
        urgent: bool,
        data: Option<&Piece>,
    ) -> Result<Option<Ticket>> {
        let (controller, nsid, sector) = locate(self.disk.index, at, len as u64)?;
        if !nvme_bulk_transfer_valid(at, len, sector, controller.piece()) {
            return Err("invalid NVMe transfer");
        }
        if data.is_some() && controller.has_lost_write()? {
            return Ok(None);
        }
        // The second queue can end between the copy of the data and its write.
        let has_place = matches!(data.map(|piece| &piece.0), Some(Data::Place(..)));
        if nvme_bulk_should_use_first_queue(controller.bulk.works, data.is_some(), has_place) {
            if Arc::strong_count(&self.turn) > 1 {
                return Ok(None);
            }
            self.most = self.most.max(1);
            let job = match data {
                None => Job::read(self.disk, vec![(at, len)]),
                Some(piece) => {
                    self.disk.wrote(controller.epoch());
                    Job::write(self.disk, vec![(at, len)], piece.bytes().to_vec())
                }
            };
            return Ok(Some(Ticket(Way::First(
                job.without_wait(),
                self.turn.clone(),
            ))));
        }
        if !self.check_controller(controller)? {
            return Ok(None);
        }
        if !nvme_bulk_has_queue_room(controller.bulk.commands.len(), controller.share(urgent)) {
            return Ok(None);
        }
        let buffer = match data.map(|piece| &piece.0) {
            Some(Data::Place(buffer, _)) => Some(buffer.clone()),
            _ => controller.bulk.free_buffer(controller.piece()),
        };
        let Some(buffer) = buffer else {
            return Ok(None);
        };
        if data.is_some() {
            self.disk.wrote(controller.epoch());
        }
        let reply = controller.send(nsid, sector, at, len, buffer, data.is_some());
        self.most = self.most.max(controller.bulk.commands.len());
        Ok(Some(Ticket(Way::Second(reply))))
    }
}
