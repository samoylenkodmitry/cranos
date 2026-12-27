//! Large requests of the store for saved memory. A second queue of the controller does several of them at a
//! time. The first queue stays for everything else, so a guest never waits behind a long line.
//!
//! The drive gets only the buffers of this file. A buffer takes the next command after both events:
//! 1. The drive has answered its last command, or a reset has stopped the drive. Only
//!    [`NvmeController::reap`] and [`Bulk::drive_stopped`] drop a command.
//! 2. No core uses the buffer. A [`Blank`] and a [`Piece`] on any core hold it.
//!
//! A user that ends early only drops its ticket. The late answer reaches nobody. A write without a user can
//! still change the disk, so no new write starts before its end.
use super::background::{self, COMMAND_LIMIT, WAIT};
use super::controller::NvmeController;
use super::disk::{OpenDisk, locate};
use super::job::Job;
use super::queue::{NvmeCmd, NvmeQueue};
use super::{cpu, kprintln, mem};
use cranos_runtime::kernel_client_tasks_tray_hotpath::{
    nvme_bulk_find_cid_index, nvme_bulk_lba_nlb, nvme_bulk_prp2, nvme_bulk_select_write_slot,
};
use cranos_runtime::kernel_policy_endpoints_hotpath::{
    nvme_bulk_piece_bytes, nvme_bulk_share, nvme_bulk_transfer_valid,
};
use cranos_runtime::kernel_prep_bulk_worker_tls_hotpath::{
    nvme_bulk_has_queue_room, nvme_bulk_should_use_first_queue,
};
use std::sync::{Arc, OnceLock};

type Result<T> = core::result::Result<T, &'static str>;
type Reply = Arc<OnceLock<Result<Piece>>>;

/// The number of the second queue.
pub(super) const QUEUE: u16 = 2;
/// So many commands can be on their way.
pub const PLACES: usize = 16;
const PIECE: usize = 512 * 1024;
const PAGE: usize = 4096;
/// A user without a waiting person gets so many places.
const PLACES_LATER: usize = 4;
/// It gets one place while other users of the drive work. Their last request is younger than this time.
const OTHERS_NS: u64 = 5_000_000;
/// The driver gives up the second queue after so many answers without a command.
const MAX_BREAKS: u8 = 2;

/// Memory for one command. The driver never frees it.
struct Buffer {
    data: u64,
    /// The addresses of its pages after the first one.
    list: u64,
}

/// Data in the memory of the driver. Nobody changes it: the data of a read, or the data for a write.
pub struct Piece(Data);

/// Empty memory of the driver for the data of a write. Any core can fill it.
pub struct Blank(Data);

enum Data {
    /// The length of the data in the buffer.
    Place(Arc<Buffer>, usize),
    Own(Vec<u8>),
}

impl Blank {
    /// Copies the data. It is not longer than [`Stream::piece`].
    pub fn fill(mut self, from: &[u8]) -> Piece {
        match &mut self.0 {
            Data::Place(buffer, len) => {
                assert!(from.len() <= *len);
                // SAFETY: no command and no other core has the buffer before the end of this function.
                unsafe { core::ptr::copy_nonoverlapping(from.as_ptr(), buffer.data as *mut u8, from.len()) };
                *len = from.len();
            }
            Data::Own(data) => {
                data.clear();
                data.extend_from_slice(from);
            }
        }
        Piece(self.0)
    }
}

impl Piece {
    pub fn bytes(&self) -> &[u8] {
        match &self.0 {
            // SAFETY: the drive has ended its command, and the buffer gets no new one before the drop.
            Data::Place(buffer, len) => unsafe { core::slice::from_raw_parts(buffer.data as *const u8, *len) },
            Data::Own(data) => data,
        }
    }
}

struct Command {
    cid: u16,
    buffer: Arc<Buffer>,
    len: usize,
    writes: bool,
    /// `None`: the user already has an error.
    reply: Option<Reply>,
}

impl Command {
    /// The drive can still write this data to the disk, and nobody waits for it.
    fn is_lost_write(&self) -> bool {
        self.writes && self.reply.as_ref().is_none_or(|reply| Arc::strong_count(reply) == 1)
    }
}

pub(super) struct Bulk {
    pub(super) queue: NvmeQueue,
    /// The controller has this queue.
    pub(super) works: bool,
    buffers: Vec<Arc<Buffer>>,
    /// In the order of their start.
    commands: Vec<Command>,
    /// Compact SoA copy of in-flight command IDs (`0..commands.len()`).
    command_cids: [u16; PLACES],
    /// The first command is the oldest one since this time.
    oldest_since: u64,
    breaks: u8,
}

impl Bulk {
    pub(super) fn new(queue: NvmeQueue) -> Self {
        Self {
            queue,
            works: true,
            buffers: Vec::new(),
            commands: Vec::with_capacity(PLACES),
            command_cids: [0; PLACES],
            oldest_since: 0,
            breaks: 0,
        }
    }

    pub(super) fn is_busy(&self) -> bool {
        !self.commands.is_empty()
    }

    /// The users get an error. The drive keeps the buffers.
    pub(super) fn end_all(&mut self, error: &'static str) {
        for reply in self.commands.iter_mut().filter_map(|command| command.reply.take()) {
            let _ = reply.set(Err(error));
        }
    }

    /// The drive can read and write no memory at this point.
    pub(super) fn drive_stopped(&mut self) {
        self.end_all("the NVMe controller started again");
        self.commands.clear();
        self.queue.reset();
        if self.works && self.breaks >= MAX_BREAKS {
            kprintln!("[nvme] the second queue gave wrong answers, so the store uses the first one");
            self.works = false;
        }
    }

    fn ensure_buffers(&mut self, piece: usize) {
        if self.buffers.is_empty() {
            self.buffers.reserve(PLACES);
            let buffer = || mem::alloc_dma_zeroed(piece + PAGE, PAGE).map(|data| Buffer::new(data, piece));
            self.buffers.extend((0..PLACES).map_while(|_| buffer()).map(Arc::new));
            if self.buffers.is_empty() {
                kprintln!("[nvme] no memory for the second queue, so the store uses the first one");
                self.works = false;
            }
        }
    }

    fn free_buffer(&mut self, piece: usize) -> Option<Arc<Buffer>> {
        self.ensure_buffers(piece);
        // A command and an answer hold a second reference.
        self.buffers.iter_mut().find_map(|buffer| Arc::get_mut(buffer).is_some().then(|| buffer.clone()))
    }

    fn free_write_buffer(&mut self, piece: usize, max_used: usize) -> Option<Arc<Buffer>> {
        self.ensure_buffers(piece);
        let n = self.buffers.len().min(PLACES);
        let mut counts = [0usize; PLACES];
        for (slot, buffer) in counts[..n].iter_mut().zip(self.buffers.iter()) {
            *slot = Arc::strong_count(buffer);
        }
        let idx = nvme_bulk_select_write_slot(&counts[..n], max_used)?;
        self.buffers.get(idx).cloned()
    }
}

impl Buffer {
    fn new(data: u64, len: usize) -> Self {
        let list = data + len as u64;
        for page in 1..len / PAGE {
            // SAFETY: the list has its own page after the data.
            unsafe { (list as *mut u64).add(page - 1).write_volatile(data + (page * PAGE) as u64) };
        }
        Self { data, list }
    }
}

impl NvmeController {
    /// The largest request of a [`Stream`].
    fn piece(&self) -> usize {
        nvme_bulk_piece_bytes(self.max_xfer_bytes, PIECE, PAGE)
    }

    fn send(&mut self, nsid: u32, sector: usize, at: u64, len: usize, buffer: Arc<Buffer>, writes: bool) -> Reply {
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
        let Bulk { queue, commands, command_cids, oldest_since, .. } = &mut self.bulk;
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
        commands.push(Command { cid, buffer, len, writes, reply: Some(reply.clone()) });
        self.command_started_beside(now);
        background::set_busy();
        reply
    }

    /// Takes the answers of the drive in any order. Returns true after an answer.
    pub(super) fn reap(&mut self) -> bool {
        let now = cpu::now_nanos();
        let mut answered = false;
        while self.bulk.is_busy() {
            let Some(done) = self.bulk.queue.next_completion() else { break };
            let active = self.bulk.commands.len();
            let at = if active <= PLACES {
                nvme_bulk_find_cid_index(&self.bulk.command_cids[..active], done.cid)
            } else {
                self.bulk.commands.iter().position(|command| command.cid == done.cid)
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
            let Command { buffer, len, reply, .. } = self.bulk.commands.remove(at);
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

    /// Returns true while the drive can still do a write that nobody waits for. A drive that left or failed
    /// gives an error, because nobody learns the end of its write.
    fn has_lost_write(&self) -> Result<bool> {
        let lost = self.bulk.commands.iter().any(Command::is_lost_write);
        if lost && !self.is_recovering() {
            self.accepts()?;
        }
        Ok(lost)
    }

    /// So many commands may be on their way.
    fn share(&self, urgent: bool) -> usize {
        nvme_bulk_share(urgent, self.others_work(OTHERS_NS), PLACES, PLACES_LATER)
    }
}

/// Returns true while the drive can still do a write of the second queue that nobody waits for.
pub fn has_lost_write(disk: OpenDisk) -> Result<bool> {
    locate(disk.index, 0, 0)?.0.has_lost_write()
}

/// One user of the second queue. A controller with one queue does its requests one after the other.
///
/// Only the desktop core uses it. A [`Piece`] can go to another core.
pub struct Stream {
    disk: OpenDisk,
    /// The recovery of the controller has time until then.
    limit: Option<u64>,
    /// A request in the first queue holds a second reference.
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
            Way::First(job, _) => job.poll().map(|(_, data)| data.map(|data| Piece(Data::Own(data)))),
        }
    }
}

impl Stream {
    pub fn new(disk: OpenDisk) -> Self {
        Self { disk, limit: None, turn: Arc::new(()), most: 0 }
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
        Ok(controller
            .bulk
            .free_write_buffer(piece, PLACES / 2)
            .map(|buffer| Blank(Data::Place(buffer, piece))))
    }

    /// Brings all writes with an answer from the cache of the drive to the disk.
    pub async fn flush(&mut self) -> Result<()> {
        self.disk.flush_later().await
    }

    fn start(&mut self, at: u64, len: usize, urgent: bool, data: Option<&Piece>) -> Result<Option<Ticket>> {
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
            return Ok(Some(Ticket(Way::First(job.without_wait(), self.turn.clone()))));
        }
        if let Err(error) = controller.accepts() {
            let now = cpu::now_nanos();
            let waits = controller.is_recovering() && now < *self.limit.get_or_insert(now + WAIT);
            return if waits { Ok(None) } else { Err(error) };
        }
        self.limit = None;
        self.disk.check_at(controller.epoch())?;
        if !nvme_bulk_has_queue_room(controller.bulk.commands.len(), controller.share(urgent)) {
            return Ok(None);
        }
        let buffer = match data.map(|piece| &piece.0) {
            Some(Data::Place(buffer, _)) => Some(buffer.clone()),
            _ => controller.bulk.free_buffer(controller.piece()),
        };
        let Some(buffer) = buffer else { return Ok(None) };
        if data.is_some() {
            self.disk.wrote(controller.epoch());
        }
        let reply = controller.send(nsid, sector, at, len, buffer, data.is_some());
        self.most = self.most.max(controller.bulk.commands.len());
        Ok(Some(Ticket(Way::Second(reply))))
    }
}
