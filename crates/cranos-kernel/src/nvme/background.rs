//! Cooperative I/O on the desktop core. One outstanding command owns the
//! controller's queue, PRP list and bounce buffer. Only the controller sees
//! the DMA address. No reference to the submitter survives a poll.
use super::controller::NvmeController;
use super::disk::{OpenDisk, locate};
use super::queue::NvmeCmd;
use super::{NVME_CTRLS, cpu, pass_time};
use core::future::poll_fn;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use core::task::Poll;
use cranos_runtime::nvme_recovery::Health;
use std::sync::{Arc, OnceLock};

type Result<T> = core::result::Result<T, &'static str>;
type Reply = Arc<OnceLock<Result<Vec<u8>>>>;
const PAGE: usize = 4096;
/// A new request waits this long for the recovery of the controller.
pub const WAIT: u64 = 5_000_000_000;
pub(super) const COMMAND_LIMIT: u64 = 5_000_000_000;
/// A drive with a full write cache can need several seconds.
const FLUSH_LIMIT: u64 = 10_000_000_000;
static BUSY: AtomicBool = AtomicBool::new(false);
/// The time of the next look at an idle controller or of the next recovery step.
static NEXT_STEP: AtomicU64 = AtomicU64::new(0);

/// A command failed outside of `poll`. The recovery starts in the next pass.
pub(super) fn wake() {
    NEXT_STEP.store(0, Ordering::Release);
}

fn flush_command(nsid: u32) -> NvmeCmd {
    let mut cmd = NvmeCmd::ZERO;
    cmd.nsid = nsid;
    cmd
}

#[derive(Default)]
pub(super) struct Slot {
    command: Option<Command>,
}

/// The offset and the length cover whole sectors. The length fits into one command.
pub(super) enum Request<'a> {
    Read { offset: u64, len: usize },
    Write { offset: u64, data: &'a [u8], flush: bool },
    Flush,
}

#[derive(Clone, Copy)]
enum Operation {
    Read(usize),
    Write { flush: bool },
    Flush,
}

struct Command {
    cid: u16,
    started: u64,
    deadline: u64,
    nsid: u32,
    op: Operation,
    reply: Reply,
}

impl NvmeController {
    fn begin_io(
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
            Request::Write { offset, data, flush } => {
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

    /// Existing synchronous clients can use the same controller. Finish
    /// the outstanding command before they reuse the queue or DMA buffer.
    /// Progress only owns a reply slot. It never reenters the application.
    /// The desktop core waits here, so a slow flush of another user gives an error. It goes on.
    pub(super) fn prepare_sync(&mut self) -> Result<()> {
        let _wait = pass_time::disk_wait();
        while self.progress_io() {
            let command = self.background.command.as_ref();
            if command.is_some_and(|c| cpu::now_nanos() >= c.started + COMMAND_LIMIT) {
                return Err("the NVMe disk is busy");
            }
            core::hint::spin_loop();
        }
        self.recover()
    }

    fn progress_io(&mut self) -> bool {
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
        if self.io_q.fault().is_none() {
            self.recovery.answered();
        }
        let _ = command.reply.set(result);
        false
    }
}

/// Only the desktop core calls this function. A cancelled recipient cannot
/// delay later users of this controller. The driver still reaps its command.
/// The recovery of a controller also advances here.
pub(crate) fn poll() -> bool {
    let now = cpu::now_nanos();
    if !BUSY.load(Ordering::Acquire) && now < NEXT_STEP.load(Ordering::Acquire) {
        return false;
    }
    let mut busy = false;
    let mut completed = false;
    let mut next = u64::MAX;
    for controller in unsafe { &mut *(&raw mut NVME_CTRLS) } {
        let submitted = controller.background.command.is_some();
        let pending = controller.progress_io();
        busy |= pending;
        completed |= submitted && !pending;
        if !pending {
            let _ = controller.recover();
            next = next.min(controller.next_step(now));
        }
    }
    BUSY.store(busy, Ordering::Release);
    NEXT_STEP.store(next, Ordering::Release);
    completed
}

/// A disk works on a command of this queue.
pub(crate) fn is_busy() -> bool {
    BUSY.load(Ordering::Acquire)
}

/// The controller has no completion interrupt. Check fast transfers before
/// sleeping for a full 4 ms timer interval. A slow device gets at most 50 us
/// of idle polling per turn. A ready reply returns to the normal scheduler.
pub(crate) fn ready_before_idle() -> bool {
    if !BUSY.load(Ordering::Acquire) {
        return false;
    }
    let start = cpu::now_nanos();
    for _ in 0..512 {
        if poll() {
            return true;
        }
        if cpu::now_nanos().saturating_sub(start) >= 50_000 {
            break;
        }
        core::hint::spin_loop();
    }
    false
}

/// Runs one command and returns the data of a read. No poll waits on the device.
/// A request waits for a short recovery. Each command and each wait has a bound.
pub(super) async fn command(disk: &mut OpenDisk, request: Request<'_>) -> Result<Vec<u8>> {
    let mut reply = Reply::default();
    let mut submitted = false;
    let mut limit = None;
    poll_fn(|_| {
        if !submitted {
            let (controller, nsid, sector) = locate(disk.index, 0, 0)?;
            if controller.background.command.is_some() {
                // The bound of the other command also limits this wait.
                return Poll::Pending;
            }
            if let Err(error) = controller.recover() {
                let now = cpu::now_nanos();
                let wait = controller.recovery.health() == Health::Recovering
                    && now < *limit.get_or_insert(now + WAIT);
                return if wait { Poll::Pending } else { Poll::Ready(Err(error)) };
            }
            disk.check_at(controller.epoch())?;
            controller.begin_io(nsid, sector, &request, reply.clone())?;
            if let Request::Write { flush: false, .. } = request {
                disk.wrote(controller.epoch());
            }
            submitted = true;
        }
        // The driver drops its part of the reply after the end of the command.
        match Arc::get_mut(&mut reply).and_then(OnceLock::take) {
            Some(result) => Poll::Ready(result),
            None => Poll::Pending,
        }
    })
    .await
}

/// The caller supplies page-aligned ranges on a dedicated volume. A flush follows each write.
/// An async task may issue at most one command per poll.
pub(crate) async fn transfer(
    disk: &OpenDisk,
    offset: usize,
    data: &mut [u8],
    write: bool,
) -> Result<()> {
    let mut disk = *disk;
    let (controller, _, sector) = locate(disk.index, offset as u64, data.len() as u64)?;
    if !matches!(sector, 512 | 4096)
        || offset % PAGE != 0
        || data.is_empty()
        || data.len() % PAGE != 0
    {
        return Err("invalid NVMe page range");
    }
    let chunk = controller.max_xfer_bytes.min(128 * 1024) / PAGE * PAGE;
    if chunk == 0 {
        return Err("invalid NVMe transfer limit");
    }
    for (i, part) in data.chunks_mut(chunk).enumerate() {
        let offset = (offset + i * chunk) as u64;
        if write {
            let request = Request::Write { offset, data: part, flush: true };
            command(&mut disk, request).await?;
        } else {
            let request = Request::Read { offset, len: part.len() };
            part.copy_from_slice(&command(&mut disk, request).await?);
        }
    }
    Ok(())
}
