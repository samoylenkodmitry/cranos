//! Cooperative I/O on the desktop core. One outstanding command owns the
//! controller's queue, PRP list and bounce buffer. Only the controller sees
//! the DMA address. No reference to the submitter survives a poll.
use super::{BOUNCE_BYTES, NVME_CTRLS, NVME_DISKS, NvmeCmd, NvmeController, cpu};
use core::future::poll_fn;
use core::sync::atomic::{AtomicBool, Ordering};
use core::task::Poll;
use std::sync::{Arc, OnceLock};

type Result<T> = core::result::Result<T, &'static str>;
type Reply = Arc<OnceLock<Result<Vec<u8>>>>;
const PAGE: usize = 4096;
static BUSY: AtomicBool = AtomicBool::new(false);

#[derive(Default)]
pub(super) struct Slot {
    command: Option<Command>,
    failed: bool,
}

#[derive(Clone, Copy)]
enum Operation {
    Read(usize),
    Write,
    Flush,
}

struct Command {
    cid: u16,
    deadline: u64,
    nsid: u32,
    op: Operation,
    reply: Reply,
}

impl Slot {
    pub(super) fn check_idle(&self) -> Result<()> {
        if self.failed {
            return Err("NVMe queue retired");
        }
        if self.command.is_some() {
            return Err("NVMe queue busy");
        }
        Ok(())
    }
}

impl NvmeController {
    fn begin_io(
        &mut self,
        nsid: u32,
        sector: usize,
        offset: usize,
        data: &[u8],
        write: bool,
        reply: Reply,
    ) -> Result<()> {
        self.background.check_idle()?;
        let mut cmd = NvmeCmd::ZERO;
        cmd.cdw0 = if write { 1 } else { 2 };
        cmd.nsid = nsid;
        cmd.cdw10 = (offset / sector) as u32;
        cmd.cdw11 = ((offset / sector) as u64 >> 32) as u32;
        cmd.cdw12 = (data.len() / sector - 1) as u32;
        cmd.prp1 = self.bounce_phys;
        let pages = data.len() / PAGE;
        if pages == 2 {
            cmd.prp2 = cmd.prp1 + PAGE as u64;
        } else if pages > 2 {
            let list = self.prp_list_phys as *mut u64;
            for i in 1..pages {
                unsafe { list.add(i - 1).write_volatile(cmd.prp1 + (i * PAGE) as u64) };
            }
            cmd.prp2 = self.prp_list_phys;
        }
        if write {
            unsafe {
                core::ptr::copy_nonoverlapping(data.as_ptr(), cmd.prp1 as *mut u8, data.len())
            };
        }
        self.background.command = Some(Command {
            cid: self.io_q.submit(cmd),
            nsid,
            op: if write {
                Operation::Write
            } else {
                Operation::Read(data.len())
            },
            reply,
            deadline: cpu::now_nanos().saturating_add(5_000_000_000),
        });
        BUSY.store(true, Ordering::Release);
        Ok(())
    }

    /// Existing synchronous clients can use the same controller. Finish
    /// the outstanding command before they reuse the queue or DMA buffer.
    /// Progress only owns a reply slot. It never reenters the application.
    pub(super) fn prepare_sync(&mut self) -> Result<()> {
        while self.progress_io() {
            core::hint::spin_loop();
        }
        self.background.check_idle()
    }

    fn progress_io(&mut self) -> bool {
        let Some(command) = &mut self.background.command else {
            return false;
        };
        let result = match self.io_q.completion(command.cid) {
            None if cpu::now_nanos() < command.deadline => return true,
            None => {
                // A timed-out command may still own the DMA buffer. Keep the
                // queue and buffer out of circulation until controller reset.
                self.background.failed = true;
                Err("NVMe command timeout")
            }
            Some(Err(error)) => {
                self.background.failed = true;
                Err(error)
            }
            Some(Ok(_)) => match command.op {
                Operation::Read(len) => {
                    let bytes =
                        unsafe { core::slice::from_raw_parts(self.bounce_phys as *const u8, len) };
                    Ok(bytes.to_vec())
                }
                Operation::Write => {
                    // The controller finishes a submitted write even if the
                    // application has already stopped and dropped its reply.
                    let mut flush = NvmeCmd::ZERO;
                    flush.nsid = command.nsid;
                    command.cid = self.io_q.submit(flush);
                    command.op = Operation::Flush;
                    command.deadline = cpu::now_nanos().saturating_add(3_000_000_000);
                    return true;
                }
                Operation::Flush => Ok(Vec::new()),
            },
        };
        let _ = command.reply.set(result);
        self.background.command = None;
        false
    }
}

/// Only the desktop core calls this function. A cancelled recipient cannot
/// delay later users of this controller. The driver still reaps its command.
pub(crate) fn poll() -> bool {
    if !BUSY.load(Ordering::Acquire) {
        return false;
    }
    let mut busy = false;
    let mut completed = false;
    for controller in unsafe { &mut *(&raw mut NVME_CTRLS) } {
        let submitted = controller.background.command.is_some();
        let pending = controller.progress_io();
        busy |= pending;
        completed |= submitted && !pending;
    }
    BUSY.store(busy, Ordering::Release);
    completed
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

/// The caller supplies page-aligned ranges on a dedicated volume. An async
/// task may issue at most one command per poll. No poll waits on the device.
pub(crate) async fn transfer(
    index: usize,
    offset: usize,
    data: &mut [u8],
    write: bool,
) -> Result<()> {
    let (controller, nsid, sector, chunk) = {
        let disk = unsafe { &*(&raw const NVME_DISKS) }
            .get(index)
            .ok_or("missing namespace")?;
        let ctrl = unsafe { &*(&raw const NVME_CTRLS) }
            .get(disk.ctrl_idx)
            .ok_or("missing controller")?;
        if !matches!(disk.sector_size, 512 | 4096)
            || offset % PAGE != 0
            || data.is_empty()
            || data.len() % PAGE != 0
            || offset
                .checked_add(data.len())
                .is_none_or(|end| (end / disk.sector_size) as u64 > disk.total_sectors)
        {
            return Err("invalid NVMe page range");
        }
        let chunk = ctrl.max_xfer_bytes.min(BOUNCE_BYTES) / PAGE * PAGE;
        if chunk == 0 {
            return Err("invalid NVMe transfer limit");
        }
        (disk.ctrl_idx, disk.nsid, disk.sector_size, chunk)
    };
    for (i, part) in data.chunks_mut(chunk).enumerate() {
        let reply = Arc::new(OnceLock::new());
        let mut submitted = false;
        poll_fn(|_| {
            if !submitted {
                let ctrl = &mut unsafe { &mut *(&raw mut NVME_CTRLS) }[controller];
                if ctrl.background.command.is_none() {
                    ctrl.begin_io(nsid, sector, offset + i * chunk, part, write, reply.clone())?;
                    submitted = true;
                }
            }
            let Some(result) = reply.get() else {
                return Poll::Pending;
            };
            let bytes = result.as_ref().map_err(|e| *e)?;
            if !write {
                part.copy_from_slice(bytes);
            }
            Poll::Ready(Ok::<_, &'static str>(()))
        })
        .await?;
    }
    Ok(())
}
