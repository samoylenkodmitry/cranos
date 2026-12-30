use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use cranos_runtime::kernel_wregs_gsp_nvbg_vrb_hotpath::nvme_io_is_slow;
use std::sync::{Arc, OnceLock};

use super::super::queue::NvmeCmd;

pub(super) type Result<T> = core::result::Result<T, &'static str>;
pub(super) type Reply = Arc<OnceLock<Result<Vec<u8>>>>;

const PAGE: usize = 4096;
/// A new request waits this long for the recovery of the controller.
pub const WAIT: u64 = 5_000_000_000;
pub(in super::super) const COMMAND_LIMIT: u64 = 5_000_000_000;
pub(super) const ADMIN_LIMIT: u64 = 2_000_000_000;
const SLOW_IO_LIMIT: u64 = 500_000_000;
pub(super) const MAX_ADMIN_BYTES: usize = PAGE;
pub(super) const FLUSH_LIMIT: u64 = 10_000_000_000;
// The queue sends no interrupt. The desktop core sleeps until its next timer tick, so it waits for a short request.
pub(super) const LAST_LOOK_NS: u64 = 300_000;

pub(super) static BUSY: AtomicBool = AtomicBool::new(false);
// A request has its answer, and its owner did not run since then.
pub(super) static ANSWERED: AtomicBool = AtomicBool::new(false);
pub(super) static NEXT_STEP: AtomicU64 = AtomicU64::new(0);

pub(in super::super) fn wake() {
    NEXT_STEP.store(0, Ordering::Release);
}

pub(in super::super) fn set_busy() {
    BUSY.store(true, Ordering::Release);
}

pub(super) fn flush_command(nsid: u32) -> NvmeCmd {
    let mut cmd = NvmeCmd::ZERO;
    cmd.nsid = nsid;
    cmd
}

#[derive(Default)]
pub(in super::super) struct Slot {
    pub(super) command: Option<Command>,
    pub(super) admin: Option<AdminCommand>,
}

impl Slot {
    pub(in super::super) fn has_command(&self) -> bool {
        self.command.is_some()
    }

    pub(in super::super) fn has_admin(&self) -> bool {
        self.admin.is_some()
    }

    pub(super) fn io_is_slow(&self, now: u64) -> bool {
        self.command
            .as_ref()
            .is_some_and(|c| nvme_io_is_slow(c.started, now, SLOW_IO_LIMIT))
    }
}

pub(super) struct AdminCommand {
    pub(super) cid: u16,
    pub(super) len: usize,
    pub(super) started: u64,
    pub(super) deadline: u64,
    pub(super) reply: Reply,
}

pub(in super::super) enum Request<'a> {
    Read {
        offset: u64,
        len: usize,
    },
    Write {
        offset: u64,
        data: &'a [u8],
        flush: bool,
    },
    Flush,
}

#[derive(Clone, Copy)]
pub(super) enum Operation {
    Read(usize),
    Write { flush: bool },
    Flush,
}

pub(super) struct Command {
    pub(super) cid: u16,
    pub(super) started: u64,
    pub(super) deadline: u64,
    pub(super) nsid: u32,
    pub(super) op: Operation,
    pub(super) reply: Reply,
}
