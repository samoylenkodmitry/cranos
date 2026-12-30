//! Single-owner storage RPC broker and non-blocking pooled-VM VFS channel state machine.
//!
//! Eliminates AP-pool starvation when a pooled guest executes `HC_VFS_RO` against `storage-service`
//! (which itself runs on the shared AP vCPU pool):
//! - [`StorageRpcBroker`] owns the single-slot `storage-service` mailbox without holding a spinlock
//!   across yields, multiplexing queued non-blocking callers and synchronous callers with monotonic
//!   [`RpcTicket`] IDs while preserving generation checks and late-reply discard.
//! - [`PooledVfsChannel`] lets a pooled guest vCPU submit a VFS hypercall and return its physical AP
//!   core to [`crate::vcpu_sched::PoolScheduler`] immediately, waking on completion or queuing
//!   concurrent sibling vCPU callers without spinning on a lock.

#![forbid(unsafe_code)]

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use crate::surface::Binding;
use crate::vfs_bridge::{
    OP_CLAIM_FILE, OP_FALLOCATE, OP_GIVE_CACHE, OP_OPEN_VOLUME, OP_RENAME, OP_REPLACE, OP_SYMLINK,
    OP_SYNC_UNMOUNT, OP_SYNC_VOLUME, OP_WRITE, STATUS_EIO, STATUS_OK,
};

/// Maximum queued storage RPC tickets waiting behind the active in-flight mailbox operation.
pub const MAX_QUEUED_RPCS: usize = 32;

const MAX_POOLED_RPC_BUFS: usize = MAX_QUEUED_RPCS + 8;

/// The service ended before it got the request, so the next service can get it. Only CranOS sees this.
pub const STATUS_NOT_SENT: i16 = i16::MIN;

const _: () = assert!(crate::mp_table::MAX_VM_VCPUS <= u8::BITS as usize);

/// Monotonic identifier for one submitted `VFS2` RPC managed by [`StorageRpcBroker`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RpcTicket(pub u64);

// The bits of a ticket below the number of its broker.
const TICKET_BITS: u32 = 56;

impl RpcTicket {
    /// The number of the broker that gave the ticket. See [`StorageRpcBroker::numbered`].
    pub const fn broker(self) -> usize {
        (self.0 >> TICKET_BITS) as usize
    }
}

/// Arguments and payload of a single `VFS2` storage-service operation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VfsMessage {
    pub status: i16,
    pub arg0: u64,
    pub arg1: u32,
    pub aux0: u32,
    pub aux1: u32,
    pub payload: Vec<u8>,
}

impl VfsMessage {
    /// The path of a request `op`. A request for a whole volume has none.
    pub fn path(&self, op: u16) -> Option<&[u8]> {
        match op {
            OP_SYNC_VOLUME | OP_OPEN_VOLUME | OP_GIVE_CACHE | OP_SYNC_UNMOUNT => None,
            // More data follows the path.
            OP_WRITE | OP_SYMLINK | OP_FALLOCATE | OP_RENAME | OP_REPLACE | OP_CLAIM_FILE => {
                self.payload.get(..self.aux0 as usize)
            }
            _ => Some(&self.payload),
        }
    }
}

/// The requests that hung in the storage service. A later service would hang in them too.
#[derive(Debug, Default)]
pub struct HungRequests {
    running: Option<u16>,
    path: Vec<u8>,
    refused: VecDeque<(u16, Vec<u8>)>,
}

impl HungRequests {
    /// A disk with more of them has other problems. The oldest one gets another try.
    pub const MOST: usize = 16;

    pub const fn new() -> Self {
        Self {
            running: None,
            path: Vec::new(),
            refused: VecDeque::new(),
        }
    }

    /// The service took this request.
    pub fn runs(&mut self, op: u16, request: &VfsMessage) {
        self.path.clear();
        self.running = request.path(op).map(|path| {
            self.path.extend_from_slice(path);
            op
        });
    }

    /// The request that runs hangs. Returns false when it names no file.
    pub fn hangs(&mut self) -> bool {
        let Some(op) = self.running.take() else {
            return false;
        };
        if self.refused.len() == Self::MOST {
            self.refused.pop_front();
        }
        self.refused.push_back((op, core::mem::take(&mut self.path)));
        true
    }

    /// Only the same work on the same file is refused. So a person can still delete the file.
    pub fn refuses(&self, op: u16, request: &VfsMessage) -> bool {
        !self.refused.is_empty()
            && request.path(op).is_some_and(|path| {
                self.refused
                    .iter()
                    .any(|(hung, file)| *hung == op && file == path)
            })
    }

    pub fn forget(&mut self) {
        self.refused.clear();
    }
}

/// What an eject did. Each text is for the person.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Eject {
    /// The service unmounted all volumes or it ended. The error names what is not saved.
    Ended(Result<(), String>),
    /// The service still runs. Its VM must not end now, because it can be in the middle of a write.
    Pending(&'static str),
}

/// The text for a service that has the eject and still writes to a slow disk.
pub const EJECT_STILL_SAVES: &str =
    "A slow disk still saves changes. Remove it after the storage service has stopped.";

/// Formats a bounded user-safe eject error summary into `out` from untrusted service payload
/// bytes without intermediate `from_utf8_lossy` / `format!` heap allocations.
pub fn write_eject_error_into(payload: &[u8], out: &mut String) {
    out.clear();
    const PREFIX: &str = "Not every change is saved on: ";
    let mut emitted = 0usize;
    for chunk in payload.utf8_chunks() {
        for ch in chunk.valid().chars() {
            if ch.is_ascii_alphanumeric() || matches!(ch, ',' | ' ' | '_' | '-') {
                if emitted == 0 {
                    out.push_str(PREFIX);
                }
                out.push(ch);
                emitted += 1;
                if emitted >= 120 {
                    return;
                }
            }
        }
        if !chunk.invalid().is_empty() {
            continue;
        }
    }
    if emitted == 0 {
        out.push_str("A volume did not save every change.");
    }
}

/// Reads the reply of the storage service to `OP_SYNC_UNMOUNT`. The payload names the volumes with
/// an error. An older service sends no names. `runs`: the service has not ended. `received`: it
/// took the eject. An eject that waits too long behind other requests never reaches the service.
pub fn eject_result(reply: Result<VfsMessage, i16>, runs: bool, received: bool) -> Eject {
    let reply = match reply {
        Ok(reply) => reply,
        Err(_) if runs && received => return Eject::Pending(EJECT_STILL_SAVES),
        Err(_) if runs => {
            return Eject::Pending("The storage service is busy. No disk is ejected. Try again.");
        }
        Err(_) => {
            return Eject::Ended(Err(String::from(
                "The storage service did not confirm that every change is saved.",
            )));
        }
    };
    if reply.status == STATUS_OK {
        return Eject::Ended(Ok(()));
    }
    // The service reads file systems that it does not trust, so its text is limited here.
    let mut msg = String::with_capacity(64);
    write_eject_error_into(&reply.payload, &mut msg);
    Eject::Ended(Err(msg))
}

/// Low-level single-slot storage mailbox operations driven exclusively by [`StorageRpcBroker`].
pub trait StorageMailboxOps {
    /// Submits one operation for `generation` into the idle mailbox.
    fn submit(&self, generation: u64, op: u16, data: VfsMessage) -> Result<(), i16>;
    /// Polls the active operation for completion, abort, or timeout (`expired == true`).
    fn poll(&self, generation: u64, expired: bool) -> Option<Result<VfsMessage, i16>>;
}

struct QueuedRpc {
    ticket: RpcTicket,
    generation: u64,
    op: u16,
    request: VfsMessage,
    deadline_ns: u64,
    unclaimed: bool,
}

struct InFlightTicket {
    ticket: RpcTicket,
    generation: u64,
    deadline_ns: u64,
    cancelled: bool,
}

/// Single BSP owner of the `storage-service` RPC mailbox.
///
/// Advances one active operation at a time, delivers replies to the exact submitting [`RpcTicket`],
/// allows synchronous callers to make forward progress while non-blocking pooled requests wait, and
/// cancels dropped callers without corrupting the underlying mailbox protocol.
pub struct StorageRpcBroker {
    next_ticket: u64,
    in_flight: Option<InFlightTicket>,
    queue: VecDeque<QueuedRpc>,
    completed: Vec<(RpcTicket, Result<VfsMessage, i16>)>,
    msg_pool: Vec<Vec<u8>>,
}

impl StorageRpcBroker {
    /// Creates an empty broker with monotonic ticket numbering starting at `1`.
    pub const fn new() -> Self {
        Self::numbered(0)
    }

    /// Like [`Self::new`]. No two brokers with different numbers give the same ticket.
    pub const fn numbered(broker: usize) -> Self {
        Self {
            next_ticket: (broker as u64) << TICKET_BITS | 1,
            in_flight: None,
            queue: VecDeque::new(),
            completed: Vec::new(),
            msg_pool: Vec::new(),
        }
    }

    /// Pre-reserves queue, completion, and payload pool buffers to avoid runtime allocations.
    pub fn with_capacity(broker: usize, queue_cap: usize, completed_cap: usize) -> Self {
        Self {
            next_ticket: (broker as u64) << TICKET_BITS | 1,
            in_flight: None,
            queue: VecDeque::with_capacity(queue_cap),
            completed: Vec::with_capacity(completed_cap),
            msg_pool: Vec::with_capacity(MAX_POOLED_RPC_BUFS),
        }
    }

    fn take_payload_buf(&mut self, bytes: &[u8]) -> Vec<u8> {
        let mut buf = self.msg_pool.pop().unwrap_or_default();
        buf.clear();
        buf.extend_from_slice(bytes);
        buf
    }

    fn recycle_payload_buf(&mut self, mut buf: Vec<u8>) {
        if buf.capacity() > 0 && self.msg_pool.len() < MAX_POOLED_RPC_BUFS {
            buf.clear();
            self.msg_pool.push(buf);
        }
    }

    /// Recycles a caller-held [`VfsMessage`] payload buffer back into this broker's internal pool.
    pub fn recycle_message(&mut self, msg: VfsMessage) {
        self.recycle_payload_buf(msg.payload);
    }

    /// Enqueues a `VFS2` request from borrowed header fields and payload slice using pooled
    /// internal storage for zero steady-state allocations.
    #[expect(
        clippy::too_many_arguments,
        reason = "public VFS2 RPC enqueue API exposes flat wire header fields"
    )]
    pub fn enqueue_slice(
        &mut self,
        generation: u64,
        op: u16,
        status: i16,
        arg0: u64,
        arg1: u32,
        aux0: u32,
        aux1: u32,
        payload: &[u8],
        deadline_ns: u64,
    ) -> Result<RpcTicket, i16> {
        if self.queue.len() >= MAX_QUEUED_RPCS {
            return Err(STATUS_EIO);
        }
        let buf = self.take_payload_buf(payload);
        self.enqueue(
            generation,
            op,
            VfsMessage {
                status,
                arg0,
                arg1,
                aux0,
                aux1,
                payload: buf,
            },
            deadline_ns,
        )
    }

    /// Enqueues a validated `VFS2` request for `generation` with absolute `deadline_ns`.
    pub fn enqueue(
        &mut self,
        generation: u64,
        op: u16,
        request: VfsMessage,
        deadline_ns: u64,
    ) -> Result<RpcTicket, i16> {
        if self.queue.len() >= MAX_QUEUED_RPCS {
            return Err(STATUS_EIO);
        }
        let ticket = RpcTicket(self.next_ticket);
        self.next_ticket = self.next_ticket.wrapping_add(1).max(1);
        self.queue.push_back(QueuedRpc {
            ticket,
            generation,
            op,
            request,
            deadline_ns,
            unclaimed: false,
        });
        Ok(ticket)
    }

    /// Nobody waits for the reply of `ticket`. The service still gets the request, unlike after
    /// [`Self::cancel`].
    pub fn leave(&mut self, ticket: RpcTicket) {
        match self.queue.iter_mut().find(|q| q.ticket == ticket) {
            Some(queued) => queued.unclaimed = true,
            None => self.cancel(ticket),
        }
    }

    fn finish(&mut self, ticket: RpcTicket, unclaimed: bool, result: Result<VfsMessage, i16>) {
        if unclaimed {
            if let Ok(msg) = result {
                self.recycle_payload_buf(msg.payload);
            }
        } else {
            self.completed.push((ticket, result));
        }
    }

    /// Advances the active mailbox operation and dispatches the next queued ticket when idle.
    ///
    /// Returns `true` when a newly submitted ticket needs `storage-service` to be woken.
    pub fn advance(&mut self, now_ns: u64, mailbox: &impl StorageMailboxOps) -> bool {
        if let Some(cur) = &self.in_flight
            && let Some(result) = mailbox.poll(cur.generation, now_ns >= cur.deadline_ns)
        {
            let done = self.in_flight.take().expect("in_flight checked");
            self.finish(done.ticket, done.cancelled, result);
        }

        while self.in_flight.is_none() {
            let Some(next) = self.queue.pop_front() else {
                return false;
            };
            if now_ns >= next.deadline_ns {
                let req_buf = next.request.payload;
                self.recycle_payload_buf(req_buf);
                self.finish(next.ticket, next.unclaimed, Err(STATUS_EIO));
                continue;
            }
            match mailbox.submit(next.generation, next.op, next.request) {
                Ok(()) => {
                    self.in_flight = Some(InFlightTicket {
                        ticket: next.ticket,
                        generation: next.generation,
                        deadline_ns: next.deadline_ns,
                        cancelled: next.unclaimed,
                    });
                    return true;
                }
                Err(status) => {
                    self.finish(next.ticket, next.unclaimed, Err(status));
                }
            }
        }
        false
    }

    /// Collects a completed reply into `out_msg`, recycling any previous `out_msg.payload` buffer
    /// into this broker's internal pool for zero steady-state heap allocations.
    pub fn take_completed_into(
        &mut self,
        ticket: RpcTicket,
        out_msg: &mut VfsMessage,
    ) -> Option<Result<(), i16>> {
        let idx = self.completed.iter().position(|(t, _)| *t == ticket)?;
        let (_, res) = self.completed.swap_remove(idx);
        match res {
            Ok(msg) => {
                let prev = core::mem::replace(out_msg, msg);
                self.recycle_payload_buf(prev.payload);
                Some(Ok(()))
            }
            Err(e) => Some(Err(e)),
        }
    }

    /// Takes the completed result for `ticket`, if resolved.
    pub fn take_completed(&mut self, ticket: RpcTicket) -> Option<Result<VfsMessage, i16>> {
        let idx = self.completed.iter().position(|(t, _)| *t == ticket)?;
        Some(self.completed.swap_remove(idx).1)
    }

    /// Cancels `ticket` cleanly whether it is queued, in flight, or already completed.
    ///
    /// An in-flight ticket stays owned by the mailbox until the worker finishes or times out so
    /// the mailbox protocol and late-reply discard remain intact, and its result is discarded.
    pub fn cancel(&mut self, ticket: RpcTicket) {
        if let Some(idx) = self.completed.iter().position(|(t, _)| *t == ticket) {
            if let (_, Ok(msg)) = self.completed.swap_remove(idx) {
                self.recycle_payload_buf(msg.payload);
            }
            return;
        }
        if let Some(idx) = self.queue.iter().position(|q| q.ticket == ticket) {
            if let Some(removed) = self.queue.remove(idx) {
                self.recycle_payload_buf(removed.request.payload);
            }
            return;
        }
        if let Some(cur) = self.in_flight.as_mut()
            && cur.ticket == ticket
        {
            cur.cancelled = true;
        }
    }

    /// Ends all queued tickets of the stopped `generation` with [`STATUS_NOT_SENT`] in place
    /// without reallocating the queue buffer. Call it before the end of the mailbox, because
    /// [`Self::advance`] gives the next queued ticket to the mailbox.
    ///
    /// Any in-flight ticket for `generation` resolves on the next [`Self::advance`] once the
    /// underlying mailbox reports its aborted state.
    pub fn abort_generation(&mut self, generation: u64) {
        let n = self.queue.len();
        for _ in 0..n {
            if let Some(item) = self.queue.pop_front() {
                if item.generation == generation {
                    self.recycle_payload_buf(item.request.payload);
                    self.finish(item.ticket, item.unclaimed, Err(STATUS_NOT_SENT));
                } else {
                    self.queue.push_back(item);
                }
            }
        }
    }

    /// Returns `true` while any request is in flight or queued.
    pub fn has_pending(&self) -> bool {
        self.in_flight.is_some() || !self.queue.is_empty()
    }

    /// Returns the number of unclaimed completed replies currently retained.
    pub fn completed_len(&self) -> usize {
        self.completed.len()
    }

    /// Formats broker queue/completion telemetry as compact JSON directly into `out`.
    pub fn write_status_json_into(&self, out: &mut String) {
        out.clear();
        let _ = write!(
            out,
            "{{\"in_flight\":{},\"queued\":{},\"completed\":{},\"pooled_bufs\":{}}}",
            self.in_flight.is_some(),
            self.queue.len(),
            self.completed.len(),
            self.msg_pool.len(),
        );
    }
}

impl Default for StorageRpcBroker {
    fn default() -> Self {
        Self::new()
    }
}

/// Guest VFS hypercall parameters submitted by one pooled vCPU before yielding its AP core.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PooledVfsReq {
    pub vcpu_id: u8,
    pub binding: Binding,
    pub cr3: u64,
    pub gva: u64,
    pub len: usize,
    pub next_rip: u64,
}

/// Outcome of a pooled vCPU attempting to submit an `HC_VFS_RO` hypercall.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PooledVfsSubmit {
    /// Request accepted; AP must wake BSP and yield its physical core without advancing `RIP`.
    SubmittedYield,
    /// Another vCPU of the same VM owns the channel; caller is recorded in `waiters_mask` and
    /// must yield without advancing `RIP` (zero spin on locks).
    BusyYield,
    /// VM channel has been aborted; caller may fail the hypercall or exit immediately.
    Aborted,
}

/// How long the processor of a guest waits for the answer of the storage service. The service
/// answers from its memory in 0.05 to 0.3 ms. After a pause it first sleeps up to 2 ms. A freeze or a
/// close ends the wait at once.
pub const DIRECT_WAIT_NS: u64 = 3_000_000;
/// The service itself needs a core. A free core takes its virtual processor in less time than this.
/// After this time no core is free, so the waiting processor must give its own core away. The service
/// can also wait for its disk. A wait of this length needs the desktop core.
pub const DIRECT_CORE_NS: u64 = 100_000;

/// Why the processor of a guest stops to wait for the storage service.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum DirectEnd {
    /// The answer is here.
    Answered,
    /// The time is over.
    Late,
    /// Another virtual processor waits for a core.
    CoreNeeded,
    /// The guest freezes or ends.
    Stopped,
    /// Another core held the lock of the broker, so no request is sent.
    Locked,
    /// The request needs a disk of the kernel. Only the desktop core reads these.
    Local,
    /// The service waits for its disk. The desktop core does that work. It works on the disk again and
    /// again while it has an open request, and once in each turn without one.
    Disk,
}

impl DirectEnd {
    pub const COUNT: usize = 7;
    pub const NAMES: [&str; Self::COUNT] = [
        "answered",
        "late",
        "core_needed",
        "stopped",
        "locked",
        "local",
        "disk",
    ];
}

/// The wait of one request. It holds no lock and sends nothing.
pub struct DirectWait {
    until_ns: u64,
    // The start of the time in which a core or the disk was needed without a break.
    needed_ns: Option<u64>,
}

impl DirectWait {
    pub const fn new(now_ns: u64) -> Self {
        Self {
            until_ns: now_ns.saturating_add(DIRECT_WAIT_NS),
            needed_ns: None,
        }
    }

    /// Returns the reason to end the wait. `core_needed`: a virtual processor waits for a core now.
    /// `disk_needed`: the service waits for its disk now.
    pub fn end(
        &mut self,
        now_ns: u64,
        stopped: bool,
        core_needed: bool,
        disk_needed: bool,
    ) -> Option<DirectEnd> {
        if stopped {
            return Some(DirectEnd::Stopped);
        }
        if now_ns >= self.until_ns {
            return Some(DirectEnd::Late);
        }
        let reason = match (core_needed, disk_needed) {
            (true, _) => DirectEnd::CoreNeeded,
            (_, true) => DirectEnd::Disk,
            _ => {
                self.needed_ns = None;
                return None;
            }
        };
        let since = *self.needed_ns.get_or_insert(now_ns);
        (now_ns.saturating_sub(since) >= DIRECT_CORE_NS).then_some(reason)
    }
}

/// Outcome checked at the top of a pooled vCPU slice before re-entering `VMRUN`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PooledVfsResume {
    /// BSP completed the request; vCPU writes `ret` to `RAX`, advances `RIP = next_rip`, and
    /// wakes every sibling vCPU bit in `wake_waiters_mask`.
    Ready {
        ret: u64,
        next_rip: u64,
        wake_waiters_mask: u8,
    },
    /// BSP is still servicing this vCPU's request (unrelated IPI/timer wake); yield halted again.
    StillWaiting,
    /// Channel was aborted during wait; exit slice.
    Aborted,
    /// This vCPU does not own an active VFS slot (e.g. a woken waiter re-executing `VMMCALL`).
    NotOwner,
}

/// Action required by snapshot freeze once all vCPUs of the VM are quiesced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FreezeVfsAction {
    /// Channel is idle; safe to capture snapshot immediately.
    ReadyToSnapshot,
    /// A request is still submitted or in flight; BSP must finish draining it before capture.
    NeedDrain,
    /// BSP finished the request while frozen; apply `ret`/`next_rip` to `vcpu_id` before capture
    /// and wake `(1 << vcpu_id) | wake_waiters_mask` if unfreezing the original VM.
    ApplyReply {
        vcpu_id: u8,
        next_rip: u64,
        ret: u64,
        wake_waiters_mask: u8,
    },
    /// Channel was aborted; decline snapshot capture cleanly.
    DeclineSnapshot,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PooledVfsState {
    Idle,
    // The processor of the guest works on its own request. The desktop core has nothing to do.
    Direct(PooledVfsReq),
    Submitted(PooledVfsReq),
    InFlight {
        vcpu_id: u8,
        next_rip: u64,
    },
    Completed {
        vcpu_id: u8,
        next_rip: u64,
        ret: u64,
    },
    Aborted,
}

/// Per-VM non-blocking state machine coordinating pooled AP `HC_VFS_RO` yields with BSP.
pub struct PooledVfsChannel {
    state: PooledVfsState,
    waiters_mask: u8,
}

impl PooledVfsChannel {
    /// Creates an idle pooled VFS channel for a freshly attached VM slot.
    pub const fn new() -> Self {
        Self {
            state: PooledVfsState::Idle,
            waiters_mask: 0,
        }
    }

    /// Attempts to submit `req` from `req.vcpu_id` without blocking.
    pub fn submit(&mut self, req: PooledVfsReq) -> PooledVfsSubmit {
        match self.state {
            PooledVfsState::Idle => {
                self.state = PooledVfsState::Submitted(req);
                PooledVfsSubmit::SubmittedYield
            }
            PooledVfsState::Direct(_)
            | PooledVfsState::Submitted(_)
            | PooledVfsState::InFlight { .. }
            | PooledVfsState::Completed { .. } => {
                if req.vcpu_id < 8 {
                    self.waiters_mask |= 1u8 << req.vcpu_id;
                }
                PooledVfsSubmit::BusyYield
            }
            PooledVfsState::Aborted => PooledVfsSubmit::Aborted,
        }
    }

    /// Like [`Self::submit`], but the processor of the guest keeps the request. It must end this with
    /// [`Self::finish_direct`], [`Self::give_back`] or [`Self::hand_over`].
    pub fn submit_direct(&mut self, req: PooledVfsReq) -> PooledVfsSubmit {
        let result = self.submit(req);
        if result == PooledVfsSubmit::SubmittedYield {
            self.state = PooledVfsState::Direct(req);
        }
        result
    }

    /// The processor has the answer. Returns the other processors that wait for this channel, or
    /// `None` when the guest ended meanwhile.
    pub fn finish_direct(&mut self) -> Option<u8> {
        self.leave_direct(|_| PooledVfsState::Idle)?;
        Some(core::mem::take(&mut self.waiters_mask))
    }

    /// The desktop core does the request from the start. Nobody sent it to the storage service.
    pub fn give_back(&mut self) -> bool {
        self.leave_direct(PooledVfsState::Submitted).is_some()
    }

    /// The desktop core waits for the answer to a request that the storage service already has.
    pub fn hand_over(&mut self) -> bool {
        self.leave_direct(|req| PooledVfsState::InFlight {
            vcpu_id: req.vcpu_id,
            next_rip: req.next_rip,
        })
        .is_some()
    }

    fn leave_direct(&mut self, next: impl FnOnce(PooledVfsReq) -> PooledVfsState) -> Option<()> {
        let PooledVfsState::Direct(req) = self.state else {
            return None;
        };
        self.state = next(req);
        Some(())
    }

    /// Takes a newly submitted request on BSP, transitioning `Submitted -> InFlight`.
    pub fn take_submitted(&mut self) -> Option<PooledVfsReq> {
        let PooledVfsState::Submitted(req) = self.state else {
            return None;
        };
        self.state = PooledVfsState::InFlight {
            vcpu_id: req.vcpu_id,
            next_rip: req.next_rip,
        };
        Some(req)
    }

    /// The desktop core cannot work on this request now. [`Self::take_submitted`] returns it again.
    pub fn put_back(&mut self, req: PooledVfsReq) {
        if matches!(self.state, PooledVfsState::InFlight { vcpu_id, .. } if vcpu_id == req.vcpu_id)
        {
            self.state = PooledVfsState::Submitted(req);
        }
    }

    /// Records the BSP hypercall return value for `vcpu_id`, transitioning `InFlight -> Completed`.
    ///
    /// Returns `true` when `vcpu_id` should be woken via `PoolScheduler::wake_vcpu`.
    pub fn complete(&mut self, vcpu_id: u8, ret: u64) -> bool {
        let PooledVfsState::InFlight {
            vcpu_id: active,
            next_rip,
        } = self.state
        else {
            return false;
        };
        if active != vcpu_id {
            return false;
        }
        self.state = PooledVfsState::Completed {
            vcpu_id,
            next_rip,
            ret,
        };
        true
    }

    /// Polled by `vcpu_id` at the top of its slice before entering `VMRUN`.
    pub fn poll_vcpu_resume(&mut self, vcpu_id: u8) -> PooledVfsResume {
        match self.state {
            PooledVfsState::Completed {
                vcpu_id: done,
                next_rip,
                ret,
            } if done == vcpu_id => {
                self.state = PooledVfsState::Idle;
                let wake_waiters_mask = core::mem::take(&mut self.waiters_mask);
                PooledVfsResume::Ready {
                    ret,
                    next_rip,
                    wake_waiters_mask,
                }
            }
            PooledVfsState::Direct(req) | PooledVfsState::Submitted(req)
                if req.vcpu_id == vcpu_id =>
            {
                PooledVfsResume::StillWaiting
            }
            PooledVfsState::InFlight {
                vcpu_id: active, ..
            } if active == vcpu_id => PooledVfsResume::StillWaiting,
            PooledVfsState::Aborted => PooledVfsResume::Aborted,
            _ => PooledVfsResume::NotOwner,
        }
    }

    /// Resolves outstanding channel state once every vCPU of the VM is frozen for snapshot capture.
    ///
    /// `ended`: the VM stops, or the time for the freeze is over. Then a reply stays here and its
    /// vCPU gets it after the freeze.
    pub fn finish_for_freeze(&mut self, ended: bool) -> FreezeVfsAction {
        if ended {
            return FreezeVfsAction::DeclineSnapshot;
        }
        match self.state {
            PooledVfsState::Idle => FreezeVfsAction::ReadyToSnapshot,
            PooledVfsState::Direct(_)
            | PooledVfsState::Submitted(_)
            | PooledVfsState::InFlight { .. } => FreezeVfsAction::NeedDrain,
            PooledVfsState::Completed {
                vcpu_id,
                next_rip,
                ret,
            } => {
                self.state = PooledVfsState::Idle;
                let wake_waiters_mask = core::mem::take(&mut self.waiters_mask);
                FreezeVfsAction::ApplyReply {
                    vcpu_id,
                    next_rip,
                    ret,
                    wake_waiters_mask,
                }
            }
            PooledVfsState::Aborted => FreezeVfsAction::DeclineSnapshot,
        }
    }

    /// Aborts the channel on VM stop/cancel and returns a bitmask of every vCPU to wake.
    pub fn abort(&mut self) -> u8 {
        let active_mask = match self.state {
            PooledVfsState::Direct(req) | PooledVfsState::Submitted(req) if req.vcpu_id < 8 => {
                1u8 << req.vcpu_id
            }
            PooledVfsState::InFlight { vcpu_id, .. }
            | PooledVfsState::Completed { vcpu_id, .. }
                if vcpu_id < 8 =>
            {
                1u8 << vcpu_id
            }
            _ => 0,
        };
        self.state = PooledVfsState::Aborted;
        active_mask | core::mem::take(&mut self.waiters_mask)
    }

    /// Returns `true` when BSP still owes work for a submitted or in-flight request.
    pub fn needs_bsp_poll(&self) -> bool {
        matches!(
            self.state,
            PooledVfsState::Submitted(_) | PooledVfsState::InFlight { .. }
        )
    }

    /// Returns `true` when any sibling vCPU is waiting to retry submission.
    pub fn has_waiters(&self) -> bool {
        self.waiters_mask != 0
    }

    /// Formats pooled VFS channel state as compact JSON directly into `out`.
    pub fn write_status_json_into(&self, out: &mut String) {
        let state = match self.state {
            PooledVfsState::Idle => "idle",
            PooledVfsState::Direct(_) => "direct",
            PooledVfsState::Submitted(_) => "submitted",
            PooledVfsState::InFlight { .. } => "in_flight",
            PooledVfsState::Completed { .. } => "completed",
            PooledVfsState::Aborted => "aborted",
        };
        out.clear();
        let _ = write!(
            out,
            "{{\"state\":\"{}\",\"waiters_mask\":{}}}",
            state, self.waiters_mask
        );
    }
}

impl Default for PooledVfsChannel {
    fn default() -> Self {
        Self::new()
    }
}
