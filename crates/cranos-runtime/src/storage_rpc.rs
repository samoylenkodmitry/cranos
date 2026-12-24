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

use alloc::collections::VecDeque;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::surface::Binding;
use crate::vfs_bridge::{STATUS_EIO, STATUS_OK};

/// Maximum queued storage RPC tickets waiting behind the active in-flight mailbox operation.
pub const MAX_QUEUED_RPCS: usize = 32;

const _: () = assert!(crate::mp_table::MAX_VM_VCPUS <= u8::BITS as usize);

/// Monotonic identifier for one submitted `VFS2` RPC managed by [`StorageRpcBroker`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RpcTicket(pub u64);

/// The bits of a ticket below the number of its broker.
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
    let names: String = String::from_utf8_lossy(&reply.payload)
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, ',' | ' ' | '_' | '-'))
        .take(120)
        .collect();
    Eject::Ended(Err(if names.is_empty() {
        String::from("A volume did not save every change.")
    } else {
        format!("Not every change is saved on: {names}")
    }))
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
        }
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
        if !unclaimed {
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
            let _ = self.completed.swap_remove(idx);
            return;
        }
        if let Some(idx) = self.queue.iter().position(|q| q.ticket == ticket) {
            self.queue.remove(idx);
            return;
        }
        if let Some(cur) = self.in_flight.as_mut()
            && cur.ticket == ticket
        {
            cur.cancelled = true;
        }
    }

    /// Fails all queued tickets bound to stopped `generation` immediately.
    ///
    /// Any in-flight ticket for `generation` resolves on the next [`Self::advance`] once the
    /// underlying mailbox reports its aborted state.
    pub fn abort_generation(&mut self, generation: u64) {
        let mut remaining = VecDeque::with_capacity(self.queue.len());
        while let Some(item) = self.queue.pop_front() {
            if item.generation == generation {
                self.finish(item.ticket, item.unclaimed, Err(STATUS_EIO));
            } else {
                remaining.push_back(item);
            }
        }
        self.queue = remaining;
    }

    /// Returns `true` while any request is in flight or queued.
    pub fn has_pending(&self) -> bool {
        self.in_flight.is_some() || !self.queue.is_empty()
    }

    /// Returns the number of unclaimed completed replies currently retained.
    pub fn completed_len(&self) -> usize {
        self.completed.len()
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
    Submitted(PooledVfsReq),
    InFlight { vcpu_id: u8, next_rip: u64 },
    Completed { vcpu_id: u8, next_rip: u64, ret: u64 },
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
            PooledVfsState::Submitted(_)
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
            PooledVfsState::Submitted(req) if req.vcpu_id == vcpu_id => {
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
            PooledVfsState::Submitted(_) | PooledVfsState::InFlight { .. } => {
                FreezeVfsAction::NeedDrain
            }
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
            PooledVfsState::Submitted(req) if req.vcpu_id < 8 => 1u8 << req.vcpu_id,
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
}

impl Default for PooledVfsChannel {
    fn default() -> Self {
        Self::new()
    }
}
