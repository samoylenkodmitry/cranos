//! One host caller at a time shares the VFS2 buffer with one storage worker.
//! All state changes hold the frame lock. Pollers can check the atomic state
//! without taking that lock on every spin or every idle guest hypercall.

use crate::sync::SpinMutex;
use core::sync::atomic::{AtomicU32, Ordering};
use cranos_runtime::storage_rpc::{StorageMailboxOps, VfsMessage};
use cranos_runtime::vfs_bridge::STATUS_EIO;

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
enum RpcState {
    Idle = 0,
    RequestReady = 1,
    InFlight = 2,
    ReplyReady = 3,
    Aborted = 4,
}

struct Frame {
    generation: u64,
    op: u16,
    data: Option<VfsMessage>,
    // VFS2 has no request ID. After a timeout the worker still owes one
    // SEND for its last RECV. No later RECV may overtake that reply.
    discard_reply: bool,
    /// The service ended after its last reply. This happens right after an eject.
    ended: bool,
}

impl Frame {
    const fn empty(generation: u64) -> Self {
        Self {
            generation,
            op: 0,
            data: None,
            discard_reply: false,
            ended: false,
        }
    }
}

pub(super) struct RpcMailbox {
    state: AtomicU32,
    frame: SpinMutex<Frame>,
}

impl RpcMailbox {
    pub(super) const fn new() -> Self {
        Self {
            state: AtomicU32::new(RpcState::Aborted as u32),
            frame: SpinMutex::new(Frame::empty(0)),
        }
    }

    pub(super) fn start(&self, generation: u64) {
        let mut frame = self.frame.lock();
        *frame = Frame::empty(generation);
        self.state.store(RpcState::Idle as u32, Ordering::Release);
    }

    /// The service has ended. The caller still gets a reply that is here.
    pub(super) fn abort(&self, generation: u64) {
        let mut frame = self.frame.lock();
        if frame.generation != generation {
            return;
        }
        frame.ended = self.state.load(Ordering::Relaxed) == RpcState::ReplyReady as u32;
        if !frame.ended {
            self.state
                .store(RpcState::Aborted as u32, Ordering::Release);
        }
    }

    pub(super) fn pending(&self) -> bool {
        self.state.load(Ordering::SeqCst) == RpcState::RequestReady as u32
    }

    pub(super) fn submit(&self, generation: u64, op: u16, data: VfsMessage) -> Result<(), i16> {
        let mut frame = self.frame.lock();
        if frame.generation != generation
            || self.state.load(Ordering::Relaxed) != RpcState::Idle as u32
        {
            return Err(STATUS_EIO);
        }
        frame.op = op;
        frame.data = Some(data);
        // The sender checks SERVICE_POLLING next. The sleeping vCPU clears
        // that flag before its final pending() check. Order both pairs so
        // at least one CPU observes the other CPU's store.
        self.state
            .store(RpcState::RequestReady as u32, Ordering::SeqCst);
        Ok(())
    }

    /// Hands the waiting request to `deliver`. A failed delivery leaves the request in place, so the
    /// worker gets it again at its next receive.
    pub(super) fn receive<T, E>(
        &self,
        deliver: impl FnOnce(u16, &VfsMessage) -> Result<T, E>,
    ) -> Result<Option<T>, E> {
        if !self.pending() {
            return Ok(None);
        }
        let mut frame = self.frame.lock();
        if !self.pending() || frame.discard_reply {
            return Ok(None);
        }
        let Some(data) = &frame.data else {
            return Ok(None);
        };
        let delivered = deliver(frame.op, data)?;
        frame.data = None;
        self.state
            .store(RpcState::InFlight as u32, Ordering::Release);
        Ok(Some(delivered))
    }

    /// The service advances to its next receive after a SEND without a usable
    /// reply. Such a SEND consumes the outstanding reply too.
    pub(super) fn complete(&self, reply: Option<(u16, VfsMessage)>) -> bool {
        let mut frame = self.frame.lock();
        if core::mem::take(&mut frame.discard_reply) {
            return false;
        }
        if self.state.load(Ordering::Relaxed) != RpcState::InFlight as u32 {
            return false;
        }
        frame.data = reply.and_then(|(op, data)| (op == frame.op).then_some(data));
        self.state
            .store(RpcState::ReplyReady as u32, Ordering::Release);
        frame.data.is_some()
    }

    /// A published reply wins a concurrent timeout. A stopped session stays
    /// aborted until a new storage VM starts.
    pub(super) fn poll(&self, generation: u64, expired: bool) -> Option<Result<VfsMessage, i16>> {
        let state = self.state.load(Ordering::Acquire);
        if !expired
            && (state == RpcState::RequestReady as u32 || state == RpcState::InFlight as u32)
        {
            return None;
        }
        let mut frame = self.frame.lock();
        let state = self.state.load(Ordering::Relaxed);
        if frame.generation != generation || state == RpcState::Aborted as u32 {
            return Some(Err(STATUS_EIO));
        }
        let result = if state == RpcState::ReplyReady as u32 {
            frame.data.take().ok_or(STATUS_EIO)
        } else {
            if state == RpcState::InFlight as u32 {
                frame.discard_reply = true;
            }
            frame.data = None;
            Err(STATUS_EIO)
        };
        let next = if frame.ended { RpcState::Aborted } else { RpcState::Idle };
        self.state.store(next as u32, Ordering::Release);
        Some(result)
    }
}

impl StorageMailboxOps for RpcMailbox {
    fn submit(&self, generation: u64, op: u16, data: VfsMessage) -> Result<(), i16> {
        RpcMailbox::submit(self, generation, op, data)
    }

    fn poll(&self, generation: u64, expired: bool) -> Option<Result<VfsMessage, i16>> {
        RpcMailbox::poll(self, generation, expired)
    }
}
