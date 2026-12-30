//! One host caller at a time shares the VFS2 buffer with one storage worker.
//! All state changes hold the frame lock. Pollers can check the atomic state
//! without taking that lock on every spin or every idle guest hypercall.

use crate::sync::SpinMutex;
use core::sync::atomic::{AtomicU32, Ordering};
use cranos_runtime::kernel_queues_rpc_svc_hotpath::{
    RPC_STATE_ABORTED, RPC_STATE_IDLE, RPC_STATE_IN_FLIGHT, RPC_STATE_REPLY_READY,
    RPC_STATE_REQUEST_READY, rpc_abort_preserves_reply, rpc_can_submit, rpc_next_state_after_poll,
    rpc_poll_should_wait,
};
use cranos_runtime::storage_rpc::{HungRequests, StorageMailboxOps, VfsMessage};
use cranos_runtime::vfs_bridge::STATUS_EIO;

struct Frame {
    generation: u64,
    op: u16,
    data: Option<VfsMessage>,
    // VFS2 has no request ID. After a timeout the worker still owes one
    // SEND for its last RECV. No later RECV may overtake that reply.
    discard_reply: bool,
    ended: bool,
    // They stay for the next services.
    hung: HungRequests,
}

impl Frame {
    const fn empty(generation: u64) -> Self {
        Self {
            generation,
            op: 0,
            data: None,
            discard_reply: false,
            ended: false,
            hung: HungRequests::new(),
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
            state: AtomicU32::new(RPC_STATE_ABORTED),
            frame: SpinMutex::new(Frame::empty(0)),
        }
    }

    pub(super) fn start(&self, generation: u64) {
        let mut frame = self.frame.lock();
        let hung = core::mem::take(&mut frame.hung);
        *frame = Frame {
            hung,
            ..Frame::empty(generation)
        };
        self.state.store(RPC_STATE_IDLE, Ordering::Release);
    }

    /// The request that the service took last hangs. No later service gets it. Returns false when it
    /// names no file.
    pub(super) fn hangs(&self) -> bool {
        self.frame.lock().hung.hangs()
    }

    pub(super) fn forget_hung(&self) {
        self.frame.lock().hung.forget();
    }

    pub(super) fn abort(&self, generation: u64) {
        let mut frame = self.frame.lock();
        if frame.generation != generation {
            return;
        }
        frame.ended = rpc_abort_preserves_reply(self.state.load(Ordering::Relaxed));
        if !frame.ended {
            self.state.store(RPC_STATE_ABORTED, Ordering::Release);
        }
    }

    pub(super) fn pending(&self) -> bool {
        self.state.load(Ordering::SeqCst) == RPC_STATE_REQUEST_READY
    }

    pub(super) fn submit(&self, generation: u64, op: u16, data: VfsMessage) -> Result<(), i16> {
        let mut frame = self.frame.lock();
        if !rpc_can_submit(
            frame.generation,
            generation,
            self.state.load(Ordering::Relaxed),
        ) {
            return Err(STATUS_EIO);
        }
        frame.op = op;
        if frame.hung.refuses(op, &data) {
            let mut payload = data.payload;
            payload.clear();
            frame.data = Some(VfsMessage {
                status: STATUS_EIO,
                arg0: 0,
                arg1: 0,
                aux0: 0,
                aux1: 0,
                payload,
            });
            self.state.store(RPC_STATE_REPLY_READY, Ordering::Release);
            return Ok(());
        }
        frame.data = Some(data);
        // The sender checks SERVICE_POLLING next. The sleeping vCPU clears
        // that flag before its final pending() check. Order both pairs so
        // at least one CPU observes the other CPU's store.
        self.state.store(RPC_STATE_REQUEST_READY, Ordering::SeqCst);
        Ok(())
    }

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
        let frame = &mut *frame;
        let Some(data) = &frame.data else {
            return Ok(None);
        };
        let delivered = deliver(frame.op, data)?;
        frame.hung.runs(frame.op, data);
        frame.data = None;
        self.state.store(RPC_STATE_IN_FLIGHT, Ordering::Release);
        Ok(Some(delivered))
    }

    pub(super) fn complete(&self, reply: Option<(u16, VfsMessage)>) -> bool {
        let mut frame = self.frame.lock();
        if core::mem::take(&mut frame.discard_reply) {
            return false;
        }
        if self.state.load(Ordering::Relaxed) != RPC_STATE_IN_FLIGHT {
            return false;
        }
        frame.data = reply.and_then(|(op, data)| (op == frame.op).then_some(data));
        self.state.store(RPC_STATE_REPLY_READY, Ordering::Release);
        frame.data.is_some()
    }

    pub(super) fn poll(&self, generation: u64, expired: bool) -> Option<Result<VfsMessage, i16>> {
        let state = self.state.load(Ordering::Acquire);
        if rpc_poll_should_wait(state, expired) {
            return None;
        }
        let mut frame = self.frame.lock();
        let state = self.state.load(Ordering::Relaxed);
        if frame.generation != generation || state == RPC_STATE_ABORTED {
            return Some(Err(STATUS_EIO));
        }
        let result = if state == RPC_STATE_REPLY_READY {
            frame.data.take().ok_or(STATUS_EIO)
        } else {
            if state == RPC_STATE_IN_FLIGHT {
                frame.discard_reply = true;
            }
            frame.data = None;
            Err(STATUS_EIO)
        };
        let next = rpc_next_state_after_poll(frame.ended);
        self.state.store(next, Ordering::Release);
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
