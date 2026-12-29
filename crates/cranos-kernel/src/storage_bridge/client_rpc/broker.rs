use cranos_runtime::storage_rpc::{RpcTicket, StorageRpcBroker, VfsMessage};

use super::super::{Service, service_with};

pub(crate) const VFS2_RPC_TIMEOUT_NS: u64 = 15_000_000_000;

impl Service {
    pub(crate) fn pump(&self) {
        while self.serve_disks() {}
        let need_wake = self.broker.lock().advance(self.time(), &self.rpc);
        if need_wake {
            self.wake();
        }
        self.open_volumes();
    }

    // The time for the limits of the requests, see `PausedClock`.
    pub(in crate::storage_bridge) fn time(&self) -> u64 {
        self.clock.time(crate::cpu::now_nanos())
    }

    pub(in crate::storage_bridge) fn time_limit(&self) -> u64 {
        self.time().saturating_add(VFS2_RPC_TIMEOUT_NS)
    }

    pub(in crate::storage_bridge) fn enqueue(
        &self,
        generation: u64,
        op: u16,
        request: VfsMessage,
        deadline_ns: u64,
    ) -> Result<RpcTicket, i16> {
        let sent = self.put(
            &mut self.broker.lock(),
            generation,
            op,
            request,
            deadline_ns,
        );
        self.wake_for(sent)
    }

    pub(super) fn put(
        &self,
        broker: &mut StorageRpcBroker,
        generation: u64,
        op: u16,
        request: VfsMessage,
        deadline_ns: u64,
    ) -> Result<(RpcTicket, bool), i16> {
        let ticket = broker.enqueue(generation, op, request, deadline_ns)?;
        Ok((ticket, broker.advance(self.time(), &self.rpc)))
    }

    pub(super) fn wake_for(&self, sent: Result<(RpcTicket, bool), i16>) -> Result<RpcTicket, i16> {
        let (ticket, need_wake) = sent?;
        if need_wake {
            self.wake();
        }
        Ok(ticket)
    }
}

pub(crate) fn leave_message(generation: u64, op: u16, request: VfsMessage) -> bool {
    let Some(service) = service_with(generation) else {
        return false;
    };
    let now = service.time();
    let (sent, need_wake) = {
        let mut broker = service.broker.lock();
        let ticket = broker.enqueue(
            generation,
            op,
            request,
            now.saturating_add(VFS2_RPC_TIMEOUT_NS),
        );
        if let Ok(ticket) = ticket {
            broker.leave(ticket);
        }
        (ticket.is_ok(), broker.advance(now, &service.rpc))
    };
    if need_wake {
        service.wake();
    }
    sent
}
