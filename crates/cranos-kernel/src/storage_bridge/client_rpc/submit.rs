use alloc::vec::Vec;

use cranos_runtime::storage_rpc::{RpcTicket, VfsMessage};
use cranos_runtime::vfs_bridge::STATUS_OK;

use super::super::{
    SERVICES, STATUS_EIO, STATUS_EROFS, STATUS_NOT_SENT, active_service_vol, main_service,
    service_for, service_with,
};

/// Enqueues one host-validated `VFS2` POSIX RPC on the single-owner storage broker without blocking
/// BSP or holding any spinlock across yields.
#[allow(clippy::too_many_arguments)]
pub fn submit_vfs2_rpc(
    vol_name: &str,
    require_rw: bool,
    op: u16,
    arg0: u64,
    arg1: u32,
    aux0: u32,
    aux1: u32,
    payload: Vec<u8>,
) -> Result<RpcTicket, i16> {
    let request = VfsMessage {
        status: STATUS_OK,
        arg0,
        arg1,
        aux0,
        aux1,
        payload,
    };
    submit_message(vol_name, require_rw, op, request)
}

/// Like [`submit_vfs2_rpc`]. The status of a request names the guest behind it, see
/// [`cranos_runtime::home_mark::origin`]. An older service ignores it.
pub fn submit_message(
    vol_name: &str,
    require_rw: bool,
    op: u16,
    request: VfsMessage,
) -> Result<RpcTicket, i16> {
    submit_while(vol_name, require_rw, op, request, None).unwrap_or(Err(STATUS_EIO))
}

/// Like [`submit_message`]. The processor of a guest gives `go_on`, because another core can hold the
/// broker. Returns `None` without a request when `go_on` ends the wait.
pub fn submit_while(
    vol_name: &str,
    require_rw: bool,
    op: u16,
    request: VfsMessage,
    go_on: Option<&mut dyn FnMut() -> bool>,
) -> Option<Result<RpcTicket, i16>> {
    let generation = match generation_for(vol_name, require_rw) {
        Ok(generation) => generation,
        Err(status) => return Some(Err(status)),
    };
    let Some(service) = service_with(generation) else {
        return Some(Err(STATUS_EIO));
    };
    let mut broker = match go_on {
        None => service.broker.lock(),
        Some(go_on) => loop {
            if let Some(broker) = service.broker.try_lock() {
                break broker;
            }
            if !go_on() {
                return None;
            }
            core::hint::spin_loop();
        },
    };
    let deadline_ns = service.time_limit();
    // An eject on the desktop core closes the volume first and sends its request after that. This looks
    // at the volume again under the lock of the broker, so no request of a guest comes behind the eject.
    let sent = match generation_for(vol_name, require_rw) {
        Ok(now) if now == generation => {
            service.put(&mut broker, generation, op, request, deadline_ns)
        }
        Ok(_) => Err(STATUS_EIO),
        Err(status) => Err(status),
    };
    drop(broker);
    Some(service.wake_for(sent))
}

fn generation_for(vol_name: &str, require_rw: bool) -> Result<u64, i16> {
    let (generation, rw) = active_service_vol(vol_name).ok_or(STATUS_EIO)?;
    if require_rw && !rw {
        return Err(STATUS_EROFS);
    }
    if require_rw {
        crate::disk_space::written();
    }
    Ok(generation)
}

/// Returns true when the service of this request waits for a disk. Only the desktop core reads it.
/// Without a ticket this is the service with the disks in the computer.
pub fn disks_have_work(ticket: Option<RpcTicket>) -> bool {
    ticket
        .map_or(main_service(), service_for)
        .disks
        .has_pending()
}

/// Looks for the answer to `ticket` from the processor of a guest. Unlike [`poll_guest_rpc`] it waits
/// for no lock and does nothing for the disks of the service, because only the desktop core uses them.
pub fn try_take_reply(ticket: RpcTicket) -> Option<Result<VfsMessage, i16>> {
    let service = service_for(ticket);
    let mut broker = service.broker.try_lock()?;
    let need_wake = broker.advance(service.time(), &service.rpc);
    let reply = broker.take_completed(ticket);
    drop(broker);
    if need_wake {
        service.wake();
    }
    reply
}

/// Advances the service of the request, returning `Some(result)` once `ticket` resolves.
pub fn poll_vfs2_rpc(ticket: RpcTicket) -> Option<Result<VfsMessage, i16>> {
    let sent = |status| {
        if status == STATUS_NOT_SENT {
            STATUS_EIO
        } else {
            status
        }
    };
    poll_guest_rpc(ticket).map(|result| result.map_err(sent))
}

/// Like [`poll_vfs2_rpc`] for the request of a guest, which can go to the next service after
/// [`STATUS_NOT_SENT`].
pub fn poll_guest_rpc(ticket: RpcTicket) -> Option<Result<VfsMessage, i16>> {
    let service = service_for(ticket);
    service.pump();
    service.broker.lock().take_completed(ticket)
}

/// Cancels a pending or completed non-blocking storage RPC ticket without corrupting the mailbox.
pub fn cancel_vfs2_rpc(ticket: RpcTicket) {
    service_for(ticket).broker.lock().cancel(ticket);
}

/// The service gets the request and nobody waits for the reply.
pub fn leave_rpc(ticket: RpcTicket) {
    service_for(ticket).broker.lock().leave(ticket);
}

/// Sends the next request when nobody waits for one.
pub fn pump_left_rpcs() {
    for service in &SERVICES {
        let opens = service.opening.lock().is_some();
        if opens || service.broker.lock().has_pending() {
            service.pump();
        }
    }
}
