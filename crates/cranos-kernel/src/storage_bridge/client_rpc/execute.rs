use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::storage_rpc::{RpcTicket, VfsMessage};
use cranos_runtime::vfs_bridge::{OP_READ, OP_READDIR, OP_STAT, OP_STATFS};

use super::super::{Question, STATUS_EIO, service_for};
use super::submit::{cancel_vfs2_rpc, poll_vfs2_rpc, submit_vfs2_rpc};

struct PendingRpcTicket {
    ticket: RpcTicket,
    completed: bool,
}

impl Drop for PendingRpcTicket {
    fn drop(&mut self) {
        if !self.completed {
            cancel_vfs2_rpc(self.ticket);
        }
    }
}

/// Asynchronous version of [`execute_vfs2_rpc`] that yields on BSP between polls so concurrent
/// pooled guests and desktop ticks continue making progress on small core counts.
#[allow(clippy::too_many_arguments)]
pub async fn execute_vfs2_rpc_async(
    vol_name: &str,
    require_rw: bool,
    op: u16,
    arg0: u64,
    arg1: u32,
    aux0: u32,
    aux1: u32,
    payload: Vec<u8>,
) -> Result<VfsMessage, i16> {
    wait_for_rpc_async(submit_vfs2_rpc(
        vol_name, require_rw, op, arg0, arg1, aux0, aux1, payload,
    )?)
    .await
}

/// Lets the desktop run while it waits. See [`execute_vfs2_rpc_async`].
pub async fn wait_for_rpc_async(ticket: RpcTicket) -> Result<VfsMessage, i16> {
    let mut guard = PendingRpcTicket {
        ticket,
        completed: false,
    };
    loop {
        if let Some(result) = poll_vfs2_rpc(guard.ticket) {
            guard.completed = true;
            return result;
        }
        cranos_runtime::checkpoint().await;
    }
}

/// Executes one host-validated `VFS2` POSIX RPC on `storage-service`, pumping
/// the requests to the disks and the broker of the service on BSP while waiting so neither
/// cache-miss disk I/O nor concurrent non-blocking pooled callers can deadlock.
#[allow(clippy::too_many_arguments)]
pub fn execute_vfs2_rpc(
    vol_name: &str,
    require_rw: bool,
    op: u16,
    arg0: u64,
    arg1: u32,
    aux0: u32,
    aux1: u32,
    payload: Vec<u8>,
) -> Result<VfsMessage, i16> {
    let mut payload = Some(payload);
    // A reader that runs beside the desktop only reads.
    if !require_rw
        && matches!(op, OP_READ | OP_READDIR | OP_STAT | OP_STATFS)
        && let Some(reply) = crate::read_later::ask(|| Question {
            vol: vol_name.into(),
            op,
            arg0,
            arg1,
            aux0,
            aux1,
            payload: payload.take().unwrap_or_default(),
        })
    {
        return reply;
    }
    wait_for_rpc(submit_vfs2_rpc(
        vol_name,
        require_rw,
        op,
        arg0,
        arg1,
        aux0,
        aux1,
        payload.unwrap_or_default(),
    )?)
}

const STICK_WAIT_NS: u64 = 3_000_000_000;
// The desktop waits this long for a service without memory. Only the desktop can close a program.
const MEMORY_WAIT_NS: u64 = 3_000_000_000;

/// Waits on the desktop core. See [`execute_vfs2_rpc`].
pub fn wait_for_rpc(ticket: RpcTicket) -> Result<VfsMessage, i16> {
    let _wait = crate::pass_time::disk_wait();
    let mut guard = PendingRpcTicket {
        ticket,
        completed: false,
    };
    let begin = crate::cpu::now_nanos();
    let mut last_power_ns = begin;
    // The guest of a stick waits for blocks, and only the desktop core reads them from USB.
    let reads_usb = ticket.broker() != 0 && crate::core_tls::is_bsp();
    let service = service_for(ticket);
    loop {
        if let Some(result) = poll_vfs2_rpc(guard.ticket) {
            guard.completed = true;
            return result;
        }
        let now = crate::cpu::now_nanos();
        // A service that closes its volumes can use the last memory and soon goes on.
        if service
            .clock
            .stands_ns(now)
            .is_some_and(|ns| ns > MEMORY_WAIT_NS)
            && (!service.closes_volumes() || now.saturating_sub(begin) > MEMORY_WAIT_NS)
        {
            return Err(STATUS_EIO);
        }
        if reads_usb {
            let slow = &service.slow;
            if slow.load(Ordering::Acquire)
                || crate::cpu::now_nanos().saturating_sub(begin) > STICK_WAIT_NS
            {
                slow.store(true, Ordering::Release);
                return Err(STATUS_EIO);
            }
            crate::xhci::poll_transfers_only();
        }
        keep_power(&mut last_power_ns);
        core::hint::spin_loop();
    }
}

pub(super) fn keep_power(last_ns: &mut u64) {
    let now = crate::cpu::now_nanos();
    if now.saturating_sub(*last_ns) >= 250_000_000 {
        let _ = crate::power::tick(true);
        *last_ns = now;
    }
}
