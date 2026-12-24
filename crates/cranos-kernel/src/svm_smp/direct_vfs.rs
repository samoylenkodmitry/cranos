//! A file request on the processor of the guest.
//!
//! The desktop core can need more than 100 ms for one turn. The storage service answers after 0.05 to
//! 0.3 ms. So the processor of the guest sends its request to the service itself and waits for a short
//! time. The desktop core continues with a request that needs longer.
//!
//! This code uses no disk and calls no function that does. Only the desktop core does that.

use core::cell::Cell;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::storage_rpc::{DirectEnd, DirectWait, PooledVfsReq, STATUS_NOT_SENT};

use super::{BspPendingVfs, SMP_VFS_PENDING, SmpShared, pool, wake_vcpu_mask};
use crate::cpu::now_nanos;
use crate::storage_bridge::{disks_have_work, try_take_reply};
use crate::svm::{DecodedVfsHypercall, decode_vfs_ro_hypercall, write_vfs_ro_reply};
use crate::vfs_ro::{VfsReply, VfsRpcDispatch, prepare_rpc_v2};

pub(super) enum Direct {
    /// The result of the hypercall.
    Done(u64),
    /// The desktop core has the request now.
    Desktop,
    /// The guest ends.
    Ended,
}

static ENDS: [AtomicU64; DirectEnd::COUNT] = [const { AtomicU64::new(0) }; DirectEnd::COUNT];

/// How many file requests ended in which way since the start of CranOS.
pub(crate) fn counts_json() -> alloc::string::String {
    let mut out = alloc::string::String::from("{");
    for (name, count) in DirectEnd::NAMES.iter().zip(&ENDS) {
        let comma = if out.len() > 1 { "," } else { "" };
        out.push_str(&alloc::format!("{comma}\"{name}\":{}", count.load(Ordering::Relaxed)));
    }
    out.push('}');
    out
}

/// Works on the request that `PooledVfsChannel::submit_direct` took.
///
/// # Safety
/// `req` comes from the hypercall of the guest `shared` on this core.
pub(super) unsafe fn run(slot: usize, ap: usize, shared: &SmpShared<'_>, req: PooledVfsReq) -> Direct {
    let mut wait = DirectWait::new(now_nanos());
    let mut end = DirectEnd::Late;
    let sent_ticket = Cell::new(None);
    let mut go_on = || {
        let stopped = shared.is_stopping_or_frozen() || pool::is_worker_draining_fast(ap);
        let core_needed = pool::needs_worker(unsafe { core::arch::x86_64::_rdtsc() });
        let disk_needed = disks_have_work(sent_ticket.get());
        match wait.end(now_nanos(), stopped, core_needed, disk_needed) {
            Some(reason) => {
                end = reason;
                false
            }
            None => true,
        }
    };
    let decoded =
        unsafe { decode_vfs_ro_hypercall(req.binding, &shared.mem, req.cr3, req.gva, req.len) };
    let Some(DecodedVfsHypercall { max_payload, reply_magic, decoded }) = decoded else {
        return finish(slot, shared, u64::MAX);
    };
    let answer = |magic: u32, reply: &VfsReply| {
        let ret = unsafe { write_vfs_ro_reply(&shared.mem, req.cr3, req.gva, max_payload, magic, reply) };
        finish(slot, shared, ret.unwrap_or(u64::MAX))
    };
    let (out_magic, request) = match decoded {
        Ok(decoded) => decoded,
        Err(status) => return answer(reply_magic, &VfsReply::error(0, status)),
    };
    let forward = match prepare_rpc_v2(req.binding, request, max_payload) {
        VfsRpcDispatch::Immediate(reply) => return answer(out_magic, &reply),
        VfsRpcDispatch::Local(_) | VfsRpcDispatch::Later { .. } => return give_back(slot, shared, DirectEnd::Local),
        VfsRpcDispatch::StorageService(forward) => forward,
    };
    let op = forward.opcode();
    let (ticket, pending_reply) = match forward.submit_while(req.binding, Some(&mut go_on)) {
        None => return give_back(slot, shared, DirectEnd::Locked),
        Some(Err(STATUS_NOT_SENT)) => return give_back(slot, shared, DirectEnd::Local),
        Some(Err(status)) => return answer(out_magic, &VfsReply::error(op, status)),
        Some(Ok(sent)) => sent,
    };
    sent_ticket.set(Some(ticket));
    // The end of this value cancels a request without an answer.
    let mut open = BspPendingVfs {
        req,
        max_payload,
        out_magic,
        ticket,
        pending_reply,
        completed: false,
    };
    loop {
        if let Some(result) = try_take_reply(ticket) {
            open.completed = true;
            if result == Err(STATUS_NOT_SENT) {
                open.pending_reply.not_sent();
                return give_back(slot, shared, DirectEnd::Local);
            }
            return answer(out_magic, &open.pending_reply.finish(result));
        }
        if !go_on() {
            break;
        }
        // Leave the lock and the memory bus to the other cores.
        for _ in 0..32 {
            core::hint::spin_loop();
        }
    }
    count(end);
    let mut channel = shared.pooled_vfs.lock();
    if !channel.hand_over() {
        return Direct::Ended;
    }
    // The desktop core stores this flag under the same lock.
    *shared.handed_vfs.lock() = Some(open);
    SMP_VFS_PENDING[slot].store(true, Ordering::Release);
    Direct::Desktop
}

fn count(end: DirectEnd) {
    ENDS[end as usize].fetch_add(1, Ordering::Relaxed);
}

fn finish(slot: usize, shared: &SmpShared<'_>, ret: u64) -> Direct {
    let Some(waiters) = shared.pooled_vfs.lock().finish_direct() else {
        return Direct::Ended;
    };
    count(DirectEnd::Answered);
    wake_vcpu_mask(slot, waiters);
    Direct::Done(ret)
}

/// Nobody sent the request yet. The desktop core does it from the start.
fn give_back(slot: usize, shared: &SmpShared<'_>, end: DirectEnd) -> Direct {
    count(end);
    let mut channel = shared.pooled_vfs.lock();
    if !channel.give_back() {
        return Direct::Ended;
    }
    SMP_VFS_PENDING[slot].store(true, Ordering::Release);
    Direct::Desktop
}
