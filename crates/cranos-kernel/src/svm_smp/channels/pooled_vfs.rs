use core::sync::atomic::Ordering;

use cranos_runtime::storage_rpc::{PooledVfsReq, RpcTicket, STATUS_NOT_SENT};

use crate::svm::{DecodedVfsHypercall, decode_vfs_ro_hypercall, write_vfs_ro_reply};
use crate::svm_smp::pool;
use crate::svm_smp::shared::SmpShared;
use crate::svm_smp::slots::SMP_VFS_PENDING;

pub(in crate::svm_smp) struct BspPendingVfs {
    pub(in crate::svm_smp) req: PooledVfsReq,
    pub(in crate::svm_smp) max_payload: usize,
    pub(in crate::svm_smp) out_magic: u32,
    pub(in crate::svm_smp) ticket: RpcTicket,
    pub(in crate::svm_smp) pending_reply: crate::vfs_ro::PendingStorageReply,
    pub(in crate::svm_smp) completed: bool,
}

impl Drop for BspPendingVfs {
    fn drop(&mut self) {
        if !self.completed {
            crate::storage_bridge::cancel_vfs2_rpc(self.ticket);
        }
    }
}

fn finish_pooled_vfs(slot_idx: usize, shared: &SmpShared<'_>, vcpu_id: u8, ret: u64) {
    let wake = {
        let mut ch = shared.pooled_vfs.lock();
        let wake = ch.complete(vcpu_id, ret);
        SMP_VFS_PENDING[slot_idx].store(ch.needs_bsp_poll(), Ordering::Release);
        wake
    };
    if wake {
        let _ = pool::wake_vm_vcpu(slot_idx, vcpu_id as usize);
    }
}

pub(in crate::svm_smp) fn poll_pooled_vfs(
    slot_idx: usize,
    shared: &SmpShared<'_>,
    pending: &mut Option<BspPendingVfs>,
) -> bool {
    let mut progressed = false;

    if pending.is_none() {
        *pending = shared.handed_vfs.lock().take();
    }
    if pending.is_none() {
        let submitted = shared.pooled_vfs.lock().take_submitted();
        if let Some(req) = submitted {
            progressed = true;
            let Some(DecodedVfsHypercall {
                max_payload,
                reply_magic,
                decoded,
            }) = (unsafe {
                decode_vfs_ro_hypercall(req.binding, &shared.mem, req.cr3, req.gva, req.len)
            })
            else {
                finish_pooled_vfs(slot_idx, shared, req.vcpu_id, u64::MAX);
                return true;
            };
            match decoded {
                Err(status) => {
                    let reply = crate::vfs_ro::VfsReply {
                        op: 0,
                        status,
                        arg0: 0,
                        arg1: 0,
                        aux0: 0,
                        aux1: 0,
                        payload: Vec::new(),
                    };
                    let ret = unsafe {
                        write_vfs_ro_reply(
                            &shared.mem,
                            req.cr3,
                            req.gva,
                            max_payload,
                            reply_magic,
                            &reply,
                        )
                    }
                    .unwrap_or(u64::MAX);
                    finish_pooled_vfs(slot_idx, shared, req.vcpu_id, ret);
                    return true;
                }
                Ok((out_magic, vfs_req)) => {
                    let dispatch = crate::vfs_ro::prepare_rpc_v2(req.binding, vfs_req, max_payload);
                    match dispatch.run_local() {
                        crate::vfs_ro::DesktopDispatch::Reply(reply) => {
                            let ret = unsafe {
                                write_vfs_ro_reply(
                                    &shared.mem,
                                    req.cr3,
                                    req.gva,
                                    max_payload,
                                    out_magic,
                                    &reply,
                                )
                            }
                            .unwrap_or(u64::MAX);
                            finish_pooled_vfs(slot_idx, shared, req.vcpu_id, ret);
                            return true;
                        }
                        crate::vfs_ro::DesktopDispatch::Later { .. } => {
                            shared.pooled_vfs.lock().put_back(req);
                            return false;
                        }
                        crate::vfs_ro::DesktopDispatch::StorageService(fwd) => {
                            let op = fwd.opcode();
                            match fwd.submit(req.binding) {
                                Ok((ticket, pending_reply)) => {
                                    *pending = Some(BspPendingVfs {
                                        req,
                                        max_payload,
                                        out_magic,
                                        ticket,
                                        pending_reply,
                                        completed: false,
                                    });
                                }
                                Err(STATUS_NOT_SENT) => {
                                    shared.pooled_vfs.lock().put_back(req);
                                    return false;
                                }
                                Err(status) => {
                                    let reply = crate::vfs_ro::VfsReply {
                                        op,
                                        status,
                                        arg0: 0,
                                        arg1: 0,
                                        aux0: 0,
                                        aux1: 0,
                                        payload: Vec::new(),
                                    };
                                    let ret = unsafe {
                                        write_vfs_ro_reply(
                                            &shared.mem,
                                            req.cr3,
                                            req.gva,
                                            max_payload,
                                            out_magic,
                                            &reply,
                                        )
                                    }
                                    .unwrap_or(u64::MAX);
                                    finish_pooled_vfs(slot_idx, shared, req.vcpu_id, ret);
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if let Some(cur) = pending.as_mut()
        && let Some(res) = crate::storage_bridge::poll_guest_rpc(cur.ticket)
    {
        cur.completed = true;
        let mut cur = pending.take().expect("pending checked");
        if res == Err(STATUS_NOT_SENT) {
            shared.pooled_vfs.lock().put_back(cur.req);
            cur.pending_reply.not_sent();
            return progressed;
        }
        if cur.pending_reply.asks_again(&res) {
            shared.pooled_vfs.lock().put_back(cur.req);
            return true;
        }
        let reply = cur.pending_reply.finish(res);
        let ret = unsafe {
            write_vfs_ro_reply(
                &shared.mem,
                cur.req.cr3,
                cur.req.gva,
                cur.max_payload,
                cur.out_magic,
                &reply,
            )
        }
        .unwrap_or(u64::MAX);
        finish_pooled_vfs(slot_idx, shared, cur.req.vcpu_id, ret);
        progressed = true;
    }

    progressed
}
