use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use cranos_runtime::ap_service::ApBlkMailbox;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::page_change::Inside;
use cranos_runtime::storage_rpc::{PooledVfsReq, RpcTicket, STATUS_NOT_SENT};
use cranos_runtime::surface::Binding;

use super::pool;
use super::shared::SmpShared;
use super::slots::{SMP_VFS_PENDING, SmpSlot, app_slot_entry};
use crate::svm::{
    DecodedVfsHypercall, decode_vfs_ro_hypercall, handle_vfs_ro_hypercall, write_vfs_ro_reply,
};
use crate::sync::{CachePadded, SpinMutex};

#[repr(align(64))]
pub(super) struct VcpuNotify {
    pub(super) host_apic_id: AtomicU32,
    pub(super) sipi_vector: AtomicU32,
    pub(super) ldr: AtomicU32,
    pub(super) polling: AtomicBool,
    pub(super) seen_npt_gen: AtomicU64,
    pub(super) inside: Inside,
    // Keep remote-written IRQ bits on a second cache line so IPI delivery never bounces the
    // owning core's `inside` / `seen_npt_gen` VMRUN entry/exit line.
    pub(super) irr: CachePadded<[AtomicU64; 4]>,
}

impl VcpuNotify {
    pub(super) const fn new() -> Self {
        Self {
            host_apic_id: AtomicU32::new(0),
            sipi_vector: AtomicU32::new(u32::MAX),
            ldr: AtomicU32::new(0),
            polling: AtomicBool::new(false),
            seen_npt_gen: AtomicU64::new(u64::MAX),
            inside: Inside::new(),
            irr: CachePadded::new([const { AtomicU64::new(0) }; 4]),
        }
    }

    #[inline]
    pub(super) fn raise_vector_local(&self, vec: u8) {
        let idx = (vec >> 6) as usize;
        let bit = 1u64 << (vec & 63);
        self.irr[idx].fetch_or(bit, Ordering::Release);
    }

    #[inline]
    pub(super) fn raise_vector_pooled(&self, vec: u8) -> bool {
        let idx = (vec >> 6) as usize;
        let bit = 1u64 << (vec & 63);
        self.irr[idx].fetch_or(bit, Ordering::SeqCst);
        self.polling.load(Ordering::SeqCst)
    }

    #[inline]
    pub(super) fn raise_vector_remote(&self, vec: u8) -> bool {
        let idx = (vec >> 6) as usize;
        let bit = 1u64 << (vec & 63);
        self.irr[idx].fetch_or(bit, Ordering::SeqCst);
        if self.polling.load(Ordering::SeqCst) {
            return true;
        }
        crate::smp::wake_ap(self.host_apic_id.load(Ordering::Acquire));
        false
    }

    #[inline]
    pub(super) fn snapshot_irr(&self) -> [u64; 4] {
        [
            self.irr[0].load(Ordering::Acquire),
            self.irr[1].load(Ordering::Acquire),
            self.irr[2].load(Ordering::Acquire),
            self.irr[3].load(Ordering::Acquire),
        ]
    }

    #[inline]
    pub(super) fn restore_irr(&self, irr: [u64; 4]) {
        for (slot, val) in self.irr.iter().zip(irr.iter()) {
            slot.store(*val, Ordering::Release);
        }
    }

    #[inline]
    pub(super) fn snapshot_irr_if_nonempty(&self) -> Option<[u64; 4]> {
        let out = self.snapshot_irr();
        ((out[0] | out[1] | out[2] | out[3]) != 0).then_some(out)
    }

    #[inline]
    pub(super) fn clear_vector(&self, vec: u8) {
        let idx = (vec >> 6) as usize;
        let bit = 1u64 << (vec & 63);
        self.irr[idx].fetch_and(!bit, Ordering::AcqRel);
    }

    #[inline]
    pub(super) fn has_any_irr(&self) -> bool {
        (self.irr[0].load(Ordering::Acquire)
            | self.irr[1].load(Ordering::Acquire)
            | self.irr[2].load(Ordering::Acquire)
            | self.irr[3].load(Ordering::Acquire))
            != 0
    }
}

pub(super) enum ProxyRequest {
    None,
    UsbNetTransfer {
        id: Binding,
        buf: *mut u8,
        len: usize,
        send: bool,
    },
    WindowGpuXrgbPresent {
        id: Binding,
        w: u32,
        h: u32,
        buf: *mut Vec<u8>,
    },
    VfsRpc {
        id: Binding,
        mem: *const GuestMemTable,
        cr3: u64,
        gva: u64,
        len: usize,
    },
}

pub(super) struct BspVmProxy {
    app_slot_idx: Option<usize>,
    caller_lock: SpinMutex<()>,
    mailbox: ApBlkMailbox,
    caller_apic_id: AtomicU32,
    req: UnsafeCell<ProxyRequest>,
    reply_u64: UnsafeCell<u64>,
}

unsafe impl Sync for BspVmProxy {}
unsafe impl Send for BspVmProxy {}

impl BspVmProxy {
    pub(super) fn new(slot: SmpSlot) -> Self {
        Self {
            app_slot_idx: match slot {
                SmpSlot::App(i) => Some(i),
                SmpSlot::GpuService => None,
            },
            caller_lock: SpinMutex::new(()),
            mailbox: ApBlkMailbox::new(),
            caller_apic_id: AtomicU32::new(0),
            req: UnsafeCell::new(ProxyRequest::None),
            reply_u64: UnsafeCell::new(0),
        }
    }

    #[inline]
    pub(super) fn set_pending(&self, val: bool) {
        if let Some(i) = self.app_slot_idx {
            app_slot_entry(i)
                .proxy_pending
                .store(val, Ordering::Release);
        }
    }

    pub(super) fn abort(&self) {
        self.mailbox.abort();
        self.set_pending(false);
    }

    pub(super) fn call(
        &self,
        caller_apic_id: u32,
        req: ProxyRequest,
        stop: &AtomicBool,
    ) -> Option<u64> {
        let _guard = self.caller_lock.lock();
        if stop.load(Ordering::Acquire) || self.mailbox.is_aborted() {
            return None;
        }
        unsafe {
            *self.req.get() = req;
            *self.reply_u64.get() = 0;
        }
        self.caller_apic_id.store(caller_apic_id, Ordering::Release);
        if !self.mailbox.submit() {
            return None;
        }
        self.set_pending(true);
        crate::smp::wake_bsp();
        loop {
            // Once submitted, wait for BSP to either complete `service_once` or abort on
            // `DedicatedApGroupGuard::drop` so stack-owned request buffers stay alive for BSP.
            if let Some(ok) = self.mailbox.poll_result() {
                if !ok {
                    return None;
                }
                return Some(unsafe { *self.reply_u64.get() });
            }
            core::hint::spin_loop();
        }
    }

    pub(super) fn service_once(&self) -> bool {
        if !self.mailbox.has_pending() {
            self.set_pending(false);
            return false;
        }
        let req = unsafe { core::mem::replace(&mut *self.req.get(), ProxyRequest::None) };
        let mut out_val = u64::MAX;
        match req {
            ProxyRequest::None => {}
            ProxyRequest::UsbNetTransfer { id, buf, len, send } => {
                let page = unsafe { core::slice::from_raw_parts_mut(buf, len) };
                if !send && crate::net::usb::is_owner(id) && !crate::net::usb::readable(id) {
                    crate::xhci::poll_transfers_only();
                }
                let res = crate::net::usb::transfer(id, page, send).map(|n| n as u64);
                if send && matches!(res, Some(n) if n > 0) {
                    crate::xhci::pump_usb_net();
                }
                if let Some(n) = res {
                    out_val = n;
                }
            }
            ProxyRequest::WindowGpuXrgbPresent { id, w, h, buf } => {
                let pixels = unsafe { &mut *buf };
                crate::live_window::import_xrgb(id, w, h, pixels);
                crate::live_window::publish(id, w, h, pixels);
                crate::boot_trace::maybe_record_first_app_pixel(id.surface);
                out_val = 0;
            }
            ProxyRequest::VfsRpc {
                id,
                mem,
                cr3,
                gva,
                len,
            } => {
                out_val = unsafe { handle_vfs_ro_hypercall(id, &*mem, cr3, gva, len) }
                    .unwrap_or(u64::MAX);
            }
        }
        unsafe {
            *self.reply_u64.get() = out_val;
        }
        self.set_pending(false);
        let _ = self.mailbox.complete(true);
        crate::smp::wake_ap(self.caller_apic_id.load(Ordering::Acquire));
        true
    }
}

pub(super) struct BspPendingVfs {
    pub(super) req: PooledVfsReq,
    pub(super) max_payload: usize,
    pub(super) out_magic: u32,
    pub(super) ticket: RpcTicket,
    pub(super) pending_reply: crate::vfs_ro::PendingStorageReply,
    pub(super) completed: bool,
}

impl Drop for BspPendingVfs {
    fn drop(&mut self) {
        if !self.completed {
            crate::storage_bridge::cancel_vfs2_rpc(self.ticket);
        }
    }
}

pub(super) fn wake_vcpu_mask(slot_idx: usize, mut mask: u8) {
    while mask != 0 {
        let v = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let _ = pool::wake_vm_vcpu(slot_idx, v);
    }
}

pub(super) fn finish_pooled_vfs(slot_idx: usize, shared: &SmpShared<'_>, vcpu_id: u8, ret: u64) {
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

pub(super) fn poll_pooled_vfs(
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
