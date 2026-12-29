use core::sync::atomic::Ordering;

use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::storage_rpc::{PooledVfsReq, PooledVfsSubmit};

use crate::storage_bridge::Service;
use crate::svm::Window;
use crate::svm_smp::channels::ProxyRequest;
use crate::svm_smp::direct_vfs;
use crate::svm_smp::pool;
use crate::svm_smp::slots::SERVICE_WAIT_US;
use crate::svm_smp::vcpu::VcpuSliceResult;
use crate::svm_smp::vcpu_loop::slice::SliceCtx;

use super::dispatch::VmmcallOutcome;

impl SliceCtx<'_, '_> {
    pub(super) fn wait_for_storage_news(&self, service: &Service, read_tsc: impl Fn() -> u64) {
        let shared = self.shared;
        let notify = self.notify;
        // The next request often follows at once.
        let limit = SERVICE_WAIT_US * (shared.tsc_hz / 1_000_000).max(1);
        let began = read_tsc();
        service.set_polling(true);
        loop {
            let at = read_tsc();
            if service.has_news()
                || at.wrapping_sub(began) >= limit
                || shared.is_stopping_or_frozen()
                || notify.has_any_irr()
                || self.vlapic.timer_due(at)
                || shared.vcpu0_dev_irq_hint.load(Ordering::Acquire)
                || shared.has_free_blk_reply()
                || self
                    .pool_ap_idx
                    .is_some_and(|ap| pool::needs_worker(at) || pool::is_worker_draining_fast(ap))
            {
                break;
            }
            core::hint::spin_loop();
        }
        service.set_polling(false);
    }

    pub(super) fn handle_vfs_ro_vmmcall(
        &mut self,
        cr3: u64,
        next_pc: u64,
        run_direct: impl FnOnce(usize, usize, PooledVfsReq) -> direct_vfs::Direct,
    ) -> VmmcallOutcome {
        let shared = self.shared;
        let vcpu_id = self.vcpu_id;
        if let Some(ap_idx) = self.pool_ap_idx
            && let Some(slot_idx) = shared.pooled_slot
        {
            let Some(Window::Application(id, ..)) = shared.window else {
                return VmmcallOutcome::Reply(u64::MAX);
            };
            let req = PooledVfsReq {
                vcpu_id,
                binding: id,
                cr3,
                gva: self.regs.rbx,
                len: self.regs.rcx as usize,
                next_rip: next_pc,
            };
            let submit = shared.pooled_vfs.lock().submit_direct(req);
            match submit {
                PooledVfsSubmit::SubmittedYield => match run_direct(slot_idx, ap_idx, req) {
                    direct_vfs::Direct::Done(ret) => VmmcallOutcome::Reply(ret),
                    direct_vfs::Direct::Desktop => {
                        self.waiting_pooled_vfs = true;
                        shared.start.sleeps(vcpu_id, || true, crate::cpu::now_nanos);
                        crate::smp::wake_bsp();
                        VmmcallOutcome::Break(VcpuSliceResult::Halted { deadline_tsc: None })
                    }
                    direct_vfs::Direct::Ended => VmmcallOutcome::Reply(u64::MAX),
                },
                PooledVfsSubmit::BusyYield => {
                    shared.start.sleeps(vcpu_id, || true, crate::cpu::now_nanos);
                    VmmcallOutcome::Break(VcpuSliceResult::Halted { deadline_tsc: None })
                }
                PooledVfsSubmit::Aborted => VmmcallOutcome::Reply(u64::MAX),
            }
        } else {
            let val = if let Some(Window::Application(id, ..)) = shared.window {
                shared
                    .proxy
                    .call(
                        self.host_apic_id,
                        ProxyRequest::VfsRpc {
                            id,
                            mem: (&*shared.mem) as *const GuestMemTable,
                            cr3,
                            gva: self.regs.rbx,
                            len: self.regs.rcx as usize,
                        },
                        &shared.stop,
                    )
                    .unwrap_or(u64::MAX)
            } else {
                u64::MAX
            };
            VmmcallOutcome::Reply(val)
        }
    }
}
