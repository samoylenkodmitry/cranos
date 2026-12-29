use core::sync::atomic::Ordering;

use cranos_runtime::start_record::Part;
use cranos_runtime::vlapic::HaltPollState;

use super::super::super::pool;
use super::super::super::slots::{ExitStat, SmpSlot, has_disk_request};
use super::super::super::vcpu::{ApHostTimer, ApTimerFlags, VcpuSliceResult};
use super::context::{LoopAction, SliceCtx};

pub(super) struct PollFlags {
    pub(super) venus_app_slot: Option<usize>,
    pub(super) is_service_vcpu0: bool,
    pub(super) has_storage_vcpu0: bool,
}

impl SliceCtx<'_, '_> {
    pub(super) fn can_wake(&self, ts: u64) -> bool {
        self.notify.has_any_irr()
            || self.vlapic.timer_due(ts)
            || self.shared.npt_gen.newest() != self.local_npt_gen
            || (self.vcpu_id == 0
                && (((self.shared.direct_gpu || self.shared.gpu_service_ctrl)
                    && crate::idt::has_gpu_msi_pending())
                    || self.shared.vcpu0_dev_irq_hint.load(Ordering::Acquire)
                    || self.shared.has_free_blk_reply()
                    || (self.shared.gpu_service_ctrl
                        && (crate::gpu_bridge::is_service_stopping()
                            || crate::gpu_bridge::service_vcpu0_needs_wake()))
                    || self
                        .shared
                        .storage_service
                        .is_some_and(|service| service.is_stopping() || service.keeps_awake())
                    || self
                        .shared
                        .venus_grant
                        .is_some_and(crate::gpu_bridge::has_guest_work_for_grant)))
    }

    pub(super) fn halted_pool_result(&self, now: u64, need_1ms_poll: bool) -> VcpuSliceResult {
        let cycles_1ms = (self.shared.tsc_hz / 1000).max(1);
        let deadline_tsc = match (self.vlapic.next_timer_deadline(), need_1ms_poll) {
            (Some(d), true) => Some(d.min(now.saturating_add(cycles_1ms))),
            (None, true) => Some(now.saturating_add(cycles_1ms)),
            (d, false) => d,
        };
        VcpuSliceResult::Halted { deadline_tsc }
    }

    pub(super) fn should_yield_pooled_halt(&self, now: u64) -> bool {
        self.pool_ap_idx
            .is_some_and(|ap| pool::needs_worker(now) || pool::is_worker_draining_fast(ap))
    }

    pub(super) fn pre_poll_halt(
        &mut self,
        check_now: u64,
        need_1ms_poll: bool,
    ) -> Option<LoopAction> {
        if self.shared.stop.load(Ordering::Acquire) {
            return Some(LoopAction::Break(VcpuSliceResult::Exited));
        }
        if self.can_wake(check_now) {
            self.local_exits.inc(ExitStat::HaltWake);
            return Some(LoopAction::Continue);
        }
        self.shared.start.sleeps(
            self.vcpu_id,
            || self.shared.pooled_slot.is_some_and(has_disk_request),
            crate::cpu::now_nanos,
        );
        if self.should_yield_pooled_halt(check_now) {
            return Some(LoopAction::Break(
                self.halted_pool_result(check_now, need_1ms_poll),
            ));
        }
        None
    }

    pub(super) fn begin_halt_poll(&self) -> PollFlags {
        let venus_app_slot = match self.shared.slot {
            SmpSlot::App(i) if self.vcpu_id == 0 && self.shared.venus_grant.is_some() => Some(i),
            _ => None,
        };
        let is_service_vcpu0 = self.vcpu_id == 0 && self.shared.gpu_service_ctrl;
        let has_storage_vcpu0 = self.vcpu_id == 0 && self.shared.storage_service.is_some();
        self.notify.polling.store(true, Ordering::Release);
        if let Some(slot_i) = venus_app_slot {
            crate::gpu_bridge::set_smp_client_polling(slot_i, true);
        }
        if is_service_vcpu0 {
            crate::gpu_bridge::set_service_polling(true);
        }
        if has_storage_vcpu0 && let Some(service) = self.shared.storage_service {
            service.set_polling(true);
        }
        PollFlags {
            venus_app_slot,
            is_service_vcpu0,
            has_storage_vcpu0,
        }
    }

    pub(super) fn finish_halt_poll(
        &mut self,
        check_now: u64,
        flags: PollFlags,
        hit: bool,
        after_now: u64,
        halt_poll: &mut HaltPollState,
    ) -> bool {
        self.shared
            .start
            .part(Part::Wait, || self.shared.ns_since(check_now));
        // SeqCst barrier ensures any concurrent sender seeing `polling == true`
        // has already made its IRR bit or Venus/NVENC/service hint visible
        // before the next `can_wake` or `hlt`.
        self.notify.polling.store(false, Ordering::SeqCst);
        if let Some(slot_i) = flags.venus_app_slot {
            crate::gpu_bridge::set_smp_client_polling(slot_i, false);
        }
        if flags.is_service_vcpu0 {
            crate::gpu_bridge::set_service_polling(false);
        }
        if flags.has_storage_vcpu0
            && let Some(service) = self.shared.storage_service
        {
            service.set_polling(false);
        }
        if hit || self.shared.stop.load(Ordering::Acquire) || self.can_wake(after_now) {
            halt_poll.record_hit();
            self.local_exits.inc(ExitStat::HaltPollHit);
            return true;
        }
        halt_poll.record_miss();
        false
    }

    pub(super) fn mark_oneshot_expired(&mut self) {
        if let ApHostTimer::Oneshot {
            expired_possible, ..
        } = &mut self.host_timer
        {
            *expired_possible = true;
        }
    }

    pub(super) fn block_halted(
        &mut self,
        block_start: u64,
        host_ticks_per_ms: u32,
        need_1ms_poll: bool,
        policy_epoch: &mut u64,
    ) {
        self.enter_deep_idle(
            block_start,
            host_ticks_per_ms,
            ApTimerFlags {
                need_1ms_poll,
                halted: true,
                pooled_preempt_cap: false,
            },
            policy_epoch,
        );
    }
}
