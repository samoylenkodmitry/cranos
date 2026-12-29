use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::start_record::{Part, Stop};
use cranos_runtime::vlapic::VirtualLapic;

use crate::storage_bridge::Service;
use crate::svm::{
    GuestRegs, HostXsaveCaps, VMEXIT_CPUID, VMEXIT_HLT, VMEXIT_INTR, VMEXIT_IOIO, VMEXIT_MSR,
    VMEXIT_NMI, VMEXIT_NPF, VMEXIT_PAUSE, VMEXIT_VMMCALL, VMEXIT_XSETBV,
};

use super::super::super::channels::VcpuNotify;
use super::super::super::pool;
use super::super::super::shared::SmpShared;
use super::super::super::slots::{LocalExitCounts, VMEXIT_VINTR};
use super::super::super::vcpu::{
    ApHostContext, ApHostTimer, ApTimerFlags, VcpuExecContext, VcpuSliceResult, sync_ap_host_timer,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::svm_smp::vcpu_loop) enum LoopAction {
    Continue,
    Break(VcpuSliceResult),
}

pub(in crate::svm_smp::vcpu_loop) struct SliceCtx<'a, 'b> {
    pub(in crate::svm_smp::vcpu_loop) v: u64,
    pub(in crate::svm_smp::vcpu_loop) vcpu_id: u8,
    pub(in crate::svm_smp::vcpu_loop) shared: &'a SmpShared<'b>,
    pub(in crate::svm_smp::vcpu_loop) notify: &'a VcpuNotify,
    pub(in crate::svm_smp::vcpu_loop) host_apic_id: u32,
    pub(in crate::svm_smp::vcpu_loop) host_xsave: Option<HostXsaveCaps>,
    pub(in crate::svm_smp::vcpu_loop) flush_by_asid: bool,
    pub(in crate::svm_smp::vcpu_loop) pool_ap_idx: Option<usize>,
    pub(in crate::svm_smp::vcpu_loop) regs: &'a mut GuestRegs,
    pub(in crate::svm_smp::vcpu_loop) vlapic: &'a mut VirtualLapic,
    pub(in crate::svm_smp::vcpu_loop) local_exits: &'a mut LocalExitCounts,
    pub(in crate::svm_smp::vcpu_loop) present_buf: &'a mut Vec<u8>,
    pub(in crate::svm_smp::vcpu_loop) guest_xcr0: u64,
    pub(in crate::svm_smp::vcpu_loop) apic_base: u64,
    pub(in crate::svm_smp::vcpu_loop) local_npt_gen: u64,
    pub(in crate::svm_smp::vcpu_loop) halted: bool,
    pub(in crate::svm_smp::vcpu_loop) waiting_pooled_vfs: bool,
    pub(in crate::svm_smp::vcpu_loop) vintr_armed: bool,
    pub(in crate::svm_smp::vcpu_loop) vmcb_clean: u32,
    pub(in crate::svm_smp::vcpu_loop) host_timer: ApHostTimer,
}

pub(super) struct Writeback {
    guest_xcr0: u64,
    apic_base: u64,
    local_npt_gen: u64,
    halted: bool,
    waiting_pooled_vfs: bool,
    vintr_armed: bool,
    vmcb_clean: u32,
    host_timer: ApHostTimer,
}

impl Writeback {
    pub(super) fn apply(self, vc: &mut VcpuExecContext, ap: &mut ApHostContext, policy_epoch: u64) {
        vc.guest_xcr0 = self.guest_xcr0;
        vc.apic_base = self.apic_base;
        vc.local_npt_gen = self.local_npt_gen;
        ap.policy_epoch = policy_epoch;
        vc.halted = self.halted;
        vc.waiting_pooled_vfs = self.waiting_pooled_vfs;
        vc.vintr_armed = self.vintr_armed;
        vc.vmcb_clean = self.vmcb_clean;
        ap.host_timer = self.host_timer;
    }
}

pub(super) struct SavedExitRegs {
    pub(super) rax: u64,
    pub(super) rip: u64,
    pub(super) cr2: u64,
    pub(super) cr3: u64,
    pub(super) cr4: u64,
}

impl SliceCtx<'_, '_> {
    pub(super) fn should_stop_service(&self) -> bool {
        if self.vcpu_id == 0
            && ((self.shared.gpu_service_ctrl && crate::gpu_bridge::is_service_stopping())
                || self
                    .shared
                    .storage_service
                    .is_some_and(Service::is_stopping))
        {
            self.shared.stop.store(true, Ordering::Release);
            self.shared.wake_all_aps();
            return true;
        }
        false
    }

    pub(super) fn finish_npt_gen_sync(&mut self, cur_gen: u64) {
        self.local_npt_gen = cur_gen;
        self.notify.seen_npt_gen.store(cur_gen, Ordering::SeqCst);
        if self.shared.has_deferred_frees.load(Ordering::SeqCst) {
            self.shared.drain_deferred_frees();
        }
    }

    pub(super) fn need_1ms_poll(&self) -> bool {
        let gpu_ctrl_needs_1ms = self.shared.has_gpu_ctrl
            && (!self.shared.gpu_service_ctrl || !crate::gpu_bridge::is_service_hypercall_active());
        self.vcpu_id == 0
            && (gpu_ctrl_needs_1ms || self.shared.vcpu0_pit_runs.load(Ordering::Acquire))
    }

    pub(super) fn sync_run_timer(&mut self, now: u64, host_ticks_per_ms: u32, need_1ms_poll: bool) {
        sync_ap_host_timer(
            self.vlapic,
            now,
            self.shared.tsc_hz,
            host_ticks_per_ms,
            ApTimerFlags {
                need_1ms_poll,
                halted: false,
                pooled_preempt_cap: self.pool_ap_idx.is_some(),
            },
            &mut self.host_timer,
        );
    }

    pub(super) fn enter_deep_idle(
        &mut self,
        idle_now: u64,
        host_ticks_per_ms: u32,
        flags: ApTimerFlags,
        policy_epoch: &mut u64,
    ) {
        sync_ap_host_timer(
            self.vlapic,
            idle_now,
            self.shared.tsc_hz,
            host_ticks_per_ms,
            flags,
            &mut self.host_timer,
        );
        crate::smp::enter_deep_idle_sti();
        crate::power::sync_current_core_policy(policy_epoch);
        if let ApHostTimer::Oneshot {
            expired_possible, ..
        } = &mut self.host_timer
        {
            *expired_possible = true;
        }
    }

    pub(super) fn should_preempt(
        &self,
        now: u64,
        eventinj_pending: bool,
        preempt_start: &mut u64,
        preempt_cycles: u64,
    ) -> bool {
        let Some(ap_idx) = self.pool_ap_idx else {
            return false;
        };
        if (!eventinj_pending && self.shared.snapshot_freeze.load(Ordering::Acquire))
            || pool::is_worker_draining_fast(ap_idx)
        {
            return true;
        }
        if now.wrapping_sub(*preempt_start) >= preempt_cycles {
            if pool::needs_worker(now) {
                return true;
            }
            *preempt_start = now;
        }
        false
    }

    pub(super) fn tick_slice_power(
        &mut self,
        now: u64,
        slice_start: &mut u64,
        slice_cycles: u64,
        policy_epoch: &mut u64,
    ) {
        if now.wrapping_sub(*slice_start) < slice_cycles {
            return;
        }
        crate::power::sync_current_core_policy(policy_epoch);
        if !self.halted
            && (!self.shared.gpu_service_ctrl || crate::gpu_bridge::has_active_clients())
        {
            crate::power::note_guest_activity(
                self.shared.direct_gpu
                    || (self.shared.gpu_service_ctrl && crate::gpu_bridge::has_active_clients())
                    || self.shared.venus_grant.is_some(),
            );
        }
        self.shared.exit_stats().flush_from(self.local_exits);
        *slice_start = now;
    }

    pub(super) fn note_vmrun_exit(&self, entered: u64, left: u64, pages_changed: bool) {
        self.shared
            .start
            .part(Part::Inside, || self.shared.ns_between(entered, left));
        self.notify.inside.leave();
        if pages_changed && self.shared.has_deferred_frees.load(Ordering::SeqCst) {
            self.shared.drain_deferred_frees();
        }
    }

    pub(super) fn classify_stop(&self, exit_code: u64, exit_info2: u64) -> Option<Stop> {
        if self.shared.start.is_over() {
            return None;
        }
        let stop = match Stop::of(exit_code, exit_info2, self.regs.rcx as u32) {
            Stop::Device if crate::svm_mmio::is_disk(exit_info2) => Stop::Disk,
            stop => stop,
        };
        Some(stop)
    }

    pub(super) fn dispatch_known_exit(
        &mut self,
        exit_code: u64,
        exit_info1: u64,
        exit_info2: u64,
    ) -> Option<LoopAction> {
        match exit_code {
            VMEXIT_INTR | VMEXIT_NMI | VMEXIT_VINTR | VMEXIT_CPUID | VMEXIT_XSETBV | VMEXIT_MSR
            | VMEXIT_PAUSE | VMEXIT_HLT => Some(self.handle_cpu_exit(exit_code, exit_info1)),
            VMEXIT_IOIO => Some(self.handle_ioio(exit_info1, exit_info2)),
            VMEXIT_NPF => Some(self.handle_npf(exit_code, exit_info1, exit_info2)),
            VMEXIT_VMMCALL => Some(self.handle_vmmcall()),
            _ => None,
        }
    }

    pub(super) fn record_unhandled_exit(
        &self,
        exit_code: u64,
        exit_info1: u64,
        exit_info2: u64,
        saved: SavedExitRegs,
    ) -> LoopAction {
        let mut dev = self.shared.devices.lock();
        dev.exit_code = exit_code;
        dev.exit_info1 = exit_info1;
        dev.exit_info2 = exit_info2;
        dev.guest_rax = saved.rax;
        dev.guest_rip = saved.rip;
        dev.guest_cr2 = saved.cr2;
        dev.guest_cr3 = saved.cr3;
        dev.guest_cr4 = saved.cr4;
        self.shared.stop.store(true, Ordering::Release);
        self.shared.wake_all_aps();
        LoopAction::Break(VcpuSliceResult::Exited)
    }

    pub(super) fn finish_slice(&mut self, exited_regs: Option<SavedExitRegs>) {
        self.shared.exit_stats().flush_from(self.local_exits);
        if let Some(service) = self.shared.storage_service
            && self.shared.stop.load(Ordering::Acquire)
        {
            service.stopped();
        }
        if let Some(saved) = exited_regs {
            let mut dev = self.shared.devices.lock();
            dev.guest_rax = saved.rax;
            dev.guest_rip = saved.rip;
            dev.guest_cr2 = saved.cr2;
            dev.guest_cr3 = saved.cr3;
            dev.guest_cr4 = saved.cr4;
        }
        self.notify.seen_npt_gen.store(u64::MAX, Ordering::SeqCst);
        if self.shared.has_deferred_frees.load(Ordering::SeqCst) {
            self.shared.drain_deferred_frees();
        }
    }

    pub(super) fn into_writeback(self) -> Writeback {
        self.shared.exit_stats().flush_from(self.local_exits);
        Writeback {
            guest_xcr0: self.guest_xcr0,
            apic_base: self.apic_base,
            local_npt_gen: self.local_npt_gen,
            halted: self.halted,
            waiting_pooled_vfs: self.waiting_pooled_vfs,
            vintr_armed: self.vintr_armed,
            vmcb_clean: self.vmcb_clean,
            host_timer: self.host_timer,
        }
    }
}
