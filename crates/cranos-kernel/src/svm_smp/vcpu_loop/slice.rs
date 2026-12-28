use alloc::vec::Vec;
use core::arch::asm;
use core::sync::atomic::Ordering;

use cranos_runtime::guest_memory_wait::LOOK_NS;
use cranos_runtime::start_record::{Part, Stop};
use cranos_runtime::storage_rpc::PooledVfsResume;
use cranos_runtime::vcpu_sched::DEFAULT_SLICE_US;
use cranos_runtime::vlapic::{HaltPollState, VirtualLapic};

use super::super::channels::{VcpuNotify, wake_vcpu_mask};
use super::super::pool;
use super::super::shared::SmpShared;
use super::super::slots::{ExitStat, LocalExitCounts, SmpSlot, VMEXIT_VINTR, has_disk_request};
use super::super::vcpu::{
    ApHostContext, ApHostTimer, ApTimerFlags, VcpuExecContext, VcpuSliceResult, arm_vintr,
    clear_vintr, sync_ap_host_timer,
};
use crate::storage_bridge::Service;
use crate::svm::{
    GuestRegs, HostXsaveCaps, SAVE_CR2, SAVE_CR3, SAVE_CR4, SAVE_RAX, SAVE_RFLAGS, SAVE_RIP,
    VMCB_CLEAN, VMCB_CLEAN_ALL, VMCB_CLEAN_NP, VMCB_EVENTINJ, VMCB_EXITCODE, VMCB_EXITINFO1,
    VMCB_EXITINFO2, VMCB_EXITINTINFO, VMCB_GUEST_ASID, VMCB_INT_SHADOW, VMCB_TLB_CONTROL,
    VMEXIT_CPUID, VMEXIT_HLT, VMEXIT_INTR, VMEXIT_IOIO, VMEXIT_MSR, VMEXIT_NMI, VMEXIT_NPF,
    VMEXIT_PAUSE, VMEXIT_VMMCALL, VMEXIT_XSETBV, rd_u64, run_vmrun_with_state, wr_u8, wr_u32,
    wr_u64,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum LoopAction {
    Continue,
    Break(VcpuSliceResult),
}

pub(super) struct SliceCtx<'a, 'b> {
    pub(super) v: u64,
    pub(super) vcpu_id: u8,
    pub(super) shared: &'a SmpShared<'b>,
    pub(super) notify: &'a VcpuNotify,
    pub(super) host_apic_id: u32,
    pub(super) host_xsave: Option<HostXsaveCaps>,
    pub(super) flush_by_asid: bool,
    pub(super) pool_ap_idx: Option<usize>,
    pub(super) regs: &'a mut GuestRegs,
    pub(super) vlapic: &'a mut VirtualLapic,
    pub(super) local_exits: &'a mut LocalExitCounts,
    pub(super) present_buf: &'a mut Vec<u8>,
    pub(super) guest_xcr0: u64,
    pub(super) apic_base: u64,
    pub(super) local_npt_gen: u64,
    pub(super) halted: bool,
    pub(super) waiting_pooled_vfs: bool,
    pub(super) vintr_armed: bool,
    pub(super) vmcb_clean: u32,
    pub(super) host_timer: ApHostTimer,
}

pub(in super::super) unsafe fn run_vcpu_slice(
    vc: &mut VcpuExecContext,
    shared: &SmpShared<'_>,
    ap: &mut ApHostContext,
    pool_ap_idx: Option<usize>,
) -> VcpuSliceResult {
    let vcpu_id = vc.vcpu_id;
    let notify = &shared.notify[vcpu_id as usize];
    let host_xsave = ap.host_xsave;
    let v = vc.vmcb_pa;
    let mut slice_start = unsafe {
        if !vc.ensure_initialized(shared, host_xsave.is_some()) {
            shared.stop.store(true, Ordering::Release);
            shared.wake_all_aps();
            return VcpuSliceResult::Exited;
        }

        if vc.waiting_pooled_vfs {
            if let Some(slot_idx) = shared.pooled_slot {
                let resume = shared.pooled_vfs.lock().poll_vcpu_resume(vcpu_id);
                match resume {
                    PooledVfsResume::Ready {
                        ret,
                        next_rip,
                        wake_waiters_mask,
                    } => {
                        wr_u64(v, SAVE_RAX, ret);
                        wr_u64(v, SAVE_RIP, next_rip);
                        vc.waiting_pooled_vfs = false;
                        wake_vcpu_mask(slot_idx, wake_waiters_mask);
                    }
                    PooledVfsResume::StillWaiting => {
                        if shared.stop.load(Ordering::Acquire) {
                            vc.waiting_pooled_vfs = false;
                            return VcpuSliceResult::Exited;
                        }
                        return VcpuSliceResult::Halted { deadline_tsc: None };
                    }
                    PooledVfsResume::Aborted => {
                        vc.waiting_pooled_vfs = false;
                        return VcpuSliceResult::Exited;
                    }
                    PooledVfsResume::NotOwner => {
                        vc.waiting_pooled_vfs = false;
                    }
                }
            } else {
                vc.waiting_pooled_vfs = false;
            }
        }
        let desired_asid = vc.asid.max(1);
        if vc.vmcb_asid != desired_asid {
            wr_u32(v, VMCB_GUEST_ASID, desired_asid);
            vc.vmcb_asid = desired_asid;
            vc.vmcb_clean = 0;
        }
        if vc.last_host_apic_id != ap.host_apic_id {
            // AMD APM Vol 2 §15.15.3 & §15.16: migrating a VMCB to a different physical core
            // invalidates cached VMCB state and requires flushing this vCPU's ASID TLB entries
            // on the destination core in case it ran here earlier before guest `invlpg`s.
            vc.vmcb_clean = 0;
            if vc.last_host_apic_id != u32::MAX {
                let cur_tlb = *((v as *const u8).add(VMCB_TLB_CONTROL));
                if cur_tlb != 1 {
                    wr_u8(v, VMCB_TLB_CONTROL, if ap.flush_by_asid { 3 } else { 1 });
                }
            }
            vc.last_host_apic_id = ap.host_apic_id;
            notify
                .host_apic_id
                .store(ap.host_apic_id, Ordering::Release);
        }
        if ap.last_vmcb_pa != v {
            vc.vmcb_clean = 0;
            ap.last_vmcb_pa = v;
        }
        if vc.force_tlb_flush {
            wr_u8(v, VMCB_TLB_CONTROL, 1);
            vc.vmcb_clean &= !VMCB_CLEAN_NP;
            vc.force_tlb_flush = false;
        }
        core::arch::x86_64::_rdtsc()
    };

    let VcpuExecContext {
        regs,
        guest_fx,
        vlapic,
        local_exits,
        halt_poll,
        present_buf,
        ..
    } = vc;
    let mut policy_epoch = ap.policy_epoch;
    let host_ticks_per_ms = ap.host_ticks_per_ms;
    let host_fx = &mut ap.host_fx;
    let host_vmcb_pa = ap.host_vmcb_pa;
    let vmcb_clean_supported = ap.vmcb_clean_supported;

    let mut ctx = SliceCtx {
        v,
        vcpu_id,
        shared,
        notify,
        host_apic_id: ap.host_apic_id,
        host_xsave,
        flush_by_asid: ap.flush_by_asid,
        pool_ap_idx,
        regs,
        vlapic,
        local_exits,
        present_buf,
        guest_xcr0: vc.guest_xcr0,
        apic_base: vc.apic_base,
        local_npt_gen: vc.local_npt_gen,
        halted: vc.halted,
        waiting_pooled_vfs: vc.waiting_pooled_vfs,
        vintr_armed: vc.vintr_armed,
        vmcb_clean: vc.vmcb_clean,
        host_timer: ap.host_timer,
    };

    // Dekker SeqCst publication: makes this vCPU visible to concurrent `drain_deferred_frees`
    // before checking `npt_gen` at the top of the loop so no reclaimed frame is freed early.
    notify
        .seen_npt_gen
        .store(ctx.local_npt_gen, Ordering::SeqCst);

    let slice_cycles = (shared.tsc_hz / 250).max(1);
    let preempt_cycles = (shared.tsc_hz.saturating_mul(DEFAULT_SLICE_US) / 1_000_000).max(1);
    let mut preempt_start = slice_start;
    let mut slice_result = VcpuSliceResult::Exited;
    // The last stop of this guest and its time, until CranOS has answered it.
    let mut stopped: Option<(Stop, u64)> = None;

    unsafe {
        while !shared.stop.load(Ordering::Acquire) {
            let cur_gen = shared.npt_gen.newest();
            if cur_gen != ctx.local_npt_gen {
                wr_u8(v, VMCB_TLB_CONTROL, 1);
                ctx.vmcb_clean &= !VMCB_CLEAN_NP;
                ctx.local_npt_gen = cur_gen;
                notify.seen_npt_gen.store(cur_gen, Ordering::SeqCst);
                if shared.has_deferred_frees.load(Ordering::SeqCst) {
                    shared.drain_deferred_frees();
                }
            }
            if vcpu_id == 0
                && ((shared.gpu_service_ctrl && crate::gpu_bridge::is_service_stopping())
                    || shared.storage_service.is_some_and(Service::is_stopping))
            {
                shared.stop.store(true, Ordering::Release);
                shared.wake_all_aps();
                break;
            }
            if shared.memory_wait.load(Ordering::Acquire) {
                if let Some(service) = shared.storage_service {
                    if shared.service_has_memory(service) {
                        continue;
                    }
                    if pool_ap_idx.is_some() {
                        let look = shared.tsc_hz / 1_000_000 * (LOOK_NS / 1000);
                        let deadline = core::arch::x86_64::_rdtsc().saturating_add(look);
                        slice_result = VcpuSliceResult::Halted {
                            deadline_tsc: Some(deadline),
                        };
                        break;
                    }
                } else if pool_ap_idx.is_some() {
                    shared.memory_wait_parked.mark(vcpu_id);
                    if !shared.memory_wait.load(Ordering::SeqCst) {
                        shared.memory_wait_parked.clear(vcpu_id);
                        continue;
                    }
                    slice_result = VcpuSliceResult::Halted { deadline_tsc: None };
                    break;
                }
                let idle_now = core::arch::x86_64::_rdtsc();
                sync_ap_host_timer(
                    ctx.vlapic,
                    idle_now,
                    shared.tsc_hz,
                    host_ticks_per_ms,
                    ApTimerFlags {
                        need_1ms_poll: shared.storage_service.is_some(),
                        halted: true,
                        pooled_preempt_cap: false,
                    },
                    &mut ctx.host_timer,
                );
                crate::smp::enter_deep_idle_sti();
                crate::power::sync_current_core_policy(&mut policy_epoch);
                if let ApHostTimer::Oneshot {
                    expired_possible, ..
                } = &mut ctx.host_timer
                {
                    *expired_possible = true;
                }
                continue;
            }
            let now = core::arch::x86_64::_rdtsc();
            if let Some(ap_idx) = pool_ap_idx {
                let eventinj_pending = (rd_u64(v, VMCB_EVENTINJ) & (1 << 31)) != 0;
                if (!eventinj_pending && shared.snapshot_freeze.load(Ordering::Acquire))
                    || pool::is_worker_draining_fast(ap_idx)
                {
                    slice_result = VcpuSliceResult::Preempted;
                    break;
                }
                if now.wrapping_sub(preempt_start) >= preempt_cycles {
                    if pool::needs_worker(now) {
                        slice_result = VcpuSliceResult::Preempted;
                        break;
                    }
                    preempt_start = now;
                }
            }
            if now.wrapping_sub(slice_start) >= slice_cycles {
                crate::power::sync_current_core_policy(&mut policy_epoch);
                if !ctx.halted
                    && (!shared.gpu_service_ctrl || crate::gpu_bridge::has_active_clients())
                {
                    crate::power::note_guest_activity(
                        shared.direct_gpu
                            || (shared.gpu_service_ctrl && crate::gpu_bridge::has_active_clients())
                            || shared.venus_grant.is_some(),
                    );
                }
                shared.exit_stats().flush_from(ctx.local_exits);
                slice_start = now;
            }

            // 1. Virtual LAPIC timer + cross-vCPU IPI IRR delivery.
            if let Some(tvec) = ctx.vlapic.poll_timer(now) {
                notify.raise_vector_local(tvec);
            }
            let can_accept_irq = (rd_u64(v, SAVE_RFLAGS) & (1 << 9)) != 0
                && (rd_u64(v, VMCB_INT_SHADOW) & 1) == 0
                && (rd_u64(v, VMCB_EVENTINJ) & (1 << 31)) == 0;
            if can_accept_irq {
                clear_vintr(v, &mut ctx.vintr_armed, &mut ctx.vmcb_clean);
            }
            if let Some(irr) = notify.snapshot_irr_if_nonempty()
                && let Some(vec) = ctx.vlapic.select_deliverable(&irr)
            {
                if can_accept_irq {
                    notify.clear_vector(vec);
                    ctx.vlapic.mark_in_service(vec);
                    wr_u64(v, VMCB_EVENTINJ, (1u64 << 31) | (vec as u64));
                    clear_vintr(v, &mut ctx.vintr_armed, &mut ctx.vmcb_clean);
                } else {
                    arm_vintr(v, vec, &mut ctx.vintr_armed, &mut ctx.vmcb_clean);
                }
            }

            // 2. vCPU 0 services Venus completions, direct-GPU MSIs, and legacy PIC/PIT IRQs.
            if vcpu_id == 0 {
                ctx.poll_vcpu0_devices(now, can_accept_irq);
            }

            let gpu_ctrl_needs_1ms = shared.has_gpu_ctrl
                && (!shared.gpu_service_ctrl || !crate::gpu_bridge::is_service_hypercall_active());
            let need_1ms_poll = vcpu_id == 0
                && (gpu_ctrl_needs_1ms || shared.vcpu0_pit_runs.load(Ordering::Acquire));

            if ctx.halted {
                // The wait after a halt is no work.
                if let Some((stop, left)) = stopped.take() {
                    shared.start.answered(stop, shared.ns_between(left, now));
                }
                if (rd_u64(v, VMCB_EVENTINJ) & (1 << 31)) == 0 {
                    if shared.stop.load(Ordering::Acquire) {
                        break;
                    }
                    let check_wake = |ts: u64, vlapic: &VirtualLapic, local_npt_gen: u64| -> bool {
                        notify.has_any_irr()
                            || vlapic.timer_due(ts)
                            || shared.npt_gen.newest() != local_npt_gen
                            || (vcpu_id == 0
                                && (((shared.direct_gpu || shared.gpu_service_ctrl)
                                    && crate::idt::has_gpu_msi_pending())
                                    || shared.vcpu0_dev_irq_hint.load(Ordering::Acquire)
                                    || shared.has_free_blk_reply()
                                    || (shared.gpu_service_ctrl
                                        && (crate::gpu_bridge::is_service_stopping()
                                            || crate::gpu_bridge::service_vcpu0_needs_wake()))
                                    || shared.storage_service.is_some_and(|service| {
                                        service.is_stopping() || service.keeps_awake()
                                    })
                                    || shared
                                        .venus_grant
                                        .is_some_and(crate::gpu_bridge::has_guest_work_for_grant)))
                    };
                    let check_now = core::arch::x86_64::_rdtsc();
                    if check_wake(check_now, ctx.vlapic, ctx.local_npt_gen) {
                        ctx.local_exits.inc(ExitStat::HaltWake);
                        continue;
                    }
                    shared.start.sleeps(
                        vcpu_id,
                        || shared.pooled_slot.is_some_and(has_disk_request),
                        crate::cpu::now_nanos,
                    );
                    if let Some(ap_idx) = pool_ap_idx
                        && (pool::needs_worker(check_now) || pool::is_worker_draining_fast(ap_idx))
                    {
                        let cycles_1ms = (shared.tsc_hz / 1000).max(1);
                        let deadline_tsc = match (ctx.vlapic.next_timer_deadline(), need_1ms_poll) {
                            (Some(d), true) => Some(d.min(check_now.saturating_add(cycles_1ms))),
                            (None, true) => Some(check_now.saturating_add(cycles_1ms)),
                            (d, false) => d,
                        };
                        slice_result = VcpuSliceResult::Halted { deadline_tsc };
                        break;
                    }
                    let poll_budget = halt_poll.poll_cycles();
                    if poll_budget > 0 {
                        let venus_app_slot = match shared.slot {
                            SmpSlot::App(i) if vcpu_id == 0 && shared.venus_grant.is_some() => {
                                Some(i)
                            }
                            _ => None,
                        };
                        let is_service_vcpu0 = vcpu_id == 0 && shared.gpu_service_ctrl;
                        let polling_storage = shared.storage_service.filter(|_| vcpu_id == 0);
                        notify.polling.store(true, Ordering::Release);
                        if let Some(slot_i) = venus_app_slot {
                            crate::gpu_bridge::set_smp_client_polling(slot_i, true);
                        }
                        if is_service_vcpu0 {
                            crate::gpu_bridge::set_service_polling(true);
                        }
                        if let Some(service) = polling_storage {
                            service.set_polling(true);
                        }
                        let mut hit = false;
                        loop {
                            let poll_now = core::arch::x86_64::_rdtsc();
                            if shared.stop.load(Ordering::Relaxed)
                                || check_wake(poll_now, ctx.vlapic, ctx.local_npt_gen)
                            {
                                hit = true;
                                break;
                            }
                            if poll_now.wrapping_sub(check_now) >= poll_budget
                                || pool_ap_idx.is_some_and(|ap| {
                                    pool::needs_worker(poll_now)
                                        || pool::is_worker_draining_fast(ap)
                                })
                            {
                                break;
                            }
                            if vcpu_id == 0 && (shared.direct_gpu || shared.gpu_service_ctrl) {
                                asm!("sti; pause; cli", options(nomem, nostack));
                                if let ApHostTimer::Oneshot {
                                    expired_possible, ..
                                } = &mut ctx.host_timer
                                {
                                    *expired_possible = true;
                                }
                            } else {
                                core::hint::spin_loop();
                            }
                        }
                        shared.start.part(Part::Wait, || shared.ns_since(check_now));
                        // SeqCst barrier ensures any concurrent sender seeing `polling == true`
                        // has already made its IRR bit or Venus/NVENC/service hint visible
                        // before the next `check_wake` or `hlt`.
                        notify.polling.store(false, Ordering::SeqCst);
                        if let Some(slot_i) = venus_app_slot {
                            crate::gpu_bridge::set_smp_client_polling(slot_i, false);
                        }
                        if is_service_vcpu0 {
                            crate::gpu_bridge::set_service_polling(false);
                        }
                        if let Some(service) = polling_storage {
                            service.set_polling(false);
                        }
                        if hit
                            || shared.stop.load(Ordering::Acquire)
                            || check_wake(
                                core::arch::x86_64::_rdtsc(),
                                ctx.vlapic,
                                ctx.local_npt_gen,
                            )
                        {
                            halt_poll.record_hit();
                            ctx.local_exits.inc(ExitStat::HaltPollHit);
                            continue;
                        }
                        halt_poll.record_miss();
                    }
                    if pool_ap_idx.is_some() {
                        let after_now = core::arch::x86_64::_rdtsc();
                        let cycles_1ms = (shared.tsc_hz / 1000).max(1);
                        let deadline_tsc = match (ctx.vlapic.next_timer_deadline(), need_1ms_poll) {
                            (Some(d), true) => Some(d.min(after_now.saturating_add(cycles_1ms))),
                            (None, true) => Some(after_now.saturating_add(cycles_1ms)),
                            (d, false) => d,
                        };
                        slice_result = VcpuSliceResult::Halted { deadline_tsc };
                        break;
                    }
                    let block_start = core::arch::x86_64::_rdtsc();
                    sync_ap_host_timer(
                        ctx.vlapic,
                        block_start,
                        shared.tsc_hz,
                        host_ticks_per_ms,
                        ApTimerFlags {
                            need_1ms_poll,
                            halted: true,
                            pooled_preempt_cap: false,
                        },
                        &mut ctx.host_timer,
                    );
                    crate::smp::enter_deep_idle_sti();
                    crate::power::sync_current_core_policy(&mut policy_epoch);
                    if let ApHostTimer::Oneshot {
                        expired_possible, ..
                    } = &mut ctx.host_timer
                    {
                        *expired_possible = true;
                    }
                    let block_cycles = core::arch::x86_64::_rdtsc().wrapping_sub(block_start);
                    halt_poll.record_block(block_cycles);
                    continue;
                }
                ctx.halted = false;
            }

            sync_ap_host_timer(
                ctx.vlapic,
                now,
                shared.tsc_hz,
                host_ticks_per_ms,
                ApTimerFlags {
                    need_1ms_poll,
                    halted: false,
                    pooled_preempt_cap: pool_ap_idx.is_some(),
                },
                &mut ctx.host_timer,
            );
            // Another processor waits from here to `leave`, so nothing between them takes a lock.
            let pages_changed = notify.inside.enter(&shared.npt_gen, &mut ctx.local_npt_gen);
            if pages_changed {
                wr_u8(v, VMCB_TLB_CONTROL, 1);
                ctx.vmcb_clean &= !VMCB_CLEAN_NP;
                notify
                    .seen_npt_gen
                    .store(ctx.local_npt_gen, Ordering::SeqCst);
            }
            wr_u32(
                v,
                VMCB_CLEAN,
                if vmcb_clean_supported {
                    ctx.vmcb_clean
                } else {
                    0
                },
            );
            let entered = core::arch::x86_64::_rdtsc();
            if let Some((stop, left)) = stopped.take() {
                shared
                    .start
                    .answered(stop, shared.ns_between(left, entered));
            }
            let event = || {
                Some(rd_u64(v, VMCB_EVENTINJ))
                    .filter(|event| event & (1 << 31) != 0)
                    .map(|event| event as u8)
            };
            shared.start.works(vcpu_id, event, crate::cpu::now_nanos);
            run_vmrun_with_state(
                v,
                host_vmcb_pa,
                ctx.regs,
                host_fx,
                guest_fx,
                host_xsave,
                ctx.guest_xcr0,
            );
            let left = core::arch::x86_64::_rdtsc();
            shared
                .start
                .part(Part::Inside, || shared.ns_between(entered, left));
            notify.inside.leave();
            if pages_changed && shared.has_deferred_frees.load(Ordering::SeqCst) {
                shared.drain_deferred_frees();
            }
            wr_u8(v, VMCB_TLB_CONTROL, 0);
            ctx.vmcb_clean = VMCB_CLEAN_ALL;

            let exit_code = rd_u64(v, VMCB_EXITCODE);
            let exit_info1 = rd_u64(v, VMCB_EXITINFO1);
            let exit_info2 = rd_u64(v, VMCB_EXITINFO2);
            let exit_int_info = rd_u64(v, VMCB_EXITINTINFO);
            if !shared.start.is_over() {
                let stop = match Stop::of(exit_code, exit_info2, ctx.regs.rcx as u32) {
                    Stop::Device if crate::svm_mmio::is_disk(exit_info2) => Stop::Disk,
                    stop => stop,
                };
                stopped = Some((stop, left));
            }
            if (exit_int_info & (1 << 31)) != 0 {
                // AMD APM §15.20: Event delivery (e.g. LAPIC timer/IPI vector) was intercepted
                // by a VMEXIT such as a CoW VMEXIT_NPF on kernel stack push. Re-inject it into
                // VMCB_EVENTINJ so the interrupt is never dropped and vlapic.isr never wedges.
                wr_u64(v, VMCB_EVENTINJ, exit_int_info);
            }

            let action = match exit_code {
                VMEXIT_INTR | VMEXIT_NMI | VMEXIT_VINTR | VMEXIT_CPUID | VMEXIT_XSETBV
                | VMEXIT_MSR | VMEXIT_PAUSE | VMEXIT_HLT => {
                    ctx.handle_cpu_exit(exit_code, exit_info1)
                }
                VMEXIT_IOIO => ctx.handle_ioio(exit_info1, exit_info2),
                VMEXIT_NPF => ctx.handle_npf(exit_code, exit_info1, exit_info2),
                VMEXIT_VMMCALL => ctx.handle_vmmcall(),
                _ => {
                    let mut dev = shared.devices.lock();
                    dev.exit_code = exit_code;
                    dev.exit_info1 = exit_info1;
                    dev.exit_info2 = exit_info2;
                    dev.guest_rax = rd_u64(v, SAVE_RAX);
                    dev.guest_rip = rd_u64(v, SAVE_RIP);
                    dev.guest_cr2 = rd_u64(v, SAVE_CR2);
                    dev.guest_cr3 = rd_u64(v, SAVE_CR3);
                    dev.guest_cr4 = rd_u64(v, SAVE_CR4);
                    shared.stop.store(true, Ordering::Release);
                    shared.wake_all_aps();
                    LoopAction::Break(VcpuSliceResult::Exited)
                }
            };
            if let LoopAction::Break(result) = action {
                slice_result = result;
                break;
            }
        }

        shared.exit_stats().flush_from(ctx.local_exits);
        if let Some(service) = shared.storage_service
            && shared.stop.load(Ordering::Acquire)
        {
            service.stopped();
        }
        if slice_result == VcpuSliceResult::Exited && vcpu_id == 0 {
            let mut dev = shared.devices.lock();
            dev.guest_rax = rd_u64(v, SAVE_RAX);
            dev.guest_rip = rd_u64(v, SAVE_RIP);
            dev.guest_cr2 = rd_u64(v, SAVE_CR2);
            dev.guest_cr3 = rd_u64(v, SAVE_CR3);
            dev.guest_cr4 = rd_u64(v, SAVE_CR4);
        }
        notify.seen_npt_gen.store(u64::MAX, Ordering::SeqCst);
        if shared.has_deferred_frees.load(Ordering::SeqCst) {
            shared.drain_deferred_frees();
        }
    }

    let _ = halt_poll as &mut HaltPollState;
    shared.exit_stats().flush_from(ctx.local_exits);
    let SliceCtx {
        guest_xcr0,
        apic_base,
        local_npt_gen,
        halted,
        waiting_pooled_vfs,
        vintr_armed,
        vmcb_clean,
        host_timer,
        ..
    } = ctx;
    vc.guest_xcr0 = guest_xcr0;
    vc.apic_base = apic_base;
    vc.local_npt_gen = local_npt_gen;
    ap.policy_epoch = policy_epoch;
    vc.halted = halted;
    vc.waiting_pooled_vfs = waiting_pooled_vfs;
    vc.vintr_armed = vintr_armed;
    vc.vmcb_clean = vmcb_clean;
    ap.host_timer = host_timer;
    slice_result
}
