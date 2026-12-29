use core::arch::asm;
use core::sync::atomic::Ordering;

use cranos_runtime::start_record::Stop;
use cranos_runtime::vcpu_sched::DEFAULT_SLICE_US;

use crate::svm::{
    SAVE_CR2, SAVE_CR3, SAVE_CR4, SAVE_RAX, SAVE_RFLAGS, SAVE_RIP, VMCB_CLEAN, VMCB_CLEAN_ALL,
    VMCB_CLEAN_NP, VMCB_EVENTINJ, VMCB_EXITCODE, VMCB_EXITINFO1, VMCB_EXITINFO2, VMCB_EXITINTINFO,
    VMCB_INT_SHADOW, VMCB_TLB_CONTROL, rd_u64, run_vmrun_with_state, wr_u8, wr_u32, wr_u64,
};

use super::super::super::shared::SmpShared;
use super::super::super::vcpu::{
    ApHostContext, VcpuExecContext, VcpuSliceResult, arm_vintr, clear_vintr,
};
use super::context::{LoopAction, SavedExitRegs, SliceCtx};
use super::prepare::prepare_vcpu_slice;
use super::wait::handle_memory_wait;

pub(in crate::svm_smp) unsafe fn run_vcpu_slice(
    vc: &mut VcpuExecContext,
    shared: &SmpShared<'_>,
    ap: &mut ApHostContext,
    pool_ap_idx: Option<usize>,
) -> VcpuSliceResult {
    let mut slice_start = match prepare_vcpu_slice(vc, shared, ap) {
        Ok(ts) => ts,
        Err(result) => return result,
    };

    let vcpu_id = vc.vcpu_id;
    let notify = &shared.notify[vcpu_id as usize];
    let host_xsave = ap.host_xsave;
    let v = vc.vmcb_pa;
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
        let read_saved_regs = || SavedExitRegs {
            rax: rd_u64(v, SAVE_RAX),
            rip: rd_u64(v, SAVE_RIP),
            cr2: rd_u64(v, SAVE_CR2),
            cr3: rd_u64(v, SAVE_CR3),
            cr4: rd_u64(v, SAVE_CR4),
        };
        while !shared.stop.load(Ordering::Acquire) {
            let cur_gen = shared.npt_gen.newest();
            if cur_gen != ctx.local_npt_gen {
                wr_u8(v, VMCB_TLB_CONTROL, 1);
                ctx.vmcb_clean &= !VMCB_CLEAN_NP;
                ctx.finish_npt_gen_sync(cur_gen);
            }
            if ctx.should_stop_service() {
                break;
            }
            if shared.memory_wait.load(Ordering::Acquire) {
                let wait_now = core::arch::x86_64::_rdtsc();
                match handle_memory_wait(&mut ctx, wait_now, host_ticks_per_ms, &mut policy_epoch) {
                    LoopAction::Continue => continue,
                    LoopAction::Break(res) => {
                        slice_result = res;
                        break;
                    }
                }
            }
            let now = core::arch::x86_64::_rdtsc();
            let eventinj_pending = (rd_u64(v, VMCB_EVENTINJ) & (1 << 31)) != 0;
            if ctx.should_preempt(now, eventinj_pending, &mut preempt_start, preempt_cycles) {
                slice_result = VcpuSliceResult::Preempted;
                break;
            }
            ctx.tick_slice_power(now, &mut slice_start, slice_cycles, &mut policy_epoch);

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

            let need_1ms_poll = ctx.need_1ms_poll();
            if ctx.halted {
                // The wait after a halt is no work.
                if let Some((stop, left)) = stopped.take() {
                    shared.start.answered(stop, shared.ns_between(left, now));
                }
                if (rd_u64(v, VMCB_EVENTINJ) & (1 << 31)) == 0 {
                    let check_now = core::arch::x86_64::_rdtsc();
                    match ctx.pre_poll_halt(check_now, need_1ms_poll) {
                        Some(LoopAction::Continue) => continue,
                        Some(LoopAction::Break(res)) => {
                            slice_result = res;
                            break;
                        }
                        None => {}
                    }
                    let poll_budget = halt_poll.poll_cycles();
                    if poll_budget > 0 {
                        let poll_flags = ctx.begin_halt_poll();
                        let mut hit = false;
                        loop {
                            let poll_now = core::arch::x86_64::_rdtsc();
                            if shared.stop.load(Ordering::Relaxed) || ctx.can_wake(poll_now) {
                                hit = true;
                                break;
                            }
                            if poll_now.wrapping_sub(check_now) >= poll_budget
                                || ctx.should_yield_pooled_halt(poll_now)
                            {
                                break;
                            }
                            if vcpu_id == 0 && (shared.direct_gpu || shared.gpu_service_ctrl) {
                                asm!("sti; pause; cli", options(nomem, nostack));
                                ctx.mark_oneshot_expired();
                            } else {
                                core::hint::spin_loop();
                            }
                        }
                        let after_poll = core::arch::x86_64::_rdtsc();
                        if ctx.finish_halt_poll(check_now, poll_flags, hit, after_poll, halt_poll) {
                            continue;
                        }
                    }
                    if pool_ap_idx.is_some() {
                        let after_now = core::arch::x86_64::_rdtsc();
                        slice_result = ctx.halted_pool_result(after_now, need_1ms_poll);
                        break;
                    }
                    let block_start = core::arch::x86_64::_rdtsc();
                    ctx.block_halted(
                        block_start,
                        host_ticks_per_ms,
                        need_1ms_poll,
                        &mut policy_epoch,
                    );
                    let block_cycles = core::arch::x86_64::_rdtsc().wrapping_sub(block_start);
                    halt_poll.record_block(block_cycles);
                    continue;
                }
                ctx.halted = false;
            }

            ctx.sync_run_timer(now, host_ticks_per_ms, need_1ms_poll);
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
            ctx.note_vmrun_exit(entered, left, pages_changed);
            wr_u8(v, VMCB_TLB_CONTROL, 0);
            ctx.vmcb_clean = VMCB_CLEAN_ALL;

            let exit_code = rd_u64(v, VMCB_EXITCODE);
            let exit_info1 = rd_u64(v, VMCB_EXITINFO1);
            let exit_info2 = rd_u64(v, VMCB_EXITINFO2);
            let exit_int_info = rd_u64(v, VMCB_EXITINTINFO);
            if let Some(stop) = ctx.classify_stop(exit_code, exit_info2) {
                stopped = Some((stop, left));
            }
            if (exit_int_info & (1 << 31)) != 0 {
                // AMD APM §15.20: Event delivery (e.g. LAPIC timer/IPI vector) was intercepted
                // by a VMEXIT such as a CoW VMEXIT_NPF on kernel stack push. Re-inject it into
                // VMCB_EVENTINJ so the interrupt is never dropped and vlapic.isr never wedges.
                wr_u64(v, VMCB_EVENTINJ, exit_int_info);
            }

            let action = ctx
                .dispatch_known_exit(exit_code, exit_info1, exit_info2)
                .unwrap_or_else(|| {
                    ctx.record_unhandled_exit(exit_code, exit_info1, exit_info2, read_saved_regs())
                });
            if let LoopAction::Break(result) = action {
                slice_result = result;
                break;
            }
        }

        let exited_regs =
            (slice_result == VcpuSliceResult::Exited && vcpu_id == 0).then(read_saved_regs);
        ctx.finish_slice(exited_regs);
    }

    let wb = ctx.into_writeback();
    wb.apply(vc, ap, policy_epoch);
    slice_result
}
