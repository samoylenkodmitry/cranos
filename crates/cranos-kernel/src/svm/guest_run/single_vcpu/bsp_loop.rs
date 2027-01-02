use crate::mem;
use crate::svm::hw::{rd_u64, rdmsr, wr_u8, wrmsr};
use crate::svm::hypercalls::{
    EFER_SVME, MSR_EFER, MSR_VM_HSAVE_PA, VMCB_CLEAN_NP, VMCB_INT_SHADOW, VMCB_TLB_CONTROL,
    pending_device_irq,
};
use crate::svm::vm_exec::{StepOutcome, VmExecState, YieldReason};
use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::surface::Binding;

fn suspend_budget(state: &mut VmExecState<'_>, elapsed: u64, idle_poll: bool) {
    if !idle_poll {
        crate::power::note_guest_activity(
            state.gpu_service_ctrl || state.direct_gpu || state.venus_grant.is_some(),
        );
    }
    if state.gpu_service_ctrl
        && crate::gpu_bridge::is_service_ready()
        && !crate::gpu_bridge::is_service_stopping()
    {
        state.budget.renew_service(elapsed);
    } else {
        let (nvenc_active, nvenc_frames) = state
            .venus_grant
            .filter(|info| info.nvenc)
            .map_or((false, 0), |info| {
                crate::gpu_bridge::nvenc_budget_state(info.grant)
            });
        let nvenc_progressed = nvenc_active && nvenc_frames > state.last_nvenc_frames;
        if nvenc_progressed {
            state.last_nvenc_frames = nvenc_frames;
        }
        let has_output = state.window_presents != 0 || nvenc_active;
        state
            .budget
            .suspend(elapsed, idle_poll || nvenc_progressed, has_output);
    }
    state.yield_reason = YieldReason::None;
}

pub(super) async fn run_bsp_loop(
    state: &mut VmExecState<'_>,
    surface: Option<Binding>,
    sparse_vm_id: Option<SparseVmId>,
    deadline_ns: Option<u64>,
) -> bool {
    let mut timed_out = false;
    unsafe {
        let v = state.pages.vmcb_pa;
        let orig_efer = rdmsr(MSR_EFER);
        let orig_hsave = rdmsr(MSR_VM_HSAVE_PA);
        let mut memory = crate::guest_room::Watch::of(surface, sparse_vm_id);
        wrmsr(MSR_EFER, orig_efer | EFER_SVME);
        wrmsr(MSR_VM_HSAVE_PA, state.pages.hsave_pa);
        loop {
            match state.run_one_exit(false, None) {
                StepOutcome::Continue => {
                    if deadline_ns.is_some_and(|d| crate::cpu::now_nanos() >= d) {
                        timed_out = true;
                        break;
                    }
                    continue;
                }
                StepOutcome::Exit => break,
                StepOutcome::Yield => {
                    if deadline_ns.is_some_and(|d| crate::cpu::now_nanos() >= d) {
                        timed_out = true;
                        break;
                    }
                    let elapsed = core::arch::x86_64::_rdtsc().wrapping_sub(state.slice_start);
                    let idle_poll = state.yield_reason == YieldReason::Idle;
                    suspend_budget(state, elapsed, idle_poll);
                    // VMEXIT has already restored host FP state. Never suspend
                    // with the guest HSAVE page or SVME installed. Dropping the
                    // suspended future releases its arena via DisposableGuestRam.
                    wrmsr(MSR_VM_HSAVE_PA, orig_hsave);
                    wrmsr(MSR_EFER, orig_efer);
                    memory.look();
                    cranos_runtime::checkpoint().await;
                    if state.gpu_service_ctrl && crate::gpu_bridge::is_service_stopping() {
                        wrmsr(MSR_EFER, orig_efer | EFER_SVME);
                        wrmsr(MSR_VM_HSAVE_PA, state.pages.hsave_pa);
                        break;
                    }
                    wrmsr(MSR_EFER, orig_efer | EFER_SVME);
                    wrmsr(MSR_VM_HSAVE_PA, state.pages.hsave_pa);
                    // Other guests use the same ASID while this future sleeps.
                    // Flush before resuming with this guest's NPT root.
                    wr_u8(v, VMCB_TLB_CONTROL, 1);
                    let resumed = core::arch::x86_64::_rdtsc();
                    if state.mmio_bus.has_gpu_ctrl() {
                        let dyn_npt = &mut state.dynamic_npt;
                        let vmcb_clean = &mut state.vmcb_clean;
                        let mut ensure_ram = |gpa: u64, len: usize| {
                            dyn_npt.as_mut().is_none_or(|npt| {
                                npt.ensure_ram_range_writable_with(
                                    gpa,
                                    len,
                                    || sparse_vm_id.and_then(mem::alloc_sparse_guest_frame),
                                    || {
                                        wr_u8(v, VMCB_TLB_CONTROL, 1);
                                        *vmcb_clean &= !VMCB_CLEAN_NP;
                                    },
                                )
                                .is_ok()
                            })
                        };
                        let _ = state
                            .mmio_bus
                            .pump_gpu_ctrl_with_ram(&state.mem, &mut ensure_ram);
                    }
                    if let Some(npt) = state.dynamic_npt.as_mut()
                        && state.mmio_bus.venus_grant().is_some()
                    {
                        let _ = state.mmio_bus.pump_venus_completions(
                            npt,
                            || wr_u8(v, VMCB_TLB_CONTROL, 1),
                            || sparse_vm_id.and_then(mem::alloc_sparse_guest_frame),
                            &state.mem,
                        );
                    }
                    // Real 8259A PIC priority 0: deliver any overdue PIT timer tick before
                    // device IRQs so continuous GPU/control/audio traffic never starves hrtimers.
                    let _ = state.deliver_due_pit();
                    // Offer one coalesced timer tick on wake while respecting guest PIC,
                    // interrupt shadow, and any already pending device event.
                    if (idle_poll && resumed.wrapping_sub(state.last_tick) >= state.tick_cycles
                        || state.mmio_bus.gpu_ctrl_irq_pending()
                        || state.mmio_bus.render_irq_pending())
                        && (rd_u64(v, VMCB_INT_SHADOW) & 1) == 0
                        && let Some(irq) = pending_device_irq(
                            &state.mmio_bus,
                            state.pic_imr,
                            &mut state.next_device_irq,
                        )
                        .or_else(|| (!state.pit.configured()).then_some(0))
                    {
                        let _ = state.inject_pic_irq(irq);
                    }
                    state.slice_start = resumed;
                }
            }
        }
        wrmsr(MSR_VM_HSAVE_PA, orig_hsave);
        wrmsr(MSR_EFER, orig_efer);
    }
    timed_out
}
