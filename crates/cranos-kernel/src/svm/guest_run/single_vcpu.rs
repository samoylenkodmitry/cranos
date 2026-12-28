use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use crate::gpu_bridge::VenusGuestInfo;
use crate::mem;
use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::guest::{Budget, Window};
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::surface::Binding;

use super::super::hw::*;
use super::super::hypercalls::*;
use super::super::vm_exec::*;
use super::smp_exec::GuestExecOutcome;
use super::vmcb_init::VmcbInitState;

pub(super) struct SingleVcpuArgs<'a> {
    pub(super) display_inner_guard: Option<DisplayBar1InnerGuard>,
    pub(super) pci_rt: Option<crate::pci_passthrough::GpuPassthroughRuntime>,
    pub(super) dynamic_npt: Option<crate::npt::NptTable>,
    pub(super) mmio_bus: crate::svm_mmio::MmioBus<'a>,
    pub(super) local_venus_pump: Option<&'a mut LocalVenusPump<'a>>,
    pub(super) pages: &'static SvmProbePages,
    pub(super) mem: Arc<GuestMemTable>,
    pub(super) sparse_vm_id: Option<SparseVmId>,
    pub(super) window: Option<Window>,
    pub(super) surface: Option<Binding>,
    pub(super) gpu_service_ctrl: bool,
    pub(super) direct_gpu: bool,
    pub(super) venus_grant: Option<VenusGuestInfo>,
    pub(super) cooperative: bool,
    pub(super) linux_gdt: bool,
    pub(super) input_events: &'a [u64],
    pub(super) max_exits: u32,
    pub(super) deadline_ns: Option<u64>,
    pub(super) dedicated_ap: Option<(u32, crate::svm_mmio::GuestDiskFile)>,
    pub(super) snapshot_capture: Option<String>,
    pub(super) smp_snapshot_capture: Option<crate::svm_smp::SmpSnapshotCaptureCfg>,
    pub(super) init: VmcbInitState,
}

pub(super) async fn run_single_vcpu<'a>(
    args: SingleVcpuArgs<'a>,
) -> Result<GuestExecOutcome<'a>, String> {
    let pages = args.pages;
    let sparse_vm_id = args.sparse_vm_id;
    let surface = args.surface;
    let deadline_ns = args.deadline_ns;
    let single_snap_guard = if let Some(Window::Application(id, ..)) = args.window
        && let Some(cfg) = &args.smp_snapshot_capture
    {
        SINGLE_VCPU_SAVE_ORDER.open(cfg.copies);
        SINGLE_VCPU_SNAP_SURFACE.store(id.surface, Ordering::Release);
        SingleVcpuSnapGuard(id.surface)
    } else {
        SingleVcpuSnapGuard(0)
    };
    let single_snap_name = args.snapshot_capture.or_else(|| {
        args.smp_snapshot_capture
            .as_ref()
            .map(|c| cranos_runtime::vm_snapshot::cache_name(&c.app_key))
    });
    let mut state = Box::new(VmExecState {
        display_inner_guard: args.display_inner_guard,
        pci_rt: args.pci_rt,
        dynamic_npt: args.dynamic_npt,
        mmio_bus: args.mmio_bus,
        local_venus_pump: args.local_venus_pump,
        pages,
        mem: args.mem,
        sparse_vm_id,
        window: args.window,
        surface,
        gpu_service_ctrl: args.gpu_service_ctrl,
        direct_gpu: args.direct_gpu,
        venus_grant: args.venus_grant,
        cooperative: args.cooperative,
        timed: args.linux_gdt,
        input_events: args.input_events,
        regs: args.init.regs,
        host_fx: XsaveState::reset_default(),
        guest_fx: args.init.fx,
        host_xsave: probe_host_xsave_avx(),
        guest_xcr0: args.init.xcr0,
        serial_out: Vec::new(),
        uart: args.init.uart,
        apic_base: args.init.apic_base,
        pit: args.init.pit,
        halted: false,
        last_tick: args.init.now_tsc,
        pic_icw_step: args.init.pic_icw_step,
        pic_has_icw4: args.init.pic_has_icw4,
        pic_vec_base: args.init.pic_vec_base,
        pic_imr: args.init.pic_imr,
        next_device_irq: 0,
        slice_cycles: (crate::cpu::tsc_hz() / 250).max(1),
        tick_cycles: (crate::cpu::tsc_hz() / 1000).max(1),
        slice_start: args.init.now_tsc,
        yield_reason: YieldReason::None,
        budget: Budget::new(args.window, MAX_GUEST_TSC_CYCLES, args.max_exits),
        policy_epoch: 0,
        vmcb_clean_supported: probe().vmcb_clean,
        vmcb_clean: 0,
        halt_poll: cranos_runtime::vlapic::HaltPollState::new(
            crate::cpu::tsc_hz(),
            SERVICE_HALT_POLL_START_US,
            SERVICE_HALT_POLL_MAX_US,
        ),
        service_exits: [0; SERVICE_EXIT_STAT_COUNT],
        service_exit_batch: 0,
        total_exits: 0,
        io_exits: 0,
        msr_exits: 0,
        cpuid_exits: 0,
        pause_exits: 0,
        intr_exits: 0,
        mmio_exits: 0,
        shutdown: None,
        exhausted: None,
        window_presents: 0,
        last_nvenc_frames: 0,
        window_rejected: 0,
        window_w: 0,
        window_h: 0,
        window_rgba: Vec::new(),
        window_staging: Vec::new(),
        event_cursor: 0,
        exit_code: 0,
        exit_info1: 0,
        exit_info2: 0,
        snapshot_capture_name: single_snap_name,
        snapshot_app_cfg: args.smp_snapshot_capture,
        captured_snapshot_us: 0,
    });
    let mut timed_out = false;

    if let Some((_ap_apic_id, mut bsp_blk_file)) = args.dedicated_ap {
        AP_GPU_STOP.store(false, Ordering::Release);
        crate::gpu_bridge::set_service_dedicated_ap(true);
        let state_ptr = (&mut *state as *mut VmExecState<'_>) as *mut ();
        if unsafe { crate::smp::spawn_dedicated_ap(ap_svm_entry, state_ptr) }.is_none() {
            crate::gpu_bridge::set_service_dedicated_ap(false);
            return Err(String::from(
                "failed to spawn dedicated AP for GPU-service VM",
            ));
        }
        // `ap_guard` is declared AFTER `state` so even if this future is cancelled at
        // `.await`, `DedicatedApGuard::drop` stops and joins the AP before `state`,
        // `pci_rt`, `dynamic_npt`, `iommu_guard`, or `ram` can drop.
        let ap_guard = DedicatedApGuard;
        while !crate::smp::is_dedicated_ap_done() {
            let batch_deadline = crate::cpu::now_nanos().saturating_add(2_000_000);
            while AP_GPU_BLK_CHANNEL.service_once(&mut bsp_blk_file) {
                if crate::cpu::now_nanos() >= batch_deadline {
                    break;
                }
                // Catch immediate sequential block reads during boot without sleeping.
                let wait_until = crate::cpu::now_nanos().saturating_add(150_000);
                while !AP_GPU_BLK_CHANNEL.has_pending()
                    && !crate::smp::is_dedicated_ap_done()
                    && crate::cpu::now_nanos() < wait_until
                {
                    core::hint::spin_loop();
                }
            }
            crate::gpu_bridge::drain_pending_fb_updates();
            if crate::gpu_bridge::is_service_stopping() {
                crate::smp::wake_dedicated_ap();
            }
            cranos_runtime::checkpoint().await;
        }
        drop(ap_guard);
        crate::gpu_bridge::drain_pending_fb_updates();
    } else {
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
                        if !idle_poll {
                            crate::power::note_guest_activity(
                                state.gpu_service_ctrl
                                    || state.direct_gpu
                                    || state.venus_grant.is_some(),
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
                            let nvenc_progressed =
                                nvenc_active && nvenc_frames > state.last_nvenc_frames;
                            if nvenc_progressed {
                                state.last_nvenc_frames = nvenc_frames;
                            }
                            let has_output = state.window_presents != 0 || nvenc_active;
                            state.budget.suspend(
                                elapsed,
                                idle_poll || nvenc_progressed,
                                has_output,
                            );
                        }
                        state.yield_reason = YieldReason::None;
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
    }

    let guest_rax = unsafe { rd_u64(pages.vmcb_pa, SAVE_RAX) };
    let guest_rip = unsafe { rd_u64(pages.vmcb_pa, SAVE_RIP) };
    let guest_cr2 = unsafe { rd_u64(pages.vmcb_pa, SAVE_CR2) };
    let guest_cr3 = unsafe { rd_u64(pages.vmcb_pa, SAVE_CR3) };
    let guest_cr4 = unsafe { rd_u64(pages.vmcb_pa, SAVE_CR4) };
    drop(single_snap_guard);
    let st = *state;
    Ok(GuestExecOutcome {
        display_inner_guard: st.display_inner_guard,
        pci_rt: st.pci_rt,
        dynamic_npt: st.dynamic_npt,
        mmio_bus: st.mmio_bus,
        timed_out,
        shutdown: st.shutdown,
        exhausted: st.exhausted,
        exit_code: st.exit_code,
        exit_info1: st.exit_info1,
        exit_info2: st.exit_info2,
        guest_rax,
        guest_rip,
        guest_cr2,
        guest_cr3,
        guest_cr4,
        total_exits: st.total_exits,
        io_exits: st.io_exits,
        msr_exits: st.msr_exits,
        cpuid_exits: st.cpuid_exits,
        pause_exits: st.pause_exits,
        intr_exits: st.intr_exits,
        mmio_exits: st.mmio_exits,
        window_presents: st.window_presents,
        window_rejected: st.window_rejected,
        window_w: st.window_w,
        window_h: st.window_h,
        window_rgba: st.window_rgba,
        guest_r8: st.regs.r8,
        guest_r9: st.regs.r9,
        guest_r10: st.regs.r10,
        guest_r11: st.regs.r11,
        guest_r12: st.regs.r12,
        serial_out: st.serial_out,
        captured_snapshot_us: st.captured_snapshot_us,
    })
}
