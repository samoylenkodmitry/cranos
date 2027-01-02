use alloc::boxed::Box;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use crate::svm::hw::{
    SERVICE_EXIT_STAT_COUNT, SERVICE_HALT_POLL_MAX_US, SERVICE_HALT_POLL_START_US, SvmProbePages,
    XsaveState, probe, probe_host_xsave_avx, rd_u64,
};
use crate::svm::hypercalls::{
    MAX_GUEST_TSC_CYCLES, SAVE_CR2, SAVE_CR3, SAVE_CR4, SAVE_RAX, SAVE_RIP, SINGLE_VCPU_SAVE_ORDER,
    SINGLE_VCPU_SNAP_SURFACE, SingleVcpuSnapGuard,
};
use crate::svm::vm_exec::{VmExecState, YieldReason};
use cranos_runtime::guest::{Budget, Window};

use super::super::smp_exec::GuestExecOutcome;
use super::args::SingleVcpuArgs;

pub(super) fn open_single_snap_guard(
    window: Option<Window>,
    smp_snapshot_capture: Option<&crate::svm_smp::SmpSnapshotCaptureCfg>,
) -> SingleVcpuSnapGuard {
    if let Some(Window::Application(id, ..)) = window
        && let Some(cfg) = smp_snapshot_capture
    {
        SINGLE_VCPU_SAVE_ORDER.open(cfg.copies);
        SINGLE_VCPU_SNAP_SURFACE.store(id.surface, Ordering::Release);
        SingleVcpuSnapGuard(id.surface)
    } else {
        SingleVcpuSnapGuard(0)
    }
}

pub(super) fn build_exec_state<'a>(args: SingleVcpuArgs<'a>) -> Box<VmExecState<'a>> {
    let single_snap_name = args.snapshot_capture.or_else(|| {
        args.smp_snapshot_capture
            .as_ref()
            .map(|c| cranos_runtime::vm_snapshot::cache_name(&c.app_key))
    });
    Box::new(VmExecState {
        display_inner_guard: args.display_inner_guard,
        pci_rt: args.pci_rt,
        dynamic_npt: args.dynamic_npt,
        mmio_bus: args.mmio_bus,
        local_venus_pump: args.local_venus_pump,
        pages: args.pages,
        mem: args.mem,
        sparse_vm_id: args.sparse_vm_id,
        window: args.window,
        surface: args.surface,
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
    })
}

pub(super) fn finish_outcome<'a>(
    state: Box<VmExecState<'a>>,
    pages: &'static SvmProbePages,
    timed_out: bool,
    single_snap_guard: SingleVcpuSnapGuard,
) -> GuestExecOutcome<'a> {
    let guest_rax = unsafe { rd_u64(pages.vmcb_pa, SAVE_RAX) };
    let guest_rip = unsafe { rd_u64(pages.vmcb_pa, SAVE_RIP) };
    let guest_cr2 = unsafe { rd_u64(pages.vmcb_pa, SAVE_CR2) };
    let guest_cr3 = unsafe { rd_u64(pages.vmcb_pa, SAVE_CR3) };
    let guest_cr4 = unsafe { rd_u64(pages.vmcb_pa, SAVE_CR4) };
    drop(single_snap_guard);
    let st = *state;
    GuestExecOutcome {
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
    }
}
