use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::vlapic::{
    APIC_BASE_EN, APIC_BASE_EXTD, HaltPollState, VirtualLapic, VlapicState,
};
use cranos_runtime::vm_snapshot::{SmpVcpuSnapshot, VcpuSnapshot};

use super::super::shared::SmpShared;
use super::super::slots::{
    BASE_MISC1_INTERCEPTS, HALT_POLL_MAX_US, HALT_POLL_START_US, LocalExitCounts,
};
use super::timer::ApHostTimer;
use super::vmcb::{init_vmcb_64_bsp, init_vmcb_real_mode_sipi};
use crate::svm::{
    GuestRegs, INTERCEPT_XSETBV, V_INTR_MASKING, VMCB_GUEST_ASID, VMCB_INT_CTL,
    VMCB_INTERCEPT_EXCEPTIONS, VMCB_INTERCEPT_MISC1, VMCB_INTERCEPT_MISC2, VMCB_IOPM_BASE_PA,
    VMCB_MSRPM_BASE_PA, VMCB_N_CR3, VMCB_NP_ENABLE, VMCB_TLB_CONTROL, XsaveState, wr_u8, wr_u32,
    wr_u64,
};

pub(in super::super) struct ApHostContext {
    pub(in super::super) host_apic_id: u32,
    pub(in super::super) hsave_pa: u64,
    pub(in super::super) host_vmcb_pa: u64,
    pub(in super::super) host_fx: XsaveState,
    pub(in super::super) host_xsave: Option<crate::svm::HostXsaveCaps>,
    pub(in super::super) host_ticks_per_ms: u32,
    pub(in super::super) host_timer: ApHostTimer,
    pub(in super::super) last_vmcb_pa: u64,
    pub(in super::super) vmcb_clean_supported: bool,
    pub(in super::super) flush_by_asid: bool,
    pub(in super::super) policy_epoch: u64,
}

#[derive(Clone, Copy)]
pub(in super::super) struct SnapshotVcpuRestore {
    pub(in super::super) capture_tsc: u64,
    pub(in super::super) capture_hz: u64,
    pub(in super::super) now_tsc: u64,
    pub(in super::super) intercept_xsetbv: bool,
}

pub(in super::super) struct VcpuExecContext {
    pub(in super::super) vcpu_id: u8,
    pub(in super::super) vmcb_pa: u64,
    pub(in super::super) asid: u32,
    pub(in super::super) vmcb_asid: u32,
    pub(in super::super) last_host_apic_id: u32,
    pub(in super::super) initialized: bool,
    pub(in super::super) force_tlb_flush: bool,
    pub(in super::super) entry_gpa: u64,
    pub(in super::super) initial_rsi: u64,
    pub(in super::super) initial_rsp: u64,
    pub(in super::super) regs: GuestRegs,
    pub(in super::super) guest_fx: XsaveState,
    pub(in super::super) guest_xcr0: u64,
    pub(in super::super) vlapic: VirtualLapic,
    pub(in super::super) apic_base: u64,
    pub(in super::super) local_npt_gen: u64,
    pub(in super::super) halted: bool,
    pub(in super::super) waiting_pooled_vfs: bool,
    pub(in super::super) vintr_armed: bool,
    pub(in super::super) vmcb_clean: u32,
    pub(in super::super) local_exits: LocalExitCounts,
    pub(in super::super) halt_poll: HaltPollState,
    pub(in super::super) present_buf: Vec<u8>,
}

impl VcpuExecContext {
    pub(in super::super) fn new(
        vcpu_id: u8,
        vmcb_pa: u64,
        asid: u32,
        entry_gpa: u64,
        initial_rsi: u64,
        initial_rsp: u64,
        tsc_hz: u64,
    ) -> Self {
        let mut regs = GuestRegs::default();
        if vcpu_id == 0 {
            regs.rsi = initial_rsi;
        }
        let mut vlapic = VirtualLapic::new(vcpu_id, tsc_hz);
        // Pre-enable x2APIC on guest vCPU 0 (like modern x2APIC firmware handoff) so Linux
        // `check_x2apic()` activates `x2apic_phys` directly without requiring an IOMMU IR table,
        // replacing NPF xAPIC MMIO walks with single-instruction MSR EOI/ICR/timer exits.
        // Secondary vCPUs reset in xAPIC mode on SIPI and switch to x2APIC via `MSR 0x1B` in
        // Linux `x2apic_setup()`.
        let apic_base: u64 = if vcpu_id == 0 {
            vlapic.set_x2apic(true);
            0xFEE0_0000 | APIC_BASE_EN | APIC_BASE_EXTD | 0x100
        } else {
            0xFEE0_0000 | APIC_BASE_EN
        };
        Self {
            vcpu_id,
            vmcb_pa,
            asid: asid.max(1),
            vmcb_asid: 0,
            last_host_apic_id: u32::MAX,
            initialized: false,
            force_tlb_flush: false,
            entry_gpa,
            initial_rsi,
            initial_rsp,
            regs,
            guest_fx: XsaveState::reset_default(),
            guest_xcr0: 1,
            vlapic,
            apic_base,
            local_npt_gen: 0,
            halted: false,
            waiting_pooled_vfs: false,
            vintr_armed: false,
            vmcb_clean: 0,
            local_exits: LocalExitCounts::default(),
            halt_poll: HaltPollState::new(tsc_hz, HALT_POLL_START_US, HALT_POLL_MAX_US),
            present_buf: Vec::new(),
        }
    }

    pub(in super::super) unsafe fn ensure_initialized(
        &mut self,
        shared: &SmpShared<'_>,
        intercept_xsetbv: bool,
    ) -> bool {
        if self.initialized {
            return true;
        }
        if self.vcpu_id == 0 {
            self.regs.rsi = self.initial_rsi;
            unsafe {
                init_vmcb_64_bsp(
                    self.vmcb_pa,
                    shared,
                    self.entry_gpa,
                    self.initial_rsp,
                    intercept_xsetbv,
                    self.asid,
                );
            }
        } else {
            let sipi = shared.notify[self.vcpu_id as usize]
                .sipi_vector
                .load(Ordering::Acquire);
            if sipi == u32::MAX {
                return false;
            }
            unsafe {
                init_vmcb_real_mode_sipi(
                    self.vmcb_pa,
                    shared,
                    sipi as u8,
                    intercept_xsetbv,
                    self.asid,
                );
            }
        }
        self.local_npt_gen = shared.npt_gen.newest();
        self.vmcb_asid = self.asid.max(1);
        self.vmcb_clean = 0;
        self.initialized = true;
        true
    }

    pub(in super::super) unsafe fn from_snapshot(
        vcpu_id: u8,
        vmcb_pa: u64,
        asid: u32,
        shared: &SmpShared<'_>,
        vc_snap: &VcpuSnapshot,
        smp_meta: Option<&SmpVcpuSnapshot>,
        restore: SnapshotVcpuRestore,
    ) -> Self {
        let SnapshotVcpuRestore {
            capture_tsc,
            capture_hz,
            now_tsc,
            intercept_xsetbv,
        } = restore;
        let mut ctx = Self::new(vcpu_id, vmcb_pa, asid, 0, 0, 0, shared.tsc_hz);
        let initialized = smp_meta.map_or(vcpu_id == 0, |m| m.initialized);
        if !initialized {
            return ctx;
        }
        unsafe {
            core::ptr::write_bytes(vmcb_pa as *mut u8, 0, 4096);
            wr_u32(vmcb_pa, VMCB_INTERCEPT_EXCEPTIONS, 1 << 8);
            wr_u32(vmcb_pa, VMCB_INTERCEPT_MISC1, BASE_MISC1_INTERCEPTS);
            wr_u32(
                vmcb_pa,
                VMCB_INTERCEPT_MISC2,
                (1 << 0)
                    | (1 << 1)
                    | if intercept_xsetbv {
                        INTERCEPT_XSETBV
                    } else {
                        0
                    },
            );
            wr_u32(vmcb_pa, VMCB_INT_CTL, V_INTR_MASKING);
            wr_u64(vmcb_pa, VMCB_IOPM_BASE_PA, shared.iopm_pa);
            wr_u64(vmcb_pa, VMCB_MSRPM_BASE_PA, shared.msrpm_pa);
            wr_u32(vmcb_pa, VMCB_GUEST_ASID, asid.max(1));
            wr_u8(vmcb_pa, VMCB_TLB_CONTROL, 1);
            wr_u64(vmcb_pa, VMCB_NP_ENABLE, 1);
            wr_u64(vmcb_pa, VMCB_N_CR3, shared.npt_root_pa);
            crate::guest_clock::resume(vmcb_pa, capture_tsc, capture_hz, now_tsc);
            crate::vm_snapshot_host::restore_vcpu_to_vmcb_full(
                vmcb_pa,
                vc_snap,
                &mut ctx.regs,
                &mut ctx.guest_fx,
                &mut ctx.guest_xcr0,
            );
        }
        if let Some(meta) = smp_meta {
            ctx.apic_base = meta.apic_base;
            ctx.halted = meta.halted && !meta.capturing;
            ctx.vlapic.restore_state(
                &VlapicState {
                    x2apic: meta.x2apic,
                    tpr: meta.lapic.tpr,
                    ldr: meta.lapic.ldr,
                    dfr: meta.lapic.dfr,
                    svr: meta.lapic.svr,
                    icr_lo: meta.lapic.icr_lo,
                    icr_hi: meta.lapic.icr_hi,
                    lvt: meta.lapic.lvt,
                    timer_init: meta.lapic.timer_init,
                    timer_dcr: meta.lapic.timer_dcr,
                    timer_remaining_tsc: meta.timer_remaining_tsc,
                    timer_period_tsc: meta.timer_period_tsc,
                    isr: meta.isr,
                },
                now_tsc,
            );
        }
        ctx.local_npt_gen = shared.npt_gen.newest();
        ctx.vmcb_asid = ctx.asid.max(1);
        ctx.vmcb_clean = 0;
        ctx.initialized = true;
        ctx
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in super::super) enum VcpuSliceResult {
    Preempted,
    Halted { deadline_tsc: Option<u64> },
    Exited,
}
