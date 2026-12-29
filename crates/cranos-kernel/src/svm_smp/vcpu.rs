use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::vlapic::{
    APIC_BASE_EN, APIC_BASE_EXTD, HaltPollState, VirtualLapic, VlapicState,
};
use cranos_runtime::vm_snapshot::{SmpVcpuSnapshot, VcpuSnapshot};

use super::shared::SmpShared;
use super::slots::{
    BASE_MISC1_INTERCEPTS, HALT_POLL_MAX_US, HALT_POLL_START_US, INTERCEPT_VINTR, LocalExitCounts,
    V_IRQ_ARM,
};
use crate::svm::{
    EFER_LMA, EFER_LME, EFER_NXE, EFER_SVME, GuestRegs, INTERCEPT_XSETBV, SAVE_CPL, SAVE_CR0,
    SAVE_CR3, SAVE_CR4, SAVE_CS, SAVE_DR6, SAVE_DR7, SAVE_DS, SAVE_EFER, SAVE_ES, SAVE_FS,
    SAVE_G_PAT, SAVE_GDTR, SAVE_GS, SAVE_IDTR, SAVE_LDTR, SAVE_RAX, SAVE_RFLAGS, SAVE_RIP,
    SAVE_RSP, SAVE_SS, SAVE_TR, V_INTR_MASKING, VMCB_CLEAN_INTERCEPTS, VMCB_CLEAN_TPR_IRQ,
    VMCB_GUEST_ASID, VMCB_INT_CTL, VMCB_INTERCEPT_EXCEPTIONS, VMCB_INTERCEPT_MISC1,
    VMCB_INTERCEPT_MISC2, VMCB_IOPM_BASE_PA, VMCB_MSRPM_BASE_PA, VMCB_N_CR3, VMCB_NP_ENABLE,
    VMCB_TLB_CONTROL, XsaveState, wr_u8, wr_u32, wr_u64, write_seg,
};

pub(super) unsafe fn init_vmcb_64_bsp(
    v: u64,
    shared: &SmpShared<'_>,
    entry_gpa: u64,
    initial_rsp: u64,
    intercept_xsetbv: bool,
    asid: u32,
) {
    unsafe {
        core::ptr::write_bytes(v as *mut u8, 0, 4096);
        wr_u32(v, VMCB_INTERCEPT_EXCEPTIONS, 1 << 8);
        wr_u32(v, VMCB_INTERCEPT_MISC1, BASE_MISC1_INTERCEPTS);
        wr_u32(
            v,
            VMCB_INTERCEPT_MISC2,
            (1 << 0)
                | (1 << 1)
                | if intercept_xsetbv {
                    INTERCEPT_XSETBV
                } else {
                    0
                },
        );
        wr_u32(v, VMCB_INT_CTL, V_INTR_MASKING);
        wr_u64(v, VMCB_IOPM_BASE_PA, shared.iopm_pa);
        wr_u64(v, VMCB_MSRPM_BASE_PA, shared.msrpm_pa);
        wr_u32(v, VMCB_GUEST_ASID, asid.max(1));
        wr_u8(v, VMCB_TLB_CONTROL, 1);
        wr_u64(v, VMCB_NP_ENABLE, 1);
        wr_u64(v, VMCB_N_CR3, shared.npt_root_pa);

        // Linux GDT was written at GPA 0x1800 (`0x10` = 64-bit code, `0x18` = data).
        write_seg(v, SAVE_ES, 0x18, 0x0093, 0xFFFF_FFFF, 0);
        write_seg(v, SAVE_CS, 0x10, 0x029B, 0xFFFF_FFFF, 0);
        write_seg(v, SAVE_SS, 0x18, 0x0093, 0xFFFF_FFFF, 0);
        write_seg(v, SAVE_DS, 0x18, 0x0093, 0xFFFF_FFFF, 0);
        write_seg(v, SAVE_GDTR, 0, 0, 0x1F, 0x1800);
        write_seg(v, SAVE_IDTR, 0, 0, 0, 0);
        wr_u8(v, SAVE_CPL, 0);
        wr_u64(v, SAVE_EFER, EFER_SVME | EFER_NXE | EFER_LMA | EFER_LME);
        wr_u64(v, SAVE_CR4, (1 << 10) | (1 << 9) | (1 << 5) | (1 << 4));
        wr_u64(v, SAVE_CR3, 0x2000);
        wr_u64(v, SAVE_CR0, (1 << 31) | (1 << 4) | 1);
        wr_u64(v, SAVE_DR7, 0x0400);
        wr_u64(v, SAVE_DR6, 0xFFFF_0FF0);
        wr_u64(v, SAVE_RFLAGS, 0x0002);
        wr_u64(v, SAVE_RIP, entry_gpa);
        wr_u64(v, SAVE_RSP, initial_rsp);
        wr_u64(v, SAVE_RAX, 0);
        wr_u64(v, SAVE_G_PAT, 0x0007_0406_0007_0406);
    }
}

pub(super) unsafe fn init_vmcb_real_mode_sipi(
    v: u64,
    shared: &SmpShared<'_>,
    sipi_vector: u8,
    intercept_xsetbv: bool,
    asid: u32,
) {
    unsafe {
        core::ptr::write_bytes(v as *mut u8, 0, 4096);
        wr_u32(v, VMCB_INTERCEPT_EXCEPTIONS, 1 << 8);
        wr_u32(v, VMCB_INTERCEPT_MISC1, BASE_MISC1_INTERCEPTS);
        wr_u32(
            v,
            VMCB_INTERCEPT_MISC2,
            (1 << 0)
                | (1 << 1)
                | if intercept_xsetbv {
                    INTERCEPT_XSETBV
                } else {
                    0
                },
        );
        wr_u32(v, VMCB_INT_CTL, V_INTR_MASKING);
        wr_u64(v, VMCB_IOPM_BASE_PA, shared.iopm_pa);
        wr_u64(v, VMCB_MSRPM_BASE_PA, shared.msrpm_pa);
        wr_u32(v, VMCB_GUEST_ASID, asid.max(1));
        wr_u8(v, VMCB_TLB_CONTROL, 1);
        wr_u64(v, VMCB_NP_ENABLE, 1);
        wr_u64(v, VMCB_N_CR3, shared.npt_root_pa);

        let cs_sel = (sipi_vector as u16) << 8;
        let cs_base = (sipi_vector as u64) << 12;
        write_seg(v, SAVE_CS, cs_sel, 0x009B, 0xFFFF, cs_base);
        write_seg(v, SAVE_ES, 0, 0x0093, 0xFFFF, 0);
        write_seg(v, SAVE_SS, 0, 0x0093, 0xFFFF, 0);
        write_seg(v, SAVE_DS, 0, 0x0093, 0xFFFF, 0);
        write_seg(v, SAVE_FS, 0, 0x0093, 0xFFFF, 0);
        write_seg(v, SAVE_GS, 0, 0x0093, 0xFFFF, 0);
        write_seg(v, SAVE_GDTR, 0, 0, 0xFFFF, 0);
        write_seg(v, SAVE_LDTR, 0, 0x0082, 0xFFFF, 0);
        write_seg(v, SAVE_IDTR, 0, 0, 0xFFFF, 0);
        write_seg(v, SAVE_TR, 0, 0x008B, 0xFFFF, 0);
        wr_u8(v, SAVE_CPL, 0);
        wr_u64(v, SAVE_EFER, EFER_SVME);
        wr_u64(v, SAVE_CR4, 0);
        wr_u64(v, SAVE_CR3, 0);
        wr_u64(v, SAVE_CR0, 0x0010); // ET=1, real mode (PE=0, PG=0)
        wr_u64(v, SAVE_DR7, 0x0400);
        wr_u64(v, SAVE_DR6, 0xFFFF_0FF0);
        wr_u64(v, SAVE_RFLAGS, 0x0002);
        wr_u64(v, SAVE_RIP, 0);
        wr_u64(v, SAVE_RSP, 0);
        wr_u64(v, SAVE_RAX, 0);
        wr_u64(v, SAVE_G_PAT, 0x0007_0406_0007_0406);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ApHostTimer {
    Periodic1ms,
    Oneshot {
        deadline_tsc: Option<u64>,
        horizon_ms: u32,
        expired_possible: bool,
    },
}

const HALTED_SLEEP_MS: u32 = 100;

#[derive(Clone, Copy)]
pub(super) struct ApTimerFlags {
    pub(super) need_1ms_poll: bool,
    pub(super) halted: bool,
    pub(super) pooled_preempt_cap: bool,
}

pub(super) fn sync_ap_host_timer(
    vlapic: &VirtualLapic,
    now_tsc: u64,
    tsc_hz: u64,
    host_ticks_per_ms: u32,
    flags: ApTimerFlags,
    host_timer: &mut ApHostTimer,
) {
    let ApTimerFlags {
        need_1ms_poll,
        halted,
        pooled_preempt_cap,
    } = flags;
    let max_horizon_ms = if need_1ms_poll {
        1
    } else if halted {
        HALTED_SLEEP_MS
    } else if pooled_preempt_cap {
        2
    } else {
        4
    };
    let cap_ms = if need_1ms_poll {
        1
    } else if halted {
        HALTED_SLEEP_MS
    } else if pooled_preempt_cap {
        2
    } else {
        16
    };
    if let Some(deadline) = vlapic.next_timer_deadline()
        && let Some(rem) = vlapic.remaining_timer_cycles(now_tsc)
        && let Some(ticks) =
            cranos_runtime::vlapic::oneshot_host_lapic_ticks(rem, tsc_hz, host_ticks_per_ms, cap_ms)
    {
        let desired = ApHostTimer::Oneshot {
            deadline_tsc: Some(deadline),
            horizon_ms: cap_ms,
            expired_possible: false,
        };
        if *host_timer != desired {
            crate::smp::arm_ap_oneshot_timer_ticks(ticks);
            *host_timer = desired;
        }
        return;
    }
    if !need_1ms_poll && host_ticks_per_ms > 0 {
        let desired = ApHostTimer::Oneshot {
            deadline_tsc: None,
            horizon_ms: max_horizon_ms,
            expired_possible: false,
        };
        if *host_timer != desired {
            crate::smp::arm_ap_oneshot_timer_ticks(
                host_ticks_per_ms.saturating_mul(max_horizon_ms).max(1),
            );
            *host_timer = desired;
        }
        return;
    }
    if *host_timer != ApHostTimer::Periodic1ms {
        crate::smp::restore_ap_periodic_timer();
        *host_timer = ApHostTimer::Periodic1ms;
    }
}

#[inline]
pub(super) unsafe fn arm_vintr(v: u64, vec: u8, vintr_armed: &mut bool, vmcb_clean: &mut u32) {
    if !*vintr_armed {
        unsafe {
            wr_u32(v, VMCB_INT_CTL, V_IRQ_ARM);
            wr_u8(v, VMCB_INT_CTL + 4, vec);
            wr_u32(
                v,
                VMCB_INTERCEPT_MISC1,
                BASE_MISC1_INTERCEPTS | INTERCEPT_VINTR,
            );
        }
        *vintr_armed = true;
        *vmcb_clean &= !(VMCB_CLEAN_INTERCEPTS | VMCB_CLEAN_TPR_IRQ);
    }
}

#[inline]
pub(super) unsafe fn clear_vintr(v: u64, vintr_armed: &mut bool, vmcb_clean: &mut u32) {
    if *vintr_armed {
        unsafe {
            wr_u32(v, VMCB_INT_CTL, V_INTR_MASKING);
            wr_u32(v, VMCB_INTERCEPT_MISC1, BASE_MISC1_INTERCEPTS);
        }
        *vintr_armed = false;
        *vmcb_clean &= !(VMCB_CLEAN_INTERCEPTS | VMCB_CLEAN_TPR_IRQ);
    }
}

pub(super) struct ApHostContext {
    pub(super) host_apic_id: u32,
    pub(super) hsave_pa: u64,
    pub(super) host_vmcb_pa: u64,
    pub(super) host_fx: XsaveState,
    pub(super) host_xsave: Option<crate::svm::HostXsaveCaps>,
    pub(super) host_ticks_per_ms: u32,
    pub(super) host_timer: ApHostTimer,
    pub(super) last_vmcb_pa: u64,
    pub(super) vmcb_clean_supported: bool,
    pub(super) flush_by_asid: bool,
    pub(super) policy_epoch: u64,
}

#[derive(Clone, Copy)]
pub(super) struct SnapshotVcpuRestore {
    pub(super) capture_tsc: u64,
    pub(super) capture_hz: u64,
    pub(super) now_tsc: u64,
    pub(super) intercept_xsetbv: bool,
}

pub(super) struct VcpuExecContext {
    pub(super) vcpu_id: u8,
    pub(super) vmcb_pa: u64,
    pub(super) asid: u32,
    pub(super) vmcb_asid: u32,
    pub(super) last_host_apic_id: u32,
    pub(super) initialized: bool,
    pub(super) force_tlb_flush: bool,
    pub(super) entry_gpa: u64,
    pub(super) initial_rsi: u64,
    pub(super) initial_rsp: u64,
    pub(super) regs: GuestRegs,
    pub(super) guest_fx: XsaveState,
    pub(super) guest_xcr0: u64,
    pub(super) vlapic: VirtualLapic,
    pub(super) apic_base: u64,
    pub(super) local_npt_gen: u64,
    pub(super) halted: bool,
    pub(super) waiting_pooled_vfs: bool,
    pub(super) vintr_armed: bool,
    pub(super) vmcb_clean: u32,
    pub(super) local_exits: LocalExitCounts,
    pub(super) halt_poll: HaltPollState,
    pub(super) present_buf: Vec<u8>,
}

impl VcpuExecContext {
    pub(super) fn new(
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

    pub(super) unsafe fn ensure_initialized(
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

    pub(super) unsafe fn from_snapshot(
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
pub(super) enum VcpuSliceResult {
    Preempted,
    Halted { deadline_tsc: Option<u64> },
    Exited,
}
