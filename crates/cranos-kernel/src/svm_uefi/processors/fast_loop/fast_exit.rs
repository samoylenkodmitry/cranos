use cranos_runtime::win_platform::{HV_X64_MSR_EOI, HV_X64_MSR_TPR};

use crate::svm::{
    SAVE_RAX, SAVE_RIP, VMCB_CLEAN_TPR_IRQ, VMCB_EXITINFO1, VMCB_INT_CTL, VMCB_NEXT_RIP,
    VMEXIT_MSR, VMEXIT_PAUSE, rd_u32, rd_u64, wr_u32, wr_u64,
};

use super::super::pool::PooledRun;
use super::super::vcpu::Processor;

pub(super) enum FastExitPlan {
    Pause,
    MsrRead(u64),
    MsrWriteSpecCtrl(u64),
    MsrWriteNop,
    MsrWriteTscAux(u64),
    MsrWriteFastEoi,
    MsrWriteTpr {
        cur: u32,
        new_v_tpr: u32,
        old_v_tpr: u32,
    },
}

#[inline]
pub(super) fn service_host_interrupt() {
    let host_if: u64;
    unsafe {
        core::arch::asm!("pushfq; pop {}", out(reg) host_if, options(nomem));
        if (host_if & 0x200) == 0 {
            core::arch::asm!("sti; nop; nop; cli", options(nomem, nostack));
        } else {
            core::arch::asm!("nop; nop", options(nomem, nostack));
        }
    }
}

impl PooledRun<'_> {
    // Pure side-effect-free classification of processor-private MSRs, safe Hyper-V TPR/EOI
    // accesses, and `PAUSE` so unhandled exits bail out before paying an NPT shootdown re-entry.
    #[inline]
    pub(super) fn classify_fast_in_guest_exit(
        &self,
        p: &Processor,
        code: u64,
        irr_unmask_prio: u8,
        fast_eoi_safe: bool,
    ) -> Option<FastExitPlan> {
        match code {
            VMEXIT_PAUSE => Some(FastExitPlan::Pause),
            VMEXIT_MSR => {
                let vmcb = p.vmcb;
                let is_write = (unsafe { rd_u64(vmcb, VMCB_EXITINFO1) } & 1) != 0;
                let msr = p.regs.rcx as u32;
                if is_write {
                    let val = (unsafe { rd_u64(vmcb, SAVE_RAX) } & 0xFFFF_FFFF)
                        | ((p.regs.rdx & 0xFFFF_FFFF) << 32);
                    match msr {
                        0x0048 => Some(FastExitPlan::MsrWriteSpecCtrl(val & 0x7)),
                        0x0049 => Some(FastExitPlan::MsrWriteNop),
                        0xC000_0103 => Some(FastExitPlan::MsrWriteTscAux(val & 0xFFFF_FFFF)),
                        HV_X64_MSR_EOI => (fast_eoi_safe && p.pending_fast_eois == 0)
                            .then_some(FastExitPlan::MsrWriteFastEoi),
                        HV_X64_MSR_TPR => {
                            let cur = unsafe { rd_u32(vmcb, VMCB_INT_CTL) };
                            let old_v_tpr = cur & 0xF;
                            let new_v_tpr = ((val as u32) >> 4) & 0xF;
                            (!(new_v_tpr < old_v_tpr && (new_v_tpr as u8) < irr_unmask_prio))
                                .then_some(FastExitPlan::MsrWriteTpr {
                                    cur,
                                    new_v_tpr,
                                    old_v_tpr,
                                })
                        }
                        _ => None,
                    }
                } else {
                    let val = match msr {
                        0x0048 => p.spec_ctrl,
                        0x0049 => 0,
                        0xC000_0103 => p.tsc_aux,
                        0x008B => self.host_ucode_rev,
                        0xC001_0114 => 0x0000_0010,
                        0x01A0 => 0x0000_0001,
                        HV_X64_MSR_EOI => 0,
                        HV_X64_MSR_TPR => {
                            u64::from((unsafe { rd_u32(vmcb, VMCB_INT_CTL) } & 0xF) << 4)
                        }
                        _ => return None,
                    };
                    Some(FastExitPlan::MsrRead(val))
                }
            }
            _ => None,
        }
    }

    // Applies a classified fast exit without leaving `in_guest` or taking `self.run`; returns the
    // VMCB clean bits that must be invalidated.
    #[inline]
    pub(super) fn apply_fast_in_guest_exit(p: &mut Processor, plan: FastExitPlan) -> u32 {
        let vmcb = p.vmcb;
        let mut dirty_clean = 0u32;
        match plan {
            FastExitPlan::Pause => return 0,
            FastExitPlan::MsrRead(val) => {
                unsafe { wr_u64(vmcb, SAVE_RAX, val & 0xFFFF_FFFF) };
                p.regs.rdx = val >> 32;
            }
            FastExitPlan::MsrWriteSpecCtrl(val) => p.spec_ctrl = val,
            FastExitPlan::MsrWriteNop => {}
            FastExitPlan::MsrWriteTscAux(val) => p.tsc_aux = val,
            FastExitPlan::MsrWriteFastEoi => p.pending_fast_eois = 1,
            FastExitPlan::MsrWriteTpr {
                cur,
                new_v_tpr,
                old_v_tpr,
            } => {
                if new_v_tpr != old_v_tpr {
                    unsafe { wr_u32(vmcb, VMCB_INT_CTL, (cur & !0xFF) | new_v_tpr) };
                    dirty_clean = VMCB_CLEAN_TPR_IRQ;
                }
            }
        }
        unsafe {
            let rip = rd_u64(vmcb, SAVE_RIP);
            let next_rip = rd_u64(vmcb, VMCB_NEXT_RIP);
            let adv = if next_rip != 0 && next_rip != rip {
                next_rip
            } else {
                rip.wrapping_add(2)
            };
            wr_u64(vmcb, SAVE_RIP, adv);
        }
        dirty_clean
    }
}
