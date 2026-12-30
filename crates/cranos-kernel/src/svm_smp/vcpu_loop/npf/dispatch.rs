use core::sync::atomic::Ordering;

use cranos_runtime::vlapic::IcrAction;

use super::super::super::slots::{ExitStat, LAPIC_BASE, LAPIC_END};
use super::super::super::vcpu::VcpuSliceResult;
use super::super::slice::{LoopAction, SliceCtx};
use super::device::NpfExitInfo;
use crate::svm::{SAVE_CR3, SAVE_RAX, SAVE_RIP, rd_u64, wr_u64};
use crate::svm_mmio::MmioOp;

impl SliceCtx<'_, '_> {
    #[inline(always)]
    pub(in super::super) fn handle_npf(
        &mut self,
        exit_code: u64,
        exit_info1: u64,
        exit_info2: u64,
    ) -> LoopAction {
        if let Some(action) = self.try_handle_ram_fault(exit_info1, exit_info2) {
            return action;
        }
        let v = self.v;
        let vcpu_id = self.vcpu_id;
        let shared = self.shared;
        let notify = self.notify;

        unsafe {
            let cr3 = rd_u64(v, SAVE_CR3);
            let rip = rd_u64(v, SAVE_RIP);
            let mut rax = rd_u64(v, SAVE_RAX);
            let site = crate::svm_mmio::NpfInsnSite {
                vmcb: v,
                cr3,
                rip,
                gpa: exit_info2,
            };
            if (LAPIC_BASE..LAPIC_END).contains(&exit_info2) {
                self.local_exits.inc(ExitStat::NpfLapic);
                // Lock-free per-vCPU virtual xAPIC register access.
                let mut icr_action = IcrAction::None;
                let now_tsc = core::arch::x86_64::_rdtsc();
                let irr_snap = notify.snapshot_irr();
                let ilen = crate::svm_mmio::emulate_npf_access(
                    &shared.mem,
                    site,
                    &mut rax,
                    self.regs,
                    |op| match op {
                        MmioOp::Read(addr, _) => {
                            (LAPIC_BASE..LAPIC_END).contains(&addr).then(|| {
                                self.vlapic
                                    .read32((addr - LAPIC_BASE) as u32, now_tsc, &irr_snap)
                            })
                        }
                        MmioOp::Write(addr, _, val) => {
                            if !(LAPIC_BASE..LAPIC_END).contains(&addr) {
                                return None;
                            }
                            let off = (addr - LAPIC_BASE) as u32;
                            if off == 0x0D0 {
                                notify.ldr.store(val & 0xFF00_0000, Ordering::Release);
                            }
                            icr_action = self.vlapic.write32(off, val, now_tsc);
                            Some(0)
                        }
                    },
                );
                if let Some(ilen) = ilen {
                    wr_u64(v, SAVE_RAX, rax);
                    wr_u64(v, SAVE_RIP, rip.wrapping_add(ilen));
                    if !matches!(icr_action, IcrAction::None) {
                        shared.dispatch_icr(vcpu_id, icr_action, self.local_exits);
                    }
                    LoopAction::Continue
                } else {
                    shared.stop.store(true, Ordering::Release);
                    shared.wake_all_aps();
                    LoopAction::Break(VcpuSliceResult::Exited)
                }
            } else {
                let exit = NpfExitInfo {
                    exit_code,
                    exit_info1,
                    exit_info2,
                };
                self.handle_device_npf(exit, site, rax)
            }
        }
    }
}
