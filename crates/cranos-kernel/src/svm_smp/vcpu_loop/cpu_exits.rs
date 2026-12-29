use core::arch::asm;
use core::sync::atomic::Ordering;

use cranos_runtime::svm_msrpm::{GUEST_MTRR_DEF_TYPE, MSR_MTRR_DEF_TYPE};
use cranos_runtime::vlapic::{
    APIC_BASE_EN, APIC_BASE_EXTD, IcrAction, X2APIC_MSR_BASE, X2APIC_MSR_END,
};

use super::super::slots::{ExitStat, VMEXIT_VINTR};
use super::super::vcpu::{ApHostTimer, VcpuSliceResult, clear_vintr};
use super::slice::{LoopAction, SliceCtx};
use crate::svm::{
    EFER_SVME, MSR_EFER, SAVE_CR4, SAVE_CSTAR, SAVE_EFER, SAVE_FS_BASE, SAVE_G_PAT, SAVE_GS_BASE,
    SAVE_KERNEL_GS_BASE, SAVE_LSTAR, SAVE_RAX, SAVE_RFLAGS, SAVE_RIP, SAVE_SFMASK, SAVE_STAR,
    VMCB_CLEAN_CRX, VMCB_CLEAN_NP, VMCB_INT_SHADOW, VMCB_NEXT_RIP, VMEXIT_CPUID, VMEXIT_HLT,
    VMEXIT_INTR, VMEXIT_MSR, VMEXIT_NMI, VMEXIT_PAUSE, VMEXIT_XSETBV, handle_guest_xsetbv, rd_u64,
    wr_u64,
};

impl SliceCtx<'_, '_> {
    #[inline(always)]
    pub(super) fn handle_cpu_exit(&mut self, exit_code: u64, exit_info1: u64) -> LoopAction {
        let v = self.v;
        let vcpu_id = self.vcpu_id;
        let shared = self.shared;
        let notify = self.notify;

        unsafe {
            match exit_code {
                VMEXIT_INTR | VMEXIT_NMI => {
                    self.local_exits.inc(ExitStat::Intr);
                    if let ApHostTimer::Oneshot {
                        expired_possible, ..
                    } = &mut self.host_timer
                    {
                        *expired_possible = true;
                    }
                    let host_if: u64;
                    asm!("pushfq; pop {}", out(reg) host_if, options(nomem));
                    if (host_if & 0x200) == 0 {
                        asm!("sti; nop; nop; cli", options(nomem, nostack));
                    } else {
                        asm!("nop; nop", options(nomem, nostack));
                    }
                }
                VMEXIT_VINTR => {
                    self.local_exits.inc(ExitStat::Vintr);
                    clear_vintr(v, &mut self.vintr_armed, &mut self.vmcb_clean);
                }
                VMEXIT_CPUID => {
                    self.local_exits.inc(ExitStat::Cpuid);
                    let leaf = rd_u64(v, SAVE_RAX) as u32;
                    let sub = self.regs.rcx as u32;
                    let (mut a, mut b, mut c, mut d) = match leaf {
                        0x4000_0000 => (0x4000_0000, 0x6E61_7243, 0x694D_534F, 0x566F_7263),
                        0xB => cranos_runtime::vlapic::cpuid_x2apic_topology_leaf(
                            sub,
                            vcpu_id,
                            shared.vcpu_count,
                        ),
                        0xD => cranos_runtime::svm_xstate::cpuid_xsave_leaf(
                            sub,
                            self.guest_xcr0,
                            self.host_xsave.map_or(0, |x| x.host_sub1_eax),
                            self.host_xsave.is_some(),
                        ),
                        0xA | 0xC | 0xF | 0x10 | 0x1F | 0x8000_001D | 0x8000_001E | 0x8000_001F => {
                            (0, 0, 0, 0)
                        }
                        _ => crate::ring0::cpuid_read(leaf, sub),
                    };
                    if leaf == 0 {
                        a = a.min(if self.host_xsave.is_some() { 0xD } else { 0xB });
                    } else if leaf == 1 {
                        c = cranos_runtime::svm_xstate::filter_cpuid_leaf1_ecx(
                            c,
                            rd_u64(v, SAVE_CR4),
                            self.host_xsave.is_some(),
                            true,
                        );
                        b = (b & 0x0000_FFFF)
                            | ((vcpu_id as u32) << 24)
                            | ((shared.vcpu_count as u32) << 16);
                        d |= (1 << 9) | (1 << 28);
                    } else if leaf == 7 && sub == 0 {
                        b = cranos_runtime::svm_xstate::filter_cpuid_leaf7_ebx(
                            b,
                            self.host_xsave.is_some(),
                            true,
                        );
                        c &= !(1 << 22); // Hide RDPID (host TSC_AUX is not virtualized per vCPU)
                        d = cranos_runtime::svm_xstate::filter_cpuid_leaf7_edx(d);
                    } else if leaf == 0x8000_0001 {
                        // Hide nested SVM, IBS, SKINIT, WDT, TopoExt, unemulated PMU/uncore, MONITORX.
                        c &= !((1 << 2)
                            | (1 << 10)
                            | (1 << 12)
                            | (1 << 13)
                            | (1 << 22)
                            | (1 << 23)
                            | (1 << 24)
                            | (1 << 28)
                            | (1 << 29));
                        d &= !(1 << 27); // Hide RDTSCP (host TSC_AUX is not virtualized per vCPU)
                    } else if leaf == 0x8000_0008 {
                        b = cranos_runtime::svm_xstate::filter_cpuid_ext8_ebx(b);
                        // NC = vcpu_count - 1; ApicIdSize = 3 bits (up to 8 vCPUs).
                        c = (c & !0xFFFF)
                            | (3 << 12)
                            | ((shared.vcpu_count.saturating_sub(1)) as u32);
                    }
                    wr_u64(v, SAVE_RAX, a as u64);
                    self.regs.rbx = b as u64;
                    self.regs.rcx = c as u64;
                    self.regs.rdx = d as u64;
                    let nrip = rd_u64(v, VMCB_NEXT_RIP);
                    wr_u64(
                        v,
                        SAVE_RIP,
                        if nrip != 0 {
                            nrip
                        } else {
                            rd_u64(v, SAVE_RIP) + 2
                        },
                    );
                }
                VMEXIT_XSETBV => {
                    self.local_exits.inc(ExitStat::Xsetbv);
                    handle_guest_xsetbv(v, self.regs, self.host_xsave, &mut self.guest_xcr0);
                }
                VMEXIT_MSR => {
                    let msr = self.regs.rcx as u32;
                    let is_write = (exit_info1 & 1) != 0;
                    if (X2APIC_MSR_BASE..=X2APIC_MSR_END).contains(&msr) && self.vlapic.is_x2apic()
                    {
                        self.local_exits.inc(ExitStat::X2apicMsr);
                        if is_write {
                            let val = (rd_u64(v, SAVE_RAX) & 0xFFFF_FFFF) | (self.regs.rdx << 32);
                            let now_tsc = if msr == 0x838 {
                                core::arch::x86_64::_rdtsc()
                            } else {
                                0
                            };
                            if let Some(action) = self.vlapic.x2apic_write_msr(msr, val, now_tsc)
                                && !matches!(action, IcrAction::None)
                            {
                                shared.dispatch_icr(vcpu_id, action, self.local_exits);
                            }
                        } else {
                            let now_tsc = if msr == 0x839 {
                                core::arch::x86_64::_rdtsc()
                            } else {
                                0
                            };
                            let irr_snap = if (0x820..=0x827).contains(&msr) {
                                notify.snapshot_irr()
                            } else {
                                [0; 4]
                            };
                            let val = self
                                .vlapic
                                .x2apic_read_msr(msr, now_tsc, &irr_snap)
                                .unwrap_or(0);
                            wr_u64(v, SAVE_RAX, val & 0xFFFF_FFFF);
                            self.regs.rdx = val >> 32;
                        }
                    } else if is_write {
                        self.local_exits.inc(ExitStat::Msr);
                        let val = (rd_u64(v, SAVE_RAX) & 0xFFFF_FFFF) | (self.regs.rdx << 32);
                        match msr {
                            MSR_EFER => {
                                wr_u64(v, SAVE_EFER, val | EFER_SVME);
                                self.vmcb_clean &= !VMCB_CLEAN_CRX;
                            }
                            0x0000_001B => {
                                self.apic_base = val;
                                let x2 = (val & (APIC_BASE_EN | APIC_BASE_EXTD))
                                    == (APIC_BASE_EN | APIC_BASE_EXTD);
                                self.vlapic.set_x2apic(x2);
                            }
                            0x0000_0277 => {
                                wr_u64(v, SAVE_G_PAT, val);
                                self.vmcb_clean &= !VMCB_CLEAN_NP;
                            }
                            0xC000_0081 => wr_u64(v, SAVE_STAR, val),
                            0xC000_0082 => wr_u64(v, SAVE_LSTAR, val),
                            0xC000_0083 => wr_u64(v, SAVE_CSTAR, val),
                            0xC000_0084 => wr_u64(v, SAVE_SFMASK, val),
                            0xC000_0100 => wr_u64(v, SAVE_FS_BASE, val),
                            0xC000_0101 => wr_u64(v, SAVE_GS_BASE, val),
                            0xC000_0102 => wr_u64(v, SAVE_KERNEL_GS_BASE, val),
                            _ => {}
                        }
                    } else {
                        self.local_exits.inc(ExitStat::Msr);
                        let val = match msr {
                            MSR_EFER => rd_u64(v, SAVE_EFER) & !EFER_SVME,
                            0x0000_001B => self.apic_base,
                            0x0000_0277 => rd_u64(v, SAVE_G_PAT),
                            MSR_MTRR_DEF_TYPE => GUEST_MTRR_DEF_TYPE,
                            0xC000_0081 => rd_u64(v, SAVE_STAR),
                            0xC000_0082 => rd_u64(v, SAVE_LSTAR),
                            0xC000_0083 => rd_u64(v, SAVE_CSTAR),
                            0xC000_0084 => rd_u64(v, SAVE_SFMASK),
                            0xC000_0100 => rd_u64(v, SAVE_FS_BASE),
                            0xC000_0101 => rd_u64(v, SAVE_GS_BASE),
                            0xC000_0102 => rd_u64(v, SAVE_KERNEL_GS_BASE),
                            crate::pci_passthrough::MSR_FAM10H_MMIO_CONF_BASE
                                if shared.direct_gpu =>
                            {
                                crate::pci_passthrough::VIRTUAL_ECAM_MSR_VALUE
                            }
                            _ => 0,
                        };
                        wr_u64(v, SAVE_RAX, val & 0xFFFF_FFFF);
                        self.regs.rdx = val >> 32;
                    }
                    let nrip = rd_u64(v, VMCB_NEXT_RIP);
                    wr_u64(
                        v,
                        SAVE_RIP,
                        if nrip != 0 {
                            nrip
                        } else {
                            rd_u64(v, SAVE_RIP) + 2
                        },
                    );
                }
                VMEXIT_PAUSE => {
                    let nrip = rd_u64(v, VMCB_NEXT_RIP);
                    wr_u64(
                        v,
                        SAVE_RIP,
                        if nrip != 0 {
                            nrip
                        } else {
                            rd_u64(v, SAVE_RIP) + 2
                        },
                    );
                }
                VMEXIT_HLT => {
                    self.local_exits.inc(ExitStat::Hlt);
                    let nrip = rd_u64(v, VMCB_NEXT_RIP);
                    let next_pc = if nrip != 0 {
                        nrip
                    } else {
                        rd_u64(v, SAVE_RIP) + 1
                    };
                    wr_u64(v, VMCB_INT_SHADOW, rd_u64(v, VMCB_INT_SHADOW) & !1);
                    wr_u64(v, SAVE_RIP, next_pc);
                    if (rd_u64(v, SAVE_RFLAGS) & (1 << 9)) == 0 {
                        // CLI + HLT on vCPU 0 means guest halted permanently.
                        if vcpu_id == 0 {
                            shared.stop.store(true, Ordering::Release);
                            shared.wake_all_aps();
                            return LoopAction::Break(VcpuSliceResult::Exited);
                        }
                    }
                    self.halted = true;
                }
                _ => {}
            }
        }
        LoopAction::Continue
    }
}
