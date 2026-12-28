use core::arch::x86_64::__cpuid_count;
use core::sync::atomic::Ordering;

use cranos_runtime::guest_apics::topology;
use cranos_runtime::win_platform::{CLOCK_PAGE, clock_page};

use super::super::api::*;
use super::super::processors::*;
use crate::cpu;
use crate::svm::{SAVE_CR4, SAVE_RAX, SAVE_RIP, rd_u64, wr_u64};

impl Guest<'_> {
    pub(super) fn handle_cpuid(
        &mut self,
        b: &mut Boot,
        p: &mut Processor,
        rip: u64,
        next_rip: u64,
    ) {
        let vmcb = p.vmcb;
        let me = p.id;
        let leaf = unsafe { rd_u64(vmcb, SAVE_RAX) } as u32;
        let sub = p.regs.rcx as u32;
        let (eax, ebx, ecx, edx) = if let Some(hv) = b.exec.hyperv.cpuid(leaf) {
            hv
        } else if leaf == CLOCK_PAGE {
            UEFI_CLOCK_READS.fetch_add(1, Ordering::Relaxed);
            UEFI_CLOCK_READ_NS.store(cpu::now_nanos(), Ordering::Relaxed);
            clock_page(crate::local_time::guest_ns())
        } else {
            let res = __cpuid_count(leaf, sub);
            let (a, reg_b, mut c, mut d) = (res.eax, res.ebx, res.ecx, res.edx);
            match leaf {
                0x0000_0001 => {
                    let g_cr4 = unsafe { rd_u64(vmcb, SAVE_CR4) };
                    // OSXSAVE synced to guest CR4,
                    // mask MONITOR/MWAIT (3), VMX (5), PDCM (15), PCID (17).
                    c = (c | (1 << 31) | (1 << 21))
                        & !((1 << 3) | (1 << 5) | (1 << 15) | (1 << 17) | (1 << 27));
                    if (g_cr4 & (1 << 18)) != 0 {
                        c |= 1 << 27;
                    }
                    d |= (1 << 9) | (1 << 12) | (1 << 16);
                }
                0x8000_0001 => {
                    // Clear SVM (bit 2) and TopologyExtensions (bit 22)
                    // so Windows does not hit BugCheck 0x3E (MULTIPROCESSOR_CONFIGURATION_NOT_SUPPORTED).
                    c &= !((1 << 2) | (1 << 22));
                }
                0x8000_0007 => {
                    d |= 1 << 8;
                }
                _ => {}
            }
            topology(leaf, sub, me, b.apics.count(), [a, reg_b, c, d]).into()
        };
        unsafe {
            wr_u64(vmcb, SAVE_RAX, u64::from(eax));
            p.regs.rbx = u64::from(ebx);
            p.regs.rcx = u64::from(ecx);
            p.regs.rdx = u64::from(edx);
            let adv = if next_rip != 0 && next_rip != rip {
                next_rip
            } else {
                rip.wrapping_add(2)
            };
            wr_u64(vmcb, SAVE_RIP, adv);
        }
    }
}
