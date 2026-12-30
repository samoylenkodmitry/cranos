use crate::cpu;
use crate::kprintln;
use crate::svm::{
    EFER_SVME, MSR_EFER, MSR_VM_HSAVE_PA, VMCB_CLEAN, VMCB_CLEAN_NP, VMCB_TLB_CONTROL, rdmsr,
    wr_u8, wr_u32, wrmsr,
};
use crate::svm_smp::Turn;
use crate::svm_uefi::api::{Boot, Guest, UEFI_STATUS};
use crate::svm_uefi::processors::{Processor, Processors};

impl Guest<'_> {
    pub(super) fn commit_vmcb_entry(
        &mut self,
        b: &mut Boot,
        all: &Processors,
        p: &mut Processor,
        core: &mut Turn,
        exits: u64,
    ) {
        let me = p.id;
        let vmcb = p.vmcb;
        // Run one VMRUN hardware step (cooperative BSP VMs MUST keep VMCB_CLEAN=0 and SVME=1).
        unsafe {
            if core.worker.is_none() {
                // Another guest of the desktop core can have used its own page before this step.
                let cur_efer = rdmsr(MSR_EFER);
                if (cur_efer & EFER_SVME) == 0 {
                    wrmsr(MSR_EFER, cur_efer | EFER_SVME);
                }
                wrmsr(MSR_VM_HSAVE_PA, core.hsave_pa);
            }
            // A piece of memory moved from the copy to this container. The old place must not stay in use.
            let mut need_tlb_flush = false;
            if b.npt.cow_fault_count() != p.flushed_moves {
                p.flushed_moves = b.npt.cow_fault_count();
                need_tlb_flush = true;
            }
            if exits == 0 {
                let total_us = cpu::now_nanos().saturating_sub(self.called_ns) / 1000;
                UEFI_STATUS.lock().start_us = total_us;
                if let Some(s) = b.start_prebuilt.take() {
                    kprintln!(
                        "[uefi-start] total={}us prep={}us copy={}us yield={}us({}) runs={} copy_mib={} known_pages={} flash={}us devices={}us",
                        total_us,
                        s.prep_us,
                        s.copy_us,
                        s.yield_us,
                        s.yields,
                        s.runs,
                        s.copy_bytes >> 20,
                        s.known_pages,
                        b.start_flash_us,
                        b.start_devices_us
                    );
                }
            }
            b.still &= !(1 << me);
            b.halted &= !(1 << me);
            // Another processor waits from here to the end of the run, so nothing between them takes the lock.
            if all.enters(p, core) {
                need_tlb_flush = true;
            }
            if need_tlb_flush {
                wr_u8(vmcb, VMCB_TLB_CONTROL, self.flush_tlb_ctrl);
                p.vmcb_clean &= !VMCB_CLEAN_NP;
            }
            wr_u32(
                vmcb,
                VMCB_CLEAN,
                if core.worker.is_some() && self.vmcb_clean_supported {
                    p.vmcb_clean
                } else {
                    0
                },
            );
        }
    }
}
