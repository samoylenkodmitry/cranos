use cranos_runtime::start_record::Part;

use super::super::slice::{LoopAction, SliceCtx};
use crate::svm::{VMCB_CLEAN_NP, VMCB_TLB_CONTROL, wr_u8};

enum NpfRamOutcome {
    Handled { record_part: bool },
    Oom,
    Unhandled,
}

impl SliceCtx<'_, '_> {
    fn flush_npt_tlb(&mut self, flush_ctrl: u8) {
        unsafe { wr_u8(self.v, VMCB_TLB_CONTROL, flush_ctrl) };
        self.vmcb_clean &= !VMCB_CLEAN_NP;
    }

    unsafe fn resolve_cow_fault(
        &mut self,
        exit_info2: u64,
        chunk_idx: Option<u32>,
        flush_ctrl: u8,
    ) -> NpfRamOutcome {
        enum CowStep<'a> {
            AlreadyUpgraded,
            Wait {
                owner: usize,
                chunk: u32,
            },
            Copy {
                src_hpa: u64,
                claim: Option<cranos_runtime::cow_in_flight::CowClaimGuard<'a>>,
            },
        }

        let v = self.v;
        let vcpu_id = self.vcpu_id;
        let shared = self.shared;

        loop {
            let step = {
                let guard = shared.npt.lock();
                match guard
                    .as_ref()
                    .and_then(|npt| npt.cow_source_hpa(exit_info2))
                {
                    Some(src_hpa) => {
                        if let Some(chunk) = chunk_idx {
                            match shared.cow_in_flight.try_claim(
                                vcpu_id as usize,
                                chunk,
                                shared.vcpu_count as usize,
                            ) {
                                Ok(claim) => CowStep::Copy {
                                    src_hpa,
                                    claim: Some(claim),
                                },
                                Err(owner) => CowStep::Wait { owner, chunk },
                            }
                        } else {
                            CowStep::Copy {
                                src_hpa,
                                claim: None,
                            }
                        }
                    }
                    None => CowStep::AlreadyUpgraded,
                }
            };
            match step {
                CowStep::AlreadyUpgraded => {
                    // Another vCPU already upgraded this CoW leaf to RW; flush
                    // this vCPU's stale RO NPT TLB entry and retry instruction.
                    self.flush_npt_tlb(flush_ctrl);
                    return NpfRamOutcome::Handled { record_part: false };
                }
                CowStep::Wait { owner, chunk } => {
                    if !shared
                        .cow_in_flight
                        .wait_until_clear(owner, chunk, &shared.stop)
                    {
                        self.flush_npt_tlb(flush_ctrl);
                        return NpfRamOutcome::Handled { record_part: false };
                    }
                }
                CowStep::Copy { src_hpa, mut claim } => {
                    if let Some(dst_hpa) = shared.alloc_sparse_frame() {
                        if !dst_hpa.is_multiple_of(cranos_runtime::npt_plan::PAGE_2M) {
                            shared.free_sparse_frame(dst_hpa);
                            return NpfRamOutcome::Unhandled;
                        }
                        unsafe { crate::npt::copy_page_2m(dst_hpa, src_hpa) };
                        let commit = {
                            let mut guard = shared.npt.lock();
                            let res = guard.as_mut().map(|npt| {
                                npt.commit_cow_frame(exit_info2, dst_hpa, || unsafe {
                                    shared.leave_old_pages_from(
                                        vcpu_id,
                                        v,
                                        flush_ctrl,
                                        &mut self.vmcb_clean,
                                        &mut self.local_npt_gen,
                                    );
                                })
                            });
                            drop(claim.take());
                            res
                        };
                        return match commit {
                            Some(Ok(true)) => NpfRamOutcome::Handled { record_part: true },
                            Some(Ok(false)) => {
                                shared.free_sparse_frame(dst_hpa);
                                self.flush_npt_tlb(flush_ctrl);
                                NpfRamOutcome::Handled { record_part: false }
                            }
                            _ => {
                                shared.free_sparse_frame(dst_hpa);
                                NpfRamOutcome::Unhandled
                            }
                        };
                    }
                    let already_done = {
                        let guard = shared.npt.lock();
                        let done = guard
                            .as_ref()
                            .is_some_and(|npt| !npt.is_cow_gpa(exit_info2));
                        drop(claim.take());
                        done
                    };
                    if already_done {
                        self.flush_npt_tlb(flush_ctrl);
                        return NpfRamOutcome::Handled { record_part: false };
                    }
                    return NpfRamOutcome::Oom;
                }
            }
        }
    }

    pub(super) fn try_handle_ram_fault(
        &mut self,
        exit_info1: u64,
        exit_info2: u64,
    ) -> Option<LoopAction> {
        let shared = self.shared;
        let demand_bm = shared.demand_bitmap.as_ref()?;
        let ram_off = shared.mem.layout().gpa_to_offset(exit_info2, 1)?;
        let flush_ctrl = if self.flush_by_asid { 3u8 } else { 1u8 };
        let is_copy = (exit_info1 & 0x03) == 0x03;

        let (began, outcome) = unsafe {
            let began = core::arch::x86_64::_rdtsc();
            let outcome = if is_copy {
                self.resolve_cow_fault(exit_info2, u32::try_from(ram_off >> 21).ok(), flush_ctrl)
            } else if shared.sparse_vm_id.is_some() {
                let chunk_idx = ram_off >> 21;
                if demand_bm.is_chunk_mapped(chunk_idx) {
                    self.flush_npt_tlb(flush_ctrl);
                    NpfRamOutcome::Handled { record_part: true }
                } else if let Some((dst_hpa, already_zeroed)) = shared.alloc_sparse_frame_zeroed() {
                    if !dst_hpa.is_multiple_of(cranos_runtime::npt_plan::PAGE_2M) {
                        shared.free_sparse_frame(dst_hpa);
                        NpfRamOutcome::Unhandled
                    } else {
                        if !already_zeroed {
                            crate::npt::zero_page_2m(dst_hpa);
                        }
                        let commit = shared
                            .npt
                            .lock()
                            .as_mut()
                            .map(|npt| npt.commit_demand_frame(exit_info2, dst_hpa));
                        match commit {
                            Some(Ok(true)) => NpfRamOutcome::Handled { record_part: true },
                            Some(Ok(false)) => {
                                shared.free_sparse_frame_clean(dst_hpa);
                                self.flush_npt_tlb(flush_ctrl);
                                NpfRamOutcome::Handled { record_part: true }
                            }
                            _ => {
                                shared.free_sparse_frame_clean(dst_hpa);
                                NpfRamOutcome::Unhandled
                            }
                        }
                    }
                } else if demand_bm.is_chunk_mapped(chunk_idx) {
                    self.flush_npt_tlb(flush_ctrl);
                    NpfRamOutcome::Handled { record_part: true }
                } else {
                    NpfRamOutcome::Oom
                }
            } else {
                let mut npt_guard = shared.npt.lock();
                if let Some(npt) = npt_guard.as_mut() {
                    match npt.fault_demand_ram_with(exit_info2, || shared.alloc_sparse_frame()) {
                        Ok(true) => NpfRamOutcome::Handled { record_part: true },
                        Ok(false) => {
                            self.flush_npt_tlb(flush_ctrl);
                            NpfRamOutcome::Handled { record_part: true }
                        }
                        Err(_) => NpfRamOutcome::Unhandled,
                    }
                } else {
                    NpfRamOutcome::Unhandled
                }
            };
            (began, outcome)
        };

        match outcome {
            NpfRamOutcome::Handled { record_part } => {
                if record_part {
                    shared
                        .start
                        .part(if is_copy { Part::Copy } else { Part::Empty }, || {
                            shared.ns_since(began)
                        });
                }
                Some(LoopAction::Continue)
            }
            // The loop stops this processor. After the pause it runs the same instruction again.
            NpfRamOutcome::Oom if shared.can_pause_for_memory() => {
                shared.request_memory_pause();
                Some(LoopAction::Continue)
            }
            NpfRamOutcome::Oom | NpfRamOutcome::Unhandled => None,
        }
    }
}
