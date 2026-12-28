use crate::cpu;
use crate::nvgpu_card::GpuSysBuf;
use crate::nvgpu_exec::ComputeState;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::vram_layout::{FencePollDecision, decide_fence_poll};

#[inline]
pub(crate) fn record_patch(
    copies: &mut Vec<(u64, u64, usize)>,
    vram_base: u64,
    sys: &GpuSysBuf,
    off: usize,
    len: usize,
) {
    sys.flush(off, len);
    copies.push((vram_base + off as u64, sys.gpu_va() + off as u64, len));
}

#[derive(Clone, Copy)]
pub(super) struct StepBudget {
    pub tick_t0: u64,
    pub budget_ns: u64,
}

impl StepBudget {
    #[inline]
    pub(super) fn elapsed_ns(self) -> u64 {
        cpu::now_nanos().saturating_sub(self.tick_t0)
    }

    #[inline]
    pub(super) fn should_yield(self) -> bool {
        decide_fence_poll(self.elapsed_ns(), self.budget_ns) == FencePollDecision::YieldPending
    }
}

pub(super) struct SemDmaPatch {
    pub vram_base: u64,
    pub sem_off: usize,
    pub target: u32,
    pub copy_sem: u32,
    pub deadline: u64,
}

pub(super) fn poll_copy_coop(
    st: &mut ComputeState,
    copy_sem: u32,
    deadline: u64,
    budget: StepBudget,
    label: &str,
) -> Result<bool, String> {
    loop {
        if st.poll_copy_sem_with_deadline(copy_sem, deadline, label)? {
            return Ok(true);
        }
        if budget.should_yield() {
            return Ok(false);
        }
        core::hint::spin_loop();
    }
}

pub(super) fn poll_sem_patch_dma(
    st: &mut ComputeState,
    sys: &GpuSysBuf,
    patch: &mut SemDmaPatch,
    budget: StepBudget,
    label: &str,
) -> Result<bool, String> {
    loop {
        if !poll_copy_coop(st, patch.copy_sem, patch.deadline, budget, label)? {
            return Ok(false);
        }
        let (_, expected) = st.peek_next_compute_sem();
        if expected != patch.target {
            sys.write_u32(patch.sem_off, expected)?;
            sys.flush(patch.sem_off, 4);
            patch.copy_sem = st.dma_copy_batch_async(&[(
                patch.vram_base + patch.sem_off as u64,
                sys.gpu_va() + patch.sem_off as u64,
                4,
            )])?;
            patch.target = expected;
            patch.deadline = cpu::now_nanos().saturating_add(4_000_000_000);
            continue;
        }
        let (_, committed) = st.next_compute_sem();
        debug_assert_eq!(committed, patch.target);
        return Ok(true);
    }
}

pub(super) fn poll_compute_coop(
    st: &mut ComputeState,
    target: u32,
    deadline: u64,
    budget: StepBudget,
    label: &str,
) -> Result<bool, String> {
    loop {
        if st.poll_compute_sem(target, deadline, label)? {
            return Ok(true);
        }
        if budget.should_yield() {
            return Ok(false);
        }
        core::hint::spin_loop();
    }
}
