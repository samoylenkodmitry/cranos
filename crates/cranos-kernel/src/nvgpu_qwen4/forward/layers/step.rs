use crate::nvgpu_exec::ComputeState;
use crate::{cpu, kprintln};
use alloc::string::String;
use cranos_llm::{ParallelRunner, Qwen4ExpModel};
use cranos_runtime::vram_layout::ResumableBatchPhase;

use crate::nvgpu_qwen4::forward::fence::{
    SemDmaPatch, StepBudget, poll_compute_coop, poll_sem_patch_dma,
};
use crate::nvgpu_qwen4::kernels::{QMD_REL0_PAYLOAD_OFF, SLOT_STRIDE};
use crate::nvgpu_qwen4::state::{BatchSubStage, NvGpuQwen4, Qwen4BatchJob};

use super::cpu_misses::{log_pre_fault_context, run_cpu_moe_misses};
use super::moe_dispatch::dispatch_after_pre_compute;

pub(in crate::nvgpu_qwen4::forward) fn step_layers(
    g: &mut NvGpuQwen4,
    st: &mut ComputeState,
    model: &Qwen4ExpModel<'_>,
    runner: &dyn ParallelRunner,
    job: &mut Qwen4BatchJob,
    budget: StepBudget,
) -> Result<bool, String> {
    let gv = job.gv;
    let n_handoffs = job.n_handoffs;
    let b_tok = job.b_tok;
    let pos0 = job.pos0;
    let commit = job.commit;
    let layer_pump_interval_ns = crate::vram_arbiter::chunk_deadline_us().saturating_mul(1_000);
    let mut last_pump_ns = cpu::now_nanos();

    while let ResumableBatchPhase::Layers { next_layer, .. } = job.progress.phase() {
        match core::mem::replace(&mut job.sub, BatchSubStage::Idle) {
            BatchSubStage::Idle => {
                let i = next_layer;
                let layer_t0 = cpu::now_nanos();
                let h = &g.graphs[job.g_slot].handoffs[i];
                let poff = h.pre_last * SLOT_STRIDE + QMD_REL0_PAYLOAD_OFF;
                let entry_slot = if job.prev_had_cpu_miss {
                    h.pre_first_add
                } else {
                    h.pre_first_skip
                };
                job.layer_added[i] = job.prev_had_cpu_miss;
                let (_, pt) = st.peek_next_compute_sem();
                let gsys = job.gsys.as_ref().expect("q4 batch gsys missing");
                gsys.write_u32(poff, pt)?;
                gsys.flush(poff, 4);
                let copy_sem =
                    st.dma_copy_batch_async(&[(gv + poff as u64, gsys.gpu_va() + poff as u64, 4)])?;
                job.sub = BatchSubStage::WaitPrePatchDma {
                    layer_idx: i,
                    entry_slot,
                    poff,
                    target: pt,
                    copy_sem,
                    deadline: cpu::now_nanos().saturating_add(4_000_000_000),
                    t_patch0: layer_t0,
                    layer_t0,
                };
            }
            BatchSubStage::WaitPrePatchDma {
                layer_idx,
                entry_slot,
                poff,
                target,
                copy_sem,
                deadline,
                t_patch0,
                layer_t0,
            } => {
                let mut patch = SemDmaPatch {
                    vram_base: gv,
                    sem_off: poff,
                    target,
                    copy_sem,
                    deadline,
                };
                let gsys = job.gsys.as_ref().expect("q4 batch gsys missing");
                if !poll_sem_patch_dma(st, gsys, &mut patch, budget, "q4_pre_patch_dma")? {
                    job.sub = BatchSubStage::WaitPrePatchDma {
                        layer_idx,
                        entry_slot,
                        poff,
                        target: patch.target,
                        copy_sem: patch.copy_sem,
                        deadline: patch.deadline,
                        t_patch0,
                        layer_t0,
                    };
                    return Ok(false);
                }
                g.prof.patch_dma_ns += cpu::now_nanos().saturating_sub(t_patch0);
                let t_pre0 = cpu::now_nanos();
                g.state_dirty = true;
                if let Err(err) = st.submit_qmd_chain_checked(
                    gv + (entry_slot * SLOT_STRIDE) as u64,
                    patch.target,
                    "q4_pre_b",
                ) {
                    log_pre_fault_context(g, st, job, layer_idx, entry_slot, job.prev_had_cpu_miss);
                    return Err(err);
                }
                job.sub = BatchSubStage::WaitPreCompute {
                    layer_idx,
                    target: patch.target,
                    deadline: t_pre0.saturating_add(4_000_000_000),
                    t_pre0,
                    layer_t0,
                };
            }
            BatchSubStage::WaitPreCompute {
                layer_idx,
                target,
                deadline,
                t_pre0,
                layer_t0,
            } => match poll_compute_coop(st, target, deadline, budget, "q4_pre_b") {
                Ok(false) => {
                    job.sub = BatchSubStage::WaitPreCompute {
                        layer_idx,
                        target,
                        deadline,
                        t_pre0,
                        layer_t0,
                    };
                    return Ok(false);
                }
                Err(err) => {
                    let h = &g.graphs[job.g_slot].handoffs[layer_idx];
                    let entry_slot = if job.layer_added[layer_idx] {
                        h.pre_first_add
                    } else {
                        h.pre_first_skip
                    };
                    log_pre_fault_context(
                        g,
                        st,
                        job,
                        layer_idx,
                        entry_slot,
                        job.layer_added[layer_idx],
                    );
                    return Err(err);
                }
                Ok(true) => {
                    g.prof.gpu_pre_ns += cpu::now_nanos().saturating_sub(t_pre0);
                    dispatch_after_pre_compute(g, st, model, runner, job, layer_idx, layer_t0)?;
                }
            },
            BatchSubStage::WaitMoePatchDma {
                layer_idx,
                shexp_first,
                soff,
                target,
                copy_sem,
                deadline,
                hit_cnt,
                miss_cnt,
                layer_t0,
            } => {
                let mut patch = SemDmaPatch {
                    vram_base: gv,
                    sem_off: soff,
                    target,
                    copy_sem,
                    deadline,
                };
                let gsys = job.gsys.as_ref().expect("q4 batch gsys missing");
                if !poll_sem_patch_dma(st, gsys, &mut patch, budget, "q4_moe_patch_dma")? {
                    job.sub = BatchSubStage::WaitMoePatchDma {
                        layer_idx,
                        shexp_first,
                        soff,
                        target: patch.target,
                        copy_sem: patch.copy_sem,
                        deadline: patch.deadline,
                        hit_cnt,
                        miss_cnt,
                        layer_t0,
                    };
                    return Ok(false);
                }
                st.submit_qmd_chain_checked(
                    gv + (shexp_first * SLOT_STRIDE) as u64,
                    patch.target,
                    "q4_shexp_moe_b",
                )?;
                let h_layer_idx = g.graphs[job.g_slot].handoffs[layer_idx].layer_idx;
                run_cpu_moe_misses(g, st, model, runner, job, h_layer_idx, miss_cnt)?;
                let t_wait0 = cpu::now_nanos();
                job.sub = BatchSubStage::WaitMoeCompute {
                    layer_idx,
                    target: patch.target,
                    deadline: t_wait0.saturating_add(4_000_000_000),
                    hit_cnt,
                    miss_cnt,
                    t_wait0,
                    layer_t0,
                };
            }
            BatchSubStage::WaitMoeCompute {
                layer_idx,
                target,
                deadline,
                hit_cnt,
                miss_cnt,
                t_wait0,
                layer_t0,
            } => match poll_compute_coop(st, target, deadline, budget, "q4_shexp_moe_b") {
                Ok(false) => {
                    job.sub = BatchSubStage::WaitMoeCompute {
                        layer_idx,
                        target,
                        deadline,
                        hit_cnt,
                        miss_cnt,
                        t_wait0,
                        layer_t0,
                    };
                    return Ok(false);
                }
                Err(err) => {
                    let msys = job.msys.as_ref().expect("q4 batch msys missing");
                    kprintln!(
                        "[nvgpu-qwen4] fault context: stage=q4_shexp_moe_b layer={layer_idx}/{n_handoffs} b_tok={b_tok} pos0={pos0} commit={commit} hit_cnt={hit_cnt} miss_cnt={miss_cnt} gv={gv:#x} msys={:#x} exp_desc={:#x} sem={:#x} card=({})",
                        msys.gpu_va(),
                        g.a.slot_g_sys_va,
                        g.sem_va,
                        st.debug_va_summary(),
                    );
                    return Err(err);
                }
                Ok(true) => {
                    let now_layer = cpu::now_nanos();
                    g.prof.overlap_wait_ns += now_layer.saturating_sub(t_wait0);
                    job.progress
                        .record_layers_done(1, now_layer.saturating_sub(layer_t0));
                    if budget.budget_ns == u64::MAX
                        && layer_idx + 1 < n_handoffs
                        && now_layer.saturating_sub(last_pump_ns) >= layer_pump_interval_ns
                    {
                        last_pump_ns = now_layer;
                        crate::fb::pump_live_without_net();
                    }
                    if job.progress.should_yield_after_unit(
                        now_layer.saturating_sub(budget.tick_t0),
                        budget.budget_ns,
                    ) {
                        return Ok(false);
                    }
                }
            },
            other => {
                job.sub = other;
                return Err(String::from("unexpected q4 Layers substage"));
            }
        }
    }
    Ok(true)
}
