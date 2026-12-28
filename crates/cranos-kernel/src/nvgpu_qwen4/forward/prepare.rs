use crate::cpu;
use crate::nvgpu_exec::ComputeState;
use alloc::string::String;
use core::sync::atomic::Ordering;
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::qwen4_qsa_sparse_params;
use cranos_runtime::vram_layout::{ResumableBatchPhase, ResumableBatchState};

use super::super::config::CFG_QMD_PROF;
use super::super::graph::GraphSelectOutcome;
use super::super::kernels::{CBUF_GRID_X_OFF, QMD_GRID_X_OFF, SLOT_STRIDE};
use super::super::state::{BatchSubStage, NvGpuQwen4, Qwen4BatchJob, step_shared_vram_budget};
use super::super::vram::set_slot_grid_x;
use super::fence::{StepBudget, poll_copy_coop, record_patch};

fn prepare_qsa_patches(
    g: &mut NvGpuQwen4,
    st: &mut ComputeState,
    job: &mut Qwen4BatchJob,
    g_slot: usize,
    qmd_prof: bool,
) -> Result<Option<BatchSubStage>, String> {
    let t_patch0 = cpu::now_nanos();
    if qmd_prof {
        g.ts_sys.zero(0, g.ts_cap * 16)?;
        g.ts_sys.flush(0, g.ts_cap * 16);
    }
    let b_tok = job.b_tok;
    let pos0 = job.pos0;
    let pos0_u32 = pos0 as u32;
    let (gv, gsys, msys, tail_first_add, tail_first_skip, tail_last_slot, n_handoffs) = {
        let cg = &mut g.graphs[g_slot];
        let gv = cg.vram_va;
        let gsys = cg.sys.clone();
        let pc = &mut g.patch_copies;
        pc.clear();

        if let Some(off) = cg.ple_hpos_off {
            gsys.write_u32(off, job.hpos_start as u32)?;
            record_patch(pc, gv, &gsys, off, 4);
        }

        let qsa = qwen4_qsa_sparse_params(b_tok, pos0, g.idx_kpool, g.idx_top_k);
        let use_sk = qsa.use_sk;
        let flip_sparse = job.any_sparse != cg.qsa_sparse_armed;
        let flip_sk = use_sk != cg.qsa_sk_armed;
        let sc_gx = qsa.sc_gx;
        for qp in &cg.qsa_patches {
            let sel_va = if job.any_sparse { g.a.idx_sel } else { 0 };
            let (sel_off, pos_off) = if use_sk && qp.sk_part_slot.is_some() {
                (qp.sk_sel_off, qp.sk_pos_off)
            } else {
                (qp.attn_sel_off, qp.attn_pos_off)
            };
            gsys.write_u32(qp.idx_pos_off, pos0_u32)?;
            gsys.write_u32(qp.norm_pos_off, pos0_u32)?;
            gsys.write_u64(sel_off, sel_va)?;
            gsys.write_u32(pos_off, pos0_u32)?;
            record_patch(pc, gv, &gsys, qp.idx_pos_off, 4);
            record_patch(pc, gv, &gsys, qp.norm_pos_off, 4);
            record_patch(pc, gv, &gsys, sel_off, 8);
            record_patch(pc, gv, &gsys, pos_off, 4);

            if job.any_sparse {
                let sc_base = qp.idx_sc_slot * SLOT_STRIDE;
                set_slot_grid_x(&gsys, sc_base, sc_gx)?;
                gsys.write_u32(qp.idx_sc_pos_off, pos0_u32)?;
                gsys.write_u32(qp.idx_sc_pos_off + 4, job.n_pool_max as u32)?;
                gsys.write_u32(qp.idx_top_pos_off, pos0_u32)?;
                record_patch(pc, gv, &gsys, sc_base + QMD_GRID_X_OFF, 4);
                record_patch(pc, gv, &gsys, sc_base + CBUF_GRID_X_OFF, 4);
                record_patch(pc, gv, &gsys, qp.idx_sc_pos_off, 8);
                record_patch(pc, gv, &gsys, qp.idx_top_pos_off, 4);
            }
            if flip_sparse || flip_sk {
                let attn_entry = if use_sk {
                    qp.sk_part_slot.unwrap_or(qp.attn_slot)
                } else {
                    qp.attn_slot
                };
                let nr_off = qp.norm_rope_slot * SLOT_STRIDE;
                let nr_target = if job.any_sparse {
                    qp.idx_q_slot
                } else {
                    attn_entry
                };
                let nr_va = gv + (nr_target * SLOT_STRIDE) as u64;
                gsys.patch_qmd(nr_off, |q| q.set_dependent(nr_va))?;
                record_patch(pc, gv, &gsys, nr_off, 256);
                if flip_sk && qp.sk_part_slot.is_some() {
                    let top_off = qp.idx_top_slot * SLOT_STRIDE;
                    let att_va = gv + (attn_entry * SLOT_STRIDE) as u64;
                    gsys.patch_qmd(top_off, |q| q.set_dependent(att_va))?;
                    record_patch(pc, gv, &gsys, top_off, 256);
                }
            }
        }
        cg.qsa_sparse_armed = job.any_sparse;
        cg.qsa_sk_armed = use_sk;
        (
            gv,
            gsys,
            cg.moe_sys.clone(),
            cg.tail_first_add,
            cg.tail_first_skip,
            cg.tail_last_slot,
            cg.handoffs.len(),
        )
    };

    if g.patch_copies.is_empty() {
        g.prof.patch_dma_ns += cpu::now_nanos().saturating_sub(t_patch0);
        job.g_slot = g_slot;
        job.qmd_prof = qmd_prof;
        job.gv = gv;
        job.gsys = Some(gsys);
        job.msys = Some(msys);
        job.tail_first_add = tail_first_add;
        job.tail_first_skip = tail_first_skip;
        job.tail_last_slot = tail_last_slot;
        job.n_handoffs = n_handoffs;
        job.progress = ResumableBatchState::new(n_handoffs, job.commit);
        return Ok(None);
    }

    let copy_sem = st.dma_copy_batch_async(&g.patch_copies)?;
    Ok(Some(BatchSubStage::WaitQsaPatchDma {
        g_slot,
        qmd_prof,
        gv,
        gsys,
        msys,
        tail_first_add,
        tail_first_skip,
        tail_last_slot,
        n_handoffs,
        copy_sem,
        deadline: cpu::now_nanos().saturating_add(4_000_000_000),
        t_patch0,
    }))
}

fn start_qsa_or_finish_prepare(
    g: &mut NvGpuQwen4,
    st: &mut ComputeState,
    job: &mut Qwen4BatchJob,
    g_slot: usize,
    budget: StepBudget,
) -> Result<bool, String> {
    let qmd_prof = job.qmd_prof;
    if let Some(wait) = prepare_qsa_patches(g, st, job, g_slot, qmd_prof)? {
        job.sub = wait;
        return Ok(false);
    }
    job.progress.finish_prepare();
    Ok(job
        .progress
        .should_yield_after_unit(budget.elapsed_ns(), budget.budget_ns))
}

pub(super) fn step_prepare_graph(
    g: &mut NvGpuQwen4,
    st: &mut ComputeState,
    job: &mut Qwen4BatchJob,
    budget: StepBudget,
) -> Result<bool, String> {
    let b_tok = job.b_tok;
    let commit = job.commit;
    while matches!(job.progress.phase(), ResumableBatchPhase::PrepareGraph) {
        match core::mem::replace(&mut job.sub, BatchSubStage::Idle) {
            BatchSubStage::Idle => {
                if st.is_shared_card() && !step_shared_vram_budget(g, st)? {
                    return Ok(false);
                }
                let qmd_prof = CFG_QMD_PROF.load(Ordering::Relaxed);
                job.qmd_prof = qmd_prof;
                let g_slot = match g.begin_select_graph(b_tok, commit, job.head, qmd_prof) {
                    GraphSelectOutcome::Ready(slot) => slot,
                    GraphSelectOutcome::Building(mut gb) => {
                        let Some(slot) =
                            g.step_graph_build(st, &mut gb, budget.tick_t0, budget.budget_ns)?
                        else {
                            job.sub = BatchSubStage::BuildingGraph(gb);
                            return Ok(false);
                        };
                        slot
                    }
                };
                if start_qsa_or_finish_prepare(g, st, job, g_slot, budget)? {
                    return Ok(false);
                }
            }
            BatchSubStage::BuildingGraph(mut gb) => {
                let Some(g_slot) =
                    g.step_graph_build(st, &mut gb, budget.tick_t0, budget.budget_ns)?
                else {
                    job.sub = BatchSubStage::BuildingGraph(gb);
                    return Ok(false);
                };
                if start_qsa_or_finish_prepare(g, st, job, g_slot, budget)? {
                    return Ok(false);
                }
            }
            BatchSubStage::WaitQsaPatchDma {
                g_slot,
                qmd_prof,
                gv,
                gsys,
                msys,
                tail_first_add,
                tail_first_skip,
                tail_last_slot,
                n_handoffs,
                copy_sem,
                deadline,
                t_patch0,
            } => {
                if !poll_copy_coop(st, copy_sem, deadline, budget, "q4_qsa_patch_dma")? {
                    job.sub = BatchSubStage::WaitQsaPatchDma {
                        g_slot,
                        qmd_prof,
                        gv,
                        gsys,
                        msys,
                        tail_first_add,
                        tail_first_skip,
                        tail_last_slot,
                        n_handoffs,
                        copy_sem,
                        deadline,
                        t_patch0,
                    };
                    return Ok(false);
                }
                g.prof.patch_dma_ns += cpu::now_nanos().saturating_sub(t_patch0);
                job.g_slot = g_slot;
                job.qmd_prof = qmd_prof;
                job.gv = gv;
                job.gsys = Some(gsys);
                job.msys = Some(msys);
                job.tail_first_add = tail_first_add;
                job.tail_first_skip = tail_first_skip;
                job.tail_last_slot = tail_last_slot;
                job.n_handoffs = n_handoffs;
                job.progress = ResumableBatchState::new(n_handoffs, commit);
                job.progress.finish_prepare();
                if job
                    .progress
                    .should_yield_after_unit(budget.elapsed_ns(), budget.budget_ns)
                {
                    return Ok(false);
                }
            }
            other => {
                job.sub = other;
                return Err(String::from("unexpected q4 PrepareGraph substage"));
            }
        }
    }
    Ok(true)
}
