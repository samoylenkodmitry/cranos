use crate::nvgpu_exec::ComputeState;
use crate::{cpu, kprintln};
use alloc::string::String;
use core::sync::atomic::{AtomicUsize, Ordering};
use cranos_llm::{ParallelRunner, Qwen4ExpModel};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::qwen4_moe_launch_grid;
use cranos_runtime::vram_layout::ResumableBatchPhase;

use super::super::kernels::{MAX_BATCH, QMD_REL0_PAYLOAD_OFF, SLOT_STRIDE};
use super::super::state::{BatchSubStage, NvGpuQwen4, Qwen4BatchJob};
use super::super::vram::set_slot_grid_x;
use super::fence::{SemDmaPatch, StepBudget, poll_compute_coop, poll_sem_patch_dma};

fn log_pre_fault_context(
    g: &NvGpuQwen4,
    st: &ComputeState,
    job: &Qwen4BatchJob,
    layer_idx: usize,
    entry_slot: usize,
    prev_miss: bool,
) {
    let gsys = job.gsys.as_ref().expect("q4 batch gsys missing");
    let msys = job.msys.as_ref().expect("q4 batch msys missing");
    kprintln!(
        "[nvgpu-qwen4] fault context: stage=q4_pre_b layer={layer_idx}/{} b_tok={} pos0={} commit={} prev_miss={prev_miss} entry={entry_slot} gv={:#x} gsys={:#x} msys={:#x} emb_sys={:#x} res_hc={:#x} state={:#x} rope={:#x} sem={:#x} init_prog={:#x} card=({})",
        job.n_handoffs,
        job.b_tok,
        job.pos0,
        job.commit,
        job.gv,
        gsys.gpu_va(),
        msys.gpu_va(),
        g.a.emb_sys_va,
        g.a.res_hc,
        g.state_slab_va,
        g.a.rope_cos,
        g.sem_va,
        g.q4k.init_hc_b,
        st.debug_va_summary(),
    );
}

fn run_cpu_moe_misses(
    g: &mut NvGpuQwen4,
    st: &mut ComputeState,
    model: &Qwen4ExpModel<'_>,
    runner: &dyn ParallelRunner,
    job: &mut Qwen4BatchJob,
    h_layer_idx: usize,
    miss_cnt: usize,
) -> Result<(), String> {
    let b_tok = job.b_tok;
    let dim = g.embed_dim;
    g.prof.total_layers += 1;
    let t2 = cpu::now_nanos();
    if miss_cnt > 0 {
        if !g.logged_cpu_workers {
            g.logged_cpu_workers = true;
            let req = runner.worker_count();
            let snap = crate::smp::parallel_worker_snapshot();
            let pwr = crate::power::snapshot();
            let actual = AtomicUsize::new(0);
            runner.run_parallel(&|wid, total| {
                if wid == 0 {
                    actual.store(total, Ordering::Relaxed);
                }
            });
            kprintln!(
                "[nvgpu-qwen4] cpu miss worker pool: requested={} unreserved={} actual={} phys={} reserved_mask={:#x} cpu_c={} cpu_mhz={} b_tok={} miss_cnt={}",
                req,
                snap.unreserved_cores,
                actual.load(Ordering::Relaxed),
                snap.phys_cores,
                snap.reserved_mask,
                pwr.temp_c.unwrap_or(0),
                pwr.pstate_mhz,
                b_tok,
                miss_cnt,
            );
        }
        let n_elem = b_tok * dim;
        g.cur_sys.read_f32_slice(0, &mut g.cur_host[..n_elem])?;
        let miss_eids = g.moe_dispatch.miss_eids(miss_cnt);
        if b_tok == 1 {
            model.eval_routed_experts(
                h_layer_idx,
                &g.cur_host[..dim],
                miss_eids,
                g.moe_dispatch.miss_weights_b1(miss_cnt),
                &mut g.moe_host[..dim],
                runner,
                &mut g.moe_scratch,
            );
        } else {
            g.moe_host[..n_elem].fill(0.0);
            model.eval_routed_experts_grouped(
                h_layer_idx,
                &g.cur_host[..n_elem],
                b_tok,
                miss_eids,
                g.moe_dispatch.miss_masks(miss_cnt),
                g.moe_dispatch.miss_weights(miss_cnt),
                &mut g.moe_host[..n_elem],
                runner,
                &mut g.grouped_scratch,
            );
        }
        g.moe_out_sys.write_f32_slice(0, &g.moe_host[..n_elem])?;
        g.moe_out_sys.flush(0, n_elem * 4);
        g.cache
            .maybe_promote_missed(st, h_layer_idx, miss_eids, b_tok);
        job.prev_had_cpu_miss = true;
    } else {
        g.prof.gpu_only_layers += 1;
        job.prev_had_cpu_miss = false;
    }
    g.prof.overlap_cpu_ns += cpu::now_nanos().saturating_sub(t2);
    Ok(())
}

pub(super) fn step_layers(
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
    let bt_u = b_tok as u32;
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
                    let h = &g.graphs[job.g_slot].handoffs[layer_idx];
                    let h_layer_idx = h.layer_idx;
                    let h_has_gpu_cache = h.has_gpu_cache;
                    let h_merged_gu = h.merged_gu;
                    let h_g_cta = h.g_cta;
                    let h_u_cta = h.u_cta;
                    let h_d_cta = h.d_cta;
                    let h_shexp_first = h.shexp_first;
                    let h_shexp_last_nocache = h.shexp_last_nocache;

                    let mut top_idx_buf = [0u32; MAX_BATCH * 8];
                    let mut top_w_buf = [0.0f32; MAX_BATCH * 8];
                    let idx_bytes = unsafe {
                        core::slice::from_raw_parts_mut(
                            top_idx_buf.as_mut_ptr() as *mut u8,
                            b_tok * 8 * 4,
                        )
                    };
                    g.top_idx_sys.read_bytes(0, idx_bytes)?;
                    g.top_w_sys.read_f32_slice(0, &mut top_w_buf[..b_tok * 8])?;

                    let cache = &mut g.cache;
                    let plan = g.moe_dispatch.plan_layer(
                        b_tok,
                        &top_idx_buf[..b_tok * 8],
                        &top_w_buf[..b_tok * 8],
                        job.spec_budget,
                        h_has_gpu_cache,
                        h_merged_gu,
                        |eid, weight| {
                            if h_has_gpu_cache {
                                cache.lookup(st, h_layer_idx, eid, weight)
                            } else {
                                cache.stats.misses += 1;
                                None
                            }
                        },
                    );
                    let hit_cnt = plan.hit_cnt;
                    let miss_cnt = plan.miss_cnt;

                    if h_has_gpu_cache {
                        let desc = g.moe_dispatch.exp_desc();
                        for &(off, len) in &plan.write_ranges[..plan.write_range_cnt] {
                            g.exp_desc_sys.write_bytes(off, &desc[off..off + len])?;
                        }
                        g.exp_desc_sys.flush(plan.flush_off, plan.flush_len);
                        let grid = qwen4_moe_launch_grid(
                            hit_cnt,
                            bt_u,
                            h_g_cta,
                            h_u_cta,
                            h_d_cta,
                            g.a.moe_gate,
                            h_merged_gu,
                        );
                        let (_, shtt) = st.next_compute_sem();
                        let msys = job.msys.as_ref().expect("q4 batch msys missing");
                        let moff = h_layer_idx * 4 * SLOT_STRIDE;
                        if h_merged_gu {
                            set_slot_grid_x(msys, moff, grid.gate_grid_x)?;
                            let silu_off = moff + SLOT_STRIDE;
                            set_slot_grid_x(msys, silu_off, grid.silu_grid_x)?;
                            msys.write_u64(silu_off + 256 + 0x160 + 8, grid.merged_up_va)?;
                            msys.write_u32(silu_off + 256 + 0x160 + 48, grid.launch_e)?;
                            let dn_off = moff + 2 * SLOT_STRIDE;
                            set_slot_grid_x(msys, dn_off, grid.down_grid_x)?;
                            msys.write_u32(dn_off + QMD_REL0_PAYLOAD_OFF, shtt)?;
                            msys.flush(moff, 3 * SLOT_STRIDE);
                        } else {
                            set_slot_grid_x(msys, moff, grid.gate_grid_x)?;
                            set_slot_grid_x(msys, moff + SLOT_STRIDE, grid.up_grid_x)?;
                            let silu_off = moff + 2 * SLOT_STRIDE;
                            set_slot_grid_x(msys, silu_off, grid.silu_grid_x)?;
                            msys.write_u32(silu_off + 256 + 0x160 + 48, grid.launch_e)?;
                            let dn_off = moff + 3 * SLOT_STRIDE;
                            set_slot_grid_x(msys, dn_off, grid.down_grid_x)?;
                            msys.write_u32(dn_off + QMD_REL0_PAYLOAD_OFF, shtt)?;
                            msys.flush(moff, 4 * SLOT_STRIDE);
                        }
                        st.submit_qmd_chain_checked(
                            gv + (h_shexp_first * SLOT_STRIDE) as u64,
                            shtt,
                            "q4_shexp_moe_b",
                        )?;
                        run_cpu_moe_misses(g, st, model, runner, job, h_layer_idx, miss_cnt)?;
                        let t_wait0 = cpu::now_nanos();
                        job.sub = BatchSubStage::WaitMoeCompute {
                            layer_idx,
                            target: shtt,
                            deadline: t_wait0.saturating_add(4_000_000_000),
                            hit_cnt,
                            miss_cnt,
                            t_wait0,
                            layer_t0,
                        };
                    } else {
                        let (_, shtt) = st.peek_next_compute_sem();
                        let soff = h_shexp_last_nocache * SLOT_STRIDE + QMD_REL0_PAYLOAD_OFF;
                        let gsys = job.gsys.as_ref().expect("q4 batch gsys missing");
                        gsys.write_u32(soff, shtt)?;
                        gsys.flush(soff, 4);
                        let copy_sem = st.dma_copy_batch_async(&[(
                            gv + soff as u64,
                            gsys.gpu_va() + soff as u64,
                            4,
                        )])?;
                        job.sub = BatchSubStage::WaitMoePatchDma {
                            layer_idx,
                            shexp_first: h_shexp_first,
                            soff,
                            target: shtt,
                            copy_sem,
                            deadline: cpu::now_nanos().saturating_add(4_000_000_000),
                            hit_cnt,
                            miss_cnt,
                            layer_t0,
                        };
                    }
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
