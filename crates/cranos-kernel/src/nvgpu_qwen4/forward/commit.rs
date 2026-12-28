use crate::nvgpu_exec::{self, ComputeState};
use crate::{cpu, nvgpu_qwen4_b_kernels as qkb, nvgpu_qwen4_v2_kernels as qk2};
use alloc::string::String;
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::write_qwen4_invalid_commit_err_into;

use super::super::kernels::{MTP_HEAD_SLOT, QMD_REL0_PAYLOAD_OFF, SLOT_STRIDE};
use super::super::state::{ACTIVE_Q4, CommitSubStage, MixerGpu, NvGpuQwen4, Qwen4CommitJob};
use super::super::vram::{ChainBuilder, wr32, wr64, wrf32};
use super::fence::{SemDmaPatch, StepBudget, poll_compute_coop, poll_sem_patch_dma, record_patch};

/// Result of advancing a resumable selective speculative state commit job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommitStep {
    Pending,
    Done,
}

fn step_commit_inner(
    g: &mut NvGpuQwen4,
    st: &mut ComputeState,
    job: &mut Qwen4CommitJob,
    budget: StepBudget,
) -> Result<bool, String> {
    loop {
        match core::mem::replace(&mut job.stage, CommitSubStage::Done) {
            CommitSubStage::WaitCommitDma {
                copy_sem,
                deadline,
                target,
                k_acc,
                pos0,
                hpos,
                t0,
            } => {
                let mut patch = SemDmaPatch {
                    vram_base: g.commit_vram_va,
                    sem_off: g.commit_last_slot * SLOT_STRIDE + QMD_REL0_PAYLOAD_OFF,
                    target,
                    copy_sem,
                    deadline,
                };
                if !poll_sem_patch_dma(st, &g.commit_sys, &mut patch, budget, "q4_commit_dma")? {
                    job.stage = CommitSubStage::WaitCommitDma {
                        copy_sem: patch.copy_sem,
                        deadline: patch.deadline,
                        target: patch.target,
                        k_acc,
                        pos0,
                        hpos,
                        t0,
                    };
                    return Ok(false);
                }
                g.state_dirty = true;
                st.submit_qmd_chain_checked(g.commit_vram_va, patch.target, "q4_commit")?;
                job.stage = CommitSubStage::WaitCommitCompute {
                    target: patch.target,
                    deadline: cpu::now_nanos().saturating_add(4_000_000_000),
                    k_acc,
                    pos0,
                    hpos,
                    t0,
                };
            }
            CommitSubStage::WaitCommitCompute {
                target,
                deadline,
                k_acc,
                pos0,
                hpos,
                t0,
            } => {
                if !poll_compute_coop(st, target, deadline, budget, "q4_commit")? {
                    job.stage = CommitSubStage::WaitCommitCompute {
                        target,
                        deadline,
                        k_acc,
                        pos0,
                        hpos,
                        t0,
                    };
                    return Ok(false);
                }
                if g.commit_ple_hpos_off.is_some() {
                    g.ple_hist_pos = (hpos + k_acc) % 9;
                }
                g.token_history.truncate(pos0 + k_acc);
                g.pending_btok = 0;
                g.prof.commit_ns += cpu::now_nanos().saturating_sub(t0);

                if let Some(mtp) = g.mtp.as_mut()
                    && mtp.pending_btok > 0
                {
                    let n = k_acc.min(mtp.pending_btok);
                    mtp.sync_toks.extend_from_slice(&mtp.pending_toks[..n]);
                    mtp.sync_h
                        .extend_from_slice(&mtp.pending_h[..n * mtp.hc_dim]);
                    mtp.pending_btok = 0;
                }
                if let Some(df) = g.dflash.as_mut()
                    && let Some(inj) = df.begin_inject(st, g.a.tap_va, pos0, k_acc)?
                {
                    job.stage = CommitSubStage::WaitDflashInject { inj, k_acc };
                    continue;
                }
                job.stage = CommitSubStage::Done;
                return Ok(true);
            }
            CommitSubStage::WaitDflashInject { mut inj, k_acc } => {
                let df = g
                    .dflash
                    .as_mut()
                    .ok_or_else(|| String::from("GPU dflash2 missing during commit inject"))?;
                if !df.step_inject(st, &mut inj, budget.tick_t0, budget.budget_ns)? {
                    job.stage = CommitSubStage::WaitDflashInject { inj, k_acc };
                    return Ok(false);
                }
                job.stage = CommitSubStage::Done;
                return Ok(true);
            }
            CommitSubStage::Done => return Ok(true),
        }
    }
}

/// Begins a resumable zero-copy selective state commit after speculative verification, bounded by
/// `budget_ns` so Core 0 yields cleanly when commit DMA/compute or DFlash2 inject waits on the GPU.
pub fn begin_commit_batch(k_acc: usize, budget_ns: u64) -> Result<CommitStep, String> {
    let g = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() }
        .ok_or_else(|| String::from("GPU qwen4exp not loaded"))?;
    if k_acc == 0 || k_acc > g.pending_btok {
        let mut err = String::with_capacity(48);
        write_qwen4_invalid_commit_err_into(&mut err, k_acc, g.pending_btok);
        return Err(err);
    }
    if let Some(prev) = g.active_commit.take() {
        let (comp, copy) = prev.draining_fences();
        g.record_draining_fences(comp, copy);
    }
    let tick_t0 = cpu::now_nanos();
    let budget = StepBudget { tick_t0, budget_ns };
    let k_u = k_acc as u32;
    let dim = g.embed_dim as u32;
    let cdim = g.ssm_conv_dim as u32;
    let zdim = g.ssm_d_inner as u32;
    let pos0 = g.pending_pos0;
    let hpos = g.pending_hpos;
    let eps = g.rms_eps;
    let q4k = g.q4k;

    nvgpu_exec::with_compute(|st| {
        let (sva, sem_t) = st.peek_next_compute_sem();
        let copy_sem = if !g.commit_built {
            let a = &g.a;
            g.commit_ple_hpos_off = None;
            g.commit_ku_offs.clear();
            g.commit_qsa_offs.clear();
            let mut cb = ChainBuilder::new(g.commit_vram_va, &g.commit_sys, MTP_HEAD_SLOT);
            for lg in &g.lgpus {
                if lg.ple.is_some() {
                    let mut pp = [0u8; 92];
                    wr64(&mut pp, 0, 0); // p_res == 0 -> fast commit-only tmp_norm -> hist!
                    wr64(&mut pp, 56, a.ple_hist);
                    wr64(&mut pp, 64, a.ple_tmp_norm);
                    wr32(&mut pp, 72, hpos as u32);
                    wr32(&mut pp, 76, dim);
                    wr32(&mut pp, 80, k_u);
                    wr32(&mut pp, 84, k_u);
                    wrf32(&mut pp, 88, eps);
                    let sl = cb.push(&qkb::K_Q4_PLE_GATE_CONV_ADD_B, q4k.ple_conv_b, 4, 256, &pp);
                    g.commit_ple_hpos_off = Some(cb.param_off(sl, 72));
                    g.commit_ku_offs.push(cb.param_off(sl, 80));
                }
                match &lg.mixer {
                    MixerGpu::DeltaNet {
                        dt,
                        a: sa,
                        cstate,
                        sstate,
                        save_qkvz,
                        save_conv,
                        save_ba,
                        ..
                    } => {
                        let mut cp = [0u8; 60];
                        wr64(&mut cp, 0, *save_qkvz);
                        wr64(&mut cp, 8, *cstate);
                        wr64(&mut cp, 16, 0);
                        wr64(&mut cp, 24, 0); // out_conv == 0 -> fast commit-only!
                        wr64(&mut cp, 32, 0);
                        wr32(&mut cp, 40, cdim);
                        wr32(&mut cp, 44, zdim);
                        wr32(&mut cp, 48, k_u);
                        wr32(&mut cp, 52, k_u);
                        wrf32(&mut cp, 56, eps);
                        let sl_c = cb.push(
                            &qkb::K_Q4_GDN_CONV_SILU_B,
                            q4k.gdn_conv_b,
                            cdim.div_ceil(128),
                            128,
                            &cp,
                        );
                        g.commit_ku_offs.push(cb.param_off(sl_c, 48));

                        let mut gp = [0u8; 92];
                        wr64(&mut gp, 0, *save_conv);
                        wr64(&mut gp, 8, 0);
                        wr64(&mut gp, 16, *save_ba);
                        wr64(&mut gp, 24, *dt);
                        wr64(&mut gp, 32, *sa);
                        wr64(&mut gp, 40, 0);
                        wr64(&mut gp, 48, *sstate);
                        wr64(&mut gp, 56, 0); // p_out == 0 -> fast commit-only!
                        wr64(&mut gp, 64, 0);
                        wr64(&mut gp, 72, 0);
                        wr32(&mut gp, 80, k_u);
                        wr32(&mut gp, 84, k_u);
                        wrf32(&mut gp, 88, eps);
                        let sl_g = cb.push(&qk2::K_Q4_GDN_STEP_B, q4k.gdn_step_b, 32, 512, &gp);
                        g.commit_ku_offs.push(cb.param_off(sl_g, 80));
                    }
                    MixerGpu::Qsa {
                        ik_norm,
                        idx_acc,
                        idx_pool,
                        save_k,
                        ..
                    } => {
                        let mut ip = [0u8; 64];
                        wr64(&mut ip, 0, *save_k);
                        wr64(&mut ip, 8, *idx_acc);
                        wr64(&mut ip, 16, *idx_pool);
                        wr64(&mut ip, 24, *ik_norm);
                        wr64(&mut ip, 32, a.rope_cos);
                        wr64(&mut ip, 40, a.rope_sin);
                        wr32(&mut ip, 48, pos0 as u32);
                        wr32(&mut ip, 52, k_u);
                        wr32(&mut ip, 56, k_u);
                        wrf32(&mut ip, 60, eps);
                        let sl_i = cb.push(
                            &qkb::K_Q4_IDX_POOL_UPDATE_B,
                            q4k.idx_pool_upd_b,
                            1,
                            128,
                            &ip,
                        );
                        g.commit_qsa_offs.push(cb.param_off(sl_i, 48));
                    }
                }
            }
            cb.check()?;
            let last = cb.end_segment();
            g.commit_last_slot = last;
            g.commit_sys.patch_qmd(last * SLOT_STRIDE, |q| {
                q.set_release0(sva, sem_t);
            })?;
            let cbytes = cb.count * SLOT_STRIDE;
            g.commit_sys.flush(0, cbytes);
            let sem =
                st.dma_copy_batch_async(&[(g.commit_vram_va, g.commit_sys.gpu_va(), cbytes)])?;
            g.commit_built = true;
            sem
        } else {
            let cv = g.commit_vram_va;
            let csys = &g.commit_sys;
            let pc = &mut g.patch_copies;
            pc.clear();
            if let Some(off) = g.commit_ple_hpos_off {
                csys.write_u32(off, hpos as u32)?;
                record_patch(pc, cv, csys, off, 4);
            }
            for &off in &g.commit_ku_offs {
                csys.write_u32(off, k_u)?;
                csys.write_u32(off + 4, k_u)?;
                record_patch(pc, cv, csys, off, 8);
            }
            let pos_u = pos0 as u32;
            for &off in &g.commit_qsa_offs {
                csys.write_u32(off, pos_u)?;
                csys.write_u32(off + 4, k_u)?;
                csys.write_u32(off + 8, k_u)?;
                record_patch(pc, cv, csys, off, 12);
            }
            let soff = g.commit_last_slot * SLOT_STRIDE + QMD_REL0_PAYLOAD_OFF;
            csys.write_u32(soff, sem_t)?;
            record_patch(pc, cv, csys, soff, 4);
            st.dma_copy_batch_async(pc)?
        };

        let mut job = Qwen4CommitJob {
            stage: CommitSubStage::WaitCommitDma {
                copy_sem,
                deadline: cpu::now_nanos().saturating_add(4_000_000_000),
                target: sem_t,
                k_acc,
                pos0,
                hpos,
                t0: tick_t0,
            },
        };
        match step_commit_inner(g, st, &mut job, budget) {
            Ok(true) => Ok(CommitStep::Done),
            Ok(false) => {
                g.active_commit = Some(job);
                Ok(CommitStep::Pending)
            }
            Err(e) => {
                if !nvgpu_exec::is_shared_compute_lost() {
                    let (comp, copy) = job.draining_fences();
                    g.record_draining_fences(comp, copy);
                }
                Err(e)
            }
        }
    })
}

/// Advances an in-flight resumable selective state commit job for up to `budget_ns` nanoseconds.
pub fn step_commit_batch(budget_ns: u64) -> Result<CommitStep, String> {
    let g = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() }
        .ok_or_else(|| String::from("GPU qwen4exp not loaded"))?;
    let mut job = g
        .active_commit
        .take()
        .ok_or_else(|| String::from("no active GPU qwen4exp commit"))?;
    let budget = StepBudget {
        tick_t0: cpu::now_nanos(),
        budget_ns,
    };
    let res = nvgpu_exec::with_compute(|st| step_commit_inner(g, st, &mut job, budget));
    match res {
        Ok(true) => Ok(CommitStep::Done),
        Ok(false) => {
            g.active_commit = Some(job);
            Ok(CommitStep::Pending)
        }
        Err(e) => {
            if !nvgpu_exec::is_shared_compute_lost() {
                let (comp, copy) = job.draining_fences();
                g.record_draining_fences(comp, copy);
            }
            Err(e)
        }
    }
}

/// Zero-copy selective state commit after a read-only speculative verification batch (`commit = false`).
/// Commits exactly `k_acc` (`1..=pending_btok`) tokens into PLE history, all 30 DeltaNet conv+SSM
/// states (`p_out == 0` fast commit mode), all 10 QSA indexer accumulators, and DFlash2's ring KV.
#[expect(dead_code)]
pub fn commit_batch(k_acc: usize) -> Result<(), String> {
    if begin_commit_batch(k_acc, u64::MAX)? == CommitStep::Done {
        return Ok(());
    }
    while step_commit_batch(u64::MAX)? == CommitStep::Pending {}
    Ok(())
}
