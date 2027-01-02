use crate::nvgpu_exec::ComputeState;
use crate::{nvgpu_qwen4_b_kernels as qkb, nvgpu_qwen4_v2_kernels as qk2};
use alloc::string::String;

use super::super::super::kernels::{MTP_HEAD_SLOT, QMD_REL0_PAYLOAD_OFF, SLOT_STRIDE};
use super::super::super::state::{MixerGpu, NvGpuQwen4};
use super::super::super::vram::{ChainBuilder, wr32, wr64, wrf32};
use super::super::fence::record_patch;

pub(super) struct CommitParams {
    pub(super) k_u: u32,
    pub(super) pos0: usize,
    pub(super) hpos: usize,
    pub(super) sva: u64,
    pub(super) sem_t: u32,
}

pub(super) fn build_or_patch_commit_chain(
    g: &mut NvGpuQwen4,
    st: &mut ComputeState,
    params: CommitParams,
) -> Result<u32, String> {
    if !g.commit_built {
        build_commit_chain(g, st, params)
    } else {
        patch_commit_chain(g, st, params)
    }
}

fn build_commit_chain(
    g: &mut NvGpuQwen4,
    st: &mut ComputeState,
    params: CommitParams,
) -> Result<u32, String> {
    let dim = g.embed_dim as u32;
    let cdim = g.ssm_conv_dim as u32;
    let zdim = g.ssm_d_inner as u32;
    let eps = g.rms_eps;
    let q4k = g.q4k;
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
            wr32(&mut pp, 72, params.hpos as u32);
            wr32(&mut pp, 76, dim);
            wr32(&mut pp, 80, params.k_u);
            wr32(&mut pp, 84, params.k_u);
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
                wr32(&mut cp, 48, params.k_u);
                wr32(&mut cp, 52, params.k_u);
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
                wr32(&mut gp, 80, params.k_u);
                wr32(&mut gp, 84, params.k_u);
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
                wr32(&mut ip, 48, params.pos0 as u32);
                wr32(&mut ip, 52, params.k_u);
                wr32(&mut ip, 56, params.k_u);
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
        q.set_release0(params.sva, params.sem_t);
    })?;
    let cbytes = cb.count * SLOT_STRIDE;
    g.commit_sys.flush(0, cbytes);
    let sem = st.dma_copy_batch_async(&[(g.commit_vram_va, g.commit_sys.gpu_va(), cbytes)])?;
    g.commit_built = true;
    Ok(sem)
}

fn patch_commit_chain(
    g: &mut NvGpuQwen4,
    st: &mut ComputeState,
    params: CommitParams,
) -> Result<u32, String> {
    let cv = g.commit_vram_va;
    let csys = &g.commit_sys;
    let pc = &mut g.patch_copies;
    pc.clear();
    if let Some(off) = g.commit_ple_hpos_off {
        csys.write_u32(off, params.hpos as u32)?;
        record_patch(pc, cv, csys, off, 4);
    }
    for &off in &g.commit_ku_offs {
        csys.write_u32(off, params.k_u)?;
        csys.write_u32(off + 4, params.k_u)?;
        record_patch(pc, cv, csys, off, 8);
    }
    let pos_u = params.pos0 as u32;
    for &off in &g.commit_qsa_offs {
        csys.write_u32(off, pos_u)?;
        csys.write_u32(off + 4, params.k_u)?;
        csys.write_u32(off + 8, params.k_u)?;
        record_patch(pc, cv, csys, off, 12);
    }
    let soff = g.commit_last_slot * SLOT_STRIDE + QMD_REL0_PAYLOAD_OFF;
    csys.write_u32(soff, params.sem_t)?;
    record_patch(pc, cv, csys, soff, 4);
    st.dma_copy_batch_async(pc)
}
