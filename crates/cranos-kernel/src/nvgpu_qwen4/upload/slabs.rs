use crate::cpu;
use crate::nvgpu_exec::ComputeState;
use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_llm::Qwen4ExpModel;
use cranos_llm::quant::SimdCaps;

use super::super::config::HeadMode;
use super::super::graph::CachedGraph;
use super::super::kernels::{DenseMat, GRAPH_CACHE_SLOTS, HC_COUNT, MAX_BATCH, MAX_UNIQ_EXP};
use super::super::state::ActAddrs;
use super::super::vram::{UploadStage, VramSlab};
use super::job::Qwen4UploadJob;
use super::stages::{Q4SlabAlloc, Q4Slabs};

impl Qwen4UploadJob {
    #[inline(never)]
    pub(super) fn step_alloc_slabs(
        &mut self,
        st: &mut ComputeState,
        m: &Qwen4ExpModel<'_>,
        a: &mut Q4SlabAlloc,
        deadline: u64,
    ) -> Result<Option<Box<Q4Slabs>>, String> {
        let total_steps = if a.need_q4_stage { 12u8 } else { 10u8 };
        while a.step < total_steps {
            match a.step {
                0 => {
                    let sz = (a.w_bytes + (2 << 20) - 1) & !((2 << 20) - 1);
                    let Some((va, _)) = st.step_vram_slab(&mut a.waiting, sz, 2 << 20)? else {
                        return Ok(None);
                    };
                    self.allocated = true;
                    a.w_slab = Some(VramSlab::from_base(va, sz));
                }
                1 => {
                    let Some((va, _)) =
                        st.step_vram_slab(&mut a.waiting, a.state_total as u64, 2 << 20)?
                    else {
                        return Ok(None);
                    };
                    a.state_slab_va = va;
                }
                2 => {
                    let Some((va, _)) = st.step_vram_slab(&mut a.waiting, a.kv_total, 2 << 20)?
                    else {
                        return Ok(None);
                    };
                    a.kv_slab_va = va;
                }
                3 => {
                    let sz = (a.act_cap + (2 << 20) - 1) & !((2 << 20) - 1);
                    let Some((va, _)) = st.step_vram_slab(&mut a.waiting, sz, 2 << 20)? else {
                        return Ok(None);
                    };
                    a.act_slab = Some(VramSlab::from_base(va, sz));
                }
                4 => {
                    let Some(buf) = st.step_sys_buf(
                        &mut a.waiting,
                        a.graph_bytes_cap * GRAPH_CACHE_SLOTS as u64,
                        4096,
                    )?
                    else {
                        return Ok(None);
                    };
                    a.all_g_sys = Some(buf);
                }
                5 => {
                    let Some(buf) = st.step_sys_buf(
                        &mut a.waiting,
                        a.moe_qmd_bytes * GRAPH_CACHE_SLOTS as u64,
                        4096,
                    )?
                    else {
                        return Ok(None);
                    };
                    a.all_m_sys = Some(buf);
                }
                6 => {
                    let Some(buf) =
                        st.step_sys_buf(&mut a.waiting, (a.ts_cap * 16) as u64, 4096)?
                    else {
                        return Ok(None);
                    };
                    a.ts_sys = Some(buf);
                }
                7 => {
                    let Some(buf) = st.step_sys_buf(&mut a.waiting, a.commit_bytes_cap, 4096)?
                    else {
                        return Ok(None);
                    };
                    a.commit_sys = Some(buf);
                }
                8 => {
                    let Some(buf) = st.step_sys_buf(&mut a.waiting, 294_912, 4096)? else {
                        return Ok(None);
                    };
                    a.sys = Some(buf);
                    a.stage_vram_mark = st.vram_cursor();
                }
                9 => {
                    let Some((va, _)) =
                        st.step_vram_slab(&mut a.waiting, (a.chunk_blocks * 34) as u64, 2 << 20)?
                    else {
                        return Ok(None);
                    };
                    a.raw_va = va;
                }
                10 => {
                    let Some((va, _)) =
                        st.step_vram_slab(&mut a.waiting, (a.chunk_blocks * 32) as u64, 2 << 20)?
                    else {
                        return Ok(None);
                    };
                    a.q8_qs_va = va;
                }
                _ => {
                    let Some((va, _)) =
                        st.step_vram_slab(&mut a.waiting, (a.chunk_blocks * 2) as u64, 4096)?
                    else {
                        return Ok(None);
                    };
                    a.q8_ds_va = va;
                }
            }
            a.step += 1;
            if cpu::now_nanos() >= deadline {
                return Ok(None);
            }
        }

        let dense_q4 = self.cfg.dense_q4;
        let q4k = self.q4k.expect("q4k uploaded before alloc_slabs");
        let c = &m.config;
        let dim = c.embed_dim;
        let hc_dim = c.hc_dim;
        let vocab = c.vocab_size;
        let max_seq = self.effective_max_seq;
        let kpool = c.idx_kpool.max(1);
        let max_pools = (max_seq / kpool).max(1);
        let sel_stride = c.idx_top_k + kpool + 4;

        let w_slab = a.w_slab.take().expect("q4 w_slab missing");
        let mut act = a.act_slab.take().expect("q4 act_slab missing");
        let all_g_sys = a.all_g_sys.take().expect("q4 all_g_sys missing");
        let all_m_sys = a.all_m_sys.take().expect("q4 all_m_sys missing");
        let ts_sys = a.ts_sys.take().expect("q4 ts_sys missing");
        let commit_sys = a.commit_sys.take().expect("q4 commit_sys missing");
        let sys = a.sys.take().expect("q4 sys missing");

        let res_hc = act.alloc((MAX_BATCH * hc_dim * 4) as u64, 256)?;
        let hc_xn = act.alloc((MAX_BATCH * hc_dim * 4) as u64, 256)?;
        let hc_lo = act.alloc((MAX_BATCH * (c.hc_low_rank + HC_COUNT) * 4) as u64, 256)?;
        let hc_lo_silu = act.alloc((MAX_BATCH * c.hc_low_rank * 4) as u64, 256)?;
        let hc_gate = act.alloc((MAX_BATCH * hc_dim * 4) as u64, 256)?;
        let cur = act.alloc((MAX_BATCH * dim * 4) as u64, 256)?;
        let block_out = act.alloc((MAX_BATCH * dim * 4) as u64, 256)?;
        let ple_key = act.alloc((MAX_BATCH * hc_dim * 4) as u64, 256)?;
        let ple_val = act.alloc((MAX_BATCH * dim * 4) as u64, 256)?;
        let ple_tmp_norm = act.alloc((MAX_BATCH * hc_dim * 4) as u64, 256)?;
        let z_out = act.alloc((MAX_BATCH * c.ssm_d_inner * 4) as u64, 256)?;
        let gdn_qkvz_stride = (MAX_BATCH * (c.ssm_conv_dim + c.ssm_d_inner) * 4) as u64;
        let gdn_conv_stride = (MAX_BATCH * c.ssm_conv_dim * 4) as u64;
        let gdn_ba_stride = (MAX_BATCH * 64 * 4) as u64;
        let gdn_save_qkvz_base = act.alloc((c.n_recr_layers as u64) * gdn_qkvz_stride, 256)?;
        let gdn_save_conv_base = act.alloc((c.n_recr_layers as u64) * gdn_conv_stride, 256)?;
        let gdn_save_ba_base = act.alloc((c.n_recr_layers as u64) * gdn_ba_stride, 256)?;
        let idx_k_stride = (MAX_BATCH * 128 * 4) as u64;
        let idx_save_k_base = act.alloc((c.n_attn_layers as u64) * idx_k_stride, 256)?;
        let q_full = act.alloc((MAX_BATCH * 9216 * 4) as u64, 256)?;
        let q_out = act.alloc((MAX_BATCH * 16 * 256 * 4) as u64, 256)?;
        let idx_q_raw = act.alloc((MAX_BATCH * 512 * 4) as u64, 256)?;
        let idx_scores = act.alloc((MAX_BATCH * max_pools * 4) as u64, 256)?;
        let idx_sel = act.alloc((MAX_BATCH * sel_stride * 4) as u64, 256)?;
        let router = act.alloc((MAX_BATCH * 256 * 4) as u64, 256)?;
        let moe_single_bytes = (MAX_UNIQ_EXP * MAX_BATCH * 512 * 4) as u64;
        let moe_gate = act.alloc(moe_single_bytes * 2, 256)?;
        let moe_up = moe_gate + moe_single_bytes;
        let moe_qs = act.alloc((MAX_UNIQ_EXP * MAX_BATCH * 512) as u64, 256)?;
        let moe_ds = act.alloc((MAX_UNIQ_EXP * MAX_BATCH * 16 * 4) as u64, 256)?;
        let shexp_gu = act.alloc((MAX_BATCH * 1024 * 4) as u64, 256)?;
        let shexp_qs = act.alloc((MAX_BATCH * 512) as u64, 256)?;
        let shexp_ds = act.alloc((MAX_BATCH * 16 * 4) as u64, 256)?;
        let shexp_out = act.alloc((MAX_BATCH * dim * 4) as u64, 256)?;
        let shexp_scalar = act.alloc(256, 256)?;
        let act_qs = act.alloc((MAX_BATCH * hc_dim) as u64, 256)?;
        let act_ds = act.alloc(((MAX_BATCH * hc_dim / 32) * 4) as u64, 256)?;
        let act_dsum = act.alloc(((MAX_BATCH * hc_dim / 32) * 4) as u64, 256)?;
        let tap_va = act.alloc((MAX_BATCH * 5 * dim * 4) as u64, 256)?;
        let logits = act.alloc((MAX_BATCH * vocab * 4) as u64, 256)?;

        let all_g_vram_va = act.alloc(a.graph_bytes_cap * GRAPH_CACHE_SLOTS as u64, 256)?;
        let mut graphs = Vec::with_capacity(GRAPH_CACHE_SLOTS);
        for s in 0..GRAPH_CACHE_SLOTS {
            let goff = (a.graph_bytes_cap as usize) * s;
            let moff = (a.moe_qmd_bytes as usize) * s;
            graphs.push(CachedGraph {
                vram_va: all_g_vram_va + goff as u64,
                sys: all_g_sys.slice(goff, a.graph_bytes_cap as usize),
                moe_sys: all_m_sys.slice(moff, a.moe_qmd_bytes as usize),
                btok: 0,
                commit: false,
                head: HeadMode::None,
                qmd_prof: false,
                last_use: 0,
                handoffs: Vec::with_capacity(c.n_layers),
                tail_first_add: 0,
                tail_first_skip: 0,
                tail_last_slot: 0,
                ple_hpos_off: None,
                qsa_patches: Vec::with_capacity(c.n_attn_layers),
                qsa_sparse_armed: false,
                qsa_sk_armed: false,
                prof_names: Vec::new(),
                moe_names: Vec::new(),
            });
        }
        let commit_vram_va = act.alloc(a.commit_bytes_cap, 256)?;

        let emb_sys = sys.slice(0, 65_536);
        let ple_sys = sys.slice(65_536, 65_536);
        let cur_sys = sys.slice(131_072, 65_536);
        let moe_out_sys = sys.slice(196_608, 65_536);
        let top_idx_sys = sys.slice(262_144, 256);
        let top_w_sys = sys.slice(262_400, 256);
        let argmax_sys = sys.slice(262_656, 256);
        let exp_desc_sys = sys.slice(266_240, 4096);
        let emb_sys_va = emb_sys.gpu_va();
        let ple_sys_va = ple_sys.gpu_va();
        let cur_sys_va = cur_sys.gpu_va();
        let moe_out_sys_va = moe_out_sys.gpu_va();
        let top_idx_sys_va = top_idx_sys.gpu_va();
        let top_w_sys_va = top_w_sys.gpu_va();
        let argmax_sys_va = argmax_sys.gpu_va();
        let exp_desc_sys_va = exp_desc_sys.gpu_va();

        st.flush_tlb();

        let stg = UploadStage {
            raw_va: a.raw_va,
            q8_qs_va: a.q8_qs_va,
            q8_ds_va: a.q8_ds_va,
            chunk_blocks: a.chunk_blocks,
            repack_q4_prog: q4k.repack_q4,
            arena_pa: self.arena_pa,
            arena_cap: self.arena_cap as u64,
            arena_gpu_va: a.arena_gpu_va,
            caps: SimdCaps::detect(),
            row_f32: Vec::with_capacity(hc_dim),
            bf16_buf: Vec::new(),
            d_vals: Vec::with_capacity(hc_dim / 32),
            d_f16: Vec::with_capacity(hc_dim / 32),
            q8_buf: Vec::new(),
        };

        let conv_base = a.state_slab_va + a.state_ssm_bytes;
        let ple_hist = conv_base + a.state_conv_bytes;
        let idx_acc_base = ple_hist + a.state_ple_bytes;

        Ok(Some(Box::new(Q4Slabs {
            w_slab,
            state_slab_va: a.state_slab_va,
            state_total: a.state_total,
            kv_slab_va: a.kv_slab_va,
            kv_total: a.kv_total,
            kv_layer_bytes: a.kv_layer_bytes,
            conv_base,
            idx_acc_base,
            gdn_save_qkvz_base,
            gdn_save_conv_base,
            gdn_save_ba_base,
            gdn_qkvz_stride,
            gdn_conv_stride,
            gdn_ba_stride,
            idx_save_k_base,
            idx_k_stride,
            stage_vram_mark: a.stage_vram_mark,
            stg: Some(stg),
            a: ActAddrs {
                res_hc,
                hc_xn,
                hc_lo,
                hc_lo_silu,
                hc_gate,
                cur,
                block_out,
                ple_key,
                ple_val,
                ple_hist,
                ple_tmp_norm,
                z_out,
                q_full,
                q_out,
                idx_q_raw,
                idx_scores,
                idx_sel,
                router,
                moe_gate,
                moe_up,
                moe_qs,
                moe_ds,
                shexp_gu,
                shexp_qs,
                shexp_ds,
                shexp_out,
                shexp_scalar,
                act_qs,
                act_ds,
                act_dsum,
                tap_va,
                logits,
                rope_cos: 0,
                rope_sin: 0,
                out_hc_norm: 0,
                out_hc_down: 0,
                out_hc_up: 0,
                lm_head: DenseMat {
                    qs: 0,
                    ds: 0,
                    is_q4: dense_q4,
                },
                emb_sys_va,
                ple_sys_va,
                cur_sys_va,
                moe_out_sys_va,
                top_idx_sys_va,
                top_w_sys_va,
                argmax_sys_va,
                slot_g_sys_va: exp_desc_sys_va,
                slot_u_sys_va: exp_desc_sys_va + 512,
                slot_d_sys_va: exp_desc_sys_va + 1024,
                slot_mask_sys_va: exp_desc_sys_va + 1536,
                slot_tokw_sys_va: exp_desc_sys_va + 2048,
            },
            graphs,
            ts_sys,
            ts_cap: a.ts_cap,
            commit_sys,
            commit_vram_va,
            commit_cap: a.commit_cap,
            graph_cap: a.graph_cap,
            emb_sys,
            ple_sys,
            cur_sys,
            moe_out_sys,
            top_idx_sys,
            top_w_sys,
            argmax_sys,
            exp_desc_sys,
        })))
    }
}
