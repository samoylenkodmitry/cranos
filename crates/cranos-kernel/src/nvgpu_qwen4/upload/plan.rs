use crate::kprintln;
use crate::nvgpu_exec::ComputeState;
use alloc::boxed::Box;
use alloc::string::String;
use cranos_llm::{Qwen4ExpModel, Qwen4Mixer};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::write_qwen4_vram_insufficient_err_into;
use cranos_runtime::vram_layout::{KvCacheSizingRequest, plan_remainder_kv_cache};

use super::super::kernels::SLOT_STRIDE;
use super::super::vram::{bf16_aligned, bf16_slice_aligned, dense_aligned, f32_aligned};
use super::job::Qwen4UploadJob;
use super::stages::Q4SlabAlloc;

impl Qwen4UploadJob {
    #[inline(never)]
    pub(super) fn prepare_slab_alloc(
        &mut self,
        st: &mut ComputeState,
        m: &Qwen4ExpModel<'_>,
    ) -> Result<Box<Q4SlabAlloc>, String> {
        let dense_q4 = self.cfg.dense_q4;
        let c = &m.config;
        let hc_dim = c.hc_dim;
        let kpool = c.idx_kpool.max(1);

        let arena_gpu_va = if self.arena_pa != 0 && self.arena_cap > 0 {
            if let Some(va) = st.weights_window_va(self.arena_pa, self.arena_cap as u64) {
                kprintln!(
                    "[nvgpu-qwen4] using mapped host Model Arena ({} MiB @ {:#x}) -> GPU VA {:#x}",
                    self.arena_cap >> 20,
                    self.arena_pa,
                    va
                );
                va
            } else if st.is_native() {
                match st.ensure_model_arena_ro(self.arena_pa, self.arena_cap as u64) {
                    Ok(va) => {
                        kprintln!(
                            "[nvgpu-qwen4] mapped host Model Arena ({} MiB @ {:#x}) -> GPU VA {:#x}",
                            self.arena_cap >> 20,
                            self.arena_pa,
                            va
                        );
                        va
                    }
                    Err(e) => {
                        kprintln!(
                            "[nvgpu-qwen4] host arena map skipped ({}); using staged DMA",
                            e
                        );
                        0
                    }
                }
            } else {
                0
            }
        } else {
            0
        };
        self.arena_gpu_va = arena_gpu_va;

        let mut w_bytes: u64 = 0;
        w_bytes += f32_aligned(m.rope_cos.len()) + f32_aligned(m.rope_sin.len());
        w_bytes += f32_aligned(m.output_hc.norm.len())
            + bf16_aligned(m.output_hc.down.unwrap())
            + bf16_aligned(m.output_hc.up)
            + dense_aligned(m.output, dense_q4);
        for l in &m.layers {
            for hc in [&l.hc_attn, &l.hc_ffn] {
                w_bytes += f32_aligned(hc.norm.len())
                    + dense_aligned(hc.down_inject.unwrap(), dense_q4)
                    + dense_aligned(hc.up, dense_q4);
            }
            if let Some(p) = &l.ple {
                w_bytes += dense_aligned(p.key, dense_q4)
                    + dense_aligned(p.value, dense_q4)
                    + f32_aligned(p.norm_key.len())
                    + f32_aligned(p.norm_query.len())
                    + f32_aligned(p.norm_conv.len())
                    + f32_aligned(p.conv1d.len());
            }
            match &l.mixer {
                Qwen4Mixer::DeltaNet(d) => {
                    w_bytes += dense_aligned(d.qkv_gate.unwrap(), dense_q4)
                        + bf16_aligned(d.beta_alpha.unwrap())
                        + f32_aligned(d.conv1d.len())
                        + f32_aligned(d.dt_bias.len())
                        + f32_aligned(d.ssm_a.len())
                        + f32_aligned(d.ssm_norm.len())
                        + dense_aligned(d.ssm_out, dense_q4);
                }
                Qwen4Mixer::Qsa(q) => {
                    w_bytes += dense_aligned(q.wq, dense_q4)
                        + dense_aligned(q.wk, dense_q4)
                        + dense_aligned(q.wv, dense_q4)
                        + dense_aligned(q.wo, dense_q4)
                        + f32_aligned(q.q_norm.len())
                        + f32_aligned(q.k_norm.len())
                        + bf16_aligned(q.idx_k_proj.unwrap())
                        + bf16_aligned(q.idx_q_proj.unwrap())
                        + f32_aligned(q.idx_q_norm.len())
                        + f32_aligned(q.idx_k_norm.len());
                }
            }
            w_bytes += bf16_aligned(l.ffn_gate_inp)
                + bf16_slice_aligned(l.ffn_gate_inp_shexp.as_ref().unwrap().len())
                + dense_aligned(l.ffn_gate_shexp.unwrap(), dense_q4)
                + dense_aligned(l.ffn_up_shexp.unwrap(), dense_q4)
                + dense_aligned(l.ffn_down_shexp.unwrap(), false);
        }
        w_bytes += 2 << 20;

        let state_ssm_bytes = (c.n_recr_layers * 32 * 128 * 128 * 4) as u64;
        let state_conv_bytes = (c.n_recr_layers * c.ssm_conv_dim * 3 * 4) as u64;
        let state_ple_bytes = (9 * hc_dim * 4) as u64;
        let state_idx_acc_bytes = (c.n_attn_layers * 128 * 4) as u64;
        let state_total =
            ((state_ssm_bytes + state_conv_bytes + state_ple_bytes + state_idx_acc_bytes + 4095)
                & !4095) as usize;
        let act_cap: u64 = 40 << 20;
        let ui_budget = crate::vram_arbiter::current_ui_vram_budget();
        let kv_plan = match plan_remainder_kv_cache(KvCacheSizingRequest {
            budget: ui_budget,
            live_free_vram_bytes: st.vram_free_mib() << 20,
            weights_bytes: w_bytes,
            runtime_scratch_bytes: (state_total as u64).saturating_add(act_cap),
            headroom_bytes: 32 << 20,
            kv_bytes_per_token: (c.n_attn_layers as u64) * 2 * (512 * 2),
            pool_bytes_per_group: (c.n_attn_layers as u64) * (128 * 2),
            layer_align_overhead_bytes: 0,
            requested_max_seq: c.max_seq_len,
            min_seq: c.max_seq_len.min(kpool.max(256)).max(kpool),
            align_tokens: kpool,
        }) {
            Ok(plan) => plan,
            Err(_) => {
                let req_pools = (c.max_seq_len / kpool).max(1);
                let req_kv = (c.n_attn_layers as u64)
                    * (2 * ((c.max_seq_len * 512 * 2) as u64) + ((req_pools * 128 * 2) as u64));
                let min_need_mib = ((w_bytes + state_total as u64 + req_kv + act_cap) >> 20) + 32;
                let mut err = String::with_capacity(112);
                write_qwen4_vram_insufficient_err_into(
                    &mut err,
                    min_need_mib,
                    dense_q4,
                    c.max_seq_len,
                    st.vram_free_mib(),
                    ui_budget.ui_reserve_mib(),
                );
                return Err(err);
            }
        };
        let max_seq = kv_plan.effective_max_seq;
        self.effective_max_seq = max_seq;
        let max_pools = (max_seq / kpool).max(1);
        let kv_layer_bytes = (max_seq * 512 * 2) as u64;
        let idx_pool_layer_bytes = (max_pools * 128 * 2) as u64;
        let kv_total = (c.n_attn_layers as u64) * (2 * kv_layer_bytes + idx_pool_layer_bytes);
        crate::vram_arbiter::set_active_kv_plan(Some(kv_plan));
        if kv_plan.shrunk_from_requested {
            kprintln!(
                "[nvgpu-qwen4] remainder KV sizing shrunk context {} -> {} tokens (kv={}MiB inside remainder={}MiB, ui_reserve={}MiB)",
                kv_plan.requested_max_seq,
                max_seq,
                kv_total >> 20,
                kv_plan.remainder_bytes >> 20,
                ui_budget.ui_reserve_mib()
            );
        }

        kprintln!(
            "[nvgpu-qwen4] uploading '{}' ({}L dense={} ctx={} always-active={}MiB state+kv={}MiB, free={}MiB, ui_reserve={}MiB, kv_budget={}MiB)...",
            c.name,
            c.n_layers,
            if dense_q4 { "Q4_0" } else { "Q8_0" },
            max_seq,
            w_bytes >> 20,
            (state_total as u64 + kv_total) >> 20,
            st.vram_free_mib(),
            ui_budget.ui_reserve_mib(),
            kv_plan.remainder_bytes >> 20
        );

        let graph_cap = 1200usize;
        let graph_bytes_cap = (graph_cap * SLOT_STRIDE) as u64;
        let moe_qmd_bytes = (c.n_layers * 4 * SLOT_STRIDE) as u64;
        let ts_cap = graph_cap + c.n_layers * 4;
        let commit_cap = 80usize;
        let commit_bytes_cap = (commit_cap * SLOT_STRIDE) as u64;
        let need_q4_stage = dense_q4 || (self.cfg.dflash_enabled && self.cfg.dflash_q4);
        let chunk_blocks = ((st.stage_bytes.min(4 << 20)) / 34) & !3;

        Ok(Box::new(Q4SlabAlloc {
            step: 0,
            waiting: false,
            w_bytes,
            state_ssm_bytes,
            state_conv_bytes,
            state_ple_bytes,
            state_total,
            kv_layer_bytes,
            kv_total,
            act_cap,
            graph_cap,
            graph_bytes_cap,
            moe_qmd_bytes,
            ts_cap,
            commit_cap,
            commit_bytes_cap,
            need_q4_stage,
            chunk_blocks,
            arena_gpu_va,
            w_slab: None,
            state_slab_va: 0,
            kv_slab_va: 0,
            act_slab: None,
            all_g_sys: None,
            all_m_sys: None,
            ts_sys: None,
            commit_sys: None,
            sys: None,
            stage_vram_mark: 0,
            raw_va: 0,
            q8_qs_va: 0,
            q8_ds_va: 0,
        }))
    }
}
