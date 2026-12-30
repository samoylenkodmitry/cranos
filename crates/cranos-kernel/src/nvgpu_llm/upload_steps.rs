use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_llm::Model;
use cranos_runtime::kernel_llm_loader_audio_idt_hotpath::append_vram_shortfall_err_into;
use cranos_runtime::vram_layout::{
    KvCacheSizingRequest, VRAM_ZERO_SEED_BYTES, plan_remainder_kv_cache,
};

use super::repack::{align256, alloc_q8_in_slab, repack_q8_chunk};
use super::upload::{
    DenseStage, DenseUploadJob, KV_ZERO_STEP_BYTES, REPACK_CHUNK_MAX_BYTES, UploadStep,
};
use super::{ACTIVE_LLM, GPU_LLM_ACTIVE, LayerGpu, NvGpuLlm};
use crate::cpu;
use crate::kprintln;
use crate::nvgpu_exec;
use crate::nvgpu_qwen4::VramSlab;

impl DenseUploadJob {
    pub fn step(&mut self, model: &Model<'_>, budget_ns: u64) -> Result<UploadStep, String> {
        if self.streaming_mode {
            self.step_inner(None, u64::MAX, budget_ns)
        } else {
            self.step_inner(Some(model), u64::MAX, budget_ns)
        }
    }

    /// Advances an overlapped streaming upload up to `ready_bytes` within `budget_ns`.
    pub fn step_streaming(
        &mut self,
        ready_bytes: u64,
        budget_ns: u64,
    ) -> Result<UploadStep, String> {
        self.step_inner(None, ready_bytes, budget_ns)
    }

    fn step_inner(
        &mut self,
        model: Option<&Model<'_>>,
        ready_bytes: u64,
        budget_ns: u64,
    ) -> Result<UploadStep, String> {
        let view = match model {
            Some(m) => Some(
                m.dense_q8_view()
                    .ok_or_else(|| String::from("dense Q8_0 view missing during upload"))?,
            ),
            None => None,
        };
        self.waiting_card_rpc = false;
        let deadline = cpu::now_nanos().saturating_add(budget_ns.max(500_000));
        let res: Result<Option<Box<NvGpuLlm>>, String> = nvgpu_exec::with_compute(|st| {
            if self.boosted {
                st.set_perf_boost(true);
            }
            loop {
                let sub_label = self.stage_label();
                let sub_t0 = cpu::now_nanos();
                match self.stage {
                    DenseStage::Finished => return Ok(None),
                    DenseStage::ResetArena => {
                        if !st.step_reset_model_arena(true)? {
                            self.waiting_card_rpc = true;
                            self.note_substep(sub_label, cpu::now_nanos().saturating_sub(sub_t0));
                            return Ok(None);
                        }
                        let c = &self.config;
                        let kv_dim = c.n_kv_heads * c.head_dim;
                        let ui_budget = crate::vram_arbiter::current_ui_vram_budget();
                        let kv_plan = plan_remainder_kv_cache(KvCacheSizingRequest {
                            budget: ui_budget,
                            live_free_vram_bytes: st.vram_free_mib() << 20,
                            weights_bytes: self.w_bytes,
                            runtime_scratch_bytes: self.act_bytes,
                            headroom_bytes: 32 << 20,
                            kv_bytes_per_token: (self.n_layers as u64) * 2 * (kv_dim as u64) * 2,
                            pool_bytes_per_group: 0,
                            layer_align_overhead_bytes: (self.n_layers as u64) * 2 * 256,
                            requested_max_seq: c.requested_max_seq,
                            min_seq: c.requested_max_seq.clamp(1, 256),
                            align_tokens: if c.requested_max_seq >= 64 { 64 } else { 1 },
                        });
                        let kv_plan = match kv_plan {
                            Ok(plan) => plan,
                            Err(_) => {
                                let need_mib =
                                    ((self.w_bytes + self.kv_total_bytes as u64 + self.act_bytes)
                                        >> 20)
                                        + 32;
                                let mut msg = String::with_capacity(80);
                                append_vram_shortfall_err_into(
                                    need_mib,
                                    st.vram_free_mib(),
                                    ui_budget.ui_reserve_mib(),
                                    &mut msg,
                                );
                                return Err(msg);
                            }
                        };
                        self.max_seq_len = kv_plan.effective_max_seq;
                        self.kv_layer_bytes = align256((self.max_seq_len * kv_dim * 2) as u64);
                        self.kv_total_bytes =
                            ((self.n_layers as u64) * 2 * self.kv_layer_bytes) as usize;
                        crate::vram_arbiter::set_active_kv_plan(Some(kv_plan));
                        if kv_plan.shrunk_from_requested {
                            kprintln!(
                                "[nvgpu-llm] remainder KV sizing shrunk context {} -> {} tokens (kv={}MiB inside remainder={}MiB, ui_reserve={}MiB)",
                                kv_plan.requested_max_seq,
                                kv_plan.effective_max_seq,
                                self.kv_total_bytes >> 20,
                                kv_plan.remainder_bytes >> 20,
                                ui_budget.ui_reserve_mib()
                            );
                        }
                        st.set_perf_boost(true);
                        self.boosted = true;
                        self.chunk_blocks =
                            (st.stage_bytes.min(REPACK_CHUNK_MAX_BYTES) / 34).max(1);
                        kprintln!(
                            "[nvgpu-llm] uploading '{}' ({}L dim={} ffn={} heads={}/{} vocab={} ctx={} weights={}MiB kv={}MiB ui_reserve={}MiB kv_budget={}MiB{}) to RTX 2070 GDDR6...",
                            c.name,
                            self.n_layers,
                            c.embed_dim,
                            c.ffn_dim,
                            c.n_heads,
                            c.n_kv_heads,
                            c.vocab_size,
                            self.max_seq_len,
                            self.w_bytes >> 20,
                            self.kv_total_bytes >> 20,
                            ui_budget.ui_reserve_mib(),
                            kv_plan.remainder_bytes >> 20,
                            if self.streaming_mode {
                                " overlapped"
                            } else {
                                ""
                            }
                        );
                        self.stage = DenseStage::MapArena { waiting: false };
                    }
                    DenseStage::MapArena { waiting } => {
                        if !self.step_map_arena(st, waiting) {
                            self.note_substep(sub_label, cpu::now_nanos().saturating_sub(sub_t0));
                            return Ok(None);
                        }
                        self.map_done_ms =
                            (cpu::now_nanos().saturating_sub(self.t0) / 1_000_000) as u32;
                    }
                    DenseStage::AllocSlab { idx, mut waiting } => {
                        let c = &self.config;
                        let dim = c.embed_dim;
                        let ffn = c.ffn_dim;
                        let nh = c.n_heads;
                        let nkvh = c.n_kv_heads;
                        let hd = c.head_dim;
                        let kv_dim = nkvh * hd;
                        let vocab = c.vocab_size;
                        let max_act = dim.max(ffn);
                        match idx {
                            0 => {
                                let sz = ((self.chunk_blocks * 34) as u64 + (2 << 20) - 1)
                                    & !((2 << 20) - 1);
                                let Some((va, _)) = st.step_vram_slab(&mut waiting, sz, 2 << 20)?
                                else {
                                    self.stage = DenseStage::AllocSlab { idx, waiting };
                                    self.waiting_card_rpc = true;
                                    return Ok(None);
                                };
                                self.allocated = true;
                                self.raw_stage_va = va;
                                self.stage = DenseStage::AllocSlab {
                                    idx: 1,
                                    waiting: false,
                                };
                            }
                            1 => {
                                let sz = (self.w_bytes + (2 << 20) - 1) & !((2 << 20) - 1);
                                let Some((va, _)) = st.step_vram_slab(&mut waiting, sz, 2 << 20)?
                                else {
                                    self.stage = DenseStage::AllocSlab { idx, waiting };
                                    self.waiting_card_rpc = true;
                                    return Ok(None);
                                };
                                self.w_slab = Some(VramSlab::from_base(va, sz));
                                self.stage = DenseStage::AllocSlab {
                                    idx: 2,
                                    waiting: false,
                                };
                            }
                            2 => {
                                let kv_alloc = ((self.kv_total_bytes as u64).max(4096) + (2 << 20)
                                    - 1)
                                    & !((2 << 20) - 1);
                                let Some((va, _)) =
                                    st.step_vram_slab(&mut waiting, kv_alloc, 2 << 20)?
                                else {
                                    self.stage = DenseStage::AllocSlab { idx, waiting };
                                    self.waiting_card_rpc = true;
                                    return Ok(None);
                                };
                                self.kv_slab_va = va;
                                self.stage = DenseStage::AllocSlab {
                                    idx: 3,
                                    waiting: false,
                                };
                            }
                            3 => {
                                let sz = (self.act_bytes + (2 << 20) - 1) & !((2 << 20) - 1);
                                let Some((va, _)) = st.step_vram_slab(&mut waiting, sz, 2 << 20)?
                                else {
                                    self.stage = DenseStage::AllocSlab { idx, waiting };
                                    self.waiting_card_rpc = true;
                                    return Ok(None);
                                };
                                let mut act_slab = VramSlab::from_base(va, sz);
                                self.x_va = act_slab.alloc((dim * 4) as u64, 256)?;
                                self.q_va = act_slab.alloc((nh * hd * 4) as u64, 256)?;
                                self.k_va = act_slab.alloc((kv_dim * 4) as u64, 256)?;
                                self.v_va = act_slab.alloc((kv_dim * 4) as u64, 256)?;
                                self.aout_va = act_slab.alloc((nh * hd * 4) as u64, 256)?;
                                self.gate_va = act_slab.alloc((ffn * 4) as u64, 256)?;
                                self.up_va = act_slab.alloc((ffn * 4) as u64, 256)?;
                                self.act_qs_va = act_slab.alloc(max_act as u64, 256)?;
                                self.act_ds_va =
                                    act_slab.alloc(((max_act / 32) * 4) as u64, 256)?;
                                self.logits_va = act_slab.alloc((vocab * 4) as u64, 256)?;
                                self.graph_vram_va =
                                    act_slab.alloc(self.graph_bytes as u64, 256)?;
                                self.stage = DenseStage::AllocSlab {
                                    idx: 4,
                                    waiting: false,
                                };
                            }
                            4 => {
                                let Some(buf) = st.step_sys_buf(&mut waiting, 4096, 4096)? else {
                                    self.stage = DenseStage::AllocSlab { idx, waiting };
                                    self.waiting_card_rpc = true;
                                    return Ok(None);
                                };
                                self.argmax_sys = Some(buf);
                                self.stage = DenseStage::AllocSlab {
                                    idx: 5,
                                    waiting: false,
                                };
                            }
                            _ => {
                                let Some(buf) =
                                    st.step_sys_buf(&mut waiting, self.graph_bytes as u64, 4096)?
                                else {
                                    self.stage = DenseStage::AllocSlab { idx, waiting };
                                    self.waiting_card_rpc = true;
                                    return Ok(None);
                                };
                                self.graph_sys = Some(buf);
                                st.flush_tlb();
                                self.alloc_done_ms =
                                    (cpu::now_nanos().saturating_sub(self.t0) / 1_000_000) as u32;
                                let mut w_slab = self
                                    .w_slab
                                    .take()
                                    .ok_or_else(|| String::from("dense upload missing w_slab"))?;
                                if let Some(plan) = self.stream_plan.take() {
                                    self.layout_stream_slab(w_slab, plan)?;
                                    self.stage = DenseStage::UploadBaseF32 { which: 1 };
                                } else {
                                    let view = view.as_ref().ok_or_else(|| {
                                        String::from("dense Q8_0 view missing during slab layout")
                                    })?;
                                    self.tok_embd = alloc_q8_in_slab(&mut w_slab, view.token_embd)?;
                                    self.out_norm_va =
                                        w_slab.alloc((view.output_norm.len() * 4) as u64, 256)?;
                                    self.lm_head = alloc_q8_in_slab(&mut w_slab, view.output)?;
                                    self.rope_cos_va =
                                        w_slab.alloc((view.rope_cos.len() * 4) as u64, 256)?;
                                    self.rope_sin_va =
                                        w_slab.alloc((view.rope_sin.len() * 4) as u64, 256)?;
                                    let mut layers_gpu = Vec::with_capacity(self.n_layers);
                                    for (li, l) in view.layers.iter().enumerate() {
                                        let kv_base =
                                            self.kv_slab_va + (li as u64) * 2 * self.kv_layer_bytes;
                                        layers_gpu.push(LayerGpu {
                                            attn_norm: w_slab
                                                .alloc((l.attn_norm.len() * 4) as u64, 256)?,
                                            q: alloc_q8_in_slab(&mut w_slab, l.attn_q)?,
                                            k: alloc_q8_in_slab(&mut w_slab, l.attn_k)?,
                                            v: alloc_q8_in_slab(&mut w_slab, l.attn_v)?,
                                            o: alloc_q8_in_slab(&mut w_slab, l.attn_output)?,
                                            ffn_norm: w_slab
                                                .alloc((l.ffn_norm.len() * 4) as u64, 256)?,
                                            gate: alloc_q8_in_slab(&mut w_slab, l.ffn_gate)?,
                                            up: alloc_q8_in_slab(&mut w_slab, l.ffn_up)?,
                                            down: alloc_q8_in_slab(&mut w_slab, l.ffn_down)?,
                                            kc: kv_base,
                                            vc: kv_base + self.kv_layer_bytes,
                                        });
                                    }
                                    self.layers_gpu = layers_gpu;
                                    self.stage = DenseStage::UploadBaseF32 { which: 0 };
                                }
                            }
                        }
                    }
                    DenseStage::UploadBaseF32 { which } => {
                        if self.streaming_mode {
                            self.step_upload_stream_rope(st, which)?;
                        } else {
                            let view = view.as_ref().ok_or_else(|| {
                                String::from("dense Q8_0 view missing during base f32 upload")
                            })?;
                            let (dst_va, data): (u64, &[f32]) = match which {
                                0 => (self.out_norm_va, view.output_norm),
                                1 => (self.rope_cos_va, view.rope_cos),
                                _ => (self.rope_sin_va, view.rope_sin),
                            };
                            let bytes = unsafe {
                                core::slice::from_raw_parts(
                                    data.as_ptr() as *const u8,
                                    data.len() * 4,
                                )
                            };
                            st.upload_bytes_to_vram(dst_va, bytes)?;
                            self.stage = if which < 2 {
                                DenseStage::UploadBaseF32 { which: which + 1 }
                            } else {
                                DenseStage::ZeroKv { off: 0 }
                            };
                        }
                    }
                    DenseStage::ZeroKv { mut off } => {
                        let next_after_kv = if self.streaming_mode {
                            DenseStage::UploadStreamItems {
                                idx: 0,
                                blk_done: 0,
                            }
                        } else {
                            DenseStage::UploadBase {
                                which: 0,
                                blk_done: 0,
                            }
                        };
                        if off >= self.kv_total_bytes {
                            self.kv_done_ms =
                                (cpu::now_nanos().saturating_sub(self.t0) / 1_000_000) as u32;
                            self.stage = next_after_kv;
                        } else {
                            let zero_step = if self.streaming_mode {
                                (KV_ZERO_STEP_BYTES / 2).max(VRAM_ZERO_SEED_BYTES)
                            } else {
                                KV_ZERO_STEP_BYTES
                            };
                            off = st.step_zero_vram_range(
                                self.kv_slab_va,
                                self.kv_total_bytes,
                                off,
                                zero_step,
                            )?;
                            self.stage = if off >= self.kv_total_bytes {
                                self.kv_done_ms =
                                    (cpu::now_nanos().saturating_sub(self.t0) / 1_000_000) as u32;
                                next_after_kv
                            } else {
                                DenseStage::ZeroKv { off }
                            };
                        }
                    }
                    DenseStage::UploadStreamItems { idx, blk_done } => {
                        if idx >= self.stream_items.len() {
                            self.norm_scratch = Vec::new();
                            self.stage = DenseStage::BuildGraph;
                        } else if !self.step_stream_item(st, idx, blk_done, ready_bytes)? {
                            self.note_substep(sub_label, cpu::now_nanos().saturating_sub(sub_t0));
                            return Ok(None);
                        }
                    }
                    DenseStage::UploadBase {
                        which,
                        mut blk_done,
                    } => {
                        let view = view.as_ref().ok_or_else(|| {
                            String::from("dense Q8_0 view missing during base upload")
                        })?;
                        let (raw, mat) = match which {
                            0 => (view.token_embd, self.tok_embd),
                            _ => (view.output, self.lm_head),
                        };
                        let total_blks = raw.len() / 34;
                        if blk_done < total_blks {
                            let take = (total_blks - blk_done).min(self.chunk_blocks);
                            repack_q8_chunk(
                                st,
                                raw,
                                mat,
                                blk_done,
                                take,
                                self.raw_stage_va,
                                self.arena_pa,
                                self.arena_cap,
                                self.arena_gpu_va,
                            )?;
                            blk_done += take;
                        }
                        if blk_done >= total_blks {
                            self.stage = if which == 0 {
                                DenseStage::UploadBase {
                                    which: 1,
                                    blk_done: 0,
                                }
                            } else {
                                DenseStage::UploadLayer {
                                    li: 0,
                                    which: 0,
                                    blk_done: 0,
                                }
                            };
                        } else {
                            self.stage = DenseStage::UploadBase { which, blk_done };
                        }
                    }
                    DenseStage::UploadLayer {
                        li,
                        which,
                        mut blk_done,
                    } => {
                        if li >= self.n_layers {
                            self.stage = DenseStage::BuildGraph;
                        } else {
                            let view = view.as_ref().ok_or_else(|| {
                                String::from("dense Q8_0 view missing during layer upload")
                            })?;
                            let l = &view.layers[li];
                            let lg = self.layers_gpu[li];
                            if which == 0 && blk_done == 0 {
                                let an = unsafe {
                                    core::slice::from_raw_parts(
                                        l.attn_norm.as_ptr() as *const u8,
                                        l.attn_norm.len() * 4,
                                    )
                                };
                                st.upload_bytes_to_vram(lg.attn_norm, an)?;
                                let fnm = unsafe {
                                    core::slice::from_raw_parts(
                                        l.ffn_norm.as_ptr() as *const u8,
                                        l.ffn_norm.len() * 4,
                                    )
                                };
                                st.upload_bytes_to_vram(lg.ffn_norm, fnm)?;
                            }
                            let (raw, mat) = match which {
                                0 => (l.attn_q, lg.q),
                                1 => (l.attn_k, lg.k),
                                2 => (l.attn_v, lg.v),
                                3 => (l.attn_output, lg.o),
                                4 => (l.ffn_gate, lg.gate),
                                5 => (l.ffn_up, lg.up),
                                _ => (l.ffn_down, lg.down),
                            };
                            let total_blks = raw.len() / 34;
                            if blk_done < total_blks {
                                let take = (total_blks - blk_done).min(self.chunk_blocks);
                                repack_q8_chunk(
                                    st,
                                    raw,
                                    mat,
                                    blk_done,
                                    take,
                                    self.raw_stage_va,
                                    self.arena_pa,
                                    self.arena_cap,
                                    self.arena_gpu_va,
                                )?;
                                blk_done += take;
                            }
                            if blk_done >= total_blks {
                                self.stage = if which < 6 {
                                    DenseStage::UploadLayer {
                                        li,
                                        which: which + 1,
                                        blk_done: 0,
                                    }
                                } else if li + 1 < self.n_layers {
                                    DenseStage::UploadLayer {
                                        li: li + 1,
                                        which: 0,
                                        blk_done: 0,
                                    }
                                } else {
                                    DenseStage::BuildGraph
                                };
                            } else {
                                self.stage = DenseStage::UploadLayer {
                                    li,
                                    which,
                                    blk_done,
                                };
                            }
                        }
                    }
                    DenseStage::BuildGraph => {
                        let llm = self.finish_graph(st)?;
                        self.built_llm = Some(llm);
                        self.stage = DenseStage::CloseWindow;
                    }
                    DenseStage::CloseWindow => {
                        if !st.step_close_weights_window()? {
                            self.waiting_card_rpc = true;
                            self.note_substep(sub_label, cpu::now_nanos().saturating_sub(sub_t0));
                            return Ok(None);
                        }
                        st.set_perf_boost(false);
                        self.boosted = false;
                        self.stage = DenseStage::Finished;
                        let mut llm = self
                            .built_llm
                            .take()
                            .ok_or_else(|| String::from("dense upload missing built_llm"))?;
                        llm.upload_ms = (cpu::now_nanos() - self.t0) / 1_000_000;
                        let vram_used_mib = st.vram_used_mib();
                        llm.vram_used_mib = vram_used_mib;
                        kprintln!(
                            "[nvgpu-llm] READY on RTX 2070 in {} ms ({} MiB VRAM used, {} MiB free, map={}ms alloc={}ms kv={}ms max_substep={}us:{})",
                            llm.upload_ms,
                            vram_used_mib,
                            st.vram_free_mib(),
                            self.map_done_ms,
                            self.alloc_done_ms,
                            self.kv_done_ms,
                            self.max_substep_us,
                            self.max_substep,
                        );
                        self.note_substep(sub_label, cpu::now_nanos().saturating_sub(sub_t0));
                        return Ok(Some(llm));
                    }
                }
                self.note_substep(sub_label, cpu::now_nanos().saturating_sub(sub_t0));
                if cpu::now_nanos() >= deadline {
                    return Ok(None);
                }
            }
        });
        match res {
            Ok(Some(llm)) => {
                self.finished = true;
                unsafe {
                    ACTIVE_LLM = Some(llm);
                }
                GPU_LLM_ACTIVE.store(true, Ordering::Release);
                Ok(UploadStep::Done(true))
            }
            Ok(None) => {
                if matches!(self.stage, DenseStage::Finished) {
                    Ok(UploadStep::Done(true))
                } else {
                    let (done, total) = self.progress();
                    Ok(UploadStep::Pending { done, total })
                }
            }
            Err(e) => Err(e),
        }
    }
}
