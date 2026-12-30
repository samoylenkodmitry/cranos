use alloc::boxed::Box;
use alloc::string::String;

use cranos_runtime::kernel_llm_loader_audio_idt_hotpath::append_vram_shortfall_err_into;
use cranos_runtime::vram_layout::{KvCacheSizingRequest, plan_remainder_kv_cache};

use crate::nvgpu_exec::ComputeState;
use crate::{cpu, kprintln};

use super::super::NvGpuLlm;
use super::super::repack::align256;
use super::super::upload::{DenseStage, DenseUploadJob, REPACK_CHUNK_MAX_BYTES};

impl DenseUploadJob {
    pub(super) fn step_reset_arena(&mut self, st: &mut ComputeState) -> Result<bool, String> {
        if !st.step_reset_model_arena(true)? {
            self.waiting_card_rpc = true;
            return Ok(false);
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
                    ((self.w_bytes + self.kv_total_bytes as u64 + self.act_bytes) >> 20) + 32;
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
        self.kv_total_bytes = ((self.n_layers as u64) * 2 * self.kv_layer_bytes) as usize;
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
        self.chunk_blocks = (st.stage_bytes.min(REPACK_CHUNK_MAX_BYTES) / 34).max(1);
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
        Ok(true)
    }

    pub(super) fn step_close_window(
        &mut self,
        st: &mut ComputeState,
    ) -> Result<Option<Box<NvGpuLlm>>, String> {
        if !st.step_close_weights_window()? {
            self.waiting_card_rpc = true;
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
        Ok(Some(llm))
    }
}
