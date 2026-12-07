//! Bare-metal TU106M (RTX 2070) GPU inference engine for dense pure-`Q8_0` LLMs (`ZeroApp-2B`).
//!
//! Repacks GGML 34-byte `Q8_0` blocks on GPU during load into 32-byte-aligned `qs` (`[i8]`) +
//! `ds` (`[f16]`) so `matvec_q8_0_dp4a` runs 128-bit coalesced `v4.u32` loads and Turing
//! `dp4a.s32.s32` at ~97% of GDDR6 hardware bandwidth (~342 GB/s).
//!
//! Pre-builds the entire 42-layer transformer as a single hardware-chained `QMDV02_03` pipeline
//! (~550 QMDs in coherent sysmem). Each token launch patches only `tok`, `pos`, and `seq_len`,
//! writes one GPFIFO entry, rings the `NV_USERMODE` doorbell, and awaits one sysmem semaphore.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{AtomicBool, Ordering, fence};

use cranos_llm::{Model, ParallelRunner};

use crate::cpu;
use crate::kprintln;
use crate::nvgpu::flush_dma_pub;
use crate::nvgpu_exec::{self, ComputeState, QmdV203, init_cbuf0_header};
use crate::nvgpu_kernels::{self, NvKernelBlob};

const SLOT_STRIDE: usize = 768; // 256B QMDV02_03 + 512B cbuf0 (both 256-byte aligned!)

#[derive(Clone, Copy)]
struct Q8MatGpu {
    qs_va: u64,
    ds_va: u64,
}

struct NvGpuLlm {
    n_layers: usize,
    vocab_size: usize,
    max_seq_len: usize,
    upload_ms: u64,
    vram_used_mib: u64,
    // Pre-built hardware-chained QMD pipeline: CPU shadow in coherent sysmem, executed from VRAM
    // (fits inside TU106M's 4 MiB L2 cache so SM cbuf0 reads never cross PCIe).
    graph_sys_va: u64,
    graph_sys_pa: u64,
    graph_vram_va: u64,
    graph_bytes: usize,
    last_layer_down_slot: usize,
    output_norm_slot: usize,
    argmax_slot: usize,
    // Byte offsets within `graph_sys_pa` for fast per-token patching.
    tok_patch_off: usize,
    rope_pos_offs: Vec<usize>,
    attn_seq_offs: Vec<usize>,
    // Track cached tail wiring so consecutive decode tokens only update semaphore payload.
    tail_with_logits: bool,
    // Output buffers.
    logits_va: u64,
    argmax_sys_pa: u64,
}

static GPU_LLM_ACTIVE: AtomicBool = AtomicBool::new(false);
static mut ACTIVE_LLM: Option<NvGpuLlm> = None;

pub fn is_active() -> bool {
    GPU_LLM_ACTIVE.load(Ordering::Acquire) || crate::nvgpu_qwen4::is_active()
}

pub fn status_line() -> String {
    if crate::nvgpu_qwen4::is_active() {
        return crate::nvgpu_qwen4::status_line();
    }
    if let Some(m) = unsafe { (*core::ptr::addr_of!(ACTIVE_LLM)).as_ref() } {
        format!(
            "active ({}L, {}MiB VRAM, upload={}ms)",
            m.n_layers, m.vram_used_mib, m.upload_ms
        )
    } else {
        String::from("inactive")
    }
}

pub fn reset_state() {
    if crate::nvgpu_qwen4::is_active() {
        crate::nvgpu_qwen4::reset_state();
    }
}

pub fn unload_active() {
    crate::nvgpu_qwen4::unload_active();
    GPU_LLM_ACTIVE.store(false, Ordering::Release);
    let had = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_LLM)).take().is_some() };
    if had {
        let _ = nvgpu_exec::with_compute(|st| {
            st.reset_model_arena();
            Ok(())
        });
        kprintln!("[nvgpu-llm] unloaded GPU model weights and reclaimed VRAM");
    }
}

#[inline]
fn wr32_le(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
fn wr64_le(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

#[inline]
fn wr_f32_le(buf: &mut [u8], off: usize, v: f32) {
    wr32_le(buf, off, v.to_bits());
}

fn upload_f32_slice(st: &mut ComputeState, data: &[f32]) -> Result<u64, String> {
    let bytes = unsafe { core::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    let (va, _) = st.alloc_vram_mapped(bytes.len() as u64, 4096)?;
    st.flush_tlb();
    st.upload_bytes_to_vram(va, bytes)?;
    Ok(va)
}

/// Uploads a raw GGML `Q8_0` matrix into VRAM via the reusable raw staging buffer and repacks
/// it on-GPU via `repack_q8_0` into 32-byte-aligned `qs` (`[i8]`) + `ds` (`[f16]`).
fn upload_and_repack_q8(
    st: &mut ComputeState,
    raw_q8: &[u8],
    raw_stage_va: u64,
    raw_stage_blocks: usize,
) -> Result<Q8MatGpu, String> {
    if (raw_q8.len() % 34) != 0 {
        return Err(format!("invalid Q8_0 byte length {}", raw_q8.len()));
    }
    let total_blocks = raw_q8.len() / 34;
    let qs_bytes = (total_blocks as u64) * 32;
    let ds_bytes = (total_blocks as u64) * 2;
    let (qs_va, _) = st.alloc_vram_mapped(qs_bytes, if qs_bytes >= (2 << 20) { 2 << 20 } else { 4096 })?;
    let (ds_va, _) = st.alloc_vram_mapped(ds_bytes, 4096)?;
    st.flush_tlb();

    let mut blk_done = 0usize;
    let repack_prog = st.kernels.repack_q8_0;
    while blk_done < total_blocks {
        let take_blks = (total_blocks - blk_done).min(raw_stage_blocks);
        let byte_start = blk_done * 34;
        let byte_len = take_blks * 34;
        st.upload_bytes_to_vram(raw_stage_va, &raw_q8[byte_start..byte_start + byte_len])?;

        let mut p = [0u8; 28];
        wr64_le(&mut p, 0, raw_stage_va);
        wr64_le(&mut p, 8, qs_va + (blk_done as u64) * 32);
        wr64_le(&mut p, 16, ds_va + (blk_done as u64) * 2);
        wr32_le(&mut p, 24, take_blks as u32);
        st.launch_single_sync(
            &nvgpu_kernels::K_REPACK_Q8_0,
            repack_prog,
            (take_blks as u32).div_ceil(128),
            128,
            &p,
        )?;
        blk_done += take_blks;
    }
    Ok(Q8MatGpu { qs_va, ds_va })
}

struct GraphBuilder {
    base_va: u64,
    base_pa: u64,
    count: usize,
    cap: usize,
}

impl GraphBuilder {
    fn push(
        &mut self,
        kern: &NvKernelBlob,
        prog_va: u64,
        grid_x: u32,
        block_x: u32,
        params: &[u8],
    ) -> usize {
        let idx = self.count;
        assert!(idx < self.cap, "QMD graph capacity exceeded");
        self.count += 1;

        let slot_off = idx * SLOT_STRIDE;
        let qmd_va = self.base_va + slot_off as u64;
        let cbuf_va = qmd_va + 256;
        let mut cbuf = [0u8; 512];
        init_cbuf0_header(&mut cbuf, grid_x, block_x);
        let poff = kern.param_off as usize;
        cbuf[poff..poff + params.len()].copy_from_slice(params);

        let qmd = QmdV203::build_kernel(kern, prog_va, cbuf_va, grid_x, block_x);
        let slot_pa = self.base_pa + slot_off as u64;
        unsafe {
            core::ptr::copy_nonoverlapping(qmd.bytes.as_ptr(), slot_pa as *mut u8, 256);
            core::ptr::copy_nonoverlapping(cbuf.as_ptr(), (slot_pa + 256) as *mut u8, 512);
        }

        // Chain previous QMD onto this one.
        if idx > 0 {
            let prev_pa = self.base_pa + ((idx - 1) * SLOT_STRIDE) as u64;
            let mut prev = QmdV203::zeroed();
            unsafe {
                core::ptr::copy_nonoverlapping(prev_pa as *const u8, prev.bytes.as_mut_ptr(), 256);
            }
            prev.set_dependent(qmd_va);
            unsafe {
                core::ptr::copy_nonoverlapping(prev.bytes.as_ptr(), prev_pa as *mut u8, 256);
            }
        }
        idx
    }

    fn param_byte_off(&self, slot: usize, param_rel_off: usize) -> usize {
        slot * SLOT_STRIDE + 256 + 0x160 + param_rel_off
    }
}

/// Uploads and compiles the hardware-chained QMD graph for a pure-`Q8_0` dense model.
pub fn try_load_model(model: &Model<'_>) -> Result<bool, String> {
    unload_active();
    if !nvgpu_exec::is_compute_ready() {
        return Ok(false);
    }
    if let Some(q4) = model.qwen4exp() {
        return crate::nvgpu_qwen4::try_load(q4);
    }
    let Some(view) = model.dense_q8_view() else {
        kprintln!(
            "[nvgpu-llm] '{}' ({}) is not pure-Q8_0 head_dim=128; staying on CPU",
            model.config.name,
            model.config.arch
        );
        return Ok(false);
    };

    let c = &model.config;
    let dim = c.embed_dim;
    let ffn = c.ffn_dim;
    let nh = c.n_heads;
    let nkvh = c.n_kv_heads;
    let hd = c.head_dim;
    let kv_dim = nkvh * hd;
    let vocab = c.vocab_size;
    let max_seq = c.max_seq_len;
    let n_layers = view.layers.len();
    let nb_dim = (dim / 32) as u32;
    let nb_ffn = (ffn / 32) as u32;

    let t0 = cpu::now_nanos();
    let llm = nvgpu_exec::with_compute(|st| {
        st.reset_model_arena();
        let est_mib = (c.total_weight_bytes >> 20) + 192;
        if est_mib > st.vram_free_mib() {
            return Err(format!(
                "model needs ~{} MiB VRAM, only {} MiB free",
                est_mib,
                st.vram_free_mib()
            ));
        }
        kprintln!(
            "[nvgpu-llm] uploading '{}' ({}L dim={} ffn={} heads={}/{} vocab={} ctx={}) to RTX 2070 GDDR6...",
            c.name, n_layers, dim, ffn, nh, nkvh, vocab, max_seq
        );

        // 16 MiB reusable raw Q8_0 VRAM staging buffer for GPU-side repacking.
        let stage_blocks = (st.stage_bytes) / 34;
        let (raw_stage_va, _) = st.alloc_vram_mapped((stage_blocks * 34) as u64, 2 << 20)?;

        // Upload embeddings, output norm, lm_head, and RoPE tables.
        let tok_embd = upload_and_repack_q8(st, view.token_embd, raw_stage_va, stage_blocks)?;
        let out_norm_va = upload_f32_slice(st, view.output_norm)?;
        let lm_head = upload_and_repack_q8(st, view.output, raw_stage_va, stage_blocks)?;
        let rope_cos_va = upload_f32_slice(st, view.rope_cos)?;
        let rope_sin_va = upload_f32_slice(st, view.rope_sin)?;

        // Upload F32 norms + repacked Q8_0 weights for all layers.
        struct LayerGpu {
            attn_norm: u64,
            q: Q8MatGpu,
            k: Q8MatGpu,
            v: Q8MatGpu,
            o: Q8MatGpu,
            ffn_norm: u64,
            gate: Q8MatGpu,
            up: Q8MatGpu,
            down: Q8MatGpu,
            kc: u64,
            vc: u64,
        }
        let kv_layer_bytes = (max_seq * kv_dim * 2) as u64;
        let mut layers_gpu = Vec::with_capacity(n_layers);
        for (li, l) in view.layers.iter().enumerate() {
            let attn_norm = upload_f32_slice(st, l.attn_norm)?;
            let q = upload_and_repack_q8(st, l.attn_q, raw_stage_va, stage_blocks)?;
            let k = upload_and_repack_q8(st, l.attn_k, raw_stage_va, stage_blocks)?;
            let v = upload_and_repack_q8(st, l.attn_v, raw_stage_va, stage_blocks)?;
            let o = upload_and_repack_q8(st, l.attn_output, raw_stage_va, stage_blocks)?;
            let ffn_norm = upload_f32_slice(st, l.ffn_norm)?;
            let gate = upload_and_repack_q8(st, l.ffn_gate, raw_stage_va, stage_blocks)?;
            let up = upload_and_repack_q8(st, l.ffn_up, raw_stage_va, stage_blocks)?;
            let down = upload_and_repack_q8(st, l.ffn_down, raw_stage_va, stage_blocks)?;
            let (kc, _) = st.alloc_vram_zeroed_mapped(kv_layer_bytes, 4096)?;
            let (vc, _) = st.alloc_vram_zeroed_mapped(kv_layer_bytes, 4096)?;
            layers_gpu.push(LayerGpu {
                attn_norm, q, k, v, o, ffn_norm, gate, up, down, kc, vc,
            });
            if (li + 1) % 14 == 0 {
                crate::fb::pump_live_mid_inference();
            }
        }

        // Activation scratch buffers in VRAM.
        let (x_va, _) = st.alloc_vram_mapped((dim * 4) as u64, 4096)?;
        let (q_va, _) = st.alloc_vram_mapped((nh * hd * 4) as u64, 4096)?;
        let (k_va, _) = st.alloc_vram_mapped((kv_dim * 4) as u64, 4096)?;
        let (v_va, _) = st.alloc_vram_mapped((kv_dim * 4) as u64, 4096)?;
        let (aout_va, _) = st.alloc_vram_mapped((nh * hd * 4) as u64, 4096)?;
        let (gate_va, _) = st.alloc_vram_mapped((ffn * 4) as u64, 4096)?;
        let (up_va, _) = st.alloc_vram_mapped((ffn * 4) as u64, 4096)?;
        let max_act = dim.max(ffn);
        let (act_qs_va, _) = st.alloc_vram_mapped(max_act as u64, 4096)?;
        let (act_ds_va, _) = st.alloc_vram_mapped(((max_act / 32) * 4) as u64, 4096)?;
        let (logits_va, _) = st.alloc_vram_mapped((vocab * 4) as u64, 4096)?;
        let (argmax_sys_va, argmax_sys_pa) = st.alloc_sysmem_mapped(4096, 4096)?;

        // Pre-build complete hardware-chained QMD pipeline: 1 + 13*n_layers + 3 slots.
        // Build into coherent sysmem shadow with internal VAs targeting `graph_vram_va` so all
        // QMD/cbuf0 fetches stay inside GDDR6/L2 instead of crossing PCIe Gen3.
        let total_slots = 1 + n_layers * 13 + 3;
        let graph_bytes = total_slots * SLOT_STRIDE;
        let (graph_sys_va, graph_sys_pa) = st.alloc_sysmem_mapped(graph_bytes as u64, 4096)?;
        let (graph_vram_va, _) = st.alloc_vram_mapped(graph_bytes as u64, 4096)?;
        st.flush_tlb();

        let ks = st.kernels;
        let mut gb = GraphBuilder {
            base_va: graph_vram_va,
            base_pa: graph_sys_pa,
            count: 0,
            cap: total_slots,
        };

        // Slot 0: embed_q8_0_f32
        let mut ep = [0u8; 32];
        wr64_le(&mut ep, 0, tok_embd.qs_va);
        wr64_le(&mut ep, 8, tok_embd.ds_va);
        wr64_le(&mut ep, 16, x_va);
        wr32_le(&mut ep, 24, 0); // patched per token
        wr32_le(&mut ep, 28, dim as u32);
        let emb_slot = gb.push(
            &nvgpu_kernels::K_EMBED_Q8_0_F32,
            ks.embed_q8_0_f32,
            (dim as u32).div_ceil(128),
            128,
            &ep,
        );
        let tok_patch_off = gb.param_byte_off(emb_slot, 24);

        let mut rope_pos_offs = Vec::with_capacity(n_layers);
        let mut attn_seq_offs = Vec::with_capacity(n_layers);
        let mut last_layer_down_slot = 0usize;

        let attn_scale = 1.0f32 / (128.0f32).sqrt_approx();
        let rope_pairs = ((nh + nkvh) * (hd / 2)) as u32;
        let rope_neox = if c.rope_neox { 1u32 } else { 0u32 };

        let push_mv = |gb: &mut GraphBuilder, m: Q8MatGpu, out_va: u64, rows: usize, nb: u32, add_res: u32| -> usize {
            let mut mp = [0u8; 52];
            wr64_le(&mut mp, 0, m.qs_va);
            wr64_le(&mut mp, 8, m.ds_va);
            wr64_le(&mut mp, 16, act_qs_va);
            wr64_le(&mut mp, 24, act_ds_va);
            wr64_le(&mut mp, 32, out_va);
            wr32_le(&mut mp, 40, rows as u32);
            wr32_le(&mut mp, 44, nb);
            wr32_le(&mut mp, 48, add_res);
            gb.push(
                &nvgpu_kernels::K_MATVEC_Q8_0_DP4A,
                ks.matvec_q8_0_dp4a,
                (rows as u32).div_ceil(4),
                128,
                &mp,
            )
        };

        for lg in &layers_gpu {
            // 1. rms_norm_quant_q8_0 (attn_norm)
            let mut rp = [0u8; 40];
            wr64_le(&mut rp, 0, x_va);
            wr64_le(&mut rp, 8, lg.attn_norm);
            wr64_le(&mut rp, 16, act_qs_va);
            wr64_le(&mut rp, 24, act_ds_va);
            wr32_le(&mut rp, 32, dim as u32);
            wr_f32_le(&mut rp, 36, c.rms_norm_eps);
            gb.push(&nvgpu_kernels::K_RMS_NORM_QUANT_Q8_0, ks.rms_norm_quant_q8_0, 1, 256, &rp);

            // 2-4. Q, K, V matvecs
            push_mv(&mut gb, lg.q, q_va, nh * hd, nb_dim, 0);
            push_mv(&mut gb, lg.k, k_va, kv_dim, nb_dim, 0);
            push_mv(&mut gb, lg.v, v_va, kv_dim, nb_dim, 0);

            // 5. rope_kv_store_f16
            let mut kp = [0u8; 76];
            wr64_le(&mut kp, 0, q_va);
            wr64_le(&mut kp, 8, k_va);
            wr64_le(&mut kp, 16, v_va);
            wr64_le(&mut kp, 24, lg.kc);
            wr64_le(&mut kp, 32, lg.vc);
            wr64_le(&mut kp, 40, rope_cos_va);
            wr64_le(&mut kp, 48, rope_sin_va);
            wr32_le(&mut kp, 56, nh as u32);
            wr32_le(&mut kp, 60, nkvh as u32);
            wr32_le(&mut kp, 64, hd as u32);
            wr32_le(&mut kp, 68, 0); // pos patched per token
            wr32_le(&mut kp, 72, rope_neox);
            let rs = gb.push(
                &nvgpu_kernels::K_ROPE_KV_STORE_F16,
                ks.rope_kv_store_f16,
                rope_pairs.div_ceil(128),
                128,
                &kp,
            );
            rope_pos_offs.push(gb.param_byte_off(rs, 68));

            // 6. gqa_attn_f16_hd128
            let mut ap = [0u8; 48];
            wr64_le(&mut ap, 0, q_va);
            wr64_le(&mut ap, 8, lg.kc);
            wr64_le(&mut ap, 16, lg.vc);
            wr64_le(&mut ap, 24, aout_va);
            wr32_le(&mut ap, 32, (nh / nkvh) as u32);
            wr32_le(&mut ap, 36, kv_dim as u32);
            wr32_le(&mut ap, 40, 1); // seq_len patched per token
            wr_f32_le(&mut ap, 44, attn_scale);
            let aslot = gb.push(
                &nvgpu_kernels::K_GQA_ATTN_F16_HD128,
                ks.gqa_attn_f16_hd128,
                nh as u32,
                128,
                &ap,
            );
            attn_seq_offs.push(gb.param_byte_off(aslot, 40));

            // 7. quant_f32_to_q8_0(attn_out)
            let mut qp = [0u8; 28];
            wr64_le(&mut qp, 0, aout_va);
            wr64_le(&mut qp, 8, act_qs_va);
            wr64_le(&mut qp, 16, act_ds_va);
            wr32_le(&mut qp, 24, ((nh * hd) / 32) as u32);
            gb.push(
                &nvgpu_kernels::K_QUANT_F32_TO_Q8_0,
                ks.quant_f32_to_q8_0,
                (((nh * hd) / 32) as u32).div_ceil(4),
                128,
                &qp,
            );

            // 8. attn_output matvec + residual add into x
            push_mv(&mut gb, lg.o, x_va, dim, ((nh * hd) / 32) as u32, 1);

            // 9. rms_norm_quant_q8_0 (ffn_norm)
            wr64_le(&mut rp, 8, lg.ffn_norm);
            gb.push(&nvgpu_kernels::K_RMS_NORM_QUANT_Q8_0, ks.rms_norm_quant_q8_0, 1, 256, &rp);

            // 10-11. gate & up matvecs
            push_mv(&mut gb, lg.gate, gate_va, ffn, nb_dim, 0);
            push_mv(&mut gb, lg.up, up_va, ffn, nb_dim, 0);

            // 12. fused swiglu_quant_q8_0
            let mut sp = [0u8; 36];
            wr64_le(&mut sp, 0, gate_va);
            wr64_le(&mut sp, 8, up_va);
            wr64_le(&mut sp, 16, act_qs_va);
            wr64_le(&mut sp, 24, act_ds_va);
            wr32_le(&mut sp, 32, nb_ffn);
            gb.push(
                &nvgpu_kernels::K_SWIGLU_QUANT_Q8_0,
                ks.swiglu_quant_q8_0,
                nb_ffn.div_ceil(4),
                128,
                &sp,
            );

            // 13. ffn_down matvec + residual add into x
            last_layer_down_slot = push_mv(&mut gb, lg.down, x_va, dim, nb_ffn, 1);
        }

        // Tail: output_norm -> lm_head -> argmax_f32 (skipped during non-final prefill tokens!)
        let mut onp = [0u8; 40];
        wr64_le(&mut onp, 0, x_va);
        wr64_le(&mut onp, 8, out_norm_va);
        wr64_le(&mut onp, 16, act_qs_va);
        wr64_le(&mut onp, 24, act_ds_va);
        wr32_le(&mut onp, 32, dim as u32);
        wr_f32_le(&mut onp, 36, c.rms_norm_eps);
        let output_norm_slot = gb.push(
            &nvgpu_kernels::K_RMS_NORM_QUANT_Q8_0,
            ks.rms_norm_quant_q8_0,
            1,
            256,
            &onp,
        );
        push_mv(&mut gb, lm_head, logits_va, vocab, nb_dim, 0);

        let mut amp = [0u8; 20];
        wr64_le(&mut amp, 0, logits_va);
        wr64_le(&mut amp, 8, argmax_sys_va);
        wr32_le(&mut amp, 16, vocab as u32);
        let argmax_slot = gb.push(&nvgpu_kernels::K_ARGMAX_F32, ks.argmax_f32, 1, 256, &amp);

        flush_dma_pub(graph_sys_pa, graph_bytes);
        st.dma_copy_sync(graph_vram_va, graph_sys_va, graph_bytes)?;
        let upload_ms = (cpu::now_nanos() - t0) / 1_000_000;
        let vram_used_mib = st.vram_used_mib();
        kprintln!(
            "[nvgpu-llm] READY on RTX 2070 in {} ms ({} QMDs chained in VRAM, {} MiB VRAM used, {} MiB free)",
            upload_ms,
            gb.count,
            vram_used_mib,
            st.vram_free_mib()
        );

        Ok(NvGpuLlm {
            n_layers,
            vocab_size: vocab,
            max_seq_len: max_seq,
            upload_ms,
            vram_used_mib,
            graph_sys_va,
            graph_sys_pa,
            graph_vram_va,
            graph_bytes,
            last_layer_down_slot,
            output_norm_slot,
            argmax_slot,
            tok_patch_off,
            rope_pos_offs,
            attn_seq_offs,
            tail_with_logits: true,
            logits_va,
            argmax_sys_pa,
        })
    })?;

    unsafe {
        ACTIVE_LLM = Some(llm);
    }
    GPU_LLM_ACTIVE.store(true, Ordering::Release);
    Ok(true)
}

trait SqrtApprox {
    fn sqrt_approx(self) -> f32;
}

impl SqrtApprox for f32 {
    fn sqrt_approx(self) -> f32 {
        // Exact IEEE sqrt for head_dim=128 without libm.
        let mut x = self * 0.5;
        for _ in 0..8 {
            x = 0.5 * (x + self / x);
        }
        x
    }
}

/// Runs one forward token at `pos` on the bare-metal RTX 2070 via a single chained QMD submit.
///
/// - When `compute_logits == false`: stops right after the final transformer layer (`ffn_down`).
/// - When `compute_logits == true` and `out_logits` is `None`: returns `Some(argmax_token)` with
///   zero 510 KiB logits DMA readback.
/// - When `compute_logits == true` and `out_logits` is `Some(buf)`: also DMAs full `f32` logits
///   into `buf` for temperature / top-p / repeat-penalty sampling.
pub fn forward_token(
    model: &Model<'_>,
    token: u32,
    pos: usize,
    compute_logits: bool,
    out_logits: Option<&mut [f32]>,
    runner: &dyn ParallelRunner,
) -> Result<Option<u32>, String> {
    if crate::nvgpu_qwen4::is_active()
        && let Some(q4) = model.qwen4exp()
    {
        return crate::nvgpu_qwen4::forward_token(q4, token, pos, compute_logits, out_logits, runner);
    }
    let llm = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_LLM)).as_mut() }
        .ok_or_else(|| String::from("GPU LLM not loaded"))?;
    if pos >= llm.max_seq_len {
        return Err(String::from("GPU KV cache context limit reached"));
    }
    let tok = token.min((llm.vocab_size - 1) as u32);
    let pos_u32 = pos as u32;
    let seq_u32 = (pos + 1) as u32;

    // Patch only `tok`, `pos` (x42), and `seq_len` (x42) in the sysmem shadow, then DMA the 412 KiB
    // QMD pipeline into VRAM/L2 (~32 us at 13 GB/s) before triggering the hardware chain.
    unsafe {
        write_volatile((llm.graph_sys_pa + llm.tok_patch_off as u64) as *mut u32, tok);
    }
    flush_dma_pub(llm.graph_sys_pa + llm.tok_patch_off as u64, 4);
    for &off in &llm.rope_pos_offs {
        unsafe {
            write_volatile((llm.graph_sys_pa + off as u64) as *mut u32, pos_u32);
        }
        flush_dma_pub(llm.graph_sys_pa + off as u64, 4);
    }
    for &off in &llm.attn_seq_offs {
        unsafe {
            write_volatile((llm.graph_sys_pa + off as u64) as *mut u32, seq_u32);
        }
        flush_dma_pub(llm.graph_sys_pa + off as u64, 4);
    }

    nvgpu_exec::with_compute(|st| {
        let (sem_va, target) = st.next_compute_sem();
        let down_pa = llm.graph_sys_pa + (llm.last_layer_down_slot * SLOT_STRIDE) as u64;
        let argmax_pa = llm.graph_sys_pa + (llm.argmax_slot * SLOT_STRIDE) as u64;
        let out_norm_va = llm.graph_vram_va + (llm.output_norm_slot * SLOT_STRIDE) as u64;

        fn patch_qmd(pa: u64, f: impl FnOnce(&mut QmdV203)) {
            let mut q = QmdV203::zeroed();
            unsafe {
                core::ptr::copy_nonoverlapping(pa as *const u8, q.bytes.as_mut_ptr(), 256);
            }
            f(&mut q);
            unsafe {
                core::ptr::copy_nonoverlapping(q.bytes.as_ptr(), pa as *mut u8, 256);
            }
            flush_dma_pub(pa, 256);
        }

        if compute_logits {
            if !llm.tail_with_logits {
                patch_qmd(down_pa, |q| {
                    q.clear_release0();
                    q.set_dependent(out_norm_va);
                });
                llm.tail_with_logits = true;
            }
            patch_qmd(argmax_pa, |q| {
                q.set_release0(sem_va, target);
            });
        } else {
            if llm.tail_with_logits {
                llm.tail_with_logits = false;
            }
            patch_qmd(down_pa, |q| {
                q.clear_dependent();
                q.set_release0(sem_va, target);
            });
        }

        st.dma_copy_sync(llm.graph_vram_va, llm.graph_sys_va, llm.graph_bytes)?;
        st.submit_qmd_chain_sync(llm.graph_vram_va, target, 4000, "llm_token")?;

        if !compute_logits {
            return Ok(None);
        }

        fence(Ordering::Acquire);
        let greedy = unsafe { read_volatile(llm.argmax_sys_pa as *const u32) };
        if let Some(dst) = out_logits {
            let n = dst.len().min(llm.vocab_size);
            let dst_bytes =
                unsafe { core::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, n * 4) };
            st.download_bytes_from_vram(llm.logits_va, dst_bytes)?;
        }
        Ok(Some(greedy))
    })
}
