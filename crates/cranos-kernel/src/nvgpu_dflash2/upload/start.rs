use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_llm::{DFlash2Model, GgufFile, Qwen4ExpModel};
use cranos_runtime::kernel_fs_xhci_wgpu_dflash_pass2_hotpath::{
    DFLASH_MAX_LAYERS, DFLASH_TARGET_TAPS,
};

use crate::cpu;
use crate::kprintln;
use crate::nvgpu_exec::ComputeState;
use crate::nvgpu_qwen4::{DenseMat, DenseMmKernels, SLOT_STRIDE, dense_aligned, f32_aligned};
use crate::nvgpu_qwen4_b_kernels as qkb;
use crate::nvgpu_qwen4_v2_kernels as qk2;

use super::super::disk_loader::cached_drafter;
use super::super::types::{DfKernels, MAX_BLOCK, as_q4};
use super::job::DFlash2UploadJob;

impl DFlash2UploadJob {
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    pub(crate) fn start(
        st: &mut ComputeState,
        target: &Qwen4ExpModel<'_>,
        lm_head: DenseMat,
        logits_va: u64,
        max_seq_len: usize,
        df_q4: bool,
        quant_q8: u64,
        mm: DenseMmKernels,
        rmsnorm_q_b: u64,
        swiglu_ilv_q: u64,
    ) -> Option<Box<Self>> {
        let (bytes, filename) = cached_drafter()?;
        let gguf = match GgufFile::parse(bytes) {
            Ok(g) => g,
            Err(e) => {
                kprintln!("[nvgpu-dflash2] GGUF parse failed: {}", e);
                return None;
            }
        };
        let dm = match DFlash2Model::from_gguf(&gguf) {
            Ok(m) => m,
            Err(e) => {
                kprintln!("[nvgpu-dflash2] model parse failed: {}", e);
                return None;
            }
        };
        let c = &dm.config;
        if c.embed_dim != target.config.embed_dim
            || c.embed_dim != 2048
            || c.n_heads != 16
            || c.n_kv_heads != 2
            || c.head_dim != 128
            || c.rope_dim != 128
            || c.conv_kernel != 2
            || c.conv_group != 16
            || c.selector_top_k != 16
            || c.block_size < 2
            || c.block_size > MAX_BLOCK
            || c.n_layers > DFLASH_MAX_LAYERS
            || c.target_layers.len() != DFLASH_TARGET_TAPS
            || c.vocab_size != target.config.vocab_size
        {
            kprintln!(
                "[nvgpu-dflash2] incompatible dims in '{}' (dim={}, heads={}/{}, hd={}, bs={}, taps={})",
                filename,
                c.embed_dim,
                c.n_heads,
                c.n_kv_heads,
                c.head_dim,
                c.block_size,
                c.target_layers.len()
            );
            return None;
        }
        let win_cap = c.sliding_window.max(64);
        let rope_half = c.rope_dim / 2;
        let rope_elems = max_seq_len * rope_half;
        let mut w_bytes: u64 = f32_aligned(rope_elems) * 2
            + dense_aligned(as_q4(dm.fc), df_q4)
            + f32_aligned(dm.enc_output_norm.len())
            + f32_aligned(dm.output_norm.len())
            + dense_aligned(as_q4(dm.selector_hidden), false);
        for l in &dm.layers {
            w_bytes += f32_aligned(l.attn_norm.len())
                + f32_aligned(l.attn_conv_base.len())
                + dense_aligned(as_q4(l.attn_conv_proj), false)
                + dense_aligned(as_q4(l.wq), df_q4)
                + dense_aligned(as_q4(l.wk), df_q4)
                + dense_aligned(as_q4(l.wv), df_q4)
                + dense_aligned(as_q4(l.wo), df_q4)
                + f32_aligned(l.q_norm.len())
                + f32_aligned(l.k_norm.len())
                + f32_aligned(l.ffn_norm.len())
                + f32_aligned(l.ffn_conv_base.len())
                + dense_aligned(as_q4(l.ffn_conv_proj), false)
                + dense_aligned(as_q4(l.ffn_gate), df_q4)
                + dense_aligned(as_q4(l.ffn_up), df_q4)
                + dense_aligned(as_q4(l.ffn_down), df_q4);
        }
        w_bytes += 1 << 20;

        let kv_layer_bytes = (win_cap * c.n_kv_heads * c.head_dim * 2) as u64;
        let kv_total = (c.n_layers as u64) * 2 * kv_layer_bytes;
        let need_mib = ((w_bytes + kv_total + (4 << 20)) >> 20) + 64;
        if st.vram_free_mib() < need_mib {
            kprintln!(
                "[nvgpu-dflash2] skipped: needs {} MiB headroom, {} MiB free",
                need_mib,
                st.vram_free_mib()
            );
            return None;
        }

        let t0 = cpu::now_nanos();
        let before_mib = st.vram_used_mib();
        let k = (|| -> Result<DfKernels, String> {
            Ok(DfKernels {
                quant_q8,
                mm,
                rmsnorm_q_b,
                swiglu_ilv_q,
                conv: st.upload_kernel_blob(&qk2::K_Q4_DFLASH2_CONV)?,
                qk_rope_kv: st.upload_kernel_blob(&qkb::K_Q4_DFLASH2_QK_NORM_ROPE_KV)?,
                attn_f16: st.upload_kernel_blob(&qk2::K_Q4_DFLASH2_ATTN_F16)?,
                topk1: st.upload_kernel_blob(&qk2::K_Q4_TOPK16_STAGE1)?,
                topk2: st.upload_kernel_blob(&qk2::K_Q4_TOPK16_STAGE2)?,
            })
        })();
        let k = match k {
            Ok(k) => k,
            Err(e) => {
                kprintln!("[nvgpu-dflash2] kernel upload skipped: {}", e);
                return None;
            }
        };
        let n_layers = c.n_layers;
        let graph_cap = MAX_BLOCK * ((4 + 2 * n_layers) + (8 + 15 * n_layers));
        let graph_bytes = graph_cap * SLOT_STRIDE;
        let scr_bytes = (2 << 20).max(((1 << 20) + graph_bytes as u64 + 0x1F_FFFF) & !0x1F_FFFF);
        let zero_dm = DenseMat {
            qs: 0,
            ds: 0,
            is_q4: false,
        };
        Some(Box::new(Self {
            filename,
            model: Some(dm),
            df_q4,
            t0,
            before_mib,
            max_seq_len,
            win_cap,
            w_bytes,
            kv_layer_bytes,
            kv_total,
            scr_bytes,
            graph_bytes,
            kv_slab_va: 0,
            w_slab: None,
            scr: None,
            graph_sys: None,
            sys: None,
            k,
            lm_head,
            logits_va,
            cos_va: 0,
            sin_va: 0,
            fc: zero_dm,
            enc_output_norm: 0,
            output_norm: 0,
            selector_hidden: zero_dm,
            layers: Vec::with_capacity(n_layers),
            alloc_step: 0,
            alloc_waiting: false,
            next_layer: 0,
            kv_zero_off: 0,
            base_uploaded: false,
        }))
    }
}
