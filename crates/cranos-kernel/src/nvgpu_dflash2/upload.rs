use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_llm::math::build_rope_tables_recurrence;
use cranos_llm::{DFlash2Model, GgufFile, Qwen4ExpModel};
use cranos_runtime::kernel_fs_xhci_wgpu_dflash_pass2_hotpath::{
    DFLASH_MAX_LAYERS, DFLASH_TARGET_TAPS,
};

use crate::cpu;
use crate::kprintln;
use crate::nvgpu_card::GpuSysBuf;
use crate::nvgpu_exec::ComputeState;
use crate::nvgpu_qwen4::{
    DenseMat, DenseMmKernels, SLOT_STRIDE, UploadStage, VramSlab, dense_aligned, f32_aligned,
    upload_dense_group, upload_dense_mat, upload_f32,
};
use crate::nvgpu_qwen4_b_kernels as qkb;
use crate::nvgpu_qwen4_v2_kernels as qk2;

use super::disk_loader::cached_drafter;
use super::types::{DfKernels, DfLayerGpu, MAX_BLOCK, NvGpuDFlash2, as_q4};

pub(crate) struct DFlash2UploadJob {
    pub(super) filename: String,
    pub(super) model: Option<DFlash2Model<'static>>,
    df_q4: bool,
    pub(super) t0: u64,
    pub(super) before_mib: u64,
    max_seq_len: usize,
    pub(super) win_cap: usize,
    w_bytes: u64,
    kv_layer_bytes: u64,
    pub(super) kv_total: u64,
    scr_bytes: u64,
    graph_bytes: usize,
    pub(super) kv_slab_va: u64,
    w_slab: Option<VramSlab>,
    pub(super) scr: Option<VramSlab>,
    pub(super) graph_sys: Option<GpuSysBuf>,
    pub(super) sys: Option<GpuSysBuf>,
    pub(super) k: DfKernels,
    pub(super) lm_head: DenseMat,
    pub(super) logits_va: u64,
    pub(super) cos_va: u64,
    pub(super) sin_va: u64,
    pub(super) fc: DenseMat,
    pub(super) enc_output_norm: u64,
    pub(super) output_norm: u64,
    pub(super) selector_hidden: DenseMat,
    pub(super) layers: Vec<DfLayerGpu>,
    alloc_step: u8,
    alloc_waiting: bool,
    next_layer: usize,
    kv_zero_off: usize,
    base_uploaded: bool,
}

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

    pub(crate) fn is_waiting_card_rpc(&self) -> bool {
        self.alloc_waiting
    }

    #[inline(never)]
    pub(crate) fn step(
        &mut self,
        st: &mut ComputeState,
        target: &Qwen4ExpModel<'_>,
        stg: &mut UploadStage,
        budget_ns: u64,
    ) -> Option<Result<Box<NvGpuDFlash2>, String>> {
        let deadline = cpu::now_nanos().saturating_add(budget_ns.max(500_000));
        while self.alloc_step < 5 {
            match self.alloc_step {
                0 => {
                    let sz = (self.w_bytes + (2 << 20) - 1) & !((2 << 20) - 1);
                    match st.step_vram_slab(&mut self.alloc_waiting, sz, 2 << 20) {
                        Ok(Some((va, _))) => self.w_slab = Some(VramSlab::from_base(va, sz)),
                        Ok(None) => return None,
                        Err(e) => return Some(Err(e)),
                    }
                }
                1 => match st.step_vram_slab(&mut self.alloc_waiting, self.kv_total, 2 << 20) {
                    Ok(Some((va, _))) => self.kv_slab_va = va,
                    Ok(None) => return None,
                    Err(e) => return Some(Err(e)),
                },
                2 => {
                    let sz = (self.scr_bytes + (2 << 20) - 1) & !((2 << 20) - 1);
                    match st.step_vram_slab(&mut self.alloc_waiting, sz, 2 << 20) {
                        Ok(Some((va, _))) => self.scr = Some(VramSlab::from_base(va, sz)),
                        Ok(None) => return None,
                        Err(e) => return Some(Err(e)),
                    }
                }
                3 => {
                    match st.step_sys_buf(&mut self.alloc_waiting, self.graph_bytes as u64, 4096) {
                        Ok(Some(buf)) => self.graph_sys = Some(buf),
                        Ok(None) => return None,
                        Err(e) => return Some(Err(e)),
                    }
                }
                _ => match st.step_sys_buf(&mut self.alloc_waiting, 81920, 4096) {
                    Ok(Some(buf)) => {
                        self.sys = Some(buf);
                        st.flush_tlb();
                    }
                    Ok(None) => return None,
                    Err(e) => return Some(Err(e)),
                },
            }
            self.alloc_step += 1;
            if cpu::now_nanos() >= deadline {
                return None;
            }
        }
        if self.kv_zero_off < self.kv_total as usize {
            while self.kv_zero_off < self.kv_total as usize && cpu::now_nanos() < deadline {
                let take = (self.kv_total as usize - self.kv_zero_off).min(8 << 20);
                if let Err(e) = st.zero_vram_range(self.kv_slab_va + self.kv_zero_off as u64, take)
                {
                    return Some(Err(e));
                }
                self.kv_zero_off += take;
            }
            return None;
        }
        if !self.base_uploaded {
            let model = self.model.as_ref().expect("dflash2 model missing");
            let w_slab = self.w_slab.as_mut().expect("dflash2 w_slab missing");
            let c = &model.config;
            let rope_half = c.rope_dim / 2;
            let rope_elems = self.max_seq_len * rope_half;
            let mut rope_tbl = vec![0.0f32; rope_elems * 2];
            let (cos_tbl, sin_tbl) = rope_tbl.split_at_mut(rope_elems);
            build_rope_tables_recurrence(
                cos_tbl,
                sin_tbl,
                self.max_seq_len,
                c.rope_dim,
                c.rope_base,
            );
            let res: Result<(), String> = (|| {
                self.cos_va = upload_f32(st, w_slab, cos_tbl)?;
                self.sin_va = upload_f32(st, w_slab, sin_tbl)?;
                self.fc = upload_dense_mat(st, w_slab, as_q4(model.fc), self.df_q4, stg)?;
                self.enc_output_norm = upload_f32(st, w_slab, model.enc_output_norm)?;
                self.output_norm = upload_f32(st, w_slab, model.output_norm)?;
                self.selector_hidden =
                    upload_dense_mat(st, w_slab, as_q4(model.selector_hidden), false, stg)?;
                Ok(())
            })();
            if let Err(e) = res {
                return Some(Err(e));
            }
            self.base_uploaded = true;
            return None;
        }
        let n_layers = self.model.as_ref().map_or(0, |m| m.layers.len());
        if self.next_layer < n_layers {
            let il = self.next_layer;
            let model = self.model.as_ref().expect("dflash2 model missing");
            let w_slab = self.w_slab.as_mut().expect("dflash2 w_slab missing");
            let l = &model.layers[il];
            let kb = self.kv_slab_va + (il as u64) * 2 * self.kv_layer_bytes;
            let layer: Result<DfLayerGpu, String> = (|| {
                Ok(DfLayerGpu {
                    attn_norm: upload_f32(st, w_slab, l.attn_norm)?,
                    attn_conv_base: upload_f32(st, w_slab, l.attn_conv_base)?,
                    attn_conv_proj: upload_dense_mat(
                        st,
                        w_slab,
                        as_q4(l.attn_conv_proj),
                        false,
                        stg,
                    )?,
                    wqkv: upload_dense_group(
                        st,
                        w_slab,
                        &[as_q4(l.wk), as_q4(l.wv), as_q4(l.wq)],
                        self.df_q4,
                        stg,
                    )?,
                    wo: upload_dense_mat(st, w_slab, as_q4(l.wo), self.df_q4, stg)?,
                    q_norm: upload_f32(st, w_slab, l.q_norm)?,
                    k_norm: upload_f32(st, w_slab, l.k_norm)?,
                    ffn_norm: upload_f32(st, w_slab, l.ffn_norm)?,
                    ffn_conv_base: upload_f32(st, w_slab, l.ffn_conv_base)?,
                    ffn_conv_proj: upload_dense_mat(
                        st,
                        w_slab,
                        as_q4(l.ffn_conv_proj),
                        false,
                        stg,
                    )?,
                    ffn_gu: upload_dense_group(
                        st,
                        w_slab,
                        &[as_q4(l.ffn_gate), as_q4(l.ffn_up)],
                        self.df_q4,
                        stg,
                    )?,
                    ffn_down: upload_dense_mat(st, w_slab, as_q4(l.ffn_down), self.df_q4, stg)?,
                    kc_ring: kb,
                    vc_ring: kb + self.kv_layer_bytes,
                })
            })();
            match layer {
                Ok(lg) => {
                    self.layers.push(lg);
                    self.next_layer += 1;
                    return None;
                }
                Err(e) => return Some(Err(e)),
            }
        }
        Some(self.finish(st, target))
    }
}
