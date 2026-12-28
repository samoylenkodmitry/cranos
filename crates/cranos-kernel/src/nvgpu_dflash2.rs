//! Native bare-metal TU106M (RTX 2070) GPU engine for DFlash2 block-diffusion speculative decoding.
//!
//! Runs `RadixArk/Qwen4-35B-A3B-Dflash2` (`Q8_0`, 5 causal GQA layers, 2-tap grouped dynamic
//! depthwise conv, 2048-slot F16 SWA ring KV, shared target `token_embd` and `lm_head`, and
//! RAM-resident low-rank 256 predecessor/successor candidate selector).

use alloc::alloc::{Layout, alloc, dealloc};
use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_llm::math::build_rope_tables_recurrence;
use cranos_llm::{DFlash2Mat, DFlash2Model, GgufFile, Qwen4ExpModel, Qwen4Mat};
use cranos_runtime::kernel_fs_xhci_wgpu_dflash_pass2_hotpath::{
    DFLASH_MAX_LAYERS, DFLASH_TARGET_TAPS, DflashOffsetList, DflashPatchBatch,
    dflash2_pick_drafter_index, dflash2_validate_target_layers,
};
use cranos_runtime::vram_layout::{FencePollDecision, decide_fence_poll};

use crate::cpu;
use crate::ext4;
use crate::kprintln;
use crate::model_stream::DiskModelStreamer;
use crate::nvgpu_card::GpuSysBuf;
use crate::nvgpu_exec::ComputeState;
use crate::nvgpu_qwen4::{
    ChainBuilder, DenseMat, DenseMmKernels, QMD_REL0_PAYLOAD_OFF, SLOT_STRIDE, UploadStage,
    VramSlab, dense_aligned, f32_aligned, push_mm_dense_qmd, upload_dense_group, upload_dense_mat,
    upload_f32, wr32, wr64, wrf32,
};
use crate::nvgpu_qwen4_b_kernels as qkb;
use crate::nvgpu_qwen4_v2_kernels as qk2;

const MAX_BLOCK: usize = 8;
const TOPK_CHUNKS: u32 = 64;

#[derive(Clone, Copy)]
struct InjCached {
    built: bool,
    sem_abs_off: usize,
    tap_abs_off: usize,
    pos_abs_offs: DflashOffsetList,
}

impl InjCached {
    const fn new() -> Self {
        Self {
            built: false,
            sem_abs_off: 0,
            tap_abs_off: 0,
            pos_abs_offs: DflashOffsetList::new(),
        }
    }
}

#[derive(Clone, Copy)]
struct DftCached {
    built: bool,
    sem_abs_off: usize,
    pos_abs_offs: DflashOffsetList,
    win_abs_offs: DflashOffsetList,
}

impl DftCached {
    const fn new() -> Self {
        Self {
            built: false,
            sem_abs_off: 0,
            pos_abs_offs: DflashOffsetList::new(),
            win_abs_offs: DflashOffsetList::new(),
        }
    }
}

pub(crate) struct DFlash2DiskLoader {
    streamer: Option<DiskModelStreamer>,
    ptr: *mut u8,
    layout: Layout,
    sz: usize,
    filename: String,
    t0: u64,
    cached: bool,
}

impl DFlash2DiskLoader {
    pub(crate) fn start_if_needed() -> Option<Self> {
        unsafe {
            if (*core::ptr::addr_of!(CACHED_DRAFTER)).is_some() {
                return None;
            }
        }
        let mut drafters = ext4::discovered_drafters();
        let idx = dflash2_pick_drafter_index(drafters.iter().map(|d| d.filename.as_str()))?;
        let picked = drafters.swap_remove(idx);
        let sz = picked.size_bytes as usize;
        if !(1024 * 1024..=(1024 << 20)).contains(&sz) {
            return None;
        }
        let aligned = (sz + 4095) & !4095;
        let layout = Layout::from_size_align(aligned, 4096).ok()?;
        let ptr = unsafe { alloc(layout) };
        if ptr.is_null() {
            kprintln!(
                "[nvgpu-dflash2] skipped '{}': heap alloc {} MiB failed",
                picked.filename,
                sz >> 20
            );
            return None;
        }
        let filename = picked.filename.clone();
        let streamer = unsafe { DiskModelStreamer::start(picked, ptr as u64) };
        Some(Self {
            streamer: Some(streamer),
            ptr,
            layout,
            sz,
            filename,
            t0: cpu::now_nanos(),
            cached: false,
        })
    }

    pub(crate) fn poll(&mut self, budget_ns: u64) -> bool {
        let Some(streamer) = self.streamer.as_mut() else {
            return true;
        };
        let Some(res) = streamer.poll(budget_ns) else {
            return false;
        };
        // Drop streamer first so zero `spare_work` tasks touch `self.ptr`.
        self.streamer = None;
        match res {
            Ok(()) => {
                let ms = (cpu::now_nanos() - self.t0) / 1_000_000;
                let slice: &'static [u8] =
                    unsafe { core::slice::from_raw_parts(self.ptr, self.sz) };
                kprintln!(
                    "[nvgpu-dflash2] loaded '{}' ({} MiB) from NVMe in {}ms",
                    self.filename,
                    self.sz >> 20,
                    ms
                );
                unsafe {
                    CACHED_DRAFTER = Some((slice, self.filename.clone()));
                }
                self.cached = true;
            }
            Err(e) => {
                kprintln!(
                    "[nvgpu-dflash2] NVMe load '{}' failed: {}",
                    self.filename,
                    e
                );
            }
        }
        true
    }
}

impl Drop for DFlash2DiskLoader {
    fn drop(&mut self) {
        // Always drop `streamer` first so all in-flight copies finish before `dealloc`.
        self.streamer = None;
        if !self.cached && !self.ptr.is_null() {
            unsafe { dealloc(self.ptr, self.layout) };
        }
    }
}

pub(crate) struct DFlash2UploadJob {
    filename: String,
    model: Option<DFlash2Model<'static>>,
    df_q4: bool,
    t0: u64,
    before_mib: u64,
    max_seq_len: usize,
    win_cap: usize,
    w_bytes: u64,
    kv_layer_bytes: u64,
    kv_total: u64,
    scr_bytes: u64,
    graph_bytes: usize,
    kv_slab_va: u64,
    w_slab: Option<VramSlab>,
    scr: Option<VramSlab>,
    graph_sys: Option<GpuSysBuf>,
    sys: Option<GpuSysBuf>,
    k: DfKernels,
    lm_head: DenseMat,
    logits_va: u64,
    cos_va: u64,
    sin_va: u64,
    fc: DenseMat,
    enc_output_norm: u64,
    output_norm: u64,
    selector_hidden: DenseMat,
    layers: Vec<DfLayerGpu>,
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
        let (bytes, filename) = unsafe {
            (*core::ptr::addr_of!(CACHED_DRAFTER))
                .as_ref()
                .map(|(s, n)| (*s, n.clone()))
        }?;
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

    #[inline(never)]
    fn finish(
        &mut self,
        st: &mut ComputeState,
        target: &Qwen4ExpModel<'_>,
    ) -> Result<Box<NvGpuDFlash2>, String> {
        let dm = self
            .model
            .take()
            .ok_or_else(|| String::from("dflash2 model missing in finish"))?;
        let mut scr = self
            .scr
            .take()
            .ok_or_else(|| String::from("dflash2 scr slab missing in finish"))?;
        let graph_sys = self
            .graph_sys
            .take()
            .ok_or_else(|| String::from("dflash2 graph_sys missing in finish"))?;
        let sys = self
            .sys
            .take()
            .ok_or_else(|| String::from("dflash2 sys missing in finish"))?;
        let c = &dm.config;
        let dim = c.embed_dim;
        let ff = c.ff_dim;
        let enc_dim = c.target_layers.len() * dim;
        let n_layers = c.n_layers;
        let inj_cap = 4 + 2 * n_layers;
        let dft_cap = 8 + 15 * n_layers;
        let graph_cap = MAX_BLOCK * (inj_cap + dft_cap);
        let graph_bytes = graph_cap * SLOT_STRIDE;

        let hid_a = scr.alloc((MAX_BLOCK * dim * 4) as u64, 256)?;
        let norm_va = scr.alloc((MAX_BLOCK * dim * 4) as u64, 256)?;
        let conv_va = scr.alloc((MAX_BLOCK * dim * 4) as u64, 256)?;
        let dyn_va = scr.alloc((MAX_BLOCK * 512 * 4) as u64, 256)?;
        let qkv_va = scr.alloc((MAX_BLOCK * 2560 * 4) as u64, 256)?;
        let ffn_gu_va = scr.alloc((MAX_BLOCK * 2 * ff * 4) as u64, 256)?;
        let max_cols = enc_dim.max(ff).max(dim);
        let act_qs = scr.alloc((MAX_BLOCK * max_cols) as u64, 256)?;
        let act_ds = scr.alloc(((MAX_BLOCK * max_cols / 32) * 4) as u64, 256)?;
        let act_dsum = scr.alloc(((MAX_BLOCK * max_cols / 32) * 4) as u64, 256)?;
        let part_ids_va = scr.alloc((MAX_BLOCK * (TOPK_CHUNKS as usize) * 16 * 4) as u64, 256)?;
        let part_vals_va = scr.alloc((MAX_BLOCK * (TOPK_CHUNKS as usize) * 16 * 4) as u64, 256)?;
        let graph_vram_va = scr.alloc(graph_bytes as u64, 256)?;
        let emb_sys = sys.slice(0, 65536);
        let gates_sys = sys.slice(65536, 8192);
        let cand_ids_sys = sys.slice(73728, 2048);
        let cand_vals_sys = sys.slice(75776, 2048);

        let mut emb_host = vec![0.0f32; dim];
        target.lookup_token_embd(c.mask_token_id, &mut emb_host);
        // Pre-populate constant MASK embedding rows `1..MAX_BLOCK` once in coherent `emb_sys` so
        // each `draft()` call only writes and flushes row 0 (`anchor_tok`, 8 KiB instead of 64 KiB).
        for t in 1..MAX_BLOCK {
            emb_sys.write_f32_slice(t * dim * 4, &emb_host)?;
        }
        emb_sys.flush(dim * 4, (MAX_BLOCK - 1) * dim * 4);
        emb_host.fill(0.0);

        let vram_mib = st.vram_used_mib().saturating_sub(self.before_mib);
        let target_layers = dflash2_validate_target_layers(&c.target_layers)
            .ok_or_else(|| String::from("dflash2 invalid target layer taps"))?;
        let max_draft = c.block_size - 1;
        let rank = c.selector_rank;
        let top_k = c.selector_top_k;
        let vocab_size = c.vocab_size;
        let causal = if c.causal { 1 } else { 0 };
        let eps = c.rms_eps;
        let attn_scale = 0.088388346f32;
        let ms = (cpu::now_nanos() - self.t0) / 1_000_000;
        kprintln!(
            "[nvgpu-dflash2] READY '{}' in {}ms: {}L dense={} win={} max_draft={} {}MiB VRAM",
            self.filename,
            ms,
            n_layers,
            if self.fc.is_q4 { "Q4_0" } else { "Q8_0" },
            self.win_cap,
            max_draft,
            vram_mib
        );
        Ok(Box::new(NvGpuDFlash2 {
            target_layers,
            win_cap: self.win_cap,
            max_draft,
            vram_mib,
            is_q4: self.fc.is_q4,
            model: dm,
            embed_dim: dim,
            ff_dim: ff,
            enc_dim,
            rank,
            top_k,
            vocab_size,
            causal,
            eps,
            attn_scale,
            k: self.k,
            lm_head: self.lm_head,
            logits_va: self.logits_va,
            fc: self.fc,
            enc_output_norm: self.enc_output_norm,
            output_norm: self.output_norm,
            selector_hidden: self.selector_hidden,
            cos_va: self.cos_va,
            sin_va: self.sin_va,
            layers: core::mem::take(&mut self.layers),
            kv_slab_va: self.kv_slab_va,
            kv_slab_bytes: self.kv_total as usize,
            kv_len: 0,
            kv_next_pos: 0,
            hid_a,
            norm_va,
            conv_va,
            dyn_va,
            qkv_va,
            ffn_gu_va,
            act_qs,
            act_ds,
            act_dsum,
            part_ids_va,
            part_vals_va,
            graph_vram_va,
            graph_sys,
            inj_cap,
            dft_cap,
            inj_cache: [InjCached::new(); MAX_BLOCK],
            dft_cache: [DftCached::new(); MAX_BLOCK],
            patch_copies: DflashPatchBatch::new(),
            emb_sys,
            gates_sys,
            cand_ids_sys,
            cand_vals_sys,
            emb_host,
            cand_ids_host: vec![0u32; MAX_BLOCK * top_k],
            cand_vals_host: vec![0.0f32; MAX_BLOCK * top_k],
            gates_host: vec![0.0f32; MAX_BLOCK * rank],
            inject_ns: 0,
            draft_ns: 0,
            draft_calls: 0,
        }))
    }
}

static mut CACHED_DRAFTER: Option<(&'static [u8], String)> = None;

#[inline]
fn as_q4(m: DFlash2Mat<'_>) -> Qwen4Mat<'_> {
    Qwen4Mat {
        data: m.data,
        ty: m.ty,
        rows: m.rows,
        cols: m.cols,
    }
}

#[derive(Clone, Copy)]
struct DfKernels {
    quant_q8: u64,
    mm: DenseMmKernels,
    rmsnorm_q_b: u64,
    swiglu_ilv_q: u64,
    conv: u64,
    qk_rope_kv: u64,
    attn_f16: u64,
    topk1: u64,
    topk2: u64,
}

#[derive(Clone, Copy)]
struct DfLayerGpu {
    attn_norm: u64,
    attn_conv_base: u64,
    attn_conv_proj: DenseMat,
    wqkv: DenseMat,
    wo: DenseMat,
    q_norm: u64,
    k_norm: u64,
    ffn_norm: u64,
    ffn_conv_base: u64,
    ffn_conv_proj: DenseMat,
    ffn_gu: DenseMat,
    ffn_down: DenseMat,
    kc_ring: u64,
    vc_ring: u64,
}

pub(crate) struct NvGpuDFlash2 {
    pub(crate) target_layers: [usize; DFLASH_TARGET_TAPS],
    pub(crate) win_cap: usize,
    pub(crate) max_draft: usize,
    pub(crate) vram_mib: u64,
    pub(crate) is_q4: bool,
    model: DFlash2Model<'static>,
    embed_dim: usize,
    ff_dim: usize,
    enc_dim: usize,
    rank: usize,
    top_k: usize,
    vocab_size: usize,
    causal: u32,
    eps: f32,
    attn_scale: f32,
    k: DfKernels,
    lm_head: DenseMat,
    logits_va: u64,
    fc: DenseMat,
    enc_output_norm: u64,
    output_norm: u64,
    selector_hidden: DenseMat,
    cos_va: u64,
    sin_va: u64,
    layers: Vec<DfLayerGpu>,
    kv_slab_va: u64,
    kv_slab_bytes: usize,
    pub(crate) kv_len: usize,
    pub(crate) kv_next_pos: usize,
    // VRAM activation scratch + dynamic QMD chain buffer.
    hid_a: u64,
    norm_va: u64,
    conv_va: u64,
    dyn_va: u64,
    qkv_va: u64,
    ffn_gu_va: u64,
    act_qs: u64,
    act_ds: u64,
    act_dsum: u64,
    part_ids_va: u64,
    part_vals_va: u64,
    graph_vram_va: u64,
    graph_sys: GpuSysBuf,
    inj_cap: usize,
    dft_cap: usize,
    inj_cache: [InjCached; MAX_BLOCK],
    dft_cache: [DftCached; MAX_BLOCK],
    patch_copies: DflashPatchBatch,
    // Coherent sysmem handoff cluster (emb + gates + top-16 candidates).
    emb_sys: GpuSysBuf,
    gates_sys: GpuSysBuf,
    cand_ids_sys: GpuSysBuf,
    cand_vals_sys: GpuSysBuf,
    // Reusable CPU buffers for selector walk.
    emb_host: Vec<f32>,
    cand_ids_host: Vec<u32>,
    cand_vals_host: Vec<f32>,
    gates_host: Vec<f32>,
    // Counters.
    pub(crate) inject_ns: u64,
    pub(crate) draft_ns: u64,
    pub(crate) draft_calls: u64,
}

pub(crate) struct DFlash2InjectJob {
    iv: u64,
    sem_abs_off: usize,
    target: u32,
    pos0: usize,
    n_tok: usize,
    t0: u64,
    stage: DFlash2FenceStage,
}

pub(crate) struct DFlash2DraftJob {
    dv: u64,
    sem_abs_off: usize,
    target: u32,
    anchor_tok: u32,
    n_draft: usize,
    p_min: f32,
    t0: u64,
    stage: DFlash2FenceStage,
}

#[derive(Clone, Copy)]
enum DFlash2FenceStage {
    WaitDma { copy_sem: u32, deadline: u64 },
    WaitCompute { deadline: u64 },
    Done,
}

pub(crate) type DrainingFence = (u32, u64, &'static str);
pub(crate) type DrainingFences = (Option<DrainingFence>, Option<DrainingFence>);

impl DFlash2InjectJob {
    pub(crate) fn draining_fences(&self) -> DrainingFences {
        match self.stage {
            DFlash2FenceStage::WaitDma { copy_sem, deadline } => {
                (None, Some((copy_sem, deadline, "df2_inject_dma")))
            }
            DFlash2FenceStage::WaitCompute { deadline } => {
                (Some((self.target, deadline, "df2_inject")), None)
            }
            DFlash2FenceStage::Done => (None, None),
        }
    }
}

impl DFlash2DraftJob {
    pub(crate) fn draining_fences(&self) -> DrainingFences {
        match self.stage {
            DFlash2FenceStage::WaitDma { copy_sem, deadline } => {
                (None, Some((copy_sem, deadline, "df2_draft_dma")))
            }
            DFlash2FenceStage::WaitCompute { deadline } => {
                (Some((self.target, deadline, "df2_draft")), None)
            }
            DFlash2FenceStage::Done => (None, None),
        }
    }
}

impl NvGpuDFlash2 {
    pub(crate) fn kv_slab_range(&self) -> (u64, usize) {
        (self.kv_slab_va, self.kv_slab_bytes)
    }

    pub(crate) fn reset_host_cursors(&mut self) {
        self.kv_len = 0;
        self.kv_next_pos = 0;
    }

    pub(crate) fn reset_prof(&mut self) {
        self.inject_ns = 0;
        self.draft_ns = 0;
        self.draft_calls = 0;
    }

    #[inline]
    fn push_dense(
        &self,
        cb: &mut ChainBuilder<'_>,
        mat: DenseMat,
        out: u64,
        rows: u32,
        cols: u32,
        bt: u32,
    ) {
        push_mm_dense_qmd(
            cb,
            self.k.mm,
            mat,
            self.act_qs,
            self.act_ds,
            self.act_dsum,
            out,
            rows,
            cols,
            bt,
        );
    }

    #[inline]
    fn push_quant(&self, cb: &mut ChainBuilder<'_>, src: u64, need_dsum: bool, nblk: u32) {
        let mut p = [0u8; 36];
        wr64(&mut p, 0, src);
        wr64(&mut p, 8, self.act_qs);
        wr64(&mut p, 16, self.act_ds);
        wr64(&mut p, 24, if need_dsum { self.act_dsum } else { 0 });
        wr32(&mut p, 32, nblk);
        cb.push(
            &qk2::K_Q4_QUANT_Q8_0_ROWS,
            self.k.quant_q8,
            nblk.div_ceil(4),
            128,
            &p,
        );
    }

    #[inline]
    fn push_rmsnorm_q(
        &self,
        cb: &mut ChainBuilder<'_>,
        src_w: (u64, u64),
        out_dsum: (u64, u64),
        dim: u32,
        bt: u32,
    ) {
        let mut p = [0u8; 60];
        wr64(&mut p, 0, src_w.0);
        wr64(&mut p, 8, src_w.1);
        wr64(&mut p, 16, out_dsum.0);
        wr64(&mut p, 24, self.act_qs);
        wr64(&mut p, 32, self.act_ds);
        wr64(&mut p, 40, out_dsum.1);
        wr32(&mut p, 48, dim);
        wr32(&mut p, 52, bt);
        wrf32(&mut p, 56, self.eps);
        cb.push(&qkb::K_Q4_RMSNORM_QUANT_B, self.k.rmsnorm_q_b, bt, 256, &p);
    }

    #[inline]
    fn push_conv(
        &self,
        cb: &mut ChainBuilder<'_>,
        hid_base: (u64, u64),
        out_ds: (u64, u64),
        bs: u32,
        side: u32,
    ) {
        let dim = self.embed_dim as u32;
        let mut p = [0u8; 52];
        wr64(&mut p, 0, hid_base.0);
        wr64(&mut p, 8, self.dyn_va);
        wr64(&mut p, 16, hid_base.1);
        wr64(&mut p, 24, out_ds.0);
        wr64(&mut p, 32, out_ds.1);
        wr32(&mut p, 40, dim);
        wr32(&mut p, 44, bs);
        wr32(&mut p, 48, side);
        cb.push(
            &qk2::K_Q4_DFLASH2_CONV,
            self.k.conv,
            (dim * bs).div_ceil(128),
            128,
            &p,
        );
    }

    pub(crate) fn begin_inject(
        &mut self,
        st: &mut ComputeState,
        tap_va: u64,
        pos0: usize,
        n_tok: usize,
    ) -> Result<Option<DFlash2InjectJob>, String> {
        if n_tok == 0 || n_tok > MAX_BLOCK {
            return Ok(None);
        }
        let t0 = cpu::now_nanos();
        if pos0 != self.kv_next_pos {
            self.kv_len = 0;
        }
        let bt = n_tok as u32;
        let dim = self.embed_dim as u32;
        let enc = self.enc_dim as u32;
        let (sva, target) = st.peek_next_compute_sem();
        let slot_idx = n_tok - 1;
        let inj_off = slot_idx * self.inj_cap * SLOT_STRIDE;
        let iv = self.graph_vram_va + inj_off as u64;
        let (sem_abs_off, copy_sem) = if !self.inj_cache[slot_idx].built {
            let inj_sys = self.graph_sys.slice(inj_off, self.inj_cap * SLOT_STRIDE);
            let mut pos_abs_offs = DflashOffsetList::new();
            let mut cb = ChainBuilder::new(iv, &inj_sys, self.inj_cap);
            self.push_quant(&mut cb, tap_va, bt == 1 && self.fc.is_q4, bt * (enc / 32));
            let tap_abs_off = inj_off + cb.param_off(0, 0);
            self.push_dense(&mut cb, self.fc, self.hid_a, dim, enc, bt);
            let kv_dsum = if bt == 1 && self.layers.first().is_some_and(|l| l.wqkv.is_q4) {
                self.act_dsum
            } else {
                0
            };
            self.push_rmsnorm_q(
                &mut cb,
                (self.hid_a, self.enc_output_norm),
                (0, kv_dsum),
                dim,
                bt,
            );
            for l in &self.layers {
                self.push_dense(&mut cb, l.wqkv, self.qkv_va, 512, dim, bt);
                let mut rp = [0u8; 92];
                wr64(&mut rp, 0, 0);
                wr64(&mut rp, 8, self.qkv_va);
                wr64(&mut rp, 16, self.qkv_va + (256 * 4) as u64);
                wr64(&mut rp, 24, 0);
                wr64(&mut rp, 32, l.k_norm);
                wr64(&mut rp, 40, l.kc_ring);
                wr64(&mut rp, 48, l.vc_ring);
                wr64(&mut rp, 56, self.cos_va);
                wr64(&mut rp, 64, self.sin_va);
                wr32(&mut rp, 72, pos0 as u32);
                wr32(&mut rp, 76, self.win_cap as u32);
                wr32(&mut rp, 80, bt);
                wr32(&mut rp, 84, 1);
                wrf32(&mut rp, 88, self.eps);
                let sl = cb.push(
                    &qkb::K_Q4_DFLASH2_QK_NORM_ROPE_KV,
                    self.k.qk_rope_kv,
                    bt * 2,
                    128,
                    &rp,
                );
                let _ = pos_abs_offs.push(inj_off + cb.param_off(sl, 72));
            }
            cb.check()?;
            let last = cb.end_segment();
            inj_sys.patch_qmd(last * SLOT_STRIDE, |q| {
                q.set_release0(sva, target);
            })?;
            let gbytes = cb.count * SLOT_STRIDE;
            inj_sys.flush(0, gbytes);
            let copy_sem = st.dma_copy_batch_async(&[(iv, inj_sys.gpu_va(), gbytes)])?;
            let sem_abs_off = inj_off + last * SLOT_STRIDE + QMD_REL0_PAYLOAD_OFF;
            let ent = &mut self.inj_cache[slot_idx];
            ent.sem_abs_off = sem_abs_off;
            ent.tap_abs_off = tap_abs_off;
            ent.pos_abs_offs = pos_abs_offs;
            ent.built = true;
            (sem_abs_off, copy_sem)
        } else {
            let ent = &self.inj_cache[slot_idx];
            let gsys = &self.graph_sys;
            let gv = self.graph_vram_va;
            let sv = gsys.gpu_va();
            let pc = &mut self.patch_copies;
            pc.clear();
            let shared = st.is_shared_card();
            gsys.write_u64(ent.tap_abs_off, tap_va)?;
            if !shared {
                gsys.flush(ent.tap_abs_off, 8);
            }
            let _ = pc.push(gv + ent.tap_abs_off as u64, sv + ent.tap_abs_off as u64, 8);
            let pos_u = pos0 as u32;
            for &off in ent.pos_abs_offs.as_slice() {
                gsys.write_u32(off, pos_u)?;
                if !shared {
                    gsys.flush(off, 4);
                }
                let _ = pc.push(gv + off as u64, sv + off as u64, 4);
            }
            gsys.write_u32(ent.sem_abs_off, target)?;
            if !shared {
                gsys.flush(ent.sem_abs_off, 4);
            } else {
                gsys.flush(0, 4);
            }
            let _ = pc.push(gv + ent.sem_abs_off as u64, sv + ent.sem_abs_off as u64, 4);
            let copy_sem = st.dma_copy_batch_async(pc.as_slice())?;
            (ent.sem_abs_off, copy_sem)
        };
        let deadline = cpu::now_nanos().saturating_add(4_000_000_000);
        Ok(Some(DFlash2InjectJob {
            iv,
            sem_abs_off,
            target,
            pos0,
            n_tok,
            t0,
            stage: DFlash2FenceStage::WaitDma { copy_sem, deadline },
        }))
    }

    pub(crate) fn step_inject(
        &mut self,
        st: &mut ComputeState,
        job: &mut DFlash2InjectJob,
        tick_t0: u64,
        budget_ns: u64,
    ) -> Result<bool, String> {
        loop {
            match job.stage {
                DFlash2FenceStage::WaitDma { copy_sem, deadline } => {
                    if !st.poll_copy_sem_with_deadline(copy_sem, deadline, "df2_inject_dma")? {
                        if decide_fence_poll(cpu::now_nanos().saturating_sub(tick_t0), budget_ns)
                            == FencePollDecision::YieldPending
                        {
                            return Ok(false);
                        }
                        core::hint::spin_loop();
                        continue;
                    }
                    let (_, expected) = st.peek_next_compute_sem();
                    if expected != job.target {
                        let off = job.sem_abs_off;
                        self.graph_sys.write_u32(off, expected)?;
                        self.graph_sys.flush(off, 4);
                        let copy_sem = st.dma_copy_batch_async(&[(
                            self.graph_vram_va + off as u64,
                            self.graph_sys.gpu_va() + off as u64,
                            4,
                        )])?;
                        job.target = expected;
                        job.stage = DFlash2FenceStage::WaitDma {
                            copy_sem,
                            deadline: cpu::now_nanos().saturating_add(4_000_000_000),
                        };
                        continue;
                    }
                    let (_, committed) = st.next_compute_sem();
                    debug_assert_eq!(committed, job.target);
                    st.submit_qmd_chain_checked(job.iv, job.target, "df2_inject")?;
                    job.stage = DFlash2FenceStage::WaitCompute {
                        deadline: cpu::now_nanos().saturating_add(4_000_000_000),
                    };
                }
                DFlash2FenceStage::WaitCompute { deadline } => {
                    if !st.poll_compute_sem(job.target, deadline, "df2_inject")? {
                        if decide_fence_poll(cpu::now_nanos().saturating_sub(tick_t0), budget_ns)
                            == FencePollDecision::YieldPending
                        {
                            return Ok(false);
                        }
                        core::hint::spin_loop();
                        continue;
                    }
                    self.kv_len = (self.kv_len + job.n_tok).min(self.win_cap);
                    self.kv_next_pos = job.pos0 + job.n_tok;
                    self.inject_ns += cpu::now_nanos().saturating_sub(job.t0);
                    job.stage = DFlash2FenceStage::Done;
                    return Ok(true);
                }
                DFlash2FenceStage::Done => return Ok(true),
            }
        }
    }

    #[expect(dead_code)]
    pub(crate) fn inject(
        &mut self,
        st: &mut ComputeState,
        tap_va: u64,
        pos0: usize,
        n_tok: usize,
    ) -> Result<(), String> {
        let Some(mut job) = self.begin_inject(st, tap_va, pos0, n_tok)? else {
            return Ok(());
        };
        let t0 = cpu::now_nanos();
        while !self.step_inject(st, &mut job, t0, u64::MAX)? {}
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn begin_draft(
        &mut self,
        st: &mut ComputeState,
        target: &Qwen4ExpModel<'_>,
        anchor_tok: u32,
        pos0: usize,
        n_draft: usize,
        p_min: f32,
    ) -> Result<Option<DFlash2DraftJob>, String> {
        let n_draft = n_draft.min(self.max_draft);
        if n_draft == 0 || pos0 != self.kv_next_pos {
            return Ok(None);
        }
        let t0 = cpu::now_nanos();
        let bs = n_draft + 1;
        let bs_u = bs as u32;
        let nd_u = n_draft as u32;
        let dim = self.embed_dim;
        let dim_u = dim as u32;
        let ff_u = self.ff_dim as u32;

        // Only row 0 (`anchor_tok`, 8 KiB) changes per draft; rows `1..MAX_BLOCK` hold constant
        // pre-populated MASK embeddings written once during `finish()`.
        target.lookup_token_embd(anchor_tok, &mut self.emb_host[..dim]);
        let anchor_bytes = dim * 4;
        let emb_bytes = bs * anchor_bytes;
        self.emb_sys.write_f32_slice(0, &self.emb_host[..dim])?;
        self.emb_sys.flush(0, anchor_bytes);

        let win_len = self.kv_len.min(self.win_cap);
        let win_start = (self.kv_next_pos.saturating_sub(win_len)) % self.win_cap;

        let (sva, sem_t) = st.peek_next_compute_sem();
        let slot_idx = n_draft - 1;
        let dft_base = MAX_BLOCK * self.inj_cap + slot_idx * self.dft_cap;
        let dft_off = dft_base * SLOT_STRIDE;
        let dv = self.graph_vram_va + dft_off as u64;
        let (sem_abs_off, copy_sem) = if !self.dft_cache[slot_idx].built {
            let dft_sys = self.graph_sys.slice(dft_off, self.dft_cap * SLOT_STRIDE);
            let mut pos_abs_offs = DflashOffsetList::new();
            let mut win_abs_offs = DflashOffsetList::new();
            let mut cb = ChainBuilder::new(dv, &dft_sys, self.dft_cap);

            for l in &self.layers {
                // Attention block (bs_u = n_draft + 1 >= 2 uses IMMA without dsum)
                self.push_rmsnorm_q(
                    &mut cb,
                    (self.hid_a, l.attn_norm),
                    (self.norm_va, 0),
                    dim_u,
                    bs_u,
                );
                self.push_dense(&mut cb, l.attn_conv_proj, self.dyn_va, 512, dim_u, bs_u);
                self.push_conv(
                    &mut cb,
                    (self.norm_va, l.attn_conv_base),
                    (self.act_qs, self.act_ds),
                    bs_u,
                    0,
                );
                self.push_dense(&mut cb, l.wqkv, self.qkv_va, 2560, dim_u, bs_u);

                let q_va = self.qkv_va + (512 * 4) as u64;
                let k_va = self.qkv_va;
                let v_va = self.qkv_va + (256 * 4) as u64;
                let mut rp = [0u8; 92];
                wr64(&mut rp, 0, q_va);
                wr64(&mut rp, 8, k_va);
                wr64(&mut rp, 16, v_va);
                wr64(&mut rp, 24, l.q_norm);
                wr64(&mut rp, 32, l.k_norm);
                wr64(&mut rp, 40, 0);
                wr64(&mut rp, 48, 0);
                wr64(&mut rp, 56, self.cos_va);
                wr64(&mut rp, 64, self.sin_va);
                wr32(&mut rp, 72, pos0 as u32);
                wr32(&mut rp, 76, self.win_cap as u32);
                wr32(&mut rp, 80, bs_u);
                wr32(&mut rp, 84, 0);
                wrf32(&mut rp, 88, self.eps);
                let sl_rp = cb.push(
                    &qkb::K_Q4_DFLASH2_QK_NORM_ROPE_KV,
                    self.k.qk_rope_kv,
                    bs_u * 18,
                    128,
                    &rp,
                );
                let _ = pos_abs_offs.push(dft_off + cb.param_off(sl_rp, 72));

                let mut ap = [0u8; 80];
                wr64(&mut ap, 0, q_va);
                wr64(&mut ap, 8, l.kc_ring);
                wr64(&mut ap, 16, l.vc_ring);
                wr64(&mut ap, 24, k_va);
                wr64(&mut ap, 32, v_va);
                wr64(&mut ap, 40, self.act_qs);
                wr64(&mut ap, 48, self.act_ds);
                wr32(&mut ap, 56, win_start as u32);
                wr32(&mut ap, 60, win_len as u32);
                wr32(&mut ap, 64, self.win_cap as u32);
                wr32(&mut ap, 68, bs_u);
                wr32(&mut ap, 72, self.causal);
                wrf32(&mut ap, 76, self.attn_scale);
                let sl_ap = cb.push(
                    &qk2::K_Q4_DFLASH2_ATTN_F16,
                    self.k.attn_f16,
                    bs_u * 16,
                    256,
                    &ap,
                );
                let _ = win_abs_offs.push(dft_off + cb.param_off(sl_ap, 56));

                self.push_dense(&mut cb, l.wo, self.conv_va, dim_u, dim_u, bs_u);
                self.push_conv(
                    &mut cb,
                    (self.conv_va, l.attn_conv_base),
                    (self.hid_a, 0),
                    bs_u,
                    1,
                );

                // FFN block (fused conv0+quant, [gate; up] + interleaved SwiGLU quant, conv1+residual add)
                self.push_rmsnorm_q(
                    &mut cb,
                    (self.hid_a, l.ffn_norm),
                    (self.norm_va, 0),
                    dim_u,
                    bs_u,
                );
                self.push_dense(&mut cb, l.ffn_conv_proj, self.dyn_va, 512, dim_u, bs_u);
                self.push_conv(
                    &mut cb,
                    (self.norm_va, l.ffn_conv_base),
                    (self.act_qs, self.act_ds),
                    bs_u,
                    0,
                );
                self.push_dense(&mut cb, l.ffn_gu, self.ffn_gu_va, ff_u * 2, dim_u, bs_u);
                let nb_ff = bs_u * (ff_u / 32);
                let mut sp = [0u8; 52];
                wr64(&mut sp, 0, self.ffn_gu_va);
                wr64(&mut sp, 8, self.act_qs);
                wr64(&mut sp, 16, self.act_ds);
                wr64(&mut sp, 24, 0);
                wr64(&mut sp, 32, 0);
                wr32(&mut sp, 40, 0);
                wr32(&mut sp, 44, ff_u);
                wr32(&mut sp, 48, bs_u);
                cb.push(
                    &qk2::K_Q4_SWIGLU_INTERLEAVED_QUANT,
                    self.k.swiglu_ilv_q,
                    nb_ff.div_ceil(4),
                    128,
                    &sp,
                );
                self.push_dense(&mut cb, l.ffn_down, self.conv_va, dim_u, ff_u, bs_u);
                self.push_conv(
                    &mut cb,
                    (self.conv_va, l.ffn_conv_base),
                    (self.hid_a, 0),
                    bs_u,
                    1,
                );
            }

            // Tail: only mask rows 1..=n_draft (anchor row 0 is unused by DFlash2 selector!).
            let src_tail = self.hid_a + (dim * 4) as u64;
            let dsum_va = if nd_u == 1 && self.lm_head.is_q4 {
                self.act_dsum
            } else {
                0
            };
            self.push_rmsnorm_q(
                &mut cb,
                (src_tail, self.output_norm),
                (0, dsum_va),
                dim_u,
                nd_u,
            );
            self.push_dense(
                &mut cb,
                self.selector_hidden,
                self.gates_sys.gpu_va(),
                self.rank as u32,
                dim_u,
                nd_u,
            );

            let vocab_u = self.vocab_size as u32;
            self.push_dense(&mut cb, self.lm_head, self.logits_va, vocab_u, dim_u, nd_u);

            let mut t1 = [0u8; 32];
            wr64(&mut t1, 0, self.logits_va);
            wr64(&mut t1, 8, self.part_ids_va);
            wr64(&mut t1, 16, self.part_vals_va);
            wr32(&mut t1, 24, vocab_u);
            wr32(&mut t1, 28, TOPK_CHUNKS);
            cb.push(
                &qk2::K_Q4_TOPK16_STAGE1,
                self.k.topk1,
                nd_u * TOPK_CHUNKS,
                256,
                &t1,
            );

            let mut t2 = [0u8; 36];
            wr64(&mut t2, 0, self.part_ids_va);
            wr64(&mut t2, 8, self.part_vals_va);
            wr64(&mut t2, 16, self.cand_ids_sys.gpu_va());
            wr64(&mut t2, 24, self.cand_vals_sys.gpu_va());
            wr32(&mut t2, 32, TOPK_CHUNKS * 16);
            cb.push(&qk2::K_Q4_TOPK16_STAGE2, self.k.topk2, nd_u, 32, &t2);

            cb.check()?;
            let last = cb.end_segment();
            dft_sys.patch_qmd(last * SLOT_STRIDE, |q| {
                q.set_release0(sva, sem_t);
            })?;
            let gbytes = cb.count * SLOT_STRIDE;
            dft_sys.flush(0, gbytes);
            let copy_sem = st.dma_copy_batch_async(&[
                (self.hid_a, self.emb_sys.gpu_va(), emb_bytes),
                (dv, dft_sys.gpu_va(), gbytes),
            ])?;
            let sem_abs_off = dft_off + last * SLOT_STRIDE + QMD_REL0_PAYLOAD_OFF;
            let ent = &mut self.dft_cache[slot_idx];
            ent.sem_abs_off = sem_abs_off;
            ent.pos_abs_offs = pos_abs_offs;
            ent.win_abs_offs = win_abs_offs;
            ent.built = true;
            (sem_abs_off, copy_sem)
        } else {
            let ent = &self.dft_cache[slot_idx];
            let gsys = &self.graph_sys;
            let gv = self.graph_vram_va;
            let sv = gsys.gpu_va();
            let pc = &mut self.patch_copies;
            pc.clear();
            let _ = pc.push(self.hid_a, self.emb_sys.gpu_va(), emb_bytes);
            let shared = st.is_shared_card();
            let pos_u = pos0 as u32;
            for &off in ent.pos_abs_offs.as_slice() {
                gsys.write_u32(off, pos_u)?;
                if !shared {
                    gsys.flush(off, 4);
                }
                let _ = pc.push(gv + off as u64, sv + off as u64, 4);
            }
            let ws_u = win_start as u32;
            let wl_u = win_len as u32;
            for &off in ent.win_abs_offs.as_slice() {
                gsys.write_u32(off, ws_u)?;
                gsys.write_u32(off + 4, wl_u)?;
                if !shared {
                    gsys.flush(off, 8);
                }
                let _ = pc.push(gv + off as u64, sv + off as u64, 8);
            }
            gsys.write_u32(ent.sem_abs_off, sem_t)?;
            if !shared {
                gsys.flush(ent.sem_abs_off, 4);
            } else {
                gsys.flush(0, 4);
            }
            let _ = pc.push(gv + ent.sem_abs_off as u64, sv + ent.sem_abs_off as u64, 4);
            let copy_sem = st.dma_copy_batch_async(pc.as_slice())?;
            (ent.sem_abs_off, copy_sem)
        };
        let deadline = cpu::now_nanos().saturating_add(4_000_000_000);
        Ok(Some(DFlash2DraftJob {
            dv,
            sem_abs_off,
            target: sem_t,
            anchor_tok,
            n_draft,
            p_min,
            t0,
            stage: DFlash2FenceStage::WaitDma { copy_sem, deadline },
        }))
    }

    pub(crate) fn step_draft(
        &mut self,
        st: &mut ComputeState,
        job: &mut DFlash2DraftJob,
        tick_t0: u64,
        budget_ns: u64,
        out_tokens: &mut Vec<u32>,
    ) -> Result<bool, String> {
        loop {
            match job.stage {
                DFlash2FenceStage::WaitDma { copy_sem, deadline } => {
                    if !st.poll_copy_sem_with_deadline(copy_sem, deadline, "df2_draft_dma")? {
                        if decide_fence_poll(cpu::now_nanos().saturating_sub(tick_t0), budget_ns)
                            == FencePollDecision::YieldPending
                        {
                            return Ok(false);
                        }
                        core::hint::spin_loop();
                        continue;
                    }
                    let (_, expected) = st.peek_next_compute_sem();
                    if expected != job.target {
                        let off = job.sem_abs_off;
                        self.graph_sys.write_u32(off, expected)?;
                        self.graph_sys.flush(off, 4);
                        let copy_sem = st.dma_copy_batch_async(&[(
                            self.graph_vram_va + off as u64,
                            self.graph_sys.gpu_va() + off as u64,
                            4,
                        )])?;
                        job.target = expected;
                        job.stage = DFlash2FenceStage::WaitDma {
                            copy_sem,
                            deadline: cpu::now_nanos().saturating_add(4_000_000_000),
                        };
                        continue;
                    }
                    let (_, committed) = st.next_compute_sem();
                    debug_assert_eq!(committed, job.target);
                    st.submit_qmd_chain_checked(job.dv, job.target, "df2_draft")?;
                    job.stage = DFlash2FenceStage::WaitCompute {
                        deadline: cpu::now_nanos().saturating_add(4_000_000_000),
                    };
                }
                DFlash2FenceStage::WaitCompute { deadline } => {
                    if !st.poll_compute_sem(job.target, deadline, "df2_draft")? {
                        if decide_fence_poll(cpu::now_nanos().saturating_sub(tick_t0), budget_ns)
                            == FencePollDecision::YieldPending
                        {
                            return Ok(false);
                        }
                        core::hint::spin_loop();
                        continue;
                    }
                    out_tokens.clear();
                    let nc = job.n_draft * self.top_k;
                    let ng = job.n_draft * self.rank;
                    let ids_bytes = unsafe {
                        core::slice::from_raw_parts_mut(
                            self.cand_ids_host.as_mut_ptr() as *mut u8,
                            nc * 4,
                        )
                    };
                    self.cand_ids_sys.read_bytes(0, ids_bytes)?;
                    self.cand_vals_sys
                        .read_f32_slice(0, &mut self.cand_vals_host[..nc])?;
                    self.gates_sys
                        .read_f32_slice(0, &mut self.gates_host[..ng])?;
                    self.model.select_greedy_draft(
                        job.anchor_tok,
                        job.n_draft,
                        &self.cand_ids_host[..nc],
                        &self.cand_vals_host[..nc],
                        &self.gates_host[..ng],
                        job.p_min,
                        out_tokens,
                    );
                    self.draft_ns += cpu::now_nanos().saturating_sub(job.t0);
                    self.draft_calls += 1;
                    job.stage = DFlash2FenceStage::Done;
                    return Ok(true);
                }
                DFlash2FenceStage::Done => return Ok(true),
            }
        }
    }

    #[expect(dead_code)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft(
        &mut self,
        st: &mut ComputeState,
        target: &Qwen4ExpModel<'_>,
        anchor_tok: u32,
        pos0: usize,
        n_draft: usize,
        p_min: f32,
        out_tokens: &mut Vec<u32>,
    ) -> Result<(), String> {
        out_tokens.clear();
        let Some(mut job) = self.begin_draft(st, target, anchor_tok, pos0, n_draft, p_min)? else {
            return Ok(());
        };
        let t0 = cpu::now_nanos();
        while !self.step_draft(st, &mut job, t0, u64::MAX, out_tokens)? {}
        Ok(())
    }
}
