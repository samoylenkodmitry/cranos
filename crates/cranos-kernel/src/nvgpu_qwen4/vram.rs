use crate::nvgpu_card::GpuSysBuf;
use crate::nvgpu_exec::{ComputeState, QmdV203, init_cbuf0_header};
use crate::nvgpu_kernels::{self, NvKernelBlob};
use crate::nvgpu_qwen4_v2_kernels as qk2;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_llm::quant::{
    SimdCaps, dequantize_row, f32_slice_to_bf16_le, quantize_f32_row_to_raw_q8_0,
};
use cranos_llm::{GgmlType, Qwen4ExpModel, Qwen4Mat, Qwen4Mixer};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    vram_slab_align_alloc, write_dense_cols_err_into, write_dense_group_cols_err_into,
    write_q8_len_err_into, write_vram_slab_overflow_err_into,
};

use super::kernels::{CBUF_GRID_X_OFF, DenseMat, QMD_GRID_X_OFF, SLOT_STRIDE};

pub(crate) struct VramSlab {
    pub(super) base: u64,
    pub(super) cur: u64,
    pub(super) end: u64,
}

impl VramSlab {
    pub(crate) fn from_base(base: u64, size: u64) -> Self {
        Self {
            base,
            cur: base,
            end: base + size,
        }
    }

    pub(crate) fn alloc(&mut self, bytes: u64, align: u64) -> Result<u64, String> {
        match vram_slab_align_alloc(self.base, self.cur, self.end, bytes, align) {
            Ok((p, next)) => {
                self.cur = next;
                Ok(p)
            }
            Err((need, cap)) => {
                let mut err = String::with_capacity(64);
                write_vram_slab_overflow_err_into(&mut err, need, cap);
                Err(err)
            }
        }
    }
}

#[inline]
pub(crate) fn wr32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub(crate) fn wr64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub(crate) fn wrf32(buf: &mut [u8], off: usize, v: f32) {
    wr32(buf, off, v.to_bits());
}

fn upload_raw(st: &mut ComputeState, slab: &mut VramSlab, data: &[u8]) -> Result<u64, String> {
    let va = slab.alloc(data.len() as u64, 256)?;
    st.upload_bytes_to_vram(va, data)?;
    Ok(va)
}

pub(crate) fn upload_f32(
    st: &mut ComputeState,
    slab: &mut VramSlab,
    data: &[f32],
) -> Result<u64, String> {
    let bytes = unsafe { core::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    upload_raw(st, slab, bytes)
}

pub(super) fn upload_as_bf16(
    st: &mut ComputeState,
    slab: &mut VramSlab,
    mat: Qwen4Mat<'_>,
    stg: &mut UploadStage,
) -> Result<u64, String> {
    if mat.ty == GgmlType::Bf16 {
        return upload_raw(st, slab, mat.data);
    }
    let total = mat.rows * mat.cols;
    let total_bytes = total * 2;
    let va = slab.alloc(total_bytes as u64, 256)?;
    let row_bytes = mat.data.len() / mat.rows.max(1);
    stg.row_f32.resize(mat.cols, 0.0);
    if stg.bf16_buf.len() < total_bytes {
        stg.bf16_buf.resize(total_bytes, 0);
    }
    let caps = stg.caps;
    for r in 0..mat.rows {
        dequantize_row(
            mat.ty,
            &mat.data[r * row_bytes..(r + 1) * row_bytes],
            &mut stg.row_f32,
        );
        let dst = &mut stg.bf16_buf[r * mat.cols * 2..(r + 1) * mat.cols * 2];
        f32_slice_to_bf16_le(&stg.row_f32, dst, caps);
    }
    st.upload_bytes_to_vram(va, &stg.bf16_buf[..total_bytes])?;
    Ok(va)
}

pub(super) fn upload_f32_as_bf16(
    st: &mut ComputeState,
    slab: &mut VramSlab,
    data: &[f32],
    stg: &mut UploadStage,
) -> Result<u64, String> {
    let total_bytes = data.len() * 2;
    let va = slab.alloc(total_bytes as u64, 256)?;
    if stg.bf16_buf.len() < total_bytes {
        stg.bf16_buf.resize(total_bytes, 0);
    }
    f32_slice_to_bf16_le(data, &mut stg.bf16_buf[..total_bytes], stg.caps);
    st.upload_bytes_to_vram(va, &stg.bf16_buf[..total_bytes])?;
    Ok(va)
}

pub(crate) struct UploadStage {
    pub(super) raw_va: u64,
    pub(super) q8_qs_va: u64,
    pub(super) q8_ds_va: u64,
    pub(super) chunk_blocks: usize,
    pub(super) repack_q4_prog: u64,
    pub(super) arena_pa: u64,
    pub(super) arena_cap: u64,
    pub(super) arena_gpu_va: u64,
    pub(super) caps: SimdCaps,
    pub(super) row_f32: Vec<f32>,
    pub(super) bf16_buf: Vec<u8>,
    pub(super) d_vals: Vec<f32>,
    pub(super) d_f16: Vec<u16>,
    pub(super) q8_buf: Vec<u8>,
}

fn repack_raw_q8_chunk(
    st: &mut ComputeState,
    stg: &UploadStage,
    raw_q8: &[u8],
    dst_qs: u64,
    dst_ds: u64,
    blk_offset: usize,
    want_q4: bool,
) -> Result<(), String> {
    let take = raw_q8.len() / 34;
    if take == 0 {
        return Ok(());
    }
    let slice_pa = raw_q8.as_ptr() as u64;
    if stg.arena_gpu_va != 0
        && slice_pa >= stg.arena_pa
        && slice_pa.saturating_add(raw_q8.len() as u64)
            <= stg.arena_pa.saturating_add(stg.arena_cap)
    {
        let src_va = stg.arena_gpu_va + (slice_pa - stg.arena_pa);
        st.dma_copy_sync(stg.raw_va, src_va, raw_q8.len())?;
    } else {
        st.upload_bytes_to_vram(stg.raw_va, raw_q8)?;
    }
    let prog_q8 = st.kernels.repack_q8_0;
    if !want_q4 {
        let mut p = [0u8; 28];
        wr64(&mut p, 0, stg.raw_va);
        wr64(&mut p, 8, dst_qs + (blk_offset as u64) * 32);
        wr64(&mut p, 16, dst_ds + (blk_offset as u64) * 2);
        wr32(&mut p, 24, take as u32);
        st.launch_single_sync(
            &nvgpu_kernels::K_REPACK_Q8_0,
            prog_q8,
            (take as u32).div_ceil(128),
            128,
            &p,
        )?;
    } else {
        let mut p = [0u8; 28];
        wr64(&mut p, 0, stg.raw_va);
        wr64(&mut p, 8, stg.q8_qs_va);
        wr64(&mut p, 16, stg.q8_ds_va);
        wr32(&mut p, 24, take as u32);
        st.launch_single_sync(
            &nvgpu_kernels::K_REPACK_Q8_0,
            prog_q8,
            (take as u32).div_ceil(128),
            128,
            &p,
        )?;
        let mut p4 = [0u8; 36];
        wr64(&mut p4, 0, stg.q8_qs_va);
        wr64(&mut p4, 8, stg.q8_ds_va);
        wr64(&mut p4, 16, dst_qs + (blk_offset as u64) * 16);
        wr64(&mut p4, 24, dst_ds + (blk_offset as u64) * 2);
        wr32(&mut p4, 32, take as u32);
        st.launch_single_sync(
            &qk2::K_REPACK_Q8_0_TO_Q4_0,
            stg.repack_q4_prog,
            (take as u32).div_ceil(4),
            128,
            &p4,
        )?;
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(super) struct DenseMatDst {
    pub(super) qs: u64,
    pub(super) ds: u64,
    pub(super) base_blk: usize,
}

pub(super) fn upload_dense_mat_slice(
    st: &mut ComputeState,
    mat: Qwen4Mat<'_>,
    use_q4: bool,
    dst: DenseMatDst,
    row_range: core::ops::Range<usize>,
    stg: &mut UploadStage,
) -> Result<(), String> {
    let DenseMatDst { qs, ds, base_blk } = dst;
    let row_start = row_range.start;
    let row_count = row_range.end.saturating_sub(row_range.start);
    let blks_per_row = mat.cols / 32;
    let row_end = (row_start + row_count).min(mat.rows);
    let r_take = row_end.saturating_sub(row_start);
    if r_take == 0 {
        return Ok(());
    }
    let chunk_cap = if use_q4 {
        stg.chunk_blocks & !3
    } else {
        stg.chunk_blocks
    };
    if mat.ty == GgmlType::Q8_0 {
        let start_blk = row_start * blks_per_row;
        let total = r_take * blks_per_row;
        let mut done = 0usize;
        while done < total {
            let take = (total - done).min(chunk_cap);
            let b0 = start_blk + done;
            repack_raw_q8_chunk(
                st,
                stg,
                &mat.data[b0 * 34..(b0 + take) * 34],
                qs,
                ds,
                base_blk + b0,
                use_q4,
            )?;
            done += take;
        }
        return Ok(());
    }
    let row_bytes = mat.data.len() / mat.rows.max(1);
    stg.row_f32.resize(mat.cols, 0.0);
    let rows_per_chunk = (chunk_cap / blks_per_row).max(1).min(r_take);
    let row_q8_bytes = blks_per_row * 34;
    let need_buf = rows_per_chunk * row_q8_bytes;
    if stg.q8_buf.len() < need_buf {
        stg.q8_buf.resize(need_buf, 0);
    }
    if stg.d_vals.len() < blks_per_row {
        stg.d_vals.resize(blks_per_row, 0.0);
    }
    if stg.d_f16.len() < blks_per_row {
        stg.d_f16.resize(blks_per_row, 0);
    }
    let caps = stg.caps;
    let mut cur = row_start;
    while cur < row_end {
        let take_rows = (row_end - cur).min(rows_per_chunk);
        for ri in 0..take_rows {
            let r = cur + ri;
            dequantize_row(
                mat.ty,
                &mat.data[r * row_bytes..(r + 1) * row_bytes],
                &mut stg.row_f32,
            );
            let dst_off = ri * row_q8_bytes;
            quantize_f32_row_to_raw_q8_0(
                &stg.row_f32,
                &mut stg.q8_buf[dst_off..dst_off + row_q8_bytes],
                &mut stg.d_vals[..blks_per_row],
                &mut stg.d_f16[..blks_per_row],
                caps,
            );
        }
        let chunk_bytes = take_rows * row_q8_bytes;
        repack_raw_q8_chunk(
            st,
            stg,
            &stg.q8_buf[..chunk_bytes],
            qs,
            ds,
            base_blk + cur * blks_per_row,
            use_q4,
        )?;
        cur += take_rows;
    }
    Ok(())
}

pub(super) fn alloc_dense_mat(
    slab: &mut VramSlab,
    mat: Qwen4Mat<'_>,
    want_q4: bool,
) -> Result<DenseMat, String> {
    if !mat.cols.is_multiple_of(32) {
        let mut err = String::with_capacity(48);
        write_dense_cols_err_into(&mut err, mat.cols);
        return Err(err);
    }
    let use_q4 = want_q4 && mat.cols.is_multiple_of(128);
    let total = mat.rows * (mat.cols / 32);
    let qs_stride = if use_q4 { 16u64 } else { 32u64 };
    let qs = slab.alloc((total as u64) * qs_stride, 256)?;
    let ds = slab.alloc((total as u64) * 2, 256)?;
    Ok(DenseMat {
        qs,
        ds,
        is_q4: use_q4,
    })
}

fn upload_dense_mat_into(
    st: &mut ComputeState,
    mat: Qwen4Mat<'_>,
    use_q4: bool,
    qs: u64,
    ds: u64,
    base_blk: usize,
    stg: &mut UploadStage,
) -> Result<(), String> {
    if mat.ty == GgmlType::Q8_0 {
        let total = mat.rows * (mat.cols / 32);
        if mat.data.len() != total * 34 {
            let mut err = String::with_capacity(64);
            write_q8_len_err_into(&mut err, mat.data.len(), mat.rows, mat.cols);
            return Err(err);
        }
    }
    upload_dense_mat_slice(
        st,
        mat,
        use_q4,
        DenseMatDst { qs, ds, base_blk },
        0..mat.rows,
        stg,
    )
}

pub(crate) fn upload_dense_group(
    st: &mut ComputeState,
    slab: &mut VramSlab,
    mats: &[Qwen4Mat<'_>],
    want_q4: bool,
    stg: &mut UploadStage,
) -> Result<DenseMat, String> {
    let cols = mats
        .first()
        .ok_or_else(|| String::from("empty dense group"))?
        .cols;
    if (cols % 32) != 0 {
        let mut err = String::with_capacity(48);
        write_dense_cols_err_into(&mut err, cols);
        return Err(err);
    }
    for m in mats {
        if m.cols != cols {
            let mut err = String::with_capacity(56);
            write_dense_group_cols_err_into(&mut err, cols, m.cols);
            return Err(err);
        }
    }
    let use_q4 = want_q4 && (cols % 128) == 0;
    let blks_per_row = cols / 32;
    let total: usize = mats.iter().map(|m| m.rows * blks_per_row).sum();
    let qs_stride = if use_q4 { 16u64 } else { 32u64 };
    let qs = slab.alloc((total as u64) * qs_stride, 256)?;
    let ds = slab.alloc((total as u64) * 2, 256)?;
    let mut base_blk = 0usize;
    for &m in mats {
        upload_dense_mat_into(st, m, use_q4, qs, ds, base_blk, stg)?;
        base_blk += m.rows * blks_per_row;
    }
    Ok(DenseMat {
        qs,
        ds,
        is_q4: use_q4,
    })
}

pub(crate) fn upload_dense_mat(
    st: &mut ComputeState,
    slab: &mut VramSlab,
    mat: Qwen4Mat<'_>,
    want_q4: bool,
    stg: &mut UploadStage,
) -> Result<DenseMat, String> {
    upload_dense_group(st, slab, &[mat], want_q4, stg)
}

pub(super) struct ChainCheckpoint {
    pub(super) count: usize,
    pub(super) chain_open: bool,
    pub(super) pending_qmd: Option<(usize, QmdV203)>,
    pub(super) names: Vec<&'static str>,
    pub(super) err: Option<String>,
}

pub(crate) struct ChainBuilder<'a> {
    pub(crate) base_va: u64,
    pub(crate) sys: &'a GpuSysBuf,
    pub(crate) count: usize,
    pub(crate) cap: usize,
    pub(crate) chain_open: bool,
    pending_qmd: Option<(usize, QmdV203)>,
    pub(super) ts_base_va: u64,
    pub(super) ts_tag_base: u32,
    pub(super) names: Vec<&'static str>,
    pub(super) err: Option<String>,
}

impl<'a> ChainBuilder<'a> {
    pub(crate) fn new(base_va: u64, sys: &'a GpuSysBuf, cap: usize) -> Self {
        Self {
            base_va,
            sys,
            count: 0,
            cap,
            chain_open: false,
            pending_qmd: None,
            ts_base_va: 0,
            ts_tag_base: 0,
            names: Vec::new(),
            err: None,
        }
    }

    pub(super) fn with_prof(
        base_va: u64,
        sys: &'a GpuSysBuf,
        cap: usize,
        ts_base_va: u64,
        ts_tag_base: u32,
    ) -> Self {
        Self::with_prof_reusing(base_va, sys, cap, ts_base_va, ts_tag_base, Vec::new())
    }

    pub(super) fn with_prof_reusing(
        base_va: u64,
        sys: &'a GpuSysBuf,
        cap: usize,
        ts_base_va: u64,
        ts_tag_base: u32,
        mut names: Vec<&'static str>,
    ) -> Self {
        names.clear();
        if ts_base_va != 0 && names.capacity() < cap {
            names.reserve(cap - names.len());
        }
        Self {
            base_va,
            sys,
            count: 0,
            cap,
            chain_open: false,
            pending_qmd: None,
            ts_base_va,
            ts_tag_base,
            names,
            err: None,
        }
    }

    pub(super) fn from_checkpoint(
        base_va: u64,
        sys: &'a GpuSysBuf,
        cap: usize,
        ts_base_va: u64,
        ts_tag_base: u32,
        cp: ChainCheckpoint,
    ) -> Self {
        Self {
            base_va,
            sys,
            count: cp.count,
            cap,
            chain_open: cp.chain_open,
            pending_qmd: cp.pending_qmd,
            ts_base_va,
            ts_tag_base,
            names: cp.names,
            err: cp.err,
        }
    }

    pub(super) fn into_checkpoint(mut self) -> ChainCheckpoint {
        ChainCheckpoint {
            count: self.count,
            chain_open: self.chain_open,
            pending_qmd: self.pending_qmd.take(),
            names: core::mem::take(&mut self.names),
            err: self.err.take(),
        }
    }

    pub(crate) fn flush_pending(&mut self) {
        if let Some((prev_off, prev_qmd)) = self.pending_qmd.take()
            && self.err.is_none()
            && let Err(e) = self.sys.write_bytes(prev_off, &prev_qmd.bytes)
        {
            self.err = Some(e);
        }
    }

    pub(super) fn check_err(&self) -> Result<(), String> {
        if let Some(ref e) = self.err {
            Err(e.clone())
        } else {
            Ok(())
        }
    }

    pub(crate) fn check(&mut self) -> Result<(), String> {
        self.flush_pending();
        self.check_err()
    }

    pub(crate) fn push(
        &mut self,
        kern: &NvKernelBlob,
        prog_va: u64,
        grid_x: u32,
        block_x: u32,
        params: &[u8],
    ) -> usize {
        let idx = self.count;
        assert!(idx < self.cap, "qwen4 QMD capacity exceeded");
        self.count += 1;
        let off = idx * SLOT_STRIDE;
        let qmd_va = self.base_va + off as u64;
        let cbuf_va = qmd_va + 256;

        // Flush previous QMD once with `dependent` already populated (zero per-QMD RMW/flush).
        if let Some((prev_off, mut prev_qmd)) = self.pending_qmd.take() {
            if self.chain_open {
                prev_qmd.set_dependent(qmd_va);
            }
            if self.err.is_none()
                && let Err(e) = self.sys.write_bytes(prev_off, &prev_qmd.bytes)
            {
                self.err = Some(e);
            }
        }

        let mut cbuf = [0u8; 512];
        init_cbuf0_header(&mut cbuf, grid_x, block_x);
        let poff = kern.param_off as usize;
        cbuf[poff..poff + params.len()].copy_from_slice(params);
        if self.err.is_none()
            && let Err(e) = self.sys.write_bytes(off + 256, &cbuf)
        {
            self.err = Some(e);
        }

        let mut qmd = QmdV203::build_kernel(kern, prog_va, cbuf_va, grid_x, block_x);
        if self.ts_base_va != 0 {
            qmd.set_release1_timestamp(
                self.ts_base_va + (idx as u64) * 16,
                self.ts_tag_base + idx as u32,
            );
            self.names.push(kern.name);
        }
        self.pending_qmd = Some((off, qmd));
        self.chain_open = true;
        idx
    }

    pub(crate) fn end_segment(&mut self) -> usize {
        assert!(self.count > 0);
        self.flush_pending();
        self.chain_open = false;
        self.count - 1
    }

    pub(crate) fn param_off(&self, slot: usize, rel: usize) -> usize {
        slot * SLOT_STRIDE + 256 + 0x160 + rel
    }
}

impl Drop for ChainBuilder<'_> {
    fn drop(&mut self) {
        self.flush_pending();
    }
}

#[inline]
pub(super) fn set_slot_grid_x(buf: &GpuSysBuf, off: usize, gx: u32) -> Result<(), String> {
    // `CTA_RASTER_WIDTH` occupies exact 32-bit aligned word MW(415:384) at `QMD_GRID_X_OFF` (48).
    // Callers flush the patched words via `record_patch` or a single segment `flush`.
    buf.write_u32(off + QMD_GRID_X_OFF, gx)?;
    buf.write_u32(off + CBUF_GRID_X_OFF, gx)
}
fn is_supported_dense_ty(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Q8_0
            | GgmlType::Q6K
            | GgmlType::Q5K
            | GgmlType::Q4K
            | GgmlType::Q4_0
            | GgmlType::Q5_0
            | GgmlType::Q2K
            | GgmlType::Iq4Xs
            | GgmlType::F16
            | GgmlType::Bf16
            | GgmlType::F32
    )
}

pub(super) fn check_compat(m: &Qwen4ExpModel<'_>) -> Option<&'static str> {
    let c = &m.config;
    if c.embed_dim != 2048 || c.hc_count != 4 || c.hc_low_rank != 256 {
        return Some("unsupported embed/hc dims");
    }
    if c.n_heads != 16 || c.n_kv_heads != 2 || c.head_dim != 256 || c.rope_dim != 64 {
        return Some("unsupported QSA head dims");
    }
    if c.ssm_d_conv != 4 || c.ssm_d_state != 128 || c.ssm_n_k_heads != 16 || c.ssm_n_v_heads != 32 {
        return Some("unsupported DeltaNet dims");
    }
    if c.n_experts != 256 || c.n_experts_used != 8 || c.ff_exp != 512 || c.ff_shexp != 512 {
        return Some("unsupported MoE dims");
    }
    if !is_supported_dense_ty(m.output.ty)
        || m.output_hc
            .down
            .is_none_or(|w| !is_supported_dense_ty(w.ty))
        || !is_supported_dense_ty(m.output_hc.up.ty)
    {
        return Some("unsupported output head quant");
    }
    for l in &m.layers {
        if l.hc_attn
            .down_inject
            .is_none_or(|w| !is_supported_dense_ty(w.ty))
            || !is_supported_dense_ty(l.hc_attn.up.ty)
            || l.hc_ffn
                .down_inject
                .is_none_or(|w| !is_supported_dense_ty(w.ty))
            || !is_supported_dense_ty(l.hc_ffn.up.ty)
        {
            return Some("unsupported HC quant");
        }
        if let Some(p) = &l.ple
            && (!is_supported_dense_ty(p.key.ty)
                || !is_supported_dense_ty(p.value.ty)
                || c.ple_conv_kernel != 4
                || c.ple_ngram_size != 3)
        {
            return Some("unsupported PLE shape/quant");
        }
        match &l.mixer {
            Qwen4Mixer::DeltaNet(d) => {
                if d.qkv_gate.is_none_or(|w| !is_supported_dense_ty(w.ty))
                    || d.beta_alpha.is_none_or(|w| !is_supported_dense_ty(w.ty))
                    || !is_supported_dense_ty(d.ssm_out.ty)
                {
                    return Some("unsupported DeltaNet quant");
                }
            }
            Qwen4Mixer::Qsa(q) => {
                if !is_supported_dense_ty(q.wq.ty)
                    || !is_supported_dense_ty(q.wk.ty)
                    || !is_supported_dense_ty(q.wv.ty)
                    || !is_supported_dense_ty(q.wo.ty)
                    || q.idx_k_proj.is_none_or(|w| !is_supported_dense_ty(w.ty))
                    || q.idx_q_proj.is_none_or(|w| !is_supported_dense_ty(w.ty))
                {
                    return Some("unsupported QSA quant");
                }
            }
        }
        if !is_supported_dense_ty(l.ffn_gate_inp.ty)
            || l.ffn_gate_shexp
                .is_none_or(|w| !is_supported_dense_ty(w.ty))
            || l.ffn_up_shexp.is_none_or(|w| !is_supported_dense_ty(w.ty))
            || l.ffn_down_shexp
                .is_none_or(|w| !is_supported_dense_ty(w.ty))
            || l.ffn_gate_inp_shexp.is_none()
        {
            return Some("unsupported FFN/shexp quant");
        }
    }
    None
}

pub(crate) fn dense_aligned(m: Qwen4Mat<'_>, want_q4: bool) -> u64 {
    let use_q4 = want_q4 && m.cols.is_multiple_of(128);
    let nb = ((m.rows as u64) * (m.cols as u64)) / 32;
    let qs = if use_q4 { nb * 16 } else { nb * 32 };
    ((qs + 255) & !255) + ((nb * 2 + 255) & !255)
}

pub(super) fn bf16_aligned(m: Qwen4Mat<'_>) -> u64 {
    ((m.rows as u64) * (m.cols as u64) * 2 + 255) & !255
}

pub(super) fn bf16_slice_aligned(n: usize) -> u64 {
    ((n as u64) * 2 + 255) & !255
}

pub(crate) fn f32_aligned(n: usize) -> u64 {
    ((n as u64) * 4 + 255) & !255
}
