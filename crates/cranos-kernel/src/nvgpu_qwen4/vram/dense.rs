use crate::nvgpu_exec::ComputeState;
use crate::nvgpu_kernels;
use crate::nvgpu_qwen4_v2_kernels as qk2;
use alloc::string::String;
use cranos_llm::quant::{dequantize_row, quantize_f32_row_to_raw_q8_0};
use cranos_llm::{GgmlType, Qwen4Mat};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    write_dense_cols_err_into, write_dense_group_cols_err_into, write_q8_len_err_into,
};

use super::super::kernels::DenseMat;
use super::slab::{VramSlab, wr32, wr64};
use super::upload::UploadStage;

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
pub(in super::super) struct DenseMatDst {
    pub(in super::super) qs: u64,
    pub(in super::super) ds: u64,
    pub(in super::super) base_blk: usize,
}

pub(in super::super) fn upload_dense_mat_slice(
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

pub(in super::super) fn alloc_dense_mat(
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
