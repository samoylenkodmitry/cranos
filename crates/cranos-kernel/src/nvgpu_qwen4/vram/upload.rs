use crate::nvgpu_exec::ComputeState;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_llm::quant::{SimdCaps, dequantize_row, f32_slice_to_bf16_le};
use cranos_llm::{GgmlType, Qwen4Mat};

use super::slab::VramSlab;

pub(crate) struct UploadStage {
    pub(in super::super) raw_va: u64,
    pub(in super::super) q8_qs_va: u64,
    pub(in super::super) q8_ds_va: u64,
    pub(in super::super) chunk_blocks: usize,
    pub(in super::super) repack_q4_prog: u64,
    pub(in super::super) arena_pa: u64,
    pub(in super::super) arena_cap: u64,
    pub(in super::super) arena_gpu_va: u64,
    pub(in super::super) caps: SimdCaps,
    pub(in super::super) row_f32: Vec<f32>,
    pub(in super::super) bf16_buf: Vec<u8>,
    pub(in super::super) d_vals: Vec<f32>,
    pub(in super::super) d_f16: Vec<u16>,
    pub(in super::super) q8_buf: Vec<u8>,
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

pub(in super::super) fn upload_as_bf16(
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

pub(in super::super) fn upload_f32_as_bf16(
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
