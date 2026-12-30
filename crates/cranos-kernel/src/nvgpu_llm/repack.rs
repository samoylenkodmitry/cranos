use alloc::string::String;

use cranos_runtime::kernel_llm_loader_audio_idt_hotpath::append_invalid_q8_len_err_into;

use super::Q8MatGpu;
use crate::kprintln;
use crate::nvgpu_exec::ComputeState;
use crate::nvgpu_kernels;
use crate::nvgpu_qwen4::VramSlab;

#[inline]
pub(super) fn wr32_le(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub(super) fn wr64_le(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub(super) fn wr_f32_le(buf: &mut [u8], off: usize, v: f32) {
    wr32_le(buf, off, v.to_bits());
}

#[inline]
pub(super) fn align256(n: u64) -> u64 {
    (n + 255) & !255
}

#[inline]
pub(super) fn f32_slab_bytes(len: usize) -> u64 {
    align256((len as u64) * 4)
}

#[inline]
fn q8_block_count_len(byte_len: usize) -> Result<u64, String> {
    if !byte_len.is_multiple_of(34) {
        let mut msg = String::with_capacity(44);
        append_invalid_q8_len_err_into(byte_len, &mut msg);
        return Err(msg);
    }
    Ok((byte_len / 34) as u64)
}

#[inline]
pub(super) fn q8_slab_bytes_len(byte_len: usize) -> Result<u64, String> {
    let blocks = q8_block_count_len(byte_len)?;
    Ok(align256(blocks * 32) + align256(blocks * 2))
}

#[inline]
pub(super) fn q8_slab_bytes(raw: &[u8]) -> Result<u64, String> {
    q8_slab_bytes_len(raw.len())
}

pub(super) fn alloc_q8_len_in_slab(
    slab: &mut VramSlab,
    byte_len: usize,
) -> Result<Q8MatGpu, String> {
    let blocks = q8_block_count_len(byte_len)?;
    let qs_va = slab.alloc(blocks * 32, 256)?;
    let ds_va = slab.alloc(blocks * 2, 256)?;
    Ok(Q8MatGpu { qs_va, ds_va })
}

pub(super) fn alloc_q8_in_slab(slab: &mut VramSlab, raw: &[u8]) -> Result<Q8MatGpu, String> {
    alloc_q8_len_in_slab(slab, raw.len())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn repack_q8_phys_chunk(
    st: &mut ComputeState,
    slice_pa: u64,
    mat: Q8MatGpu,
    blk_done: usize,
    take_blks: usize,
    raw_stage_va: u64,
    arena_pa: u64,
    arena_cap: u64,
    arena_gpu_va: u64,
) -> Result<(), String> {
    let byte_len = take_blks * 34;
    if arena_gpu_va != 0
        && slice_pa >= arena_pa
        && slice_pa.saturating_add(byte_len as u64) <= arena_pa.saturating_add(arena_cap)
    {
        let src_va = arena_gpu_va + (slice_pa - arena_pa);
        st.dma_copy_sync(raw_stage_va, src_va, byte_len)?;
    } else {
        let slice = unsafe { core::slice::from_raw_parts(slice_pa as *const u8, byte_len) };
        st.upload_bytes_to_vram(raw_stage_va, slice)?;
    }
    let mut p = [0u8; 28];
    wr64_le(&mut p, 0, raw_stage_va);
    wr64_le(&mut p, 8, mat.qs_va + (blk_done as u64) * 32);
    wr64_le(&mut p, 16, mat.ds_va + (blk_done as u64) * 2);
    wr32_le(&mut p, 24, take_blks as u32);
    let repack_prog = st.kernels.repack_q8_0;
    let dst_qs = mat.qs_va + (blk_done as u64) * 32;
    let dst_ds = mat.ds_va + (blk_done as u64) * 2;
    let res = st.launch_single_sync(
        &nvgpu_kernels::K_REPACK_Q8_0,
        repack_prog,
        (take_blks as u32).div_ceil(128),
        128,
        &p,
    );
    if res.is_err() {
        kprintln!(
            "[nvgpu-llm] repack_q8_0 fault args: raw_stage_va={:#x} dst_qs={:#x} dst_ds={:#x} arena_gpu_va={:#x} blk_done={} take_blks={} prog_va={:#x}",
            raw_stage_va,
            dst_qs,
            dst_ds,
            arena_gpu_va,
            blk_done,
            take_blks,
            repack_prog
        );
    }
    res
}

#[allow(clippy::too_many_arguments)]
pub(super) fn repack_q8_chunk(
    st: &mut ComputeState,
    raw_q8: &[u8],
    mat: Q8MatGpu,
    blk_done: usize,
    take_blks: usize,
    raw_stage_va: u64,
    arena_pa: u64,
    arena_cap: u64,
    arena_gpu_va: u64,
) -> Result<(), String> {
    let byte_start = blk_done * 34;
    let byte_len = take_blks * 34;
    let slice = &raw_q8[byte_start..byte_start + byte_len];
    repack_q8_phys_chunk(
        st,
        slice.as_ptr() as u64,
        mat,
        blk_done,
        take_blks,
        raw_stage_va,
        arena_pa,
        arena_cap,
        arena_gpu_va,
    )
}
