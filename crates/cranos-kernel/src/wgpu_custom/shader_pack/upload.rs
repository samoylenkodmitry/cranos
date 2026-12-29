use crate::nvgpu_3d;
use crate::nvgpu_exec;
use crate::vram_arbiter;

use super::super::resources::UploadedStage;
use super::super::state::{recycle_byte_scratch, take_byte_scratch};

pub(in super::super) fn upload_crnv_blob_parsed(
    blob: &nvgpu_3d::CrnvBlob<'_>,
) -> Option<UploadedStage> {
    if !nvgpu_exec::is_compute_ready() || !vram_arbiter::can_submit_ui_gpu() {
        return None;
    }
    if !nvgpu_3d::is_supported_sm(blob.sm) {
        return None;
    }
    if let Some(active_sm) = crate::gpu_hal::active_nvidia_sm()
        && blob.sm != active_sm
    {
        return None;
    }
    // Trailing 256 B guard keeps Turing SM instruction prefetch within mapped VRAM.
    let need = (128 + ((blob.code.len() + 127) & !127) + 256) as u64;
    let slice = vram_arbiter::alloc_ui_vram(need, 128).ok()?;
    let const_slice = if !blob.const_data.is_empty() {
        let cneed = ((blob.const_data.len() + 255) & !255) as u64;
        let Ok(cslice) = vram_arbiter::alloc_ui_vram(cneed, 256) else {
            if slice.pool_alloc_id != 0 {
                vram_arbiter::free_persistent_ui_slice(slice);
            }
            return None;
        };
        let cneed_usize = cneed as usize;
        let upload_res = if cneed_usize <= 1024 {
            let mut stack_padded = [0u8; 1024];
            stack_padded[..blob.const_data.len()].copy_from_slice(blob.const_data);
            nvgpu_exec::with_compute(|st| {
                st.upload_bytes_to_vram(cslice.gpu_va, &stack_padded[..cneed_usize])
            })
        } else {
            let mut padded = take_byte_scratch(cneed_usize, true);
            padded[..blob.const_data.len()].copy_from_slice(blob.const_data);
            let res =
                nvgpu_exec::with_compute(|st| st.upload_bytes_to_vram(cslice.gpu_va, &padded));
            recycle_byte_scratch(padded);
            res
        };
        if upload_res.is_err() {
            if cslice.pool_alloc_id != 0 {
                vram_arbiter::free_persistent_ui_slice(cslice);
            }
            if slice.pool_alloc_id != 0 {
                vram_arbiter::free_persistent_ui_slice(slice);
            }
            return None;
        }
        Some(cslice)
    } else {
        None
    };
    if nvgpu_exec::with_compute(|st| {
        nvgpu_3d::upload_shader_stage(st, slice.gpu_va, &blob.hdr, blob.code)
    })
    .is_err()
    {
        if let Some(cs) = const_slice
            && cs.pool_alloc_id != 0
        {
            vram_arbiter::free_persistent_ui_slice(cs);
        }
        if slice.pool_alloc_id != 0 {
            vram_arbiter::free_persistent_ui_slice(slice);
        }
        return None;
    }
    Some(UploadedStage {
        hdr_va: slice.gpu_va,
        code_bytes: blob.code.len() as u32,
        num_gprs: blob.num_gprs,
        slm_size: blob.slm_size,
        const_va: const_slice.map_or(0, |s| s.gpu_va),
        const_size: const_slice.map_or(0, |s| s.size as u32),
        hdr_slice: Some(slice),
        const_slice,
    })
}

pub(super) fn upload_crnv_blob(raw: &[u8]) -> Option<UploadedStage> {
    let blob = nvgpu_3d::parse_crnv(raw)?;
    upload_crnv_blob_parsed(&blob)
}
