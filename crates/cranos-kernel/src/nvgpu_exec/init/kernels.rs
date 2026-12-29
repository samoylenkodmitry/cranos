use alloc::string::String;

use crate::nvgpu::pramin_write;
use crate::nvgpu_kernels::{self, NvKernelBlob};

use super::super::mmu::{GpuMmu, align_up};
use super::super::state::LoadedKernels;

pub(in crate::nvgpu_exec) fn upload_kernel(
    mmu: &mut GpuMmu,
    k: &NvKernelBlob,
) -> Result<u64, String> {
    // Include 16 KiB trailing guard zeros so SM instruction prefetch never faults.
    let alloc_sz = align_up(k.code.len() as u64, 0x1000) + 0x4000;
    let (va, pa) = mmu.valloc_vram(alloc_sz, 0x1000, true, false)?;
    pramin_write(mmu.bar0, pa, k.code);
    Ok(va)
}

pub(super) fn upload_all_kernels(mmu: &mut GpuMmu) -> Result<LoadedKernels, String> {
    // Upload all precompiled sm_75 SASS kernels into VRAM.
    Ok(LoadedKernels {
        vec_add: upload_kernel(mmu, &nvgpu_kernels::K_VEC_ADD)?,
        bw_read: upload_kernel(mmu, &nvgpu_kernels::K_BW_READ)?,
        repack_q8_0: upload_kernel(mmu, &nvgpu_kernels::K_REPACK_Q8_0)?,
        embed_q8_0_f32: upload_kernel(mmu, &nvgpu_kernels::K_EMBED_Q8_0_F32)?,
        rms_norm_quant_q8_0: upload_kernel(mmu, &nvgpu_kernels::K_RMS_NORM_QUANT_Q8_0)?,
        quant_f32_to_q8_0: upload_kernel(mmu, &nvgpu_kernels::K_QUANT_F32_TO_Q8_0)?,
        swiglu_quant_q8_0: upload_kernel(mmu, &nvgpu_kernels::K_SWIGLU_QUANT_Q8_0)?,
        matvec_q8_0_dp4a: upload_kernel(mmu, &nvgpu_kernels::K_MATVEC_Q8_0_DP4A)?,
        rope_kv_store_f16: upload_kernel(mmu, &nvgpu_kernels::K_ROPE_KV_STORE_F16)?,
        gqa_attn_f16_hd128: upload_kernel(mmu, &nvgpu_kernels::K_GQA_ATTN_F16_HD128)?,
        argmax_f32: upload_kernel(mmu, &nvgpu_kernels::K_ARGMAX_F32)?,
        ui_aurora_1080p: upload_kernel(mmu, &crate::nvgpu_ui_kernels::K_UI_AURORA_1080P)?,
        ui_composite_rect: upload_kernel(mmu, &crate::nvgpu_ui_kernels::K_UI_COMPOSITE_RECT)?,
        ui_frost_box_h: upload_kernel(mmu, &crate::nvgpu_ui_kernels::K_UI_FROST_BOX_H)?,
        ui_frost_box_v_masked: upload_kernel(
            mmu,
            &crate::nvgpu_ui_kernels::K_UI_FROST_BOX_V_MASKED,
        )?,
        ui_glass_blur_h: upload_kernel(mmu, &crate::nvgpu_ui_kernels::K_UI_GLASS_BLUR_H)?,
        ui_glass_blur_v_tint: upload_kernel(mmu, &crate::nvgpu_ui_kernels::K_UI_GLASS_BLUR_V_TINT)?,
    })
}
