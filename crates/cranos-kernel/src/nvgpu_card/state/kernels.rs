use alloc::format;
use alloc::string::String;

use crate::nvgpu_kernels::{self, NvKernelBlob};

use super::types::SharedCardState;

impl SharedCardState {
    pub(in super::super) fn upload_base_kernel_slot(&mut self, idx: usize) -> Result<(), String> {
        match idx {
            0 => self.kernels.vec_add = self.upload_kernel_blob(&nvgpu_kernels::K_VEC_ADD)?,
            1 => self.kernels.bw_read = self.upload_kernel_blob(&nvgpu_kernels::K_BW_READ)?,
            2 => {
                self.kernels.repack_q8_0 = self.upload_kernel_blob(&nvgpu_kernels::K_REPACK_Q8_0)?
            }
            3 => {
                self.kernels.embed_q8_0_f32 =
                    self.upload_kernel_blob(&nvgpu_kernels::K_EMBED_Q8_0_F32)?
            }
            4 => {
                self.kernels.rms_norm_quant_q8_0 =
                    self.upload_kernel_blob(&nvgpu_kernels::K_RMS_NORM_QUANT_Q8_0)?
            }
            5 => {
                self.kernels.quant_f32_to_q8_0 =
                    self.upload_kernel_blob(&nvgpu_kernels::K_QUANT_F32_TO_Q8_0)?
            }
            6 => {
                self.kernels.swiglu_quant_q8_0 =
                    self.upload_kernel_blob(&nvgpu_kernels::K_SWIGLU_QUANT_Q8_0)?
            }
            7 => {
                self.kernels.matvec_q8_0_dp4a =
                    self.upload_kernel_blob(&nvgpu_kernels::K_MATVEC_Q8_0_DP4A)?
            }
            8 => {
                self.kernels.rope_kv_store_f16 =
                    self.upload_kernel_blob(&nvgpu_kernels::K_ROPE_KV_STORE_F16)?
            }
            9 => {
                self.kernels.gqa_attn_f16_hd128 =
                    self.upload_kernel_blob(&nvgpu_kernels::K_GQA_ATTN_F16_HD128)?
            }
            10 => {
                self.kernels.argmax_f32 = self.upload_kernel_blob(&nvgpu_kernels::K_ARGMAX_F32)?
            }
            11 => {
                self.kernels.ui_aurora_1080p =
                    self.upload_kernel_blob(&crate::nvgpu_ui_kernels::K_UI_AURORA_1080P)?
            }
            12 => {
                self.kernels.ui_composite_rect =
                    self.upload_kernel_blob(&crate::nvgpu_ui_kernels::K_UI_COMPOSITE_RECT)?
            }
            13 => {
                self.kernels.ui_frost_box_h =
                    self.upload_kernel_blob(&crate::nvgpu_ui_kernels::K_UI_FROST_BOX_H)?
            }
            14 => {
                self.kernels.ui_frost_box_v_masked =
                    self.upload_kernel_blob(&crate::nvgpu_ui_kernels::K_UI_FROST_BOX_V_MASKED)?
            }
            15 => {
                self.kernels.ui_glass_blur_h =
                    self.upload_kernel_blob(&crate::nvgpu_ui_kernels::K_UI_GLASS_BLUR_H)?
            }
            16 => {
                self.kernels.ui_glass_blur_v_tint =
                    self.upload_kernel_blob(&crate::nvgpu_ui_kernels::K_UI_GLASS_BLUR_V_TINT)?
            }
            _ => {}
        }
        Ok(())
    }

    pub fn upload_kernel_blob(&mut self, blob: &NvKernelBlob) -> Result<u64, String> {
        // Include 16 KiB trailing guard zeros so SM instruction prefetch never faults.
        let alloc_sz = (((blob.code.len() as u64) + 0xFFF) & !0xFFF) + 0x4000;
        if self.code_cur.saturating_add(alloc_sz) > self.code_mem.bytes {
            return Err(format!(
                "shared code VRAM exhausted uploading {}",
                blob.name
            ));
        }
        let va = self.code_mem.address + self.code_cur;
        self.zero_vram_range(va, alloc_sz as usize)?;
        self.upload_bytes_to_vram(va, blob.code)?;
        self.code_cur += alloc_sz;
        Ok(va)
    }
}
