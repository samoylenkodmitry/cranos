use alloc::string::String;

use crate::nvgpu_3d::{CrnpStageKey, lookup_crnp_key, parse_crnv, upload_shader_stage};
use crate::nvgpu_exec;
use crate::nvgpu_kernels::NvKernelBlob;
use cranos_runtime::vulkan::VkPipeline;

use super::super::state::{NativePipeline, NativeVulkanDevice};

impl NativeVulkanDevice {
    #[expect(clippy::too_many_arguments)]
    pub fn create_graphics_pipeline(
        &mut self,
        vs_hdr: &[u32; 32],
        vs_code: &[u8],
        vs_gprs: u32,
        fs_hdr: &[u32; 32],
        fs_code: &[u8],
        fs_gprs: u32,
        alpha_blend: bool,
    ) -> Result<VkPipeline, String> {
        let vs_mem = self.alloc_vram((128 + vs_code.len() + 255) as u64, 256)?;
        let fs_mem = match self.alloc_vram((128 + fs_code.len() + 255) as u64, 256) {
            Ok(m) => m,
            Err(e) => {
                let _ = self.free_vram(vs_mem);
                return Err(e);
            }
        };
        let vs_va = self.state.memories.get(&vs_mem).unwrap().gpu_va;
        let fs_va = self.state.memories.get(&fs_mem).unwrap().gpu_va;
        if let Err(e) = nvgpu_exec::with_compute(|st| {
            upload_shader_stage(st, vs_va, vs_hdr, vs_code)?;
            upload_shader_stage(st, fs_va, fs_hdr, fs_code)?;
            Ok(())
        }) {
            let _ = self.free_vram(vs_mem);
            let _ = self.free_vram(fs_mem);
            return Err(e);
        }
        let handle = VkPipeline(self.next_pipeline);
        self.next_pipeline += 1;
        self.pipelines.insert(
            handle.0,
            NativePipeline::Graphics {
                vs_mem,
                fs_mem,
                vs_va,
                vs_gprs,
                fs_va,
                fs_gprs,
                alpha_blend,
            },
        );
        Ok(handle)
    }

    /// Loads precompiled `sm_75` vertex and pixel stages directly from a `CRNP` shader archive.
    #[allow(dead_code)]
    pub fn create_graphics_pipeline_from_crnp(
        &mut self,
        pack: &[u8],
        vs_key: CrnpStageKey,
        fs_key: CrnpStageKey,
        alpha_blend: bool,
    ) -> Result<VkPipeline, String> {
        let vs_raw = lookup_crnp_key(pack, vs_key)
            .ok_or_else(|| String::from("vertex stage not found in CRNP archive"))?;
        let fs_raw = lookup_crnp_key(pack, fs_key)
            .ok_or_else(|| String::from("pixel stage not found in CRNP archive"))?;
        let vs = parse_crnv(vs_raw).ok_or_else(|| String::from("corrupt vertex CRNV blob"))?;
        let fs = parse_crnv(fs_raw).ok_or_else(|| String::from("corrupt pixel CRNV blob"))?;
        self.create_graphics_pipeline(
            &vs.hdr,
            vs.code,
            vs.num_gprs,
            &fs.hdr,
            fs.code,
            fs.num_gprs,
            alpha_blend,
        )
    }

    pub fn create_compute_pipeline(
        &mut self,
        kernel: &'static NvKernelBlob,
        params: &[u8],
        block_x: u32,
    ) -> Result<VkPipeline, String> {
        if params.len() > 64 {
            return Err(String::from("compute parameter block > 64 B"));
        }
        let prog_mem = self.alloc_vram((kernel.code.len() + 255) as u64, 256)?;
        let prog_va = self.state.memories.get(&prog_mem).unwrap().gpu_va;
        if let Err(e) = nvgpu_exec::with_compute(|st| st.upload_bytes_to_vram(prog_va, kernel.code))
        {
            let _ = self.free_vram(prog_mem);
            return Err(e);
        }
        let mut param_bytes = [0u8; 64];
        param_bytes[..params.len()].copy_from_slice(params);
        let handle = VkPipeline(self.next_pipeline);
        self.next_pipeline += 1;
        self.pipelines.insert(
            handle.0,
            NativePipeline::Compute {
                prog_mem,
                prog_va,
                kernel,
                param_bytes,
                param_len: params.len(),
                block_x,
            },
        );
        Ok(handle)
    }

    pub fn destroy_pipeline(&mut self, pipeline: VkPipeline) -> bool {
        let Some(p) = self.pipelines.remove(pipeline.0) else {
            return false;
        };
        match p {
            NativePipeline::Graphics { vs_mem, fs_mem, .. } => {
                let _ = self.free_vram(vs_mem);
                let _ = self.free_vram(fs_mem);
            }
            NativePipeline::Compute { prog_mem, .. } => {
                let _ = self.free_vram(prog_mem);
            }
        }
        true
    }
}
