use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use crate::nvgpu_3d::{CrnpStageKey, lookup_crnp_key, parse_crnv, upload_shader_stage};
use crate::nvgpu_exec;
use crate::nvgpu_kernels::NvKernelBlob;
use crate::nvgpu_ui;
use crate::vram_arbiter;
use cranos_runtime::kernel_60hz_livewin_gpu_hotpath::write_vulkan_slab_oom_into;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::format_debug_err;
use cranos_runtime::live_surface_batch::FlatHandleMap;
use cranos_runtime::vulkan::{
    AcquiredStereoEyePair, BandPresentOutcome, PhysicalDeviceProperties, StereoSwapchain,
    SubmittedStereoFrame, SurfaceBinding, SurfaceSlotTable, VK_IMAGE_USAGE_COLOR_ATTACHMENT,
    VK_IMAGE_USAGE_SAMPLED, VK_IMAGE_USAGE_STORAGE, VK_IMAGE_USAGE_TRANSFER_SRC, VkDeviceMemory,
    VkFormat, VkImage, VkPipeline, VkResult, VkSwapchain, VramSlab, VulkanDeviceState,
    execute_direct_dma_bands, plan_composite_rects_into, plan_present_subrects_into,
};

use super::state::{
    NativePipeline, NativeVulkanDevice, TOTAL_ZERO_COPY_PRESENTS, ensure_vulkan_slab,
};

impl NativeVulkanDevice {
    pub fn create() -> Result<Self, String> {
        let slab = ensure_vulkan_slab()?;
        let vram_bytes = if vram_arbiter::mode() == vram_arbiter::VramPoolMode::DesktopOnly {
            7952u64 << 20
        } else {
            slab.size
        };
        Ok(Self {
            props: PhysicalDeviceProperties::turing_tu106m(vram_bytes, 256u64 << 20),
            state: VulkanDeviceState::new(),
            vram: VramSlab::new(slab.gpu_va, slab.size),
            pipelines: FlatHandleMap::with_capacity(16),
            next_pipeline: 1,
            submit_pb: Vec::with_capacity(192),
            submit_transient_vram: Vec::new(),
            present_calls_scratch: Vec::new(),
            composite_calls_scratch: Vec::new(),
            venus_replies_scratch: Vec::new(),
        })
    }

    pub fn vram_used_bytes(&self) -> u64 {
        self.vram.used_bytes()
    }

    pub fn alloc_vram(&mut self, size_bytes: u64, align: u64) -> Result<VkDeviceMemory, String> {
        self.vram
            .alloc(&mut self.state, size_bytes, align)
            .map_err(|_| {
                let mut out = String::with_capacity(80);
                write_vulkan_slab_oom_into(
                    &mut out,
                    size_bytes >> 10,
                    self.vram.free_bytes() >> 10,
                    self.vram.largest_free_block() >> 10,
                );
                out
            })
    }

    pub fn free_vram(&mut self, mem: VkDeviceMemory) -> Result<(), String> {
        self.vram
            .free(&mut self.state, mem)
            .map_err(|r| format_debug_err("VRAM sub-allocator free failed: ", &r))
    }

    pub fn upload_memory(
        &self,
        mem: VkDeviceMemory,
        offset: u64,
        bytes: &[u8],
    ) -> Result<(), String> {
        let alloc = self
            .state
            .memories
            .get(&mem)
            .ok_or_else(|| String::from("invalid VkDeviceMemory"))?;
        let end = offset
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| String::from("upload range overflow"))?;
        if end > alloc.size_bytes {
            return Err(String::from("upload exceeds VkDeviceMemory size"));
        }
        nvgpu_exec::with_compute(|st| st.upload_bytes_to_vram(alloc.gpu_va + offset, bytes))
    }

    pub fn download_memory(
        &self,
        mem: VkDeviceMemory,
        offset: u64,
        out: &mut [u8],
    ) -> Result<(), String> {
        let alloc = self
            .state
            .memories
            .get(&mem)
            .ok_or_else(|| String::from("invalid VkDeviceMemory"))?;
        let end = offset
            .checked_add(out.len() as u64)
            .ok_or_else(|| String::from("download range overflow"))?;
        if end > alloc.size_bytes {
            return Err(String::from("download exceeds VkDeviceMemory size"));
        }
        nvgpu_exec::with_compute(|st| st.download_bytes_from_vram(alloc.gpu_va + offset, out))
    }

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

    /// Allocates a multi-buffered `DEVICE_LOCAL` VRAM swapchain ready for zero-copy PDISP scanout.
    /// Rolls back all previously allocated buffers if any image allocation fails.
    pub fn create_swapchain_vram(
        &mut self,
        width: u32,
        height: u32,
        format: VkFormat,
        image_count: usize,
    ) -> Result<(VkSwapchain, Vec<(VkImage, VkDeviceMemory)>), String> {
        self.create_swapchain_vram_with_pitch(width, height, format, image_count, None)
    }

    /// Allocates a multi-buffered `DEVICE_LOCAL` VRAM swapchain with an optional explicit padded
    /// row pitch in bytes, rolling back all allocated buffers on any failure.
    pub fn create_swapchain_vram_with_pitch(
        &mut self,
        width: u32,
        height: u32,
        format: VkFormat,
        image_count: usize,
        explicit_pitch_bytes: Option<u32>,
    ) -> Result<(VkSwapchain, Vec<(VkImage, VkDeviceMemory)>), String> {
        let count = image_count.clamp(2, 4);
        let mut pairs: Vec<(VkImage, VkDeviceMemory)> = Vec::with_capacity(count);
        let mut handles: Vec<VkImage> = Vec::with_capacity(count);
        let usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT
            | VK_IMAGE_USAGE_STORAGE
            | VK_IMAGE_USAGE_SAMPLED
            | VK_IMAGE_USAGE_TRANSFER_SRC;
        let rollback = |this: &mut Self, allocated: Vec<(VkImage, VkDeviceMemory)>| {
            for (img, mem) in allocated {
                let _ = this.state.destroy_image(img);
                let _ = this.free_vram(mem);
            }
        };
        for _ in 0..count {
            let img_res = match explicit_pitch_bytes {
                Some(pitch) => self
                    .state
                    .create_image_with_pitch(width, height, format, usage, pitch),
                None => self.state.create_image(width, height, format, usage),
            };
            let img = match img_res {
                Ok(img) => img,
                Err(r) => {
                    rollback(self, pairs);
                    return Err(format_debug_err("swapchain create_image failed: ", &r));
                }
            };
            let bytes = self.state.image_byte_size(img).unwrap_or(0);
            let mem = match self.alloc_vram(bytes, 4096) {
                Ok(mem) => mem,
                Err(e) => {
                    let _ = self.state.destroy_image(img);
                    rollback(self, pairs);
                    return Err(e);
                }
            };
            if let Err(r) = self.state.bind_image_memory(img, mem, 0) {
                let _ = self.state.destroy_image(img);
                let _ = self.free_vram(mem);
                rollback(self, pairs);
                return Err(format_debug_err("swapchain bind_image_memory failed: ", &r));
            }
            handles.push(img);
            pairs.push((img, mem));
        }
        match self.state.create_swapchain(width, height, format, handles) {
            Ok(sc) => Ok((sc, pairs)),
            Err(r) => {
                rollback(self, pairs);
                Err(format_debug_err("create_swapchain failed: ", &r))
            }
        }
    }

    /// Presents one acquired swapchain image directly from VRAM to PDISP GOP scanout (`0` CPU copy).
    pub fn queue_present_swapchain(
        &mut self,
        swapchain: VkSwapchain,
        image_index: u32,
        dst_x: u32,
        dst_y: u32,
        pace_vsync: bool,
    ) -> Result<nvgpu_ui::PresentStats, String> {
        let img = self
            .state
            .record_swapchain_present(swapchain, image_index)
            .map_err(|r| format_debug_err("swapchain present failed: ", &r))?;
        self.queue_present_khr(img, dst_x, dst_y, pace_vsync)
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

    /// Destroys a VRAM-backed swapchain and reclaims all of its images and VRAM blocks.
    pub fn destroy_swapchain_vram(
        &mut self,
        swapchain: VkSwapchain,
        backing: &[(VkImage, VkDeviceMemory)],
    ) {
        let _ = self.state.destroy_swapchain(swapchain);
        for &(img, mem) in backing {
            let _ = self.state.destroy_image(img);
            let _ = self.free_vram(mem);
        }
    }

    /// Presents one acquired swapchain image across all unoccluded visible sub-rectangles of a
    /// generation-bound compositor surface slot straight from VRAM to PDISP GOP scanout (`0` CPU
    /// bytes copied). Rejects closed windows or reused slots without painting.
    pub fn present_swapchain_to_surface(
        &mut self,
        swapchain: VkSwapchain,
        image_index: u32,
        binding: SurfaceBinding,
        slots: &SurfaceSlotTable,
        pace_vsync: bool,
    ) -> Result<nvgpu_ui::PresentStats, String> {
        let target = slots
            .resolve(binding)
            .ok_or_else(|| String::from("surface lost or generation mismatch"))?;
        let img = self
            .state
            .swapchains
            .get(&swapchain)
            .ok_or_else(|| String::from("invalid swapchain"))?
            .images
            .get(image_index as usize)
            .copied()
            .ok_or_else(|| String::from("swapchain image index out of range"))?;
        let (src_va, desc) = self
            .state
            .image_gpu_va(img)
            .ok_or_else(|| String::from("unbound swapchain VkImage"))?;
        let mut calls = core::mem::take(&mut self.present_calls_scratch);
        let res = (|| -> Result<nvgpu_ui::PresentStats, String> {
            plan_present_subrects_into(src_va, desc, target, &mut calls)
                .map_err(|r| format_debug_err("plan_present_subrects failed: ", &r))?;
            let cur_seq = TOTAL_ZERO_COPY_PRESENTS.load(Ordering::Acquire);
            if calls.is_empty() {
                let _ = self
                    .state
                    .record_swapchain_present(swapchain, image_index)
                    .map_err(|r| format_debug_err("swapchain present failed: ", &r))?;
                self.state.total_presents = self.state.total_presents.saturating_add(1);
                return Ok(nvgpu_ui::PresentStats {
                    elapsed_us: 0,
                    skipped_busy: false,
                    present_seq: cur_seq,
                });
            }
            let mut last_err: Option<String> = None;
            let band_res = execute_direct_dma_bands(&calls, pace_vsync, cur_seq, |call, pace| {
                match nvgpu_ui::present_vram_subrect(
                    call.src_va,
                    call.src_stride_bytes,
                    call.src_x,
                    call.src_y,
                    call.dst_x,
                    call.dst_y,
                    call.width,
                    call.height,
                    pace,
                ) {
                    Ok(s) => Ok(BandPresentOutcome {
                        elapsed_us: s.elapsed_us,
                        skipped_busy: s.skipped_busy,
                        present_seq: s.present_seq,
                    }),
                    Err(e) => {
                        last_err = Some(e);
                        Err(VkResult::ErrorDeviceLost)
                    }
                }
            });
            match band_res {
                Ok(stats) => {
                    let _ = self
                        .state
                        .record_swapchain_present(swapchain, image_index)
                        .map_err(|r| format_debug_err("swapchain present failed: ", &r))?;
                    self.state.total_presents = self.state.total_presents.saturating_add(1);
                    TOTAL_ZERO_COPY_PRESENTS.fetch_add(1, Ordering::Relaxed);
                    Ok(nvgpu_ui::PresentStats {
                        elapsed_us: stats.elapsed_us,
                        skipped_busy: false,
                        present_seq: stats.present_seq,
                    })
                }
                Err((VkResult::NotReady, partial)) => Ok(nvgpu_ui::PresentStats {
                    elapsed_us: partial.elapsed_us,
                    skipped_busy: true,
                    present_seq: partial.present_seq,
                }),
                Err((r, _)) => {
                    Err(last_err.unwrap_or_else(|| format_debug_err("present failed: ", &r)))
                }
            }
        })();
        calls.clear();
        if calls.capacity() <= 128 {
            self.present_calls_scratch = calls;
        }
        res
    }

    /// Composites an acquired swapchain image across all unoccluded visible sub-rectangles of a
    /// generation-bound compositor surface slot into a target `DEVICE_LOCAL` desktop VRAM surface
    /// via `sm_75` `ui_composite_rect` (stride in **pixels**, `0` CPU bytes copied).
    pub fn composite_swapchain_to_vram(
        &mut self,
        swapchain: VkSwapchain,
        image_index: u32,
        dst_va: u64,
        dst_pitch_px: u32,
        binding: SurfaceBinding,
        slots: &SurfaceSlotTable,
    ) -> Result<usize, String> {
        let target = slots
            .resolve(binding)
            .ok_or_else(|| String::from("surface lost or generation mismatch"))?;
        let img = self
            .state
            .swapchains
            .get(&swapchain)
            .ok_or_else(|| String::from("invalid swapchain"))?
            .images
            .get(image_index as usize)
            .copied()
            .ok_or_else(|| String::from("swapchain image index out of range"))?;
        let (src_va, desc) = self
            .state
            .image_gpu_va(img)
            .ok_or_else(|| String::from("unbound swapchain VkImage"))?;
        let mut calls = core::mem::take(&mut self.composite_calls_scratch);
        let res = (|| -> Result<usize, String> {
            plan_composite_rects_into(src_va, desc, target, &mut calls)
                .map_err(|r| format_debug_err("plan_composite_rects failed: ", &r))?;
            for call in &calls {
                nvgpu_ui::composite_vram_rect(
                    dst_va,
                    dst_pitch_px,
                    call.src_va,
                    call.src_pitch_px,
                    call.dst_x,
                    call.dst_y,
                    call.src_x,
                    call.src_y,
                    call.width,
                    call.height,
                    call.blend,
                    call.swap_rb,
                    call.straight_alpha,
                    call.opacity,
                )?;
            }
            let _ = self
                .state
                .record_swapchain_present(swapchain, image_index)
                .map_err(|r| format_debug_err("swapchain present failed: ", &r))?;
            self.state.total_presents = self.state.total_presents.saturating_add(1);
            if !calls.is_empty() {
                TOTAL_ZERO_COPY_PRESENTS.fetch_add(1, Ordering::Relaxed);
            }
            Ok(calls.len())
        })();
        calls.clear();
        if calls.capacity() <= 128 {
            self.composite_calls_scratch = calls;
        }
        res
    }

    /// Pairs left + right eye VRAM swapchains for direct bare-metal stereo VR submission.
    pub fn create_stereo_swapchain(
        &self,
        left: VkSwapchain,
        right: VkSwapchain,
    ) -> Result<StereoSwapchain, String> {
        StereoSwapchain::new(&self.state, left, right)
            .map_err(|r| format_debug_err("create_stereo_swapchain failed: ", &r))
    }

    pub fn acquire_stereo_pair(
        &mut self,
        stereo: &mut StereoSwapchain,
    ) -> Result<AcquiredStereoEyePair, String> {
        stereo
            .acquire_pair(&mut self.state)
            .map_err(|r| format_debug_err("acquire_stereo_pair failed: ", &r))
    }

    pub fn submit_stereo_pair(
        &mut self,
        stereo: &mut StereoSwapchain,
        left_index: u32,
        right_index: u32,
    ) -> Result<SubmittedStereoFrame, String> {
        let frame = stereo
            .submit_pair(&mut self.state, left_index, right_index)
            .map_err(|r| format_debug_err("submit_stereo_pair failed: ", &r))?;
        TOTAL_ZERO_COPY_PRESENTS.fetch_add(2, Ordering::Relaxed);
        Ok(frame)
    }
}
