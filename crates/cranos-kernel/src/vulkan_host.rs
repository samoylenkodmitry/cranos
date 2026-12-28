//! Bare-metal CranOS Native Vulkan 1.2 Execution Engine & Zero-Copy VRAM-to-PDISP Scanout (Phase 6).
//!
//! Runs directly on the NVIDIA Turing (`TU106M`, `sm_75`) GSP-RM hardware engines with
//! **zero Linux `gpu-service` micro-VM**:
//! - `TURING_A` (`0xC597`) 3D graphics render passes (`vkBeginRenderPass` .. `vkCmdDraw`)
//! - `TURING_COMPUTE_A` (`0xC5C0`) compute pipelines (`vkCmdDispatch`)
//! - `TURING_DMA_COPY_A` (`0xC5B5`) transfer queue (`vkCmdCopyBuffer`) and zero-copy
//!   VRAM-to-PDISP scanout (`vkQueuePresentKHR` -> `nvgpu_ui::present_vram_rect`)
//! - Native VirtIO-GPU Venus (`vn_protocol`) binary wire command stream decoder/executor.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::cpu;
use crate::nvgpu;
use crate::nvgpu_3d::{
    ATTR_FMT_R32_G32, ATTR_FMT_R32_G32_B32_A32, ATTR_NUM_FLOAT, BEGIN_OP_TRIANGLES,
    BIND_GROUP_PIXEL, BIND_GROUP_VERTEX, CrnpStageKey, GraphicsPipelineState, SHADER_TYPE_PIXEL,
    SHADER_TYPE_VERTEX, SamplerAddress, SamplerFilter, TicDesc, TscDesc, ZT_FORMAT_ZF32,
    emit_bind_cbuf, emit_bind_color_target_pitch, emit_bind_depth_target, emit_bind_index_buffer,
    emit_bind_shader_stage, emit_bind_tex_pools, emit_bind_vertex_stream, emit_clear_color,
    emit_clear_depth_stencil, emit_depth_func, emit_draw_arrays_instanced,
    emit_draw_indexed_instanced, emit_flush_wfi, emit_init_3d_context, emit_invalidate_shaders,
    emit_scissor, emit_vertex_attr, emit_viewport, encode_vertex_attr, fnv1a64, lookup_crnp_key,
    parse_crnv, upload_shader_stage,
};
use crate::nvgpu_3d_shaders;
use crate::nvgpu_exec;
use crate::nvgpu_kernels::NvKernelBlob;
use crate::nvgpu_ui;
use crate::nvgpu_ui_kernels;
use crate::sync::SpinMutex;
use crate::vram_arbiter::{self, UiVramSlice};
use cranos_runtime::kernel_60hz_livewin_gpu_hotpath::write_vulkan_slab_oom_into;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::format_debug_err;
use cranos_runtime::live_surface_batch::{FlatHandleMap, decode_hex_into, write_hex_lower};
use cranos_runtime::vr_livewin_gpucomp_hotpath::{
    VulkanSelfTestSnapshot, VulkanStatusSnapshot, write_venus_exec_json_prefix_into,
    write_vulkan_selftest_json_into, write_vulkan_status_json_into,
};
use cranos_runtime::vulkan::{
    AcquiredStereoEyePair, BandPresentOutcome, CommandBuffer, CompositeDestination,
    CompositeRectCall, DisplayRect, PhysicalDeviceProperties, PresentSubrectCall, RecordedCmd,
    StereoSwapchain, SubmittedStereoFrame, SurfaceBinding, SurfacePresentPlan, SurfaceSlotTable,
    SwapchainSurfaceTarget, VK_API_VERSION_1_2, VK_BUFFER_USAGE_INDEX_BUFFER,
    VK_BUFFER_USAGE_TRANSFER_DST, VK_BUFFER_USAGE_TRANSFER_SRC, VK_BUFFER_USAGE_UNIFORM_BUFFER,
    VK_BUFFER_USAGE_VERTEX_BUFFER, VK_IMAGE_USAGE_COLOR_ATTACHMENT, VK_IMAGE_USAGE_SAMPLED,
    VK_IMAGE_USAGE_STORAGE, VK_IMAGE_USAGE_TRANSFER_SRC, VN_CMD_FLAG_GENERATE_REPLY, VenusBackend,
    VenusCommand, VenusPresentOp, VenusSession, VkAttachmentLoadOp, VkDeviceMemory, VkFence,
    VkFormat, VkImage, VkPipeline, VkPipelineBindPoint, VkResult, VkSemaphore, VkSwapchain,
    VramSlab, VulkanDeviceState, decode_venus_replies, encode_venus_command,
    execute_direct_dma_bands, execute_venus_session_into, plan_composite_rects_into,
    plan_present_subrects_into, teardown_venus_session,
};

static VULKAN_SLAB: SpinMutex<Option<UiVramSlice>> = SpinMutex::new(None);
static BENCH_BUSY: AtomicBool = AtomicBool::new(false);
static TOTAL_SUBMITS: AtomicU64 = AtomicU64::new(0);
static TOTAL_RENDER_PASSES: AtomicU64 = AtomicU64::new(0);
static TOTAL_COMPUTE_DISPATCHES: AtomicU64 = AtomicU64::new(0);
static TOTAL_DMA_COPIES: AtomicU64 = AtomicU64::new(0);
static TOTAL_ZERO_COPY_PRESENTS: AtomicU64 = AtomicU64::new(0);
static TOTAL_VENUS_CMDS: AtomicU64 = AtomicU64::new(0);
static LAST_RENDER_US: AtomicU64 = AtomicU64::new(0);
static LAST_COMPUTE_US: AtomicU64 = AtomicU64::new(0);
static LAST_DMA_US: AtomicU64 = AtomicU64::new(0);
static LAST_PRESENT_US: AtomicU64 = AtomicU64::new(0);
static LAST_VENUS_US: AtomicU64 = AtomicU64::new(0);

/// Resets cached Vulkan slab handle after GPU teardown/re-init.
pub fn reset_slab() {
    *VULKAN_SLAB.lock() = None;
}

fn gpu_leased_to_vm() -> bool {
    crate::gpu_bridge::is_service_ready()
        || crate::gpu_bridge::is_service_stopping()
        || crate::gpu_bridge::is_direct_gpu_active()
}

/// Ensures bare-metal Turing GSP-RM + `nvgpu_exec` + `nvgpu_ui` + `0xC597` 3D engine are live.
/// Refuses to interfere if an active Linux `gpu-service` VM currently owns PCIe passthrough.
pub fn ensure_turing_ready() -> Result<u64, String> {
    if gpu_leased_to_vm() {
        return Err(String::from(
            "GPU is currently leased to Linux gpu-service VM; stop Venus guest apps first",
        ));
    }
    let t0 = cpu::now_nanos();
    if !nvgpu_exec::is_compute_ready() || !nvgpu_ui::is_ready() {
        let _ = nvgpu::init_gsp()?;
    }
    if !vram_arbiter::can_submit_ui_gpu() {
        return Err(String::from("GPU busy with LLM decode batch or not ready"));
    }
    nvgpu_exec::with_compute(|st| st.ensure_turing_3d())?;
    Ok(cpu::now_nanos().saturating_sub(t0) / 1000)
}

fn ensure_vulkan_slab() -> Result<UiVramSlice, String> {
    let mut guard = VULKAN_SLAB.lock();
    if let Some(slice) = *guard {
        return Ok(slice);
    }
    let slab_bytes = vram_arbiter::vulkan_slab_bytes();
    let slice = vram_arbiter::alloc_ui_vram(slab_bytes, 4096)?;
    *guard = Some(slice);
    Ok(slice)
}

#[derive(Clone, Copy)]
enum NativePipeline {
    Graphics {
        vs_mem: VkDeviceMemory,
        fs_mem: VkDeviceMemory,
        vs_va: u64,
        vs_gprs: u32,
        fs_va: u64,
        fs_gprs: u32,
        alpha_blend: bool,
    },
    Compute {
        prog_mem: VkDeviceMemory,
        prog_va: u64,
        kernel: &'static NvKernelBlob,
        param_bytes: [u8; 64],
        param_len: usize,
        block_x: u32,
    },
}

/// Logical bare-metal CranOS Vulkan device backed by a Turing GPU VRAM slab.
pub struct NativeVulkanDevice {
    pub props: PhysicalDeviceProperties,
    pub state: VulkanDeviceState,
    vram: VramSlab,
    pipelines: FlatHandleMap<NativePipeline>,
    next_pipeline: u64,
    submit_pb: Vec<u32>,
    submit_transient_vram: Vec<VkDeviceMemory>,
    present_calls_scratch: Vec<PresentSubrectCall>,
    composite_calls_scratch: Vec<CompositeRectCall>,
    venus_replies_scratch: Vec<u8>,
}

struct KernelVenusBackend<'a> {
    vram: &'a mut VramSlab,
    composite_dst: Option<CompositeDestination>,
    actual_presents: u64,
}

impl VenusBackend for KernelVenusBackend<'_> {
    fn alloc_vram(
        &mut self,
        state: &mut VulkanDeviceState,
        size_bytes: u64,
        align: u64,
    ) -> Result<VkDeviceMemory, VkResult> {
        self.vram.alloc(state, size_bytes, align)
    }

    fn free_vram(&mut self, state: &mut VulkanDeviceState, memory: VkDeviceMemory) {
        let _ = self.vram.free(state, memory);
    }

    fn on_present(&mut self, op: VenusPresentOp) -> Result<u64, VkResult> {
        let cur_seq = TOTAL_ZERO_COPY_PRESENTS.load(Ordering::Acquire);
        match op.plan {
            SurfacePresentPlan::NoOp => Ok(cur_seq),
            SurfacePresentPlan::DirectDma(calls) => {
                let stats = execute_direct_dma_bands(&calls, false, cur_seq, |call, pace| {
                    let s = nvgpu_ui::present_vram_subrect(
                        call.src_va,
                        call.src_stride_bytes,
                        call.src_x,
                        call.src_y,
                        call.dst_x,
                        call.dst_y,
                        call.width,
                        call.height,
                        pace,
                    )
                    .map_err(|_| VkResult::ErrorDeviceLost)?;
                    Ok(BandPresentOutcome {
                        elapsed_us: s.elapsed_us,
                        skipped_busy: s.skipped_busy,
                        present_seq: s.present_seq,
                    })
                })
                .map_err(|(err, _)| err)?;
                self.actual_presents = self.actual_presents.saturating_add(1);
                Ok(stats.present_seq)
            }
            SurfacePresentPlan::Composite(calls) => {
                let Some(dst) = self.composite_dst else {
                    return Err(VkResult::ErrorFormatNotSupported);
                };
                for call in &calls {
                    nvgpu_ui::composite_vram_rect(
                        dst.dst_va,
                        dst.dst_pitch_px,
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
                    )
                    .map_err(|_| VkResult::ErrorDeviceLost)?;
                }
                self.actual_presents = self.actual_presents.saturating_add(1);
                Ok(cur_seq.saturating_add(self.actual_presents))
            }
        }
    }
}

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

    /// Executes a recorded Vulkan [`CommandBuffer`] on bare-metal Turing `0xC597` / `0xC5C0` / `0xC5B5`.
    pub fn queue_submit(
        &mut self,
        cb: &CommandBuffer,
        signal_sem: Option<(VkSemaphore, u64)>,
        signal_fence: Option<VkFence>,
    ) -> Result<u64, String> {
        if cb.recording {
            return Err(String::from("cannot submit recording CommandBuffer"));
        }
        let t0 = cpu::now_nanos();
        let mut pb = core::mem::take(&mut self.submit_pb);
        pb.clear();
        if pb.capacity() < 192 {
            pb.reserve(192);
        }
        let mut transient_vram = core::mem::take(&mut self.submit_transient_vram);
        transient_vram.clear();
        let mut active_compute: Option<NativePipeline> = None;
        let mut render_passes = 0u64;
        let mut dispatches = 0u64;
        let mut dma_copies = 0u64;

        let flush_pb = |pb: &mut Vec<u32>, tag: &str| -> Result<(), String> {
            if pb.is_empty() {
                return Ok(());
            }
            emit_flush_wfi(pb);
            nvgpu_exec::with_compute(|st| {
                let _ = st.submit_gr_sync(pb, 2000, tag)?;
                st.fb_flush();
                Ok(())
            })?;
            pb.clear();
            Ok(())
        };

        let mut exec_err: Option<String> = None;
        for &cmd in &cb.cmds {
            let step_res: Result<(), String> = (|| -> Result<(), String> {
                match cmd {
                    RecordedCmd::BeginRenderPass {
                        color_image,
                        load_op,
                        clear_rgba,
                        width,
                        height,
                        depth_image,
                        clear_depth,
                    } => {
                        let (img_va, img) = self
                            .state
                            .image_gpu_va(color_image)
                            .ok_or_else(|| String::from("unbound color VkImage"))?;
                        let has_depth = depth_image.is_some();
                        emit_init_3d_context(&mut pb);
                        GraphicsPipelineState {
                            width,
                            height,
                            alpha_blend: false,
                            depth_test: has_depth,
                            depth_write: has_depth,
                            msaa_mode: 0,
                        }
                        .emit_pushbuffer(&mut pb);
                        emit_bind_color_target_pitch(
                            &mut pb,
                            img_va,
                            width,
                            height,
                            img.pitch_bytes,
                        );
                        if let Some(d_img) = depth_image {
                            let (d_va, _) = self
                                .state
                                .image_gpu_va(d_img)
                                .ok_or_else(|| String::from("unbound depth VkImage"))?;
                            emit_bind_depth_target(&mut pb, d_va, width, height, 4, ZT_FORMAT_ZF32);
                            emit_depth_func(&mut pb, 0x0203); // GL_LEQUAL
                            if let Some(z) = clear_depth {
                                emit_clear_depth_stencil(&mut pb, Some(z), None);
                            }
                        }
                        if load_op == VkAttachmentLoadOp::Clear {
                            emit_clear_color(&mut pb, clear_rgba);
                        }
                        render_passes += 1;
                    }
                    RecordedCmd::EndRenderPass => {
                        flush_pb(&mut pb, "cranos_vk_render_pass")?;
                    }
                    RecordedCmd::BindPipeline {
                        bind_point,
                        pipeline,
                    } => {
                        let pipe = *self
                            .pipelines
                            .get(pipeline.0)
                            .ok_or_else(|| String::from("invalid VkPipeline"))?;
                        match (bind_point, pipe) {
                            (
                                VkPipelineBindPoint::Graphics,
                                NativePipeline::Graphics {
                                    vs_va,
                                    vs_gprs,
                                    fs_va,
                                    fs_gprs,
                                    alpha_blend,
                                    ..
                                },
                            ) => {
                                if alpha_blend {
                                    crate::nvgpu_3d::emit_blend_state(
                                        &mut pb,
                                        Some(crate::nvgpu_3d::BlendState {
                                            color_op: 0x8006,
                                            color_src: 0x0302,
                                            color_dst: 0x0303,
                                            alpha_op: 0x8006,
                                            alpha_src: 0x0001,
                                            alpha_dst: 0x0303,
                                        }),
                                    );
                                }
                                emit_invalidate_shaders(&mut pb);
                                emit_bind_shader_stage(
                                    &mut pb,
                                    SHADER_TYPE_VERTEX,
                                    BIND_GROUP_VERTEX,
                                    vs_va,
                                    vs_gprs,
                                );
                                emit_bind_shader_stage(
                                    &mut pb,
                                    SHADER_TYPE_PIXEL,
                                    BIND_GROUP_PIXEL,
                                    fs_va,
                                    fs_gprs,
                                );
                            }
                            (VkPipelineBindPoint::Compute, p @ NativePipeline::Compute { .. }) => {
                                active_compute = Some(p);
                            }
                            _ => return Err(String::from("pipeline bind point mismatch")),
                        }
                    }
                    RecordedCmd::SetViewport {
                        x,
                        y,
                        width,
                        height,
                    } => {
                        emit_viewport(&mut pb, x, y, width, height, 0.0, 1.0);
                    }
                    RecordedCmd::SetScissor {
                        x,
                        y,
                        width,
                        height,
                    } => {
                        emit_scissor(&mut pb, x, y, width, height);
                    }
                    RecordedCmd::BindVertexBuffer {
                        binding,
                        buffer,
                        offset,
                        stride,
                    } => {
                        let (va, len) = self
                            .state
                            .buffer_gpu_va(buffer)
                            .ok_or_else(|| String::from("unbound vertex VkBuffer"))?;
                        emit_bind_vertex_stream(
                            &mut pb,
                            binding,
                            va + offset,
                            len.saturating_sub(offset) as u32,
                            stride,
                        );
                        emit_vertex_attr(
                            &mut pb,
                            0,
                            encode_vertex_attr(binding, 0, ATTR_FMT_R32_G32, ATTR_NUM_FLOAT),
                        );
                        emit_vertex_attr(
                            &mut pb,
                            1,
                            encode_vertex_attr(
                                binding,
                                8,
                                ATTR_FMT_R32_G32_B32_A32,
                                ATTR_NUM_FLOAT,
                            ),
                        );
                    }
                    RecordedCmd::BindIndexBuffer {
                        buffer,
                        offset,
                        is_u32,
                    } => {
                        let (va, len) = self
                            .state
                            .buffer_gpu_va(buffer)
                            .ok_or_else(|| String::from("unbound index VkBuffer"))?;
                        emit_bind_index_buffer(
                            &mut pb,
                            va + offset,
                            len.saturating_sub(offset) as u32,
                            is_u32,
                        );
                    }
                    RecordedCmd::BindUniformBuffer {
                        pixel_stage,
                        slot,
                        buffer,
                        offset,
                        size,
                    } => {
                        let (va, _) = self
                            .state
                            .buffer_gpu_va(buffer)
                            .ok_or_else(|| String::from("unbound uniform VkBuffer"))?;
                        let group = if pixel_stage {
                            BIND_GROUP_PIXEL
                        } else {
                            BIND_GROUP_VERTEX
                        };
                        emit_bind_cbuf(&mut pb, group, slot, va + offset, size);
                    }
                    RecordedCmd::BindDescriptorSet {
                        pixel_stage,
                        descriptor_set,
                    } => {
                        let ds = *self
                            .state
                            .descriptor_sets
                            .get(&descriptor_set)
                            .ok_or_else(|| String::from("invalid VkDescriptorSet"))?;
                        if let Some((slot, buf, offset, size)) = ds.uniform_buffer {
                            let (va, _) = self
                                .state
                                .buffer_gpu_va(buf)
                                .ok_or_else(|| String::from("unbound descriptor UBO"))?;
                            let group = if pixel_stage {
                                BIND_GROUP_PIXEL
                            } else {
                                BIND_GROUP_VERTEX
                            };
                            emit_bind_cbuf(&mut pb, group, slot, va + offset, size);
                        }
                        if let Some((img_h, samp_h)) = ds.sampled_image {
                            let (img_va, img) = self
                                .state
                                .image_gpu_va(img_h)
                                .ok_or_else(|| String::from("unbound descriptor VkImage"))?;
                            let samp = *self
                                .state
                                .samplers
                                .get(&samp_h)
                                .ok_or_else(|| String::from("invalid VkSampler"))?;
                            let bgra = matches!(
                                img.format,
                                VkFormat::B8G8R8A8Unorm | VkFormat::B8G8R8A8Srgb
                            );
                            let tic = TicDesc::pitch_2d_rgba8(
                                img_va,
                                img.width,
                                img.height,
                                img.pitch_bytes,
                                bgra,
                            );
                            let addr = if samp.clamp_to_edge {
                                SamplerAddress::ClampToEdge
                            } else {
                                SamplerAddress::Wrap
                            };
                            let filt = if samp.linear_filter {
                                SamplerFilter::Linear
                            } else {
                                SamplerFilter::Nearest
                            };
                            let tsc = TscDesc::new(addr, addr, filt, filt, false);
                            let pool_mem = self.alloc_vram(512, 256)?;
                            transient_vram.push(pool_mem);
                            let pool_va = self.state.memories.get(&pool_mem).unwrap().gpu_va;
                            let mut pool_bytes = [0u8; 512];
                            pool_bytes[0..32].copy_from_slice(&tic.to_bytes());
                            pool_bytes[256..288].copy_from_slice(&tsc.to_bytes());
                            self.upload_memory(pool_mem, 0, &pool_bytes)?;
                            emit_bind_tex_pools(&mut pb, pool_va, 1, pool_va + 256, 1);
                        }
                    }
                    RecordedCmd::Draw {
                        vertex_count,
                        instance_count,
                        first_vertex,
                        first_instance,
                    } => {
                        emit_draw_arrays_instanced(
                            &mut pb,
                            BEGIN_OP_TRIANGLES,
                            first_vertex,
                            vertex_count,
                            first_instance,
                            instance_count,
                        );
                    }
                    RecordedCmd::DrawIndexed {
                        index_count,
                        instance_count,
                        first_index,
                        vertex_offset,
                        first_instance,
                    } => {
                        emit_draw_indexed_instanced(
                            &mut pb,
                            BEGIN_OP_TRIANGLES,
                            first_index,
                            index_count,
                            vertex_offset,
                            first_instance,
                            instance_count,
                        );
                    }
                    RecordedCmd::Dispatch { group_x, .. } => {
                        flush_pb(&mut pb, "cranos_vk_pre_compute")?;
                        let Some(NativePipeline::Compute {
                            prog_va,
                            kernel,
                            param_bytes,
                            param_len,
                            block_x,
                            ..
                        }) = active_compute
                        else {
                            return Err(String::from("no compute pipeline bound"));
                        };
                        nvgpu_exec::with_compute(|st| {
                            st.launch_single_sync(
                                kernel,
                                prog_va,
                                group_x.max(1),
                                block_x.max(1),
                                &param_bytes[..param_len],
                            )?;
                            st.fb_flush();
                            Ok(())
                        })?;
                        dispatches += 1;
                    }
                    RecordedCmd::CopyBuffer {
                        src,
                        src_offset,
                        dst,
                        dst_offset,
                        size,
                    } => {
                        flush_pb(&mut pb, "cranos_vk_pre_copy")?;
                        let (src_va, _) = self
                            .state
                            .buffer_gpu_va(src)
                            .ok_or_else(|| String::from("unbound src VkBuffer"))?;
                        let (dst_va, _) = self
                            .state
                            .buffer_gpu_va(dst)
                            .ok_or_else(|| String::from("unbound dst VkBuffer"))?;
                        nvgpu_exec::with_compute(|st| {
                            st.dma_copy_sync(
                                dst_va + dst_offset,
                                src_va + src_offset,
                                size as usize,
                            )?;
                            st.fb_flush();
                            Ok(())
                        })?;
                        dma_copies += 1;
                    }
                    RecordedCmd::CopyImageToBuffer {
                        src_image,
                        dst_buffer,
                        dst_offset,
                    } => {
                        flush_pb(&mut pb, "cranos_vk_pre_img_copy")?;
                        let (src_va, img) = self
                            .state
                            .image_gpu_va(src_image)
                            .ok_or_else(|| String::from("unbound src VkImage"))?;
                        let (dst_va, _) = self
                            .state
                            .buffer_gpu_va(dst_buffer)
                            .ok_or_else(|| String::from("unbound dst VkBuffer"))?;
                        let bytes = (img.pitch_bytes as usize).saturating_mul(img.height as usize);
                        nvgpu_exec::with_compute(|st| {
                            st.dma_copy_sync(dst_va + dst_offset, src_va, bytes)?;
                            st.fb_flush();
                            Ok(())
                        })?;
                        dma_copies += 1;
                    }
                    RecordedCmd::PipelineBarrier { .. } => {
                        flush_pb(&mut pb, "cranos_vk_barrier")?;
                    }
                }
                Ok(())
            })();
            if let Err(e) = step_res {
                exec_err = Some(e);
                break;
            }
        }
        if exec_err.is_none()
            && let Err(e) = flush_pb(&mut pb, "cranos_vk_submit_tail")
        {
            exec_err = Some(e);
        }
        for mem in transient_vram.drain(..) {
            let _ = self.free_vram(mem);
        }
        pb.clear();
        if pb.capacity() <= 8192 {
            self.submit_pb = pb;
        }
        if transient_vram.capacity() <= 64 {
            self.submit_transient_vram = transient_vram;
        }
        if let Some(e) = exec_err {
            return Err(e);
        }

        if let Some((sem, val)) = signal_sem {
            self.state
                .signal_semaphore(sem, val)
                .map_err(|r| format_debug_err("signal_semaphore failed: ", &r))?;
        }
        if let Some(fence) = signal_fence {
            self.state
                .signal_fence(fence)
                .map_err(|r| format_debug_err("signal_fence failed: ", &r))?;
        }
        self.state.total_submits += 1;
        TOTAL_SUBMITS.fetch_add(1, Ordering::Relaxed);
        TOTAL_RENDER_PASSES.fetch_add(render_passes, Ordering::Relaxed);
        TOTAL_COMPUTE_DISPATCHES.fetch_add(dispatches, Ordering::Relaxed);
        TOTAL_DMA_COPIES.fetch_add(dma_copies, Ordering::Relaxed);
        Ok(cpu::now_nanos().saturating_sub(t0) / 1000)
    }

    /// Zero-copy `vkQueuePresentKHR`: copies a `DEVICE_LOCAL` VRAM `VkImage` directly into the
    /// live UEFI GOP scanout framebuffer rectangle `(dst_x, dst_y)` over `0xC5B5` DMA.
    pub fn queue_present_khr(
        &mut self,
        image: VkImage,
        dst_x: u32,
        dst_y: u32,
        pace_vsync: bool,
    ) -> Result<nvgpu_ui::PresentStats, String> {
        let (src_va, img) = self
            .state
            .image_gpu_va(image)
            .ok_or_else(|| String::from("unbound swapchain VkImage"))?;
        let stats = nvgpu_ui::present_vram_rect(
            src_va,
            img.pitch_bytes,
            dst_x,
            dst_y,
            img.width,
            img.height,
            pace_vsync,
        )?;
        self.state.total_presents += 1;
        TOTAL_ZERO_COPY_PRESENTS.fetch_add(1, Ordering::Relaxed);
        Ok(stats)
    }

    /// Executes a VirtIO-GPU Venus wire command stream against a persistent [`VenusSession`]
    /// on bare-metal CranOS Vulkan, writing encoded reply bytes directly into `replies_out`.
    pub fn execute_venus_session_stream_into(
        &mut self,
        session: &mut VenusSession,
        stream: &[u8],
        composite_dst: Option<CompositeDestination>,
        replies_out: &mut Vec<u8>,
    ) -> Result<usize, String> {
        let prev_submits = self.state.total_submits;
        let mut backend = KernelVenusBackend {
            vram: &mut self.vram,
            composite_dst,
            actual_presents: 0,
        };
        let cmds = execute_venus_session_into(
            &self.props,
            &mut self.state,
            session,
            stream,
            &mut backend,
            replies_out,
        )
        .map_err(String::from)?;

        TOTAL_SUBMITS.fetch_add(
            self.state.total_submits.saturating_sub(prev_submits),
            Ordering::Relaxed,
        );
        TOTAL_ZERO_COPY_PRESENTS.fetch_add(backend.actual_presents, Ordering::Relaxed);
        TOTAL_VENUS_CMDS.fetch_add(cmds as u64, Ordering::Relaxed);
        Ok(cmds)
    }

    /// Executes a VirtIO-GPU Venus wire command stream against a persistent [`VenusSession`]
    /// on bare-metal CranOS Vulkan (retaining handles and VRAM across batches, supporting
    /// `SwapchainKHR` creation, acquire, and zero-copy clipped VRAM-to-PDISP present).
    pub fn execute_venus_session_stream(
        &mut self,
        session: &mut VenusSession,
        stream: &[u8],
        composite_dst: Option<CompositeDestination>,
    ) -> Result<(usize, Vec<u8>), String> {
        let mut out = Vec::new();
        let cmds =
            self.execute_venus_session_stream_into(session, stream, composite_dst, &mut out)?;
        Ok((cmds, out))
    }

    /// Reclaims every Vulkan handle and VRAM block owned by `session`.
    pub fn teardown_venus_session(&mut self, session: &mut VenusSession) {
        let mut backend = KernelVenusBackend {
            vram: &mut self.vram,
            composite_dst: None,
            actual_presents: 0,
        };
        teardown_venus_session(&mut self.state, session, &mut backend);
    }

    /// Decodes and executes a one-shot VirtIO-GPU Venus binary command stream natively on
    /// bare-metal CranOS Vulkan with ZERO Linux `gpu-service` micro-VM, reclaiming all
    /// temporary handles and VRAM on completion.
    pub fn execute_venus_stream(&mut self, stream: &[u8]) -> Result<(usize, Vec<u8>), String> {
        let mut session = VenusSession::new();
        let res = self.execute_venus_session_stream(&mut session, stream, None);
        self.teardown_venus_session(&mut session);
        res
    }
}

pub fn status_json() -> String {
    let gop = nvgpu_ui::gop_geometry();
    let head = nvgpu_ui::raster_head_pos();
    let slab_mib = VULKAN_SLAB.lock().map_or(0, |s| s.size >> 20);
    let mut out = String::with_capacity(384);
    write_vulkan_status_json_into(
        &mut out,
        &VulkanStatusSnapshot {
            ready: nvgpu_exec::is_compute_ready() && nvgpu_ui::is_ready(),
            gpu_service_active: gpu_leased_to_vm(),
            vram_mode: vram_arbiter::mode().as_str(),
            slab_mib,
            gop_dims: gop.map(|(w, h, _, _)| (w, h)),
            pdisp_vline: head.map_or(0, |p| p.vline),
            total_submits: TOTAL_SUBMITS.load(Ordering::Relaxed),
            total_render_passes: TOTAL_RENDER_PASSES.load(Ordering::Relaxed),
            total_compute_dispatches: TOTAL_COMPUTE_DISPATCHES.load(Ordering::Relaxed),
            total_dma_copies: TOTAL_DMA_COPIES.load(Ordering::Relaxed),
            total_zero_copy_presents: TOTAL_ZERO_COPY_PRESENTS.load(Ordering::Relaxed),
            total_venus_cmds: TOTAL_VENUS_CMDS.load(Ordering::Relaxed),
            last_render_us: LAST_RENDER_US.load(Ordering::Relaxed),
            last_compute_us: LAST_COMPUTE_US.load(Ordering::Relaxed),
            last_dma_us: LAST_DMA_US.load(Ordering::Relaxed),
            last_present_us: LAST_PRESENT_US.load(Ordering::Relaxed),
            last_venus_us: LAST_VENUS_US.load(Ordering::Relaxed),
        },
    );
    out
}

/// Runs a full bare-metal CranOS Vulkan 1.2 hardware proof on the live RTX 2070 (`TU106M`)
/// with ZERO Linux VMs:
/// 1. `TURING_A (0xC597)` 256×256 3D Graphics Render Pass (vertex buffer + UBO + shaders)
/// 2. `TURING_COMPUTE_A (0xC5C0)` 256×256 Compute Pipeline (`ui_aurora_1080p` SASS)
/// 3. `TURING_DMA_COPY_A (0xC5B5)` 1 MiB VRAM-to-VRAM `vkCmdCopyBuffer` + byte-exact check
/// 4. Zero-copy VRAM-to-PDISP `vkQueuePresentKHR` straight to UEFI GOP scanout VRAM
/// 5. Native VirtIO-GPU Venus 13-command binary wire stream decode & execute roundtrip.
pub fn run_vulkan_hardware_bench(present_to_screen: bool) -> Result<String, String> {
    if BENCH_BUSY.swap(true, Ordering::AcqRel) {
        return Err(String::from("Vulkan hardware benchmark already running"));
    }
    struct BusyReset;
    impl Drop for BusyReset {
        fn drop(&mut self) {
            BENCH_BUSY.store(false, Ordering::Release);
        }
    }
    let _busy = BusyReset;

    let init_us = ensure_turing_ready()?;
    let mut dev = NativeVulkanDevice::create()?;
    let timeline = dev.state.create_semaphore(0);
    let fence = dev.state.create_fence(false);

    // ---- 1. Double-Buffered Swapchain + Indexed 3D Quad Render Pass (0xC597) ----
    const W: u32 = 256;
    const H: u32 = 256;
    let (swapchain, sc_pairs) = dev.create_swapchain_vram(W, H, VkFormat::R8G8B8A8Unorm, 2)?;
    let (sc_idx0, rt_img) = dev
        .state
        .acquire_next_image(swapchain)
        .map_err(|r| format_debug_err("acquire_next_image 0 failed: ", &r))?;
    let (sc_idx1, comp_img) = dev
        .state
        .acquire_next_image(swapchain)
        .map_err(|r| format_debug_err("acquire_next_image 1 failed: ", &r))?;
    let rt_mem = sc_pairs[sc_idx0 as usize].1;
    let comp_mem = sc_pairs[sc_idx1 as usize].1;
    let rt_bytes = dev.state.image_byte_size(rt_img).unwrap();
    let comp_bytes = dev.state.image_byte_size(comp_img).unwrap();
    let comp_va = dev.state.image_gpu_va(comp_img).unwrap().0;

    // 4-vertex indexed quad rendered via 6 u16 indices (`vkCmdBindIndexBuffer` + `vkCmdDrawIndexed`).
    let verts: [f32; 24] = [
        -1.0, -1.0, 1.0, 0.15, 0.2, 1.0, // v0 bottom-left red
        1.0, -1.0, 0.15, 1.0, 0.3, 1.0, // v1 bottom-right green
        1.0, 1.0, 0.2, 0.4, 1.0, 1.0, // v2 top-right blue
        -1.0, 1.0, 1.0, 0.85, 0.2, 1.0, // v3 top-left gold
    ];
    let mut vb_bytes = [0u8; 96];
    for (i, f) in verts.iter().enumerate() {
        vb_bytes[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
    }
    let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
    let mut ib_bytes = [0u8; 12];
    for (i, idx) in indices.iter().enumerate() {
        ib_bytes[i * 2..i * 2 + 2].copy_from_slice(&idx.to_le_bytes());
    }
    let vb = dev
        .state
        .create_buffer(vb_bytes.len() as u64, VK_BUFFER_USAGE_VERTEX_BUFFER)
        .map_err(|r| format_debug_err("create_buffer vb failed: ", &r))?;
    let vb_mem = dev.alloc_vram(256, 256)?;
    dev.state
        .bind_buffer_memory(vb, vb_mem, 0)
        .map_err(|r| format_debug_err("bind_buffer_memory vb failed: ", &r))?;
    dev.upload_memory(vb_mem, 0, &vb_bytes)?;

    let ib = dev
        .state
        .create_buffer(ib_bytes.len() as u64, VK_BUFFER_USAGE_INDEX_BUFFER)
        .map_err(|r| format_debug_err("create_buffer ib failed: ", &r))?;
    let ib_mem = dev.alloc_vram(256, 256)?;
    dev.state
        .bind_buffer_memory(ib, ib_mem, 0)
        .map_err(|r| format_debug_err("bind_buffer_memory ib failed: ", &r))?;
    dev.upload_memory(ib_mem, 0, &ib_bytes)?;

    let mut ubo_bytes = [0u8; 256];
    for (i, f) in [0.75f32, 0.75, 0.0, 0.0].iter().enumerate() {
        ubo_bytes[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
    }
    let ubo = dev
        .state
        .create_buffer(256, VK_BUFFER_USAGE_UNIFORM_BUFFER)
        .map_err(|r| format_debug_err("create_buffer ubo failed: ", &r))?;
    let ubo_mem = dev.alloc_vram(256, 256)?;
    dev.state
        .bind_buffer_memory(ubo, ubo_mem, 0)
        .map_err(|r| format_debug_err("bind_buffer_memory ubo failed: ", &r))?;
    dev.upload_memory(ubo_mem, 0, &ubo_bytes)?;

    let sampler = dev.state.create_sampler(true, true);
    let desc_set = dev
        .state
        .create_descriptor_set(Some((2, ubo, 0, 256)), Some((comp_img, sampler)));

    let gfx_pipe = dev.create_graphics_pipeline(
        &nvgpu_3d_shaders::VB_UBO_VS_HDR,
        nvgpu_3d_shaders::VB_UBO_VS_CODE,
        nvgpu_3d_shaders::VB_UBO_VS_NUM_GPRS,
        &nvgpu_3d_shaders::TRI_FS_HDR,
        nvgpu_3d_shaders::TRI_FS_CODE,
        nvgpu_3d_shaders::TRI_FS_NUM_GPRS,
        false,
    )?;

    let mut cb_gfx = CommandBuffer::new();
    cb_gfx.begin();
    let _ = cb_gfx.push(RecordedCmd::BeginRenderPass {
        color_image: rt_img,
        load_op: VkAttachmentLoadOp::Clear,
        clear_rgba: [16.0 / 255.0, 24.0 / 255.0, 48.0 / 255.0, 1.0],
        width: W,
        height: H,
        depth_image: None,
        clear_depth: None,
    });
    let _ = cb_gfx.push(RecordedCmd::BindPipeline {
        bind_point: VkPipelineBindPoint::Graphics,
        pipeline: gfx_pipe,
    });
    let _ = cb_gfx.push(RecordedCmd::BindVertexBuffer {
        binding: 0,
        buffer: vb,
        offset: 0,
        stride: 24,
    });
    let _ = cb_gfx.push(RecordedCmd::BindIndexBuffer {
        buffer: ib,
        offset: 0,
        is_u32: false,
    });
    let _ = cb_gfx.push(RecordedCmd::BindDescriptorSet {
        pixel_stage: false,
        descriptor_set: desc_set,
    });
    let _ = cb_gfx.push(RecordedCmd::DrawIndexed {
        index_count: 6,
        instance_count: 1,
        first_index: 0,
        vertex_offset: 0,
        first_instance: 0,
    });
    let _ = cb_gfx.push(RecordedCmd::EndRenderPass);
    let _ = cb_gfx.end();

    let render_3d_us = dev.queue_submit(&cb_gfx, Some((timeline, 1)), None)?;
    LAST_RENDER_US.store(render_3d_us, Ordering::Relaxed);

    let mut rt_readback = vec![0u8; rt_bytes as usize];
    dev.download_memory(rt_mem, 0, &mut rt_readback)?;
    let corner_px = [
        rt_readback[0],
        rt_readback[1],
        rt_readback[2],
        rt_readback[3],
    ];
    let center_off = ((H / 2) * W + (W / 2)) as usize * 4;
    let center_px = [
        rt_readback[center_off],
        rt_readback[center_off + 1],
        rt_readback[center_off + 2],
        rt_readback[center_off + 3],
    ];
    let rt_fnv = fnv1a64(&rt_readback);
    let gfx_ok = corner_px == [16, 24, 48, 255]
        && center_px != corner_px
        && center_px[3] == 255
        && (center_px[0] > 40 || center_px[1] > 40 || center_px[2] > 40);

    // ---- 2. Compute Pipeline into Swapchain Image 1 (256x256 on TURING_COMPUTE_A 0xC5C0) ----
    let is_bgrx = nvgpu_ui::gop_geometry().is_none_or(|(_, _, _, bgrx)| bgrx);
    let mut comp_params = [0u8; 28];
    comp_params[0..8].copy_from_slice(&comp_va.to_le_bytes());
    comp_params[8..12].copy_from_slice(&W.to_le_bytes());
    comp_params[12..16].copy_from_slice(&H.to_le_bytes());
    comp_params[16..20].copy_from_slice(&W.to_le_bytes());
    comp_params[20..24].copy_from_slice(&42u32.to_le_bytes());
    comp_params[24..28].copy_from_slice(&u32::from(is_bgrx).to_le_bytes());
    let comp_pipe =
        dev.create_compute_pipeline(&nvgpu_ui_kernels::K_UI_AURORA_1080P, &comp_params, 256)?;

    let mut cb_comp = CommandBuffer::new();
    cb_comp.begin();
    let _ = cb_comp.push(RecordedCmd::BindPipeline {
        bind_point: VkPipelineBindPoint::Compute,
        pipeline: comp_pipe,
    });
    let _ = cb_comp.push(RecordedCmd::Dispatch {
        group_x: (W * H).div_ceil(256),
        group_y: 1,
        group_z: 1,
    });
    let _ = cb_comp.push(RecordedCmd::PipelineBarrier {
        src_stage_mask: 0x800,
        dst_stage_mask: 0x1000,
    });
    let _ = cb_comp.end();

    let compute_us = dev.queue_submit(&cb_comp, Some((timeline, 2)), None)?;
    LAST_COMPUTE_US.store(compute_us, Ordering::Relaxed);

    let mut comp_readback = vec![0u8; comp_bytes as usize];
    dev.download_memory(comp_mem, 0, &mut comp_readback)?;
    let comp_fnv = fnv1a64(&comp_readback);
    let comp_ok = comp_readback[0..4] != [0, 0, 0, 0]
        && comp_readback[0..4] != comp_readback[center_off..center_off + 4];

    // ---- 3. 1 MiB VRAM-to-VRAM Transfer Queue (`vkCmdCopyBuffer` on 0xC5B5) ----
    const COPY_BYTES: usize = 1024 * 1024;
    let src_buf = dev
        .state
        .create_buffer(COPY_BYTES as u64, VK_BUFFER_USAGE_TRANSFER_SRC)
        .map_err(|r| format_debug_err("create_buffer src failed: ", &r))?;
    let dst_buf = dev
        .state
        .create_buffer(COPY_BYTES as u64, VK_BUFFER_USAGE_TRANSFER_DST)
        .map_err(|r| format_debug_err("create_buffer dst failed: ", &r))?;
    let src_mem = dev.alloc_vram(COPY_BYTES as u64, 4096)?;
    let dst_mem = dev.alloc_vram(COPY_BYTES as u64, 4096)?;
    dev.state
        .bind_buffer_memory(src_buf, src_mem, 0)
        .map_err(|r| format_debug_err("bind src failed: ", &r))?;
    dev.state
        .bind_buffer_memory(dst_buf, dst_mem, 0)
        .map_err(|r| format_debug_err("bind dst failed: ", &r))?;
    let mut pattern = vec![0u8; COPY_BYTES];
    for (i, b) in pattern.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(31) ^ (i >> 8)) & 0xFF) as u8;
    }
    dev.upload_memory(src_mem, 0, &pattern)?;

    let mut cb_copy = CommandBuffer::new();
    cb_copy.begin();
    let _ = cb_copy.push(RecordedCmd::CopyBuffer {
        src: src_buf,
        src_offset: 0,
        dst: dst_buf,
        dst_offset: 0,
        size: COPY_BYTES as u64,
    });
    let _ = cb_copy.end();

    let dma_1mib_us = dev.queue_submit(&cb_copy, Some((timeline, 3)), Some(fence))?;
    LAST_DMA_US.store(dma_1mib_us, Ordering::Relaxed);
    let mut copied = vec![0u8; COPY_BYTES];
    dev.download_memory(dst_mem, 0, &mut copied)?;
    let dma_ok = copied == pattern;

    // ---- 4. Zero-Copy Swapchain VRAM-to-PDISP Direct Scanout & Generation-Guarded Composite ----
    let (present_us, present_seq, present_ok) = if present_to_screen {
        let p1 = dev.queue_present_swapchain(swapchain, sc_idx0, 64, 64, false)?;
        let (gw, gh) = nvgpu_ui::gop_geometry().map_or((1920, 1080), |(w, h, _, _)| (w, h));
        let mut p_slots = SurfaceSlotTable::new();
        let p_bind = p_slots.open_slot(1, SwapchainSurfaceTarget::direct(336, 64, gw, gh));
        let p2 = dev.present_swapchain_to_surface(swapchain, sc_idx1, p_bind, &p_slots, false)?;
        p_slots.close_slot(1);
        let closed_rejected = dev
            .present_swapchain_to_surface(swapchain, sc_idx1, p_bind, &p_slots, false)
            .is_err();
        let us = p1.elapsed_us.saturating_add(p2.elapsed_us);
        LAST_PRESENT_US.store(us, Ordering::Relaxed);
        (
            us,
            p2.present_seq,
            !p1.skipped_busy && !p2.skipped_busy && closed_rejected,
        )
    } else {
        (0, 0, true)
    };

    // Exercise GPU multi-rect occluded composite (`composite_swapchain_to_vram`, stride in pixels)
    // and direct zero-copy stereo VR swapchain submission (`StereoSwapchain`), freeing both right
    // away to verify full VRAM reclamation.
    let comp_dst_mem = dev.alloc_vram(rt_bytes, 4096)?;
    let comp_dst_va = dev.state.memories.get(&comp_dst_mem).unwrap().gpu_va;
    comp_readback.resize(rt_bytes as usize, 0);
    comp_readback.fill(0xAA);
    dev.upload_memory(comp_dst_mem, 0, &comp_readback)?;
    let mut comp_slots = SurfaceSlotTable::new();
    let comp_bind = comp_slots.open_slot(
        2,
        SwapchainSurfaceTarget::direct(0, 0, W, H).with_occluders(vec![DisplayRect {
            x: 0,
            y: 100,
            width: W,
            height: 56,
        }]),
    );
    let comp_passes = dev.composite_swapchain_to_vram(
        swapchain,
        sc_idx0,
        comp_dst_va,
        W,
        comp_bind,
        &comp_slots,
    )?;
    dev.download_memory(comp_dst_mem, 0, &mut comp_readback)?;
    let _ = dev.free_vram(comp_dst_mem);
    let below_off = (200 * W + (W / 2)) as usize * 4;
    let composite_ok = comp_passes == 2
        && comp_readback[0..4] == corner_px
        && comp_readback[center_off..center_off + 4] == [0xAA, 0xAA, 0xAA, 0xAA]
        && comp_readback[below_off..below_off + 4] == rt_readback[below_off..below_off + 4];

    let (left_sc, left_pairs) = dev.create_swapchain_vram(64, 64, VkFormat::R8G8B8A8Unorm, 2)?;
    let (right_sc, right_pairs) = dev.create_swapchain_vram(64, 64, VkFormat::R8G8B8A8Unorm, 2)?;
    let mut stereo = dev.create_stereo_swapchain(left_sc, right_sc)?;
    let eye_pair = dev.acquire_stereo_pair(&mut stereo)?;
    let stereo_frame =
        dev.submit_stereo_pair(&mut stereo, eye_pair.left_index, eye_pair.right_index)?;
    let stereo_ok = stereo_frame.seq == 1
        && stereo_frame.left_va != stereo_frame.right_va
        && stereo_frame.pitch_bytes == 64 * 4;
    dev.destroy_swapchain_vram(left_sc, &left_pairs);
    dev.destroy_swapchain_vram(right_sc, &right_pairs);

    // ---- 5. Native Bare-Metal VirtIO-GPU Venus Wire Roundtrip (0 Linux VMs!) ----
    let mut venus_cs = Vec::with_capacity(256);
    for cmd in [
        VenusCommand::CreateInstance {
            instance_id: 1,
            api_version: VK_API_VERSION_1_2,
        },
        VenusCommand::EnumeratePhysicalDevices { instance_id: 1 },
        VenusCommand::GetPhysicalDeviceProperties { phys_dev_id: 1 },
        VenusCommand::GetPhysicalDeviceMemoryProperties { phys_dev_id: 1 },
        VenusCommand::CreateDevice {
            phys_dev_id: 1,
            device_id: 10,
        },
        VenusCommand::AllocateMemory {
            device_id: 10,
            memory_id: 20,
            size_bytes: 65536,
            memory_type_index: 0,
        },
        VenusCommand::CreateBuffer {
            device_id: 10,
            buffer_id: 30,
            size_bytes: 4096,
            usage: VK_BUFFER_USAGE_VERTEX_BUFFER,
        },
        VenusCommand::BindBufferMemory {
            device_id: 10,
            buffer_id: 30,
            memory_id: 20,
            offset: 0,
        },
        VenusCommand::CreateSemaphore {
            device_id: 10,
            semaphore_id: 40,
            initial_value: 0,
        },
        VenusCommand::CreateFence {
            device_id: 10,
            fence_id: 50,
            signaled: false,
        },
        VenusCommand::QueueSubmit {
            queue_id: 1,
            fence_id: 50,
            signal_semaphore_id: 40,
            signal_value: 7,
        },
        VenusCommand::WaitForFences {
            device_id: 10,
            fence_id: 50,
        },
        VenusCommand::DeviceWaitIdle { device_id: 10 },
    ] {
        encode_venus_command(&mut venus_cs, VN_CMD_FLAG_GENERATE_REPLY, cmd);
    }
    let t_v0 = cpu::now_nanos();
    let (venus_cmds, venus_reply_bytes) = dev.execute_venus_stream(&venus_cs)?;
    let venus_us = cpu::now_nanos().saturating_sub(t_v0) / 1000;
    LAST_VENUS_US.store(venus_us, Ordering::Relaxed);
    let venus_replies = decode_venus_replies(&venus_reply_bytes).map_err(String::from)?;
    let venus_all_success = venus_replies.len() == venus_cmds
        && venus_replies
            .iter()
            .all(|&(_, res, _)| res == VkResult::Success.as_i32());

    let sem_val = dev.state.semaphore_value(timeline).unwrap_or(0);
    let fence_sig = dev.state.fences.get(&fence).is_some_and(|f| f.signaled);

    let peak_slab_used_kib = dev.vram_used_bytes() >> 10;

    // Clean teardown of all bench handles and VRAM inside `dev`.
    let _ = dev.destroy_pipeline(gfx_pipe);
    let _ = dev.destroy_pipeline(comp_pipe);
    dev.destroy_swapchain_vram(swapchain, &sc_pairs);
    let _ = dev.state.destroy_descriptor_set(desc_set);
    let _ = dev.state.destroy_sampler(sampler);
    let _ = dev.state.destroy_semaphore(timeline);
    let _ = dev.state.destroy_fence(fence);
    let _ = dev.state.destroy_buffer(vb);
    let _ = dev.state.destroy_buffer(ib);
    let _ = dev.state.destroy_buffer(ubo);
    let _ = dev.state.destroy_buffer(src_buf);
    let _ = dev.state.destroy_buffer(dst_buf);
    let _ = dev.free_vram(vb_mem);
    let _ = dev.free_vram(ib_mem);
    let _ = dev.free_vram(ubo_mem);
    let _ = dev.free_vram(src_mem);
    let _ = dev.free_vram(dst_mem);
    let vram_reclaimed = dev.vram_used_bytes() == 0 && dev.state.live_object_count() == 0;

    let all_ok = gfx_ok
        && comp_ok
        && dma_ok
        && present_ok
        && composite_ok
        && stereo_ok
        && venus_all_success
        && vram_reclaimed
        && sem_val == 3
        && fence_sig;
    let dma_mbs = 1_000_000u64.checked_div(dma_1mib_us).unwrap_or(0);
    let head_vline = nvgpu_ui::raster_head_pos().map_or(0, |p| p.vline);

    let mut out = String::with_capacity(768);
    write_vulkan_selftest_json_into(
        &mut out,
        &VulkanSelfTestSnapshot {
            all_ok,
            device_name: &dev.props.device_name,
            vram_mode: vram_arbiter::mode().as_str(),
            init_us,
            composite_ok,
            composite_passes: comp_passes,
            stereo_ok,
            gfx_ok,
            render_3d_us,
            corner_px,
            center_px,
            rt_fnv,
            comp_ok,
            compute_us,
            comp_fnv,
            dma_ok,
            dma_1mib_us,
            dma_mbs,
            present_ok,
            present_us,
            present_seq,
            head_vline,
            venus_ok: venus_all_success,
            venus_cmds,
            venus_replies: venus_replies.len(),
            venus_us,
            sem_val,
            fence_sig,
            peak_slab_used_kib,
            vram_reclaimed,
        },
    );
    Ok(out)
}

/// Decodes a hex-encoded VirtIO-GPU Venus wire stream and executes it natively on bare-metal
/// CranOS Vulkan (`NativeVulkanDevice`) with zero Linux `gpu-service` VM.
pub fn execute_venus_hex(hex: &str) -> Result<String, String> {
    let mut bytes = Vec::with_capacity(hex.len() / 2);
    decode_hex_into(hex, 131_072, &mut bytes).map_err(String::from)?;
    let _ = ensure_turing_ready()?;
    let mut dev = NativeVulkanDevice::create()?;
    let mut session = VenusSession::new();
    let mut reply_bytes = core::mem::take(&mut dev.venus_replies_scratch);
    let t0 = cpu::now_nanos();
    let res = dev.execute_venus_session_stream_into(&mut session, &bytes, None, &mut reply_bytes);
    dev.teardown_venus_session(&mut session);
    let cmds = res?;
    let us = cpu::now_nanos().saturating_sub(t0) / 1000;
    let mut out = String::with_capacity(112 + reply_bytes.len().saturating_mul(2));
    write_venus_exec_json_prefix_into(&mut out, cmds, reply_bytes.len(), us);
    write_hex_lower(&mut out, &reply_bytes);
    out.push_str("\"}\n");
    Ok(out)
}

/// Returns live paravirtual Vulkan-over-`vsock` (`PVVK` v1) cooperative GPU sharing status.
pub fn pv_vsock_status_json() -> String {
    let mut out = String::with_capacity(288);
    let leased = gpu_leased_to_vm();
    let mode = vram_arbiter::mode().as_str();
    let ui_slice = vram_arbiter::vulkan_slab_bytes();
    let llm_active = !leased && !vram_arbiter::can_submit_ui_gpu();
    cranos_runtime::pv_vulkan_vsock::write_pv_vulkan_status_json_into(
        &mut out, mode, ui_slice, llm_active, leased,
    );
    out
}

/// Runs the in-kernel clean-room paravirtual Vulkan-over-`vsock` + shared-memory present ring +
/// `overlayfs`/`9p` post-init snapshot restore self-test without disturbing active display state.
pub fn run_pv_vsock_selftest_json() -> String {
    let leased = gpu_leased_to_vm();
    let ui_slice = vram_arbiter::vulkan_slab_bytes();
    let llm_active = !leased && !vram_arbiter::can_submit_ui_gpu();
    let report =
        cranos_runtime::pv_vulkan_vsock::run_pv_vulkan_vsock_selftest(ui_slice, 0, llm_active);
    let mut out = String::with_capacity(384);
    cranos_runtime::pv_vulkan_vsock::write_pv_vulkan_selftest_json_into(&mut out, &report);
    out
}
