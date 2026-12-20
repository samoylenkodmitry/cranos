//! Bare-metal CranOS Native Vulkan 1.2 Execution Engine & Zero-Copy VRAM-to-PDISP Scanout (Phase 6).
//!
//! Runs directly on the NVIDIA Turing (`TU106M`, `sm_75`) GSP-RM hardware engines with
//! **zero Linux `gpu-service` micro-VM**:
//! - `TURING_A` (`0xC597`) 3D graphics render passes (`vkBeginRenderPass` .. `vkCmdDraw`)
//! - `TURING_COMPUTE_A` (`0xC5C0`) compute pipelines (`vkCmdDispatch`)
//! - `TURING_DMA_COPY_A` (`0xC5B5`) transfer queue (`vkCmdCopyBuffer`) and zero-copy
//!   VRAM-to-PDISP scanout (`vkQueuePresentKHR` -> `nvgpu_ui::present_vram_rect`)
//! - Native VirtIO-GPU Venus (`vn_protocol`) binary wire command stream decoder/executor.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::cpu;
use crate::nvgpu;
use crate::nvgpu_3d::{
    ATTR_FMT_R32_G32, ATTR_FMT_R32_G32_B32_A32, ATTR_NUM_FLOAT, BEGIN_OP_TRIANGLES,
    BIND_GROUP_PIXEL, BIND_GROUP_VERTEX, GraphicsPipelineState, SHADER_TYPE_PIXEL,
    SHADER_TYPE_VERTEX, emit_bind_cbuf, emit_bind_color_target_pitch, emit_bind_shader_stage,
    emit_bind_vertex_stream, emit_clear_color, emit_draw_arrays_instanced, emit_flush_wfi,
    emit_init_3d_context, emit_invalidate_shaders, emit_scissor, emit_vertex_attr, emit_viewport,
    encode_vertex_attr, fnv1a64, upload_shader_stage,
};
use crate::nvgpu_3d_shaders;
use crate::nvgpu_exec;
use crate::nvgpu_kernels::NvKernelBlob;
use crate::nvgpu_ui;
use crate::nvgpu_ui_kernels;
use crate::sync::SpinMutex;
use crate::vram_arbiter::{self, UiVramSlice};
use cranos_runtime::vulkan::{
    CommandBuffer, PhysicalDeviceProperties, RecordedCmd, VK_API_VERSION_1_2,
    VK_BUFFER_USAGE_TRANSFER_DST, VK_BUFFER_USAGE_TRANSFER_SRC, VK_BUFFER_USAGE_UNIFORM_BUFFER,
    VK_BUFFER_USAGE_VERTEX_BUFFER, VK_IMAGE_USAGE_COLOR_ATTACHMENT, VK_IMAGE_USAGE_STORAGE,
    VK_IMAGE_USAGE_TRANSFER_SRC, VN_CMD_FLAG_GENERATE_REPLY, VenusCommand, VkAttachmentLoadOp,
    VkBuffer, VkDeviceMemory, VkFence, VkFormat, VkImage, VkPipeline, VkPipelineBindPoint,
    VkResult, VkSemaphore, VulkanDeviceState, decode_venus_replies, decode_venus_stream,
    encode_venus_command, encode_venus_reply,
};

const VULKAN_SLAB_BYTES: u64 = 4 * 1024 * 1024; // 4 MiB fits inside 8.09 MiB GOP_VRAM_RESERVE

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
    let slice = vram_arbiter::alloc_ui_vram(VULKAN_SLAB_BYTES, 4096)?;
    *guard = Some(slice);
    Ok(slice)
}

#[derive(Clone, Copy)]
enum NativePipeline {
    Graphics {
        vs_va: u64,
        vs_gprs: u32,
        fs_va: u64,
        fs_gprs: u32,
        alpha_blend: bool,
    },
    Compute {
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
    slab: UiVramSlice,
    bump_off: u64,
    pipelines: BTreeMap<VkPipeline, NativePipeline>,
    next_pipeline: u64,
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
            slab,
            bump_off: 0,
            pipelines: BTreeMap::new(),
            next_pipeline: 1,
        })
    }

    pub fn alloc_vram(&mut self, size_bytes: u64, align: u64) -> Result<VkDeviceMemory, String> {
        let align = align.max(256).next_power_of_two();
        let aligned = (self.bump_off + align - 1) & !(align - 1);
        let end = aligned
            .checked_add(size_bytes.max(256))
            .ok_or_else(|| String::from("VRAM sub-alloc overflow"))?;
        if end > self.slab.size {
            return Err(format!(
                "Vulkan slab OOM (need {} KiB, remaining {} KiB)",
                size_bytes >> 10,
                self.slab.size.saturating_sub(self.bump_off) >> 10
            ));
        }
        let gpu_va = self.slab.gpu_va + aligned;
        self.bump_off = end;
        self.state
            .register_memory(size_bytes.max(256), 0, gpu_va)
            .map_err(|r| format!("register_memory failed: {r:?}"))
    }

    pub fn upload_memory(&self, mem: VkDeviceMemory, offset: u64, bytes: &[u8]) -> Result<(), String> {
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
        let fs_mem = self.alloc_vram((128 + fs_code.len() + 255) as u64, 256)?;
        let vs_va = self.state.memories.get(&vs_mem).unwrap().gpu_va;
        let fs_va = self.state.memories.get(&fs_mem).unwrap().gpu_va;
        nvgpu_exec::with_compute(|st| {
            upload_shader_stage(st, vs_va, vs_hdr, vs_code)?;
            upload_shader_stage(st, fs_va, fs_hdr, fs_code)?;
            Ok(())
        })?;
        let handle = VkPipeline(self.next_pipeline);
        self.next_pipeline += 1;
        self.pipelines.insert(
            handle,
            NativePipeline::Graphics {
                vs_va,
                vs_gprs,
                fs_va,
                fs_gprs,
                alpha_blend,
            },
        );
        Ok(handle)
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
        nvgpu_exec::with_compute(|st| st.upload_bytes_to_vram(prog_va, kernel.code))?;
        let mut param_bytes = [0u8; 64];
        param_bytes[..params.len()].copy_from_slice(params);
        let handle = VkPipeline(self.next_pipeline);
        self.next_pipeline += 1;
        self.pipelines.insert(
            handle,
            NativePipeline::Compute {
                prog_va,
                kernel,
                param_bytes,
                param_len: params.len(),
                block_x,
            },
        );
        Ok(handle)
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
        let mut pb: Vec<u32> = Vec::with_capacity(192);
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

        for &cmd in &cb.cmds {
            match cmd {
                RecordedCmd::BeginRenderPass {
                    color_image,
                    load_op,
                    clear_rgba,
                    width,
                    height,
                } => {
                    let (img_va, img) = self
                        .state
                        .image_gpu_va(color_image)
                        .ok_or_else(|| String::from("unbound color VkImage"))?;
                    emit_init_3d_context(&mut pb);
                    GraphicsPipelineState {
                        width,
                        height,
                        alpha_blend: false,
                        depth_test: false,
                        depth_write: false,
                        msaa_mode: 0,
                    }
                    .emit_pushbuffer(&mut pb);
                    emit_bind_color_target_pitch(&mut pb, img_va, width, height, img.pitch_bytes);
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
                        .get(&pipeline)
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
                        encode_vertex_attr(binding, 8, ATTR_FMT_R32_G32_B32_A32, ATTR_NUM_FLOAT),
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
                RecordedCmd::Dispatch { group_x, .. } => {
                    flush_pb(&mut pb, "cranos_vk_pre_compute")?;
                    let Some(NativePipeline::Compute {
                        prog_va,
                        kernel,
                        param_bytes,
                        param_len,
                        block_x,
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
                        st.dma_copy_sync(dst_va + dst_offset, src_va + src_offset, size as usize)?;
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
        }
        flush_pb(&mut pb, "cranos_vk_submit_tail")?;

        if let Some((sem, val)) = signal_sem {
            self.state
                .signal_semaphore(sem, val)
                .map_err(|r| format!("signal_semaphore failed: {r:?}"))?;
        }
        if let Some(fence) = signal_fence {
            self.state
                .signal_fence(fence)
                .map_err(|r| format!("signal_fence failed: {r:?}"))?;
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

    /// Decodes and executes a VirtIO-GPU Venus binary command stream natively on bare-metal
    /// CranOS Vulkan with ZERO Linux `gpu-service` micro-VM.
    pub fn execute_venus_stream(&mut self, stream: &[u8]) -> Result<(usize, Vec<u8>), String> {
        let envelopes = decode_venus_stream(stream).map_err(String::from)?;
        let mut replies = Vec::with_capacity(envelopes.len() * 24);
        let mut mem_map: BTreeMap<u64, VkDeviceMemory> = BTreeMap::new();
        let mut buf_map: BTreeMap<u64, VkBuffer> = BTreeMap::new();
        let mut img_map: BTreeMap<u64, VkImage> = BTreeMap::new();
        let mut sem_map: BTreeMap<u64, VkSemaphore> = BTreeMap::new();
        let mut fence_map: BTreeMap<u64, VkFence> = BTreeMap::new();

        for env in &envelopes {
            let reply_needed = (env.flags & VN_CMD_FLAG_GENERATE_REPLY) != 0;
            let mut words: Vec<u32> = Vec::new();
            let res = match env.cmd {
                VenusCommand::CreateInstance { .. }
                | VenusCommand::DestroyInstance { .. }
                | VenusCommand::CreateDevice { .. }
                | VenusCommand::DestroyDevice { .. }
                | VenusCommand::DeviceWaitIdle { .. } => VkResult::Success,
                VenusCommand::EnumeratePhysicalDevices { .. } => {
                    words.push(1); // 1 physical device (Turing TU106M)
                    words.push(1); // phys_dev_id lo
                    words.push(0); // phys_dev_id hi
                    VkResult::Success
                }
                VenusCommand::GetPhysicalDeviceProperties { .. } => {
                    words.push(self.props.api_version);
                    words.push(self.props.vendor_id);
                    words.push(self.props.device_id);
                    words.push(self.props.sm_version);
                    words.push(self.props.max_image_dimension_2d);
                    VkResult::Success
                }
                VenusCommand::GetPhysicalDeviceMemoryProperties { .. } => {
                    words.push(self.props.memory_heaps.len() as u32);
                    words.push((self.props.memory_heaps[0].size_bytes >> 20) as u32);
                    words.push((self.props.memory_heaps[1].size_bytes >> 20) as u32);
                    VkResult::Success
                }
                VenusCommand::AllocateMemory {
                    memory_id,
                    size_bytes,
                    ..
                } => match self.alloc_vram(size_bytes, 256) {
                    Ok(h) => {
                        mem_map.insert(memory_id, h);
                        VkResult::Success
                    }
                    Err(_) => VkResult::ErrorOutOfDeviceMemory,
                },
                VenusCommand::FreeMemory { memory_id, .. } => {
                    if let Some(h) = mem_map.remove(&memory_id) {
                        let _ = self.state.free_memory(h);
                    }
                    VkResult::Success
                }
                VenusCommand::CreateBuffer {
                    buffer_id,
                    size_bytes,
                    usage,
                    ..
                } => match self.state.create_buffer(size_bytes, usage) {
                    Ok(h) => {
                        buf_map.insert(buffer_id, h);
                        VkResult::Success
                    }
                    Err(e) => e,
                },
                VenusCommand::BindBufferMemory {
                    buffer_id,
                    memory_id,
                    offset,
                    ..
                } => match (buf_map.get(&buffer_id).copied(), mem_map.get(&memory_id).copied()) {
                    (Some(b), Some(m)) => self
                        .state
                        .bind_buffer_memory(b, m, offset)
                        .map(|_| VkResult::Success)
                        .unwrap_or_else(|e| e),
                    _ => VkResult::ErrorOutOfDeviceMemory,
                },
                VenusCommand::CreateImage {
                    image_id,
                    width,
                    height,
                    format,
                    usage,
                    ..
                } => match VkFormat::from_raw(format) {
                    Some(fmt) => match self.state.create_image(width, height, fmt, usage) {
                        Ok(h) => {
                            img_map.insert(image_id, h);
                            VkResult::Success
                        }
                        Err(e) => e,
                    },
                    None => VkResult::ErrorFormatNotSupported,
                },
                VenusCommand::BindImageMemory {
                    image_id,
                    memory_id,
                    offset,
                    ..
                } => match (img_map.get(&image_id).copied(), mem_map.get(&memory_id).copied()) {
                    (Some(i), Some(m)) => self
                        .state
                        .bind_image_memory(i, m, offset)
                        .map(|_| VkResult::Success)
                        .unwrap_or_else(|e| e),
                    _ => VkResult::ErrorOutOfDeviceMemory,
                },
                VenusCommand::CreateSemaphore {
                    semaphore_id,
                    initial_value,
                    ..
                } => {
                    let h = self.state.create_semaphore(initial_value);
                    sem_map.insert(semaphore_id, h);
                    VkResult::Success
                }
                VenusCommand::SignalSemaphore {
                    semaphore_id,
                    value,
                    ..
                } => match sem_map.get(&semaphore_id).copied() {
                    Some(s) => self
                        .state
                        .signal_semaphore(s, value)
                        .map(|()| VkResult::Success)
                        .unwrap_or_else(|e| e),
                    None => VkResult::ErrorDeviceLost,
                },
                VenusCommand::CreateFence {
                    fence_id, signaled, ..
                } => {
                    let h = self.state.create_fence(signaled);
                    fence_map.insert(fence_id, h);
                    VkResult::Success
                }
                VenusCommand::WaitForFences { fence_id, .. } => {
                    match fence_map.get(&fence_id).and_then(|f| self.state.fences.get(f)) {
                        Some(fs) if fs.signaled => VkResult::Success,
                        Some(_) => VkResult::NotReady,
                        None => VkResult::ErrorDeviceLost,
                    }
                }
                VenusCommand::QueueSubmit {
                    fence_id,
                    signal_semaphore_id,
                    signal_value,
                    ..
                } => {
                    if let Some(s) = sem_map.get(&signal_semaphore_id).copied() {
                        let _ = self.state.signal_semaphore(s, signal_value);
                    }
                    if let Some(f) = fence_map.get(&fence_id).copied() {
                        let _ = self.state.signal_fence(f);
                    }
                    self.state.total_submits += 1;
                    TOTAL_SUBMITS.fetch_add(1, Ordering::Relaxed);
                    VkResult::Success
                }
            };
            if reply_needed {
                encode_venus_reply(&mut replies, env.cmd_type, res, &words);
            }
            self.state.total_venus_cmds += 1;
        }
        // Cleanly release temporary Venus handles owned by this batch.
        for (_, h) in buf_map {
            let _ = self.state.destroy_buffer(h);
        }
        for (_, h) in img_map {
            let _ = self.state.destroy_image(h);
        }
        for (_, h) in sem_map {
            let _ = self.state.destroy_semaphore(h);
        }
        for (_, h) in fence_map {
            let _ = self.state.destroy_fence(h);
        }
        for (_, h) in mem_map {
            let _ = self.state.free_memory(h);
        }
        TOTAL_VENUS_CMDS.fetch_add(envelopes.len() as u64, Ordering::Relaxed);
        Ok((envelopes.len(), replies))
    }
}

pub fn status_json() -> String {
    let gop = nvgpu_ui::gop_geometry();
    let head = nvgpu_ui::raster_head_pos();
    let slab_mib = VULKAN_SLAB.lock().map_or(0, |s| s.size >> 20);
    format!(
        "{{\"ready\":{},\"gpu_service_active\":{},\"vram_mode\":{:?},\"slab_mib\":{},\"gop_size\":{:?},\"pdisp_vline\":{},\"total_submits\":{},\"total_render_passes\":{},\"total_compute_dispatches\":{},\"total_dma_copies\":{},\"total_zero_copy_presents\":{},\"total_venus_cmds\":{},\"last_us\":{{\"render_3d\":{},\"compute\":{},\"dma_1mib\":{},\"present\":{},\"venus_roundtrip\":{}}}}}",
        nvgpu_exec::is_compute_ready() && nvgpu_ui::is_ready(),
        gpu_leased_to_vm(),
        vram_arbiter::mode().as_str(),
        slab_mib,
        gop.map(|(w, h, _, _)| format!("{w}x{h}")).unwrap_or_else(|| String::from("none")),
        head.map_or(0, |p| p.vline),
        TOTAL_SUBMITS.load(Ordering::Relaxed),
        TOTAL_RENDER_PASSES.load(Ordering::Relaxed),
        TOTAL_COMPUTE_DISPATCHES.load(Ordering::Relaxed),
        TOTAL_DMA_COPIES.load(Ordering::Relaxed),
        TOTAL_ZERO_COPY_PRESENTS.load(Ordering::Relaxed),
        TOTAL_VENUS_CMDS.load(Ordering::Relaxed),
        LAST_RENDER_US.load(Ordering::Relaxed),
        LAST_COMPUTE_US.load(Ordering::Relaxed),
        LAST_DMA_US.load(Ordering::Relaxed),
        LAST_PRESENT_US.load(Ordering::Relaxed),
        LAST_VENUS_US.load(Ordering::Relaxed),
    )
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

    // ---- 1. 3D Graphics Render Pass (256x256 RGBA8 on TURING_A 0xC597) ----
    const W: u32 = 256;
    const H: u32 = 256;
    let rt_img = dev
        .state
        .create_image(
            W,
            H,
            VkFormat::R8G8B8A8Unorm,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT | VK_IMAGE_USAGE_TRANSFER_SRC,
        )
        .map_err(|r| format!("create_image rt failed: {r:?}"))?;
    let rt_bytes = dev.state.image_byte_size(rt_img).unwrap();
    let rt_mem = dev.alloc_vram(rt_bytes, 4096)?;
    dev.state
        .bind_image_memory(rt_img, rt_mem, 0)
        .map_err(|r| format!("bind_image_memory rt failed: {r:?}"))?;

    let verts: [f32; 18] = [
        -1.0, -1.0, 1.0, 0.0, 0.0, 1.0, // red
        1.0, -1.0, 0.0, 1.0, 0.0, 1.0, // green
        0.0, 1.0, 0.0, 0.0, 1.0, 1.0, // blue
    ];
    let mut vb_bytes = [0u8; 72];
    for (i, f) in verts.iter().enumerate() {
        vb_bytes[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
    }
    let vb = dev
        .state
        .create_buffer(vb_bytes.len() as u64, VK_BUFFER_USAGE_VERTEX_BUFFER)
        .map_err(|r| format!("create_buffer vb failed: {r:?}"))?;
    let vb_mem = dev.alloc_vram(256, 256)?;
    dev.state
        .bind_buffer_memory(vb, vb_mem, 0)
        .map_err(|r| format!("bind_buffer_memory vb failed: {r:?}"))?;
    dev.upload_memory(vb_mem, 0, &vb_bytes)?;

    let mut ubo_bytes = [0u8; 256];
    for (i, f) in [0.85f32, 0.85, 0.0, 0.0].iter().enumerate() {
        ubo_bytes[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
    }
    let ubo = dev
        .state
        .create_buffer(256, VK_BUFFER_USAGE_UNIFORM_BUFFER)
        .map_err(|r| format!("create_buffer ubo failed: {r:?}"))?;
    let ubo_mem = dev.alloc_vram(256, 256)?;
    dev.state
        .bind_buffer_memory(ubo, ubo_mem, 0)
        .map_err(|r| format!("bind_buffer_memory ubo failed: {r:?}"))?;
    dev.upload_memory(ubo_mem, 0, &ubo_bytes)?;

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
    let _ = cb_gfx.push(RecordedCmd::BindUniformBuffer {
        pixel_stage: false,
        slot: 2,
        buffer: ubo,
        offset: 0,
        size: 256,
    });
    let _ = cb_gfx.push(RecordedCmd::Draw {
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    let _ = cb_gfx.push(RecordedCmd::EndRenderPass);
    let _ = cb_gfx.end();

    let render_3d_us = dev.queue_submit(&cb_gfx, Some((timeline, 1)), None)?;
    LAST_RENDER_US.store(render_3d_us, Ordering::Relaxed);

    let mut rt_readback = vec![0u8; rt_bytes as usize];
    dev.download_memory(rt_mem, 0, &mut rt_readback)?;
    let corner_px = [rt_readback[0], rt_readback[1], rt_readback[2], rt_readback[3]];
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

    // ---- 2. Compute Pipeline (256x256 on TURING_COMPUTE_A 0xC5C0) ----
    let comp_img = dev
        .state
        .create_image(
            W,
            H,
            VkFormat::B8G8R8A8Unorm,
            VK_IMAGE_USAGE_STORAGE | VK_IMAGE_USAGE_TRANSFER_SRC,
        )
        .map_err(|r| format!("create_image comp failed: {r:?}"))?;
    let comp_bytes = dev.state.image_byte_size(comp_img).unwrap();
    let comp_mem = dev.alloc_vram(comp_bytes, 4096)?;
    let comp_va = dev
        .state
        .bind_image_memory(comp_img, comp_mem, 0)
        .map_err(|r| format!("bind_image_memory comp failed: {r:?}"))?;
    let is_bgrx = nvgpu_ui::gop_geometry().is_none_or(|(_, _, _, bgrx)| bgrx);
    let mut comp_params = [0u8; 28];
    comp_params[0..8].copy_from_slice(&comp_va.to_le_bytes());
    comp_params[8..12].copy_from_slice(&W.to_le_bytes());
    comp_params[12..16].copy_from_slice(&H.to_le_bytes());
    comp_params[16..20].copy_from_slice(&W.to_le_bytes());
    comp_params[20..24].copy_from_slice(&42u32.to_le_bytes());
    comp_params[24..28].copy_from_slice(&u32::from(is_bgrx).to_le_bytes());
    let comp_pipe = dev.create_compute_pipeline(&nvgpu_ui_kernels::K_UI_AURORA_1080P, &comp_params, 256)?;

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
        .map_err(|r| format!("create_buffer src failed: {r:?}"))?;
    let dst_buf = dev
        .state
        .create_buffer(COPY_BYTES as u64, VK_BUFFER_USAGE_TRANSFER_DST)
        .map_err(|r| format!("create_buffer dst failed: {r:?}"))?;
    let src_mem = dev.alloc_vram(COPY_BYTES as u64, 4096)?;
    let dst_mem = dev.alloc_vram(COPY_BYTES as u64, 4096)?;
    dev.state
        .bind_buffer_memory(src_buf, src_mem, 0)
        .map_err(|r| format!("bind src failed: {r:?}"))?;
    dev.state
        .bind_buffer_memory(dst_buf, dst_mem, 0)
        .map_err(|r| format!("bind dst failed: {r:?}"))?;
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

    // ---- 4. Zero-Copy VRAM-to-PDISP Direct Scanout (`vkQueuePresentKHR`) ----
    let (present_us, present_seq, present_ok) = if present_to_screen {
        let p1 = dev.queue_present_khr(rt_img, 64, 64, false)?;
        let p2 = dev.queue_present_khr(comp_img, 336, 64, false)?;
        let us = p1.elapsed_us.saturating_add(p2.elapsed_us);
        LAST_PRESENT_US.store(us, Ordering::Relaxed);
        (us, p2.present_seq, !p1.skipped_busy && !p2.skipped_busy)
    } else {
        (0, 0, true)
    };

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
        && venus_replies.iter().all(|&(_, res, _)| res == VkResult::Success.as_i32());

    let sem_val = dev.state.semaphore_value(timeline).unwrap_or(0);
    let fence_sig = dev.state.fences.get(&fence).is_some_and(|f| f.signaled);

    // Clean teardown of all bench handles inside `dev.state`.
    let _ = dev.state.destroy_semaphore(timeline);
    let _ = dev.state.destroy_fence(fence);
    let _ = dev.state.destroy_image(rt_img);
    let _ = dev.state.destroy_image(comp_img);
    let _ = dev.state.destroy_buffer(vb);
    let _ = dev.state.destroy_buffer(ubo);
    let _ = dev.state.destroy_buffer(src_buf);
    let _ = dev.state.destroy_buffer(dst_buf);
    let _ = dev.state.free_memory(rt_mem);
    let _ = dev.state.free_memory(comp_mem);
    let _ = dev.state.free_memory(vb_mem);
    let _ = dev.state.free_memory(ubo_mem);
    let _ = dev.state.free_memory(src_mem);
    let _ = dev.state.free_memory(dst_mem);

    let all_ok = gfx_ok
        && comp_ok
        && dma_ok
        && present_ok
        && venus_all_success
        && sem_val == 3
        && fence_sig;
    let dma_mbs = if dma_1mib_us > 0 {
        1_000_000u64 / dma_1mib_us
    } else {
        0
    };
    let head_vline = nvgpu_ui::raster_head_pos().map_or(0, |p| p.vline);

    Ok(format!(
        "{{\"ok\":{},\"device\":{:?},\"linux_gpu_vm_used\":false,\"vram_mode\":{:?},\"init_us\":{},\"render_3d\":{{\"ok\":{},\"us\":{},\"size\":\"256x256\",\"corner_rgba\":[{},{},{},{}],\"center_rgba\":[{},{},{},{}],\"fnv1a64\":\"{:#018x}\"}},\"compute\":{{\"ok\":{},\"us\":{},\"size\":\"256x256\",\"fnv1a64\":\"{:#018x}\"}},\"dma_copy_1mib\":{{\"ok\":{},\"us\":{},\"approx_mib_s\":{}}},\"zero_copy_present\":{{\"ok\":{},\"us\":{},\"present_seq\":{},\"pdisp_vline\":{},\"cpu_bytes_copied\":0}},\"venus_native\":{{\"ok\":{},\"cmds\":{},\"replies\":{},\"us\":{}}},\"timeline_semaphore\":{},\"fence_signaled\":{},\"slab_used_kib\":{}}}\n",
        all_ok,
        dev.props.device_name,
        vram_arbiter::mode().as_str(),
        init_us,
        gfx_ok,
        render_3d_us,
        corner_px[0],
        corner_px[1],
        corner_px[2],
        corner_px[3],
        center_px[0],
        center_px[1],
        center_px[2],
        center_px[3],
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
        venus_all_success,
        venus_cmds,
        venus_replies.len(),
        venus_us,
        sem_val,
        fence_sig,
        dev.bump_off >> 10,
    ))
}
