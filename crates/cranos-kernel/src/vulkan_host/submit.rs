use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use crate::cpu;
use crate::nvgpu_3d::{
    ATTR_FMT_R32_G32, ATTR_FMT_R32_G32_B32_A32, ATTR_NUM_FLOAT, BEGIN_OP_TRIANGLES,
    BIND_GROUP_PIXEL, BIND_GROUP_VERTEX, GraphicsPipelineState, SHADER_TYPE_PIXEL,
    SHADER_TYPE_VERTEX, SamplerAddress, SamplerFilter, TicDesc, TscDesc, ZT_FORMAT_ZF32,
    emit_bind_cbuf, emit_bind_color_target_pitch, emit_bind_depth_target, emit_bind_index_buffer,
    emit_bind_shader_stage, emit_bind_tex_pools, emit_bind_vertex_stream, emit_clear_color,
    emit_clear_depth_stencil, emit_depth_func, emit_draw_arrays_instanced,
    emit_draw_indexed_instanced, emit_flush_wfi, emit_init_3d_context, emit_invalidate_shaders,
    emit_scissor, emit_vertex_attr, emit_viewport, encode_vertex_attr,
};
use crate::nvgpu_exec;
use crate::nvgpu_ui;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::format_debug_err;
use cranos_runtime::vulkan::{
    CommandBuffer, CompositeDestination, RecordedCmd, VenusSession, VkAttachmentLoadOp, VkFence,
    VkFormat, VkImage, VkPipelineBindPoint, VkSemaphore, execute_venus_session_into,
    teardown_venus_session,
};

use super::state::{
    KernelVenusBackend, NativePipeline, NativeVulkanDevice, TOTAL_COMPUTE_DISPATCHES,
    TOTAL_DMA_COPIES, TOTAL_RENDER_PASSES, TOTAL_SUBMITS, TOTAL_VENUS_CMDS,
    TOTAL_ZERO_COPY_PRESENTS,
};

impl NativeVulkanDevice {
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
