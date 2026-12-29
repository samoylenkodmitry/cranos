use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use crate::cpu;
use crate::nvgpu_3d::{
    BEGIN_OP_TRIANGLES, BIND_GROUP_PIXEL, BIND_GROUP_VERTEX, emit_bind_cbuf,
    emit_bind_index_buffer, emit_draw_arrays_instanced, emit_draw_indexed_instanced, emit_scissor,
    emit_viewport,
};
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::format_debug_err;
use cranos_runtime::vulkan::{CommandBuffer, RecordedCmd, VkDeviceMemory, VkFence, VkSemaphore};

use super::super::state::{
    NativePipeline, NativeVulkanDevice, TOTAL_COMPUTE_DISPATCHES, TOTAL_DMA_COPIES,
    TOTAL_RENDER_PASSES, TOTAL_SUBMITS,
};
use super::compute_dma::flush_pb;
use super::graphics::RenderPassArgs;

pub(super) struct SubmitState {
    pub(super) pb: Vec<u32>,
    pub(super) transient_vram: Vec<VkDeviceMemory>,
    pub(super) active_compute: Option<NativePipeline>,
    pub(super) render_passes: u64,
    pub(super) dispatches: u64,
    pub(super) dma_copies: u64,
}

impl NativeVulkanDevice {
    fn exec_recorded_cmd(
        &mut self,
        submit: &mut SubmitState,
        cmd: RecordedCmd,
    ) -> Result<(), String> {
        match cmd {
            RecordedCmd::BeginRenderPass {
                color_image,
                load_op,
                clear_rgba,
                width,
                height,
                depth_image,
                clear_depth,
            } => self.exec_begin_render_pass(
                submit,
                RenderPassArgs {
                    color_image,
                    load_op,
                    clear_rgba,
                    width,
                    height,
                    depth_image,
                    clear_depth,
                },
            ),
            RecordedCmd::EndRenderPass => flush_pb(&mut submit.pb, "cranos_vk_render_pass"),
            RecordedCmd::BindPipeline {
                bind_point,
                pipeline,
            } => self.exec_bind_pipeline(submit, bind_point, pipeline),
            RecordedCmd::SetViewport {
                x,
                y,
                width,
                height,
            } => {
                emit_viewport(&mut submit.pb, x, y, width, height, 0.0, 1.0);
                Ok(())
            }
            RecordedCmd::SetScissor {
                x,
                y,
                width,
                height,
            } => {
                emit_scissor(&mut submit.pb, x, y, width, height);
                Ok(())
            }
            RecordedCmd::BindVertexBuffer {
                binding,
                buffer,
                offset,
                stride,
            } => self.exec_bind_vertex_buffer(submit, binding, buffer, offset, stride),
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
                    &mut submit.pb,
                    va + offset,
                    len.saturating_sub(offset) as u32,
                    is_u32,
                );
                Ok(())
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
                emit_bind_cbuf(&mut submit.pb, group, slot, va + offset, size);
                Ok(())
            }
            RecordedCmd::BindDescriptorSet {
                pixel_stage,
                descriptor_set,
            } => self.exec_bind_descriptor_set(submit, pixel_stage, descriptor_set),
            RecordedCmd::Draw {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => {
                emit_draw_arrays_instanced(
                    &mut submit.pb,
                    BEGIN_OP_TRIANGLES,
                    first_vertex,
                    vertex_count,
                    first_instance,
                    instance_count,
                );
                Ok(())
            }
            RecordedCmd::DrawIndexed {
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
            } => {
                emit_draw_indexed_instanced(
                    &mut submit.pb,
                    BEGIN_OP_TRIANGLES,
                    first_index,
                    index_count,
                    vertex_offset,
                    first_instance,
                    instance_count,
                );
                Ok(())
            }
            RecordedCmd::Dispatch { group_x, .. } => self.exec_dispatch(submit, group_x),
            RecordedCmd::CopyBuffer {
                src,
                src_offset,
                dst,
                dst_offset,
                size,
            } => self.exec_copy_buffer(submit, src, src_offset, dst, dst_offset, size),
            RecordedCmd::CopyImageToBuffer {
                src_image,
                dst_buffer,
                dst_offset,
            } => self.exec_copy_image_to_buffer(submit, src_image, dst_buffer, dst_offset),
            RecordedCmd::PipelineBarrier { .. } => flush_pb(&mut submit.pb, "cranos_vk_barrier"),
        }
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
        let mut submit = SubmitState {
            pb,
            transient_vram,
            active_compute: None,
            render_passes: 0,
            dispatches: 0,
            dma_copies: 0,
        };

        let mut exec_err: Option<String> = None;
        for &cmd in &cb.cmds {
            if let Err(e) = self.exec_recorded_cmd(&mut submit, cmd) {
                exec_err = Some(e);
                break;
            }
        }
        if exec_err.is_none()
            && let Err(e) = flush_pb(&mut submit.pb, "cranos_vk_submit_tail")
        {
            exec_err = Some(e);
        }
        for mem in submit.transient_vram.drain(..) {
            let _ = self.free_vram(mem);
        }
        submit.pb.clear();
        if submit.pb.capacity() <= 8192 {
            self.submit_pb = submit.pb;
        }
        if submit.transient_vram.capacity() <= 64 {
            self.submit_transient_vram = submit.transient_vram;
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
        TOTAL_RENDER_PASSES.fetch_add(submit.render_passes, Ordering::Relaxed);
        TOTAL_COMPUTE_DISPATCHES.fetch_add(submit.dispatches, Ordering::Relaxed);
        TOTAL_DMA_COPIES.fetch_add(submit.dma_copies, Ordering::Relaxed);
        Ok(cpu::now_nanos().saturating_sub(t0) / 1000)
    }
}
