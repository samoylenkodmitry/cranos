use alloc::string::String;

use crate::nvgpu_3d::{
    ATTR_FMT_R32_G32, ATTR_FMT_R32_G32_B32_A32, ATTR_NUM_FLOAT, BIND_GROUP_PIXEL,
    BIND_GROUP_VERTEX, GraphicsPipelineState, SHADER_TYPE_PIXEL, SHADER_TYPE_VERTEX,
    SamplerAddress, SamplerFilter, TicDesc, TscDesc, ZT_FORMAT_ZF32, emit_bind_cbuf,
    emit_bind_color_target_pitch, emit_bind_depth_target, emit_bind_shader_stage,
    emit_bind_tex_pools, emit_bind_vertex_stream, emit_clear_color, emit_clear_depth_stencil,
    emit_depth_func, emit_init_3d_context, emit_invalidate_shaders, emit_vertex_attr,
    encode_vertex_attr,
};
use cranos_runtime::vulkan::{
    VkAttachmentLoadOp, VkBuffer, VkDescriptorSet, VkFormat, VkImage, VkPipeline,
    VkPipelineBindPoint,
};

use super::super::state::{NativePipeline, NativeVulkanDevice};
use super::queue::SubmitState;

pub(super) struct RenderPassArgs {
    pub(super) color_image: VkImage,
    pub(super) load_op: VkAttachmentLoadOp,
    pub(super) clear_rgba: [f32; 4],
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) depth_image: Option<VkImage>,
    pub(super) clear_depth: Option<f32>,
}

impl NativeVulkanDevice {
    pub(super) fn exec_begin_render_pass(
        &self,
        submit: &mut SubmitState,
        args: RenderPassArgs,
    ) -> Result<(), String> {
        let (img_va, img) = self
            .state
            .image_gpu_va(args.color_image)
            .ok_or_else(|| String::from("unbound color VkImage"))?;
        let has_depth = args.depth_image.is_some();
        emit_init_3d_context(&mut submit.pb);
        GraphicsPipelineState {
            width: args.width,
            height: args.height,
            alpha_blend: false,
            depth_test: has_depth,
            depth_write: has_depth,
            msaa_mode: 0,
        }
        .emit_pushbuffer(&mut submit.pb);
        emit_bind_color_target_pitch(
            &mut submit.pb,
            img_va,
            args.width,
            args.height,
            img.pitch_bytes,
        );
        if let Some(d_img) = args.depth_image {
            let (d_va, _) = self
                .state
                .image_gpu_va(d_img)
                .ok_or_else(|| String::from("unbound depth VkImage"))?;
            emit_bind_depth_target(
                &mut submit.pb,
                d_va,
                args.width,
                args.height,
                4,
                ZT_FORMAT_ZF32,
            );
            emit_depth_func(&mut submit.pb, 0x0203); // GL_LEQUAL
            if let Some(z) = args.clear_depth {
                emit_clear_depth_stencil(&mut submit.pb, Some(z), None);
            }
        }
        if args.load_op == VkAttachmentLoadOp::Clear {
            emit_clear_color(&mut submit.pb, args.clear_rgba);
        }
        submit.render_passes += 1;
        Ok(())
    }

    pub(super) fn exec_bind_pipeline(
        &self,
        submit: &mut SubmitState,
        bind_point: VkPipelineBindPoint,
        pipeline: VkPipeline,
    ) -> Result<(), String> {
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
                        &mut submit.pb,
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
                emit_invalidate_shaders(&mut submit.pb);
                emit_bind_shader_stage(
                    &mut submit.pb,
                    SHADER_TYPE_VERTEX,
                    BIND_GROUP_VERTEX,
                    vs_va,
                    vs_gprs,
                );
                emit_bind_shader_stage(
                    &mut submit.pb,
                    SHADER_TYPE_PIXEL,
                    BIND_GROUP_PIXEL,
                    fs_va,
                    fs_gprs,
                );
                Ok(())
            }
            (VkPipelineBindPoint::Compute, p @ NativePipeline::Compute { .. }) => {
                submit.active_compute = Some(p);
                Ok(())
            }
            _ => Err(String::from("pipeline bind point mismatch")),
        }
    }

    pub(super) fn exec_bind_vertex_buffer(
        &self,
        submit: &mut SubmitState,
        binding: u32,
        buffer: VkBuffer,
        offset: u64,
        stride: u32,
    ) -> Result<(), String> {
        let (va, len) = self
            .state
            .buffer_gpu_va(buffer)
            .ok_or_else(|| String::from("unbound vertex VkBuffer"))?;
        emit_bind_vertex_stream(
            &mut submit.pb,
            binding,
            va + offset,
            len.saturating_sub(offset) as u32,
            stride,
        );
        emit_vertex_attr(
            &mut submit.pb,
            0,
            encode_vertex_attr(binding, 0, ATTR_FMT_R32_G32, ATTR_NUM_FLOAT),
        );
        emit_vertex_attr(
            &mut submit.pb,
            1,
            encode_vertex_attr(binding, 8, ATTR_FMT_R32_G32_B32_A32, ATTR_NUM_FLOAT),
        );
        Ok(())
    }

    pub(super) fn exec_bind_descriptor_set(
        &mut self,
        submit: &mut SubmitState,
        pixel_stage: bool,
        descriptor_set: VkDescriptorSet,
    ) -> Result<(), String> {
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
            emit_bind_cbuf(&mut submit.pb, group, slot, va + offset, size);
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
            let bgra = matches!(img.format, VkFormat::B8G8R8A8Unorm | VkFormat::B8G8R8A8Srgb);
            let tic = TicDesc::pitch_2d_rgba8(img_va, img.width, img.height, img.pitch_bytes, bgra);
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
            submit.transient_vram.push(pool_mem);
            let pool_va = self.state.memories.get(&pool_mem).unwrap().gpu_va;
            let mut pool_bytes = [0u8; 512];
            pool_bytes[0..32].copy_from_slice(&tic.to_bytes());
            pool_bytes[256..288].copy_from_slice(&tsc.to_bytes());
            self.upload_memory(pool_mem, 0, &pool_bytes)?;
            emit_bind_tex_pools(&mut submit.pb, pool_va, 1, pool_va + 256, 1);
        }
        Ok(())
    }
}
