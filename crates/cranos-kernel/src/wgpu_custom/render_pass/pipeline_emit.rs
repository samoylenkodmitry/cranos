use alloc::sync::Arc;

use crate::nvgpu_3d::{
    self, BIND_GROUP_PIXEL, BIND_GROUP_VERTEX, GraphicsPipelineState, SHADER_TYPE_PIXEL,
    SHADER_TYPE_VERTEX,
};

use super::super::resources::CranosRenderPipeline;
use super::super::shader_pack::authorize_stage_pair;
use super::super::state::record_cross_surface_denial;
use super::cmd_emit::PassEncoderState;

impl<'a> PassEncoderState<'a> {
    pub(super) fn emit_set_pipeline(&mut self, pb: &mut Vec<u32>, p: &'a CranosRenderPipeline) {
        if self.cur_pipe.is_some_and(|prev| Arc::ptr_eq(&prev.0, &p.0)) {
            return;
        }
        self.cur_pipe = Some(p);
        let (live_vs, live_fs) = if p.owner_surface == self.device_surface {
            authorize_stage_pair(p.vs_handle, p.fs_handle, self.device_surface)
        } else {
            record_cross_surface_denial();
            (None, None)
        };
        self.pipeline_ready = live_vs.is_some() && (self.rt_opt.is_none() || live_fs.is_some());
        self.topology = p.topology;
        self.streams = p.vertex_streams.as_slice();
        GraphicsPipelineState {
            width: self.pass_w,
            height: self.pass_h,
            alpha_blend: false,
            depth_test: p.depth_test,
            depth_write: p.depth_write,
            msaa_mode: 0,
        }
        .emit_pushbuffer(pb);
        if let Some((x, y, w, h, min_d, max_d)) = self.cur_viewport {
            nvgpu_3d::emit_viewport(pb, x, y, w, h, min_d, max_d);
        }
        if let Some((x, y, w, h)) = self.cur_scissor {
            nvgpu_3d::emit_scissor(pb, x, y, w, h);
        }
        nvgpu_3d::emit_blend_state(pb, p.blend);
        nvgpu_3d::emit_depth_func(pb, p.depth_func);
        let mut active_mask = 0u32;
        for &(loc, enc) in p.vertex_attrs.iter() {
            if loc < 32 {
                active_mask |= 1u32 << loc;
            }
            nvgpu_3d::emit_vertex_attr(pb, loc, enc);
        }
        for loc in 0..16u32 {
            if (active_mask & (1u32 << loc)) == 0 {
                nvgpu_3d::emit_vertex_attr(pb, loc, nvgpu_3d::encode_vertex_attr_inactive());
            }
        }
        let zero_cb = self.scratch.map(|s| s.gpu_va + 16 * 1024);
        if let Some(vs) = live_vs {
            if vs.const_size > 0 {
                if self.cbuf_cache.bind_vs(0, vs.const_va, vs.const_size) {
                    nvgpu_3d::emit_bind_cbuf(pb, BIND_GROUP_VERTEX, 0, vs.const_va, vs.const_size);
                }
            } else if let Some(zva) = zero_cb
                && self.cbuf_cache.bind_vs(0, zva, 256)
            {
                nvgpu_3d::emit_bind_cbuf(pb, BIND_GROUP_VERTEX, 0, zva, 256);
            }
            nvgpu_3d::emit_bind_shader_stage(
                pb,
                SHADER_TYPE_VERTEX,
                BIND_GROUP_VERTEX,
                vs.hdr_va,
                vs.num_gprs,
            );
        }
        if let Some(fs) = live_fs {
            if fs.const_size > 0 {
                if self.cbuf_cache.bind_fs(0, fs.const_va, fs.const_size) {
                    nvgpu_3d::emit_bind_cbuf(pb, BIND_GROUP_PIXEL, 0, fs.const_va, fs.const_size);
                }
            } else if let Some(zva) = zero_cb
                && self.cbuf_cache.bind_fs(0, zva, 256)
            {
                nvgpu_3d::emit_bind_cbuf(pb, BIND_GROUP_PIXEL, 0, zva, 256);
            }
            nvgpu_3d::emit_bind_shader_stage(
                pb,
                SHADER_TYPE_PIXEL,
                BIND_GROUP_PIXEL,
                fs.hdr_va,
                fs.num_gprs,
            );
        } else {
            nvgpu_3d::emit_disable_shader_stage(pb, SHADER_TYPE_PIXEL);
        }
        for (slot, bound_vb) in self.bound_vbs.iter().enumerate() {
            if let Some(&(stride, per_inst)) = self.streams.get(slot)
                && let Some((va, size)) = *bound_vb
            {
                nvgpu_3d::emit_bind_vertex_stream_ex(pb, slot as u32, va, size, stride, per_inst);
            } else {
                nvgpu_3d::emit_disable_vertex_stream(pb, slot as u32);
            }
        }
    }
}
