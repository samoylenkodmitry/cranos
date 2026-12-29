use alloc::sync::Arc;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::nvgpu_3d::{
    self, BEGIN_OP_TRIANGLES, BIND_GROUP_PIXEL, BIND_GROUP_VERTEX, GraphicsPipelineState,
    SHADER_TYPE_PIXEL, SHADER_TYPE_VERTEX,
};
use cranos_runtime::wgpu_batch::{CbufBindingCache, resolve_buffer_binding};

use super::super::encoder::PassCmd;
use super::super::resources::{BoundResource, CranosRenderPipeline, UploadedStage};
use super::super::state::{recycle_pb_vec, take_pb_vec};

pub(in crate::wgpu_custom) static DRY_RUN_PB_ENCODE: AtomicBool = AtomicBool::new(false);
pub(in crate::wgpu_custom) static DRY_RUN_PB_WORDS: AtomicU64 = AtomicU64::new(0);

pub fn set_dry_run_pb_encode(enabled: bool) {
    DRY_RUN_PB_WORDS.store(0, Ordering::Relaxed);
    DRY_RUN_PB_ENCODE.store(enabled, Ordering::Release);
}

pub fn take_dry_run_pb_words() -> u64 {
    DRY_RUN_PB_WORDS.swap(0, Ordering::AcqRel)
}

/// Per-frame CPU encoding telemetry collected for one synthetic shader benchmark leg.
#[derive(Clone, Copy, Debug)]
pub struct BenchLegStats {
    pub frames: u64,
    pub total_ns: u64,
    pub allocs_per_frame: u64,
    pub bytes_per_frame: u64,
    pub passes_per_frame: u64,
    pub draws_per_frame: u64,
    pub pb_words_per_frame: u64,
}

pub(in crate::wgpu_custom) fn emit_pass_dry_run_0xc597(
    pass_w: u32,
    pass_h: u32,
    clear_rgba: Option<[f32; 4]>,
    cmds: &[PassCmd],
) -> usize {
    let mut pb = take_pb_vec();
    nvgpu_3d::emit_init_3d_context(&mut pb);
    nvgpu_3d::emit_bind_color_target_pitch_bpp(
        &mut pb,
        0x3000_0000,
        pass_w,
        pass_h,
        pass_w.saturating_mul(4),
        4,
        true,
    );
    if let Some(rgba) = clear_rgba {
        nvgpu_3d::emit_clear_color(&mut pb, rgba);
    }
    nvgpu_3d::emit_invalidate_shaders(&mut pb);
    let mut streams: &[(u32, bool)] = &[];
    let mut topology = BEGIN_OP_TRIANGLES;
    let mut bound_vbs: [Option<(u64, u32)>; 16] = [None; 16];
    let mut cbuf_cache = CbufBindingCache::new();
    let mut cur_viewport: Option<(f32, f32, f32, f32, f32, f32)> = None;
    let mut cur_scissor: Option<(u32, u32, u32, u32)> = None;
    let mut cur_pipe: Option<&CranosRenderPipeline> = None;
    let stub = UploadedStage {
        hdr_va: 0x2000_0000,
        code_bytes: 64,
        num_gprs: 16,
        slm_size: 0,
        const_va: 0,
        const_size: 0,
        hdr_slice: None,
        const_slice: None,
    };
    for cmd in cmds {
        match cmd {
            PassCmd::SetPipeline(p) => {
                if cur_pipe.is_some_and(|prev| Arc::ptr_eq(&prev.0, &p.0)) {
                    continue;
                }
                cur_pipe = Some(p);
                topology = p.topology;
                streams = p.vertex_streams.as_slice();
                GraphicsPipelineState {
                    width: pass_w,
                    height: pass_h,
                    alpha_blend: false,
                    depth_test: p.depth_test,
                    depth_write: p.depth_write,
                    msaa_mode: 0,
                }
                .emit_pushbuffer(&mut pb);
                if let Some((x, y, w, h, min_d, max_d)) = cur_viewport {
                    nvgpu_3d::emit_viewport(&mut pb, x, y, w, h, min_d, max_d);
                }
                if let Some((x, y, w, h)) = cur_scissor {
                    nvgpu_3d::emit_scissor(&mut pb, x, y, w, h);
                }
                nvgpu_3d::emit_blend_state(&mut pb, p.blend);
                nvgpu_3d::emit_depth_func(&mut pb, p.depth_func);
                let mut active_mask = 0u32;
                for &(loc, enc) in p.vertex_attrs.iter() {
                    if loc < 32 {
                        active_mask |= 1u32 << loc;
                    }
                    nvgpu_3d::emit_vertex_attr(&mut pb, loc, enc);
                }
                for loc in 0..16u32 {
                    if (active_mask & (1u32 << loc)) == 0 {
                        nvgpu_3d::emit_vertex_attr(
                            &mut pb,
                            loc,
                            nvgpu_3d::encode_vertex_attr_inactive(),
                        );
                    }
                }
                let vs = p.vs.unwrap_or(stub);
                let fs = p.fs.unwrap_or(stub);
                if cbuf_cache.bind_vs(0, 0x2001_0000, 256) {
                    nvgpu_3d::emit_bind_cbuf(&mut pb, BIND_GROUP_VERTEX, 0, 0x2001_0000, 256);
                }
                nvgpu_3d::emit_bind_shader_stage(
                    &mut pb,
                    SHADER_TYPE_VERTEX,
                    BIND_GROUP_VERTEX,
                    vs.hdr_va,
                    vs.num_gprs,
                );
                if cbuf_cache.bind_fs(0, 0x2001_0000, 256) {
                    nvgpu_3d::emit_bind_cbuf(&mut pb, BIND_GROUP_PIXEL, 0, 0x2001_0000, 256);
                }
                nvgpu_3d::emit_bind_shader_stage(
                    &mut pb,
                    SHADER_TYPE_PIXEL,
                    BIND_GROUP_PIXEL,
                    fs.hdr_va,
                    fs.num_gprs,
                );
                for (slot, vb) in bound_vbs.iter().enumerate() {
                    if let (Some(&(stride, per_inst)), Some((va, size))) = (streams.get(slot), *vb)
                    {
                        nvgpu_3d::emit_bind_vertex_stream_ex(
                            &mut pb,
                            slot as u32,
                            va,
                            size,
                            stride,
                            per_inst,
                        );
                    } else {
                        nvgpu_3d::emit_disable_vertex_stream(&mut pb, slot as u32);
                    }
                }
            }
            PassCmd::SetBindGroup {
                group,
                entries,
                dyn_offsets,
            } => {
                let mut dyn_cur = 0usize;
                let offs = dyn_offsets.as_slice();
                for e in entries.iter() {
                    match e {
                        BoundResource::Buffer {
                            binding,
                            va,
                            buf_end,
                            size,
                            explicit_size,
                            uniform: true,
                            dynamic_offset,
                            ..
                        } => {
                            let (rva, rsz) = resolve_buffer_binding(
                                *va,
                                *buf_end,
                                *size,
                                *explicit_size,
                                *dynamic_offset,
                                offs,
                                &mut dyn_cur,
                            );
                            let cbuf_slot = (2 + group * 3 + binding) % 14;
                            if cbuf_cache.bind_vs(cbuf_slot, rva, rsz) {
                                nvgpu_3d::emit_bind_cbuf(
                                    &mut pb,
                                    BIND_GROUP_VERTEX,
                                    cbuf_slot,
                                    rva,
                                    rsz,
                                );
                            }
                            if cbuf_cache.bind_fs(cbuf_slot, rva, rsz) {
                                nvgpu_3d::emit_bind_cbuf(
                                    &mut pb,
                                    BIND_GROUP_PIXEL,
                                    cbuf_slot,
                                    rva,
                                    rsz,
                                );
                            }
                        }
                        BoundResource::Buffer {
                            dynamic_offset: true,
                            ..
                        } => {
                            dyn_cur += 1;
                        }
                        _ => {}
                    }
                }
            }
            PassCmd::SetVertexBuffer { slot, va, size } => {
                if (*slot as usize) < bound_vbs.len() {
                    bound_vbs[*slot as usize] = Some((*va, *size));
                }
                if let Some(&(stride, per_inst)) = streams.get(*slot as usize) {
                    nvgpu_3d::emit_bind_vertex_stream_ex(
                        &mut pb, *slot, *va, *size, stride, per_inst,
                    );
                }
            }
            PassCmd::SetIndexBuffer { va, size, is_u32 } => {
                nvgpu_3d::emit_bind_index_buffer(&mut pb, *va, *size, *is_u32);
            }
            PassCmd::SetScissor { x, y, w, h } => {
                cur_scissor = Some((*x, *y, *w, *h));
                nvgpu_3d::emit_scissor(&mut pb, *x, *y, *w, *h);
            }
            PassCmd::SetViewport {
                x,
                y,
                w,
                h,
                min_d,
                max_d,
            } => {
                cur_viewport = Some((*x, *y, *w, *h, *min_d, *max_d));
                nvgpu_3d::emit_viewport(&mut pb, *x, *y, *w, *h, *min_d, *max_d);
            }
            PassCmd::Draw {
                first,
                count,
                first_inst,
                inst_count,
            } => {
                nvgpu_3d::emit_draw_arrays_instanced(
                    &mut pb,
                    topology,
                    *first,
                    *count,
                    *first_inst,
                    *inst_count,
                );
            }
            PassCmd::DrawIndexed {
                first,
                count,
                base_vertex,
                first_inst,
                inst_count,
            } => {
                nvgpu_3d::emit_draw_indexed_instanced(
                    &mut pb,
                    topology,
                    *first,
                    *count,
                    *base_vertex,
                    *first_inst,
                    *inst_count,
                );
            }
        }
    }
    nvgpu_3d::emit_flush_wfi(&mut pb);
    let len = pb.len();
    core::hint::black_box(&pb);
    recycle_pb_vec(pb);
    len
}
