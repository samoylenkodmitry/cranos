use alloc::string::String;
use alloc::sync::Arc;
use core::sync::atomic::Ordering;

use crate::nvgpu_3d::{self, BEGIN_OP_TRIANGLES, BIND_GROUP_PIXEL, BIND_GROUP_VERTEX};
use crate::nvgpu_exec;
use crate::vram_arbiter::UiVramSlice;
use cranos_runtime::kernel_compose_vr_livewin_wgpu_pass2_hotpath::InlineItemList;
use cranos_runtime::shader_handles::SurfaceScope;
use cranos_runtime::wgpu_batch::{
    CbufBindingCache, PassBatchScratch, SSBO_SNAP_BYTES, resolve_buffer_binding,
};

use super::super::encoder::PassCmd;
use super::super::resources::{BoundResource, CranosRenderPipeline, TextureInner};
use super::super::state::GLOBAL_STATS;
use super::quad::{QuadVramDraw, decode_quad_bind_group, execute_quad_vram_fallback};

pub(super) struct PassEncoderConfig<'a> {
    pub(super) device_surface: SurfaceScope,
    pub(super) pass_w: u32,
    pub(super) pass_h: u32,
    pub(super) rt_opt: Option<&'a TextureInner>,
    pub(super) rt_vram: Option<UiVramSlice>,
    pub(super) scratch: Option<UiVramSlice>,
}

pub(super) struct PassEncoderState<'a> {
    pub(super) device_surface: SurfaceScope,
    pub(super) pass_w: u32,
    pub(super) pass_h: u32,
    pub(super) rt_opt: Option<&'a TextureInner>,
    rt_vram: Option<UiVramSlice>,
    pub(super) scratch: Option<UiVramSlice>,
    pub(super) streams: &'a [(u32, bool)],
    pub(super) topology: u32,
    pub(super) pipeline_ready: bool,
    pub(super) bound_vbs: [Option<(u64, u32)>; 16],
    pub(super) cbuf_cache: CbufBindingCache,
    pub(super) cur_viewport: Option<(f32, f32, f32, f32, f32, f32)>,
    pub(super) cur_scissor: Option<(u32, u32, u32, u32)>,
    pub(super) cur_pipe: Option<&'a CranosRenderPipeline>,
    last_quad_tex: Option<Arc<TextureInner>>,
    last_quad_uni: Option<cranos_runtime::quad_compositor::QuadCompositeUniform>,
    pub(super) last_u0: Option<(u64, u32)>,
    pub(super) last_vb0: Option<(u64, u32)>,
    pub(super) total_words: usize,
}

struct DrawArrays {
    first: u32,
    count: u32,
    first_inst: u32,
    inst_count: u32,
}

impl<'a> PassEncoderState<'a> {
    pub(super) fn new(cfg: PassEncoderConfig<'a>) -> Self {
        Self {
            device_surface: cfg.device_surface,
            pass_w: cfg.pass_w,
            pass_h: cfg.pass_h,
            rt_opt: cfg.rt_opt,
            rt_vram: cfg.rt_vram,
            scratch: cfg.scratch,
            streams: &[],
            topology: BEGIN_OP_TRIANGLES,
            pipeline_ready: false,
            bound_vbs: [None; 16],
            cbuf_cache: CbufBindingCache::new(),
            cur_viewport: None,
            cur_scissor: None,
            cur_pipe: None,
            last_quad_tex: None,
            last_quad_uni: None,
            last_u0: None,
            last_vb0: None,
            total_words: 0,
        }
    }

    pub(super) fn emit_command(
        &mut self,
        st: &mut nvgpu_exec::ComputeState,
        batch: &PassBatchScratch,
        pb: &mut Vec<u32>,
        ci: usize,
        cmd: &'a PassCmd,
    ) -> Result<(), String> {
        match cmd {
            PassCmd::SetPipeline(p) => self.emit_set_pipeline(pb, p),
            PassCmd::SetBindGroup {
                group,
                entries,
                dyn_offsets,
            } => self.emit_set_bind_group(
                pb,
                *group,
                entries,
                dyn_offsets.as_slice(),
                batch.cmd_ssbo_index(ci),
            ),
            PassCmd::SetVertexBuffer { slot, va, size } => {
                if *slot == 0 {
                    self.last_vb0 = Some((*va, *size));
                }
                if (*slot as usize) < self.bound_vbs.len() {
                    self.bound_vbs[*slot as usize] = Some((*va, *size));
                }
                if let Some(&(stride, per_inst)) = self.streams.get(*slot as usize) {
                    nvgpu_3d::emit_bind_vertex_stream_ex(pb, *slot, *va, *size, stride, per_inst);
                }
            }
            PassCmd::SetIndexBuffer { va, size, is_u32 } => {
                nvgpu_3d::emit_bind_index_buffer(pb, *va, *size, *is_u32);
            }
            PassCmd::SetScissor { x, y, w, h } => {
                self.cur_scissor = Some((*x, *y, *w, *h));
                nvgpu_3d::emit_scissor(pb, *x, *y, *w, *h);
            }
            PassCmd::SetViewport {
                x,
                y,
                w,
                h,
                min_d,
                max_d,
            } => {
                self.cur_viewport = Some((*x, *y, *w, *h, *min_d, *max_d));
                nvgpu_3d::emit_viewport(pb, *x, *y, *w, *h, *min_d, *max_d);
            }
            PassCmd::Draw {
                first,
                count,
                first_inst,
                inst_count,
            } => self.emit_draw(
                st,
                pb,
                DrawArrays {
                    first: *first,
                    count: *count,
                    first_inst: *first_inst,
                    inst_count: *inst_count,
                },
            )?,
            PassCmd::DrawIndexed {
                first,
                count,
                base_vertex,
                first_inst,
                inst_count,
            } => {
                if self.pipeline_ready {
                    nvgpu_3d::emit_draw_indexed_instanced(
                        pb,
                        self.topology,
                        *first,
                        *count,
                        *base_vertex,
                        *first_inst,
                        *inst_count,
                    );
                }
            }
        }
        Ok(())
    }

    fn emit_set_bind_group(
        &mut self,
        pb: &mut Vec<u32>,
        group: u32,
        entries: &InlineItemList<BoundResource, 8>,
        offs: &[u32],
        ssbo_idx: Option<usize>,
    ) {
        if self
            .cur_pipe
            .is_some_and(|p| p.quad_composite_blend.is_some())
        {
            let (qtex, quni) = decode_quad_bind_group(entries, offs);
            if qtex.is_some() {
                self.last_quad_tex = qtex;
            }
            if quni.is_some() {
                self.last_quad_uni = quni;
            }
        }
        let mut dyn_cur = 0usize;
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
                } if *va != 0 => {
                    let (rva, rsz) = resolve_buffer_binding(
                        *va,
                        *buf_end,
                        *size,
                        *explicit_size,
                        *dynamic_offset,
                        offs,
                        &mut dyn_cur,
                    );
                    if *binding == 0 {
                        self.last_u0 = Some((rva, rsz));
                    }
                    let cbuf_slot = (2 + group * 3 + binding) % 14;
                    if self.cbuf_cache.bind_vs(cbuf_slot, rva, rsz) {
                        nvgpu_3d::emit_bind_cbuf(pb, BIND_GROUP_VERTEX, cbuf_slot, rva, rsz);
                    }
                    if self.cbuf_cache.bind_fs(cbuf_slot, rva, rsz) {
                        nvgpu_3d::emit_bind_cbuf(pb, BIND_GROUP_PIXEL, cbuf_slot, rva, rsz);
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
        if let (Some(pool), Some(si)) = (self.scratch, ssbo_idx) {
            let table_va = pool.gpu_va + 4096 + (si * SSBO_SNAP_BYTES) as u64;
            if self
                .cbuf_cache
                .bind_vs(15, table_va, SSBO_SNAP_BYTES as u32)
            {
                nvgpu_3d::emit_bind_cbuf(
                    pb,
                    BIND_GROUP_VERTEX,
                    15,
                    table_va,
                    SSBO_SNAP_BYTES as u32,
                );
            }
            if self
                .cbuf_cache
                .bind_fs(15, table_va, SSBO_SNAP_BYTES as u32)
            {
                nvgpu_3d::emit_bind_cbuf(
                    pb,
                    BIND_GROUP_PIXEL,
                    15,
                    table_va,
                    SSBO_SNAP_BYTES as u32,
                );
            }
        }
    }

    fn emit_draw(
        &mut self,
        st: &mut nvgpu_exec::ComputeState,
        pb: &mut Vec<u32>,
        draw: DrawArrays,
    ) -> Result<(), String> {
        if let Some(transparent) = self.cur_pipe.and_then(|p| p.quad_composite_blend) {
            GLOBAL_STATS.gpu_quad_draws.fetch_add(1, Ordering::Relaxed);
            if self.pipeline_ready {
                nvgpu_3d::emit_draw_arrays_instanced(
                    pb,
                    self.topology,
                    draw.first,
                    draw.count,
                    draw.first_inst,
                    draw.inst_count,
                );
            } else if let (Some(rt), Some(dst_vram), Some(src_tex), Some(uniform)) = (
                self.rt_opt,
                self.rt_vram,
                self.last_quad_tex.as_deref(),
                self.last_quad_uni,
            ) && let Some(src_vram) = src_tex.vram
            {
                execute_quad_vram_fallback(
                    st,
                    pb,
                    &mut self.total_words,
                    QuadVramDraw {
                        rt,
                        dst_vram,
                        src_tex,
                        src_vram,
                        uniform,
                        cur_scissor: self.cur_scissor,
                        transparent,
                    },
                )?;
            }
        } else if self.pipeline_ready {
            nvgpu_3d::emit_draw_arrays_instanced(
                pb,
                self.topology,
                draw.first,
                draw.count,
                draw.first_inst,
                draw.inst_count,
            );
        }
        Ok(())
    }
}
