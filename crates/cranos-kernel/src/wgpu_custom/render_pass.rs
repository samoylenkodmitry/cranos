// Turing `0xC597` render-pass pushbuffer encoding, state translation, fault reporting, and quad shadow fallback.

use alloc::string::String;
use alloc::sync::Arc;
use core::sync::atomic::Ordering;

use crate::nvgpu_3d::{
    self, BEGIN_OP_TRIANGLES, BIND_GROUP_PIXEL, BIND_GROUP_VERTEX, GraphicsPipelineState,
    SHADER_TYPE_PIXEL, SHADER_TYPE_VERTEX, TicDesc,
};
use crate::nvgpu_exec;
use crate::vram_arbiter::{self, UiVramSlice};
use cranos_runtime::kernel_compose_vr_livewin_wgpu_pass2_hotpath::InlineItemList;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::write_slm_alloc_err_into;
use cranos_runtime::shader_handles::SurfaceScope;
use cranos_runtime::vr_livewin_gpucomp_hotpath::{push_pte_kv_into, push_pte_tslot_into};
use cranos_runtime::wgpu_batch::{
    CbufBindingCache, SSBO_SNAP_BYTES, TEX_POOL_BYTES, resolve_buffer_binding,
};

use super::bench::{DRY_RUN_PB_ENCODE, DRY_RUN_PB_WORDS, emit_pass_dry_run_0xc597};
use super::encoder::PassCmd;
use super::resources::{BoundResource, CranosRenderPipeline, TextureInner};
use super::session_shader::execute_session_shader_shadow_pass;
use super::shader_pack::{authorize_render_pass_pipelines, authorize_stage_pair};
use super::state::{
    GLOBAL_STATS, GR_FAULTED, LAST_RENDER_ERR, acquire_pass_scratch, acquire_slm_area,
    record_cross_surface_denial, recycle_batch_scratch, recycle_byte_scratch, recycle_pb_vec,
    take_batch_scratch, take_byte_scratch, take_pb_vec,
};

pub(super) fn map_vertex_format(fmt: wgpu::VertexFormat) -> Option<(u32, u32)> {
    // `(COMPONENT_BIT_WIDTHS, NUMERICAL_TYPE)` from official Turing `clc597.h`.
    match fmt {
        wgpu::VertexFormat::Float32 => Some((0x12, 7)),
        wgpu::VertexFormat::Float32x2 => Some((0x04, 7)),
        wgpu::VertexFormat::Float32x3 => Some((0x02, 7)),
        wgpu::VertexFormat::Float32x4 => Some((0x01, 7)),
        wgpu::VertexFormat::Float16x2 => Some((0x0F, 7)),
        wgpu::VertexFormat::Float16x4 => Some((0x03, 7)),
        wgpu::VertexFormat::Uint32 => Some((0x12, 4)),
        wgpu::VertexFormat::Uint32x2 => Some((0x04, 4)),
        wgpu::VertexFormat::Uint32x3 => Some((0x02, 4)),
        wgpu::VertexFormat::Uint32x4 => Some((0x01, 4)),
        wgpu::VertexFormat::Sint32 => Some((0x12, 3)),
        wgpu::VertexFormat::Sint32x2 => Some((0x04, 3)),
        wgpu::VertexFormat::Sint32x3 => Some((0x02, 3)),
        wgpu::VertexFormat::Sint32x4 => Some((0x01, 3)),
        wgpu::VertexFormat::Uint16x2 => Some((0x0F, 4)),
        wgpu::VertexFormat::Uint16x4 => Some((0x03, 4)),
        wgpu::VertexFormat::Unorm8x2 => Some((0x18, 2)),
        wgpu::VertexFormat::Unorm8x4 => Some((0x0A, 2)),
        wgpu::VertexFormat::Uint8x4 => Some((0x0A, 4)),
        _ => None,
    }
}

pub(super) fn depth_format_info(fmt: wgpu::TextureFormat) -> Option<(u32, u32, u8)> {
    // `(NVC597_SET_ZT_FORMAT, bytes_per_pixel, TU102 NV_MMU_VER2_PTE_KIND)` per Mesa `tu102/dev_mmu.h` + `nil/image.rs`.
    match fmt {
        wgpu::TextureFormat::Depth32Float => Some((nvgpu_3d::ZT_FORMAT_ZF32, 4, 0x06)),
        wgpu::TextureFormat::Depth16Unorm => Some((nvgpu_3d::ZT_FORMAT_Z16, 2, 0x01)),
        wgpu::TextureFormat::Depth24Plus => Some((nvgpu_3d::ZT_FORMAT_X8Z24, 4, 0x03)),
        wgpu::TextureFormat::Depth24PlusStencil8 => Some((nvgpu_3d::ZT_FORMAT_S8Z24, 4, 0x03)),
        wgpu::TextureFormat::Depth32FloatStencil8 => {
            Some((nvgpu_3d::ZT_FORMAT_ZF32_X24S8, 8, 0x04))
        }
        _ => None,
    }
}

pub(super) fn map_compare(cmp: wgpu::CompareFunction) -> u32 {
    match cmp {
        wgpu::CompareFunction::Never => 0x0200,
        wgpu::CompareFunction::Less => 0x0201,
        wgpu::CompareFunction::Equal => 0x0202,
        wgpu::CompareFunction::LessEqual => 0x0203,
        wgpu::CompareFunction::Greater => 0x0204,
        wgpu::CompareFunction::NotEqual => 0x0205,
        wgpu::CompareFunction::GreaterEqual => 0x0206,
        wgpu::CompareFunction::Always => 0x0207,
    }
}

pub(super) fn map_blend_op(op: wgpu::BlendOperation) -> u32 {
    match op {
        wgpu::BlendOperation::Add => 0x8006,
        wgpu::BlendOperation::Min => 0x8007,
        wgpu::BlendOperation::Max => 0x8008,
        wgpu::BlendOperation::Subtract => 0x800A,
        wgpu::BlendOperation::ReverseSubtract => 0x800B,
    }
}

pub(super) fn map_blend_factor(f: wgpu::BlendFactor) -> u32 {
    match f {
        wgpu::BlendFactor::Zero => 0x4000,
        wgpu::BlendFactor::One => 0x4001,
        wgpu::BlendFactor::Src => 0x4300,
        wgpu::BlendFactor::OneMinusSrc => 0x4301,
        wgpu::BlendFactor::SrcAlpha => 0x4302,
        wgpu::BlendFactor::OneMinusSrcAlpha => 0x4303,
        wgpu::BlendFactor::DstAlpha => 0x4304,
        wgpu::BlendFactor::OneMinusDstAlpha => 0x4305,
        wgpu::BlendFactor::Dst => 0x4306,
        wgpu::BlendFactor::OneMinusDst => 0x4307,
        wgpu::BlendFactor::SrcAlphaSaturated => 0x4308,
        wgpu::BlendFactor::Constant => 0xC001,
        wgpu::BlendFactor::OneMinusConstant => 0xC002,
        wgpu::BlendFactor::Src1 => 0xC900,
        wgpu::BlendFactor::OneMinusSrc1 => 0xC901,
        wgpu::BlendFactor::Src1Alpha => 0xC902,
        wgpu::BlendFactor::OneMinusSrc1Alpha => 0xC903,
    }
}

type PassFaultMeta = (
    u32,
    u32,
    u32,
    Option<(u64, u64, u32, u64)>,
    usize,
    usize,
    usize,
);

#[cold]
#[allow(clippy::too_many_arguments)]
fn format_pass_fault(
    st: &nvgpu_exec::ComputeState,
    err: &str,
    rt_opt: Option<&TextureInner>,
    rt_vram: Option<UiVramSlice>,
    bl_target: Option<UiVramSlice>,
    depth_target: Option<&TextureInner>,
    meta: PassFaultMeta,
    cur_pipe: Option<&CranosRenderPipeline>,
    last_t0: Option<(usize, u64, u64, bool)>,
    last_u0: Option<(u64, u32)>,
    last_vb0: Option<(u64, u32)>,
    pool_va: Option<u64>,
    tic_bytes: &[u8; 64 * 32],
    tsc_bytes: &[u8; 64 * 32],
    cmds: &[PassCmd],
) -> String {
    let (pass_w, pass_h, max_slm, slm_binding, start, end, total_words) = meta;
    let dfmt = depth_target.and_then(|d| d.depth_format).unwrap_or(0);
    let rtp = rt_opt.map_or(0, |rt| rt.pitch_bytes);
    let rtva = rt_vram.map_or(0, |v| v.gpu_va);
    let rtsz = rt_vram.map_or(0, |v| v.size);
    let rtbgra = rt_opt.is_some_and(|rt| rt.bgra);
    let rd_words = |src: &[u8]| -> [u32; 8] {
        let mut w = [0u32; 8];
        for (i, slot) in w.iter_mut().enumerate() {
            *slot =
                u32::from_le_bytes([src[i * 4], src[i * 4 + 1], src[i * 4 + 2], src[i * 4 + 3]]);
        }
        w
    };
    let tslot = last_t0.map_or(0, |t| t.0).min(62);
    let tic0 = rd_words(&tic_bytes[tslot * 32..tslot * 32 + 32]);
    let tsc1 = rd_words(&tsc_bytes[(tslot + 1) * 32..(tslot + 1) * 32 + 32]);
    let mut out = String::with_capacity(1024);
    let _ = core::fmt::write(
        &mut out,
        format_args!(
            "{err} [rt={pass_w}x{pass_h}/p={rtp}/va={rtva:#x}/bgra={rtbgra}/bl={} depth={dfmt:#x} slm={max_slm}:{slm_binding:#x?} cmds={start}..{end}/{} pb={total_words} pipe=(",
            bl_target.is_some(),
            cmds.len(),
        ),
    );
    match cur_pipe {
        Some(p) => {
            let v = p.vs.map_or((0, 0, 0, 0), |s| {
                (s.hdr_va, s.code_bytes, s.const_va, s.const_size)
            });
            let f = p.fs.map_or((0, 0, 0, 0), |s| {
                (s.hdr_va, s.code_bytes, s.const_va, s.const_size)
            });
            let _ = core::fmt::write(
                &mut out,
                format_args!(
                    "vs={}({:#x}+{},c={:#x}:{}) fs={}({:#x}+{},c={:#x}:{})",
                    p.vs_tag, v.0, v.1, v.2, v.3, p.fs_tag, f.0, f.1, f.2, f.3
                ),
            );
        }
        None => out.push_str("none"),
    }
    let _ = core::fmt::write(
        &mut out,
        format_args!(") tic0={tic0:x?} tsc1={tsc1:x?} ptes=("),
    );
    if let Some((slot, _, sz, bl)) = last_t0 {
        push_pte_tslot_into(&mut out, slot, bl, sz);
    }
    let mut add_pte = |tag: &str, va: u64| {
        if va != 0 {
            let desc = st.dump_pte(va);
            push_pte_kv_into(&mut out, tag, &desc);
        }
    };
    add_pte("rt", rtva);
    add_pte("rtE", rtva.saturating_add(rtsz.saturating_sub(1)));
    if let Some((_, va, sz, _)) = last_t0 {
        add_pte("t", va);
        add_pte("tE", va.saturating_add(sz.saturating_sub(1)));
    }
    if let Some((va, sz)) = last_u0 {
        add_pte("u", va);
        add_pte("uE", va.saturating_add((sz as u64).saturating_sub(1)));
    }
    if let Some((va, sz)) = last_vb0 {
        add_pte("vb0", va);
        add_pte("vb0E", va.saturating_add((sz as u64).saturating_sub(1)));
    }
    if let Some(p) = cur_pipe {
        if let Some(v) = p.vs {
            add_pte("vs", v.hdr_va);
        }
        if let Some(f) = p.fs {
            add_pte("fs", f.hdr_va);
            add_pte("fsE", f.hdr_va.saturating_add(128 + f.code_bytes as u64));
            add_pte("fsc", f.const_va);
        }
    }
    if let Some(pva) = pool_va {
        add_pte("pool", pva);
    }
    out.push_str(") trace=");
    describe_pass_cmds_into(&mut out, &cmds[0..end]);
    out.push(']');
    out
}

#[cold]
fn describe_pass_cmds_into(out: &mut String, cmds: &[PassCmd]) {
    let mut first_cmd = true;
    for cmd in cmds.iter().take(64) {
        if !first_cmd {
            out.push(' ');
        }
        first_cmd = false;
        match cmd {
            PassCmd::SetPipeline(p) => {
                let vs = p.vs.map_or(0, |s| s.hdr_va);
                let fs = p.fs.map_or(0, |s| s.hdr_va);
                let vslm = p.vs.map_or(0, |s| s.slm_size);
                let fslm = p.fs.map_or(0, |s| s.slm_size);
                let _ = core::fmt::write(
                    out,
                    format_args!(
                        "P(vs={vs:#x}/{vslm},fs={fs:#x}/{fslm},a={},s={})",
                        p.vertex_attrs.len(),
                        p.vertex_streams.len()
                    ),
                );
            }
            PassCmd::SetBindGroup {
                group,
                entries,
                dyn_offsets,
            } => {
                let _ = core::fmt::write(out, format_args!("BG{group}("));
                let mut cur = 0usize;
                let offs = dyn_offsets.as_slice();
                for e in entries.iter() {
                    match e {
                        BoundResource::Buffer {
                            binding,
                            va,
                            buf_end,
                            size,
                            explicit_size,
                            uniform,
                            storage,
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
                                &mut cur,
                            );
                            let tag = if *storage {
                                "S"
                            } else if *uniform {
                                "U"
                            } else {
                                "B"
                            };
                            let _ = core::fmt::write(
                                out,
                                format_args!("{tag}{binding}={rva:#x}:{rsz}/{buf_end:#x},"),
                            );
                        }
                        BoundResource::Texture { binding, tex } => {
                            let tva = tex.vram.map_or(0, |v| v.gpu_va);
                            let _ = core::fmt::write(
                                out,
                                format_args!(
                                    "T{binding}={tva:#x}({}x{}p{}b{}),",
                                    tex.width, tex.height, tex.pitch_bytes, tex.bpp
                                ),
                            );
                        }
                        BoundResource::Sampler { binding, .. } => {
                            let _ = core::fmt::write(out, format_args!("M{binding},"));
                        }
                    }
                }
                out.push(')');
            }
            PassCmd::SetVertexBuffer { slot, va, size } => {
                let _ = core::fmt::write(out, format_args!("VB{slot}({va:#x}:{size})"));
            }
            PassCmd::SetIndexBuffer { va, size, is_u32 } => {
                let _ = core::fmt::write(
                    out,
                    format_args!("IB({va:#x}:{size},u{})", if *is_u32 { 32 } else { 16 }),
                );
            }
            PassCmd::SetScissor { x, y, w, h } => {
                let _ = core::fmt::write(out, format_args!("SC({x},{y},{w},{h})"));
            }
            PassCmd::SetViewport { w, h, .. } => {
                let _ = core::fmt::write(out, format_args!("VP({},{})", *w as u32, *h as u32));
            }
            PassCmd::Draw {
                first,
                count,
                first_inst,
                inst_count,
            } => {
                let _ = core::fmt::write(
                    out,
                    format_args!("D({first}+{count}x{inst_count}@{first_inst})"),
                );
            }
            PassCmd::DrawIndexed {
                first,
                count,
                base_vertex,
                first_inst,
                inst_count,
            } => {
                let _ = core::fmt::write(
                    out,
                    format_args!("DI({first}+{count}bv{base_vertex}x{inst_count}@{first_inst})"),
                );
            }
        }
    }
}

fn decode_quad_bind_group(
    entries: &InlineItemList<BoundResource, 8>,
    dyn_offsets: &[u32],
) -> (
    Option<Arc<TextureInner>>,
    Option<cranos_runtime::quad_compositor::QuadCompositeUniform>,
) {
    let mut tex = None;
    let mut uniform = None;
    let mut dyn_cur = 0usize;
    for e in entries.iter() {
        match e {
            BoundResource::Texture { tex: t, .. } => {
                if tex.is_none() {
                    tex = Some(Arc::clone(t));
                }
            }
            BoundResource::Buffer {
                uniform: true,
                dynamic_offset,
                shadow_buf,
                ..
            } => {
                let dyn_off = if *dynamic_offset {
                    let v = dyn_offsets.get(dyn_cur).copied().unwrap_or(0) as u64;
                    dyn_cur += 1;
                    v
                } else {
                    0
                };
                if uniform.is_none()
                    && let Some((buf, base_off)) = shadow_buf
                    && let Ok(sh) = buf.shadow.lock()
                {
                    let start = base_off.saturating_add(dyn_off) as usize;
                    if let Some(slice) = sh.get(start..) {
                        uniform =
                            cranos_runtime::quad_compositor::QuadCompositeUniform::from_le_bytes(
                                slice,
                            );
                    }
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
    (tex, uniform)
}

pub(super) fn execute_quad_composite_shadow_pass(rt: &TextureInner, cmds: &[PassCmd]) {
    let mut cur_transparent: Option<bool> = None;
    let mut cur_scissor = cranos_runtime::compositor::PixelRect::new(0, 0, rt.width, rt.height);
    let mut cur_tex: Option<Arc<TextureInner>> = None;
    let mut cur_uniform: Option<cranos_runtime::quad_compositor::QuadCompositeUniform> = None;
    for cmd in cmds {
        match cmd {
            PassCmd::SetPipeline(p) => {
                cur_transparent = p.quad_composite_blend;
            }
            PassCmd::SetScissor { x, y, w, h } => {
                cur_scissor = cranos_runtime::compositor::PixelRect::new(*x, *y, *w, *h);
            }
            PassCmd::SetBindGroup {
                entries,
                dyn_offsets,
                ..
            } => {
                let (tex, uni) = decode_quad_bind_group(entries, dyn_offsets.as_slice());
                if tex.is_some() {
                    cur_tex = tex;
                }
                if uni.is_some() {
                    cur_uniform = uni;
                }
            }
            PassCmd::Draw { .. } | PassCmd::DrawIndexed { .. } => {
                let (Some(transparent), Some(src_tex), Some(uniform)) =
                    (cur_transparent, cur_tex.as_ref(), cur_uniform)
                else {
                    continue;
                };
                GLOBAL_STATS.gpu_quad_draws.fetch_add(1, Ordering::Relaxed);
                let dst_pitch = rt.pitch_bytes as usize;
                let src_pitch = src_tex.pitch_bytes as usize;
                let rt_ptr = core::ptr::from_ref(rt) as usize;
                let src_ptr = Arc::as_ptr(src_tex) as usize;
                if src_ptr == rt_ptr {
                    let src_copy = match src_tex.shadow.lock() {
                        Ok(g) => {
                            let mut buf = take_byte_scratch(g.len(), false);
                            buf.copy_from_slice(&g);
                            buf
                        }
                        Err(_) => Vec::new(),
                    };
                    if let Ok(mut dst_sh) = rt.shadow.lock() {
                        cranos_runtime::quad_compositor::rasterize_quad_draw_pitched_rgba(
                            &mut dst_sh,
                            rt.width,
                            rt.height,
                            dst_pitch,
                            &src_copy,
                            src_tex.width,
                            src_tex.height,
                            src_pitch,
                            cur_scissor,
                            uniform,
                            transparent,
                        );
                    }
                    recycle_byte_scratch(src_copy);
                } else if src_ptr < rt_ptr {
                    if let (Ok(src_sh), Ok(mut dst_sh)) = (src_tex.shadow.lock(), rt.shadow.lock())
                    {
                        cranos_runtime::quad_compositor::rasterize_quad_draw_pitched_rgba(
                            &mut dst_sh,
                            rt.width,
                            rt.height,
                            dst_pitch,
                            &src_sh,
                            src_tex.width,
                            src_tex.height,
                            src_pitch,
                            cur_scissor,
                            uniform,
                            transparent,
                        );
                    }
                } else if let (Ok(mut dst_sh), Ok(src_sh)) =
                    (rt.shadow.lock(), src_tex.shadow.lock())
                {
                    cranos_runtime::quad_compositor::rasterize_quad_draw_pitched_rgba(
                        &mut dst_sh,
                        rt.width,
                        rt.height,
                        dst_pitch,
                        &src_sh,
                        src_tex.width,
                        src_tex.height,
                        src_pitch,
                        cur_scissor,
                        uniform,
                        transparent,
                    );
                }
            }
            _ => {}
        }
    }
}

pub(super) fn execute_render_pass_0xc597(
    device_surface: SurfaceScope,
    rt_opt: Option<&TextureInner>,
    clear_rgba: Option<[f32; 4]>,
    depth_target: Option<&TextureInner>,
    clear_depth: Option<f32>,
    clear_stencil: Option<u32>,
    cmds: &[PassCmd],
) {
    let (pass_w, pass_h) = match (rt_opt, depth_target) {
        (Some(rt), _) => (rt.width, rt.height),
        (None, Some(dt)) => (dt.width, dt.height),
        (None, None) => return,
    };
    let rt_vram = rt_opt.and_then(|rt| rt.vram);
    let has_depth_vram =
        depth_target.is_some_and(|dt| dt.vram.is_some() && dt.depth_format.is_some());
    if rt_vram.is_none() && !has_depth_vram {
        if DRY_RUN_PB_ENCODE.load(Ordering::Relaxed) {
            let words = emit_pass_dry_run_0xc597(pass_w, pass_h, clear_rgba, cmds);
            DRY_RUN_PB_WORDS.fetch_add(words as u64, Ordering::Relaxed);
            return;
        }
        if !authorize_render_pass_pipelines(device_surface, cmds) {
            return;
        }
        if let (Some(rt), Some(c)) = (rt_opt, clear_rgba)
            && let Ok(mut sh) = rt.shadow.lock()
        {
            let px = [
                (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                (c[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
            ];
            for dst in sh.as_chunks_mut::<4>().0 {
                *dst = px;
            }
        }
        if let Some(rt) = rt_opt {
            execute_quad_composite_shadow_pass(rt, cmds);
            execute_session_shader_shadow_pass(device_surface, rt, cmds);
        }
        return;
    }
    if !vram_arbiter::can_submit_ui_gpu() {
        GLOBAL_STATS.llm_yields.fetch_add(1, Ordering::Relaxed);
        return;
    }

    let scratch = acquire_pass_scratch();
    let bl_target = if has_depth_vram {
        rt_opt.and_then(|rt| rt.ensure_bl_vram())
    } else {
        None
    };
    let max_slm = cmds
        .iter()
        .filter_map(|c| match c {
            PassCmd::SetPipeline(p) => Some(
                p.vs.map_or(0, |s| s.slm_size)
                    .max(p.fs.map_or(0, |s| s.slm_size)),
            ),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    let slm_binding = if max_slm > 0 {
        match acquire_slm_area(max_slm) {
            Ok(binding) => Some(binding),
            Err(err) => {
                if let Ok(mut slot) = LAST_RENDER_ERR.lock()
                    && slot.is_none()
                {
                    let mut msg = String::with_capacity(32 + err.len());
                    write_slm_alloc_err_into(&mut msg, max_slm, &err);
                    *slot = Some(msg);
                }
                return;
            }
        }
    } else {
        None
    };

    if GR_FAULTED.load(Ordering::Acquire) {
        return;
    }
    let encode_tex_desc = |tex: &TextureInner| -> Option<[u8; 32]> {
        if tex.depth_format == Some(nvgpu_3d::ZT_FORMAT_ZF32) {
            return tex.vram.map(|tv| {
                TicDesc::block_linear_2d_r32f(tv.gpu_va, tex.width, tex.height, 0).to_bytes()
            });
        }
        let use_bl = tex.active_bl.load(Ordering::Acquire);
        let bl_s = if use_bl {
            tex.bl_vram.lock().ok().and_then(|g| *g)
        } else {
            None
        };
        if let Some(tv) = bl_s {
            Some(if tex.bpp == 1 {
                TicDesc::block_linear_2d_r8(tv.gpu_va, tex.width, tex.height, 0).to_bytes()
            } else {
                TicDesc::block_linear_2d_rgba8(tv.gpu_va, tex.width, tex.height, 0, tex.bgra)
                    .to_bytes()
            })
        } else {
            tex.vram.map(|tv| {
                if tex.bpp == 1 {
                    TicDesc::pitch_2d_r8(tv.gpu_va, tex.width, tex.height, tex.pitch_bytes)
                        .to_bytes()
                } else {
                    TicDesc::pitch_2d_rgba8(
                        tv.gpu_va,
                        tex.width,
                        tex.height,
                        tex.pitch_bytes,
                        tex.bgra,
                    )
                    .to_bytes()
                }
            })
        }
    };
    let mut batch = take_batch_scratch();
    batch.begin_pass(cmds.len());
    let mut pb = take_pb_vec();
    let res = nvgpu_exec::with_compute(|st| {
        st.ensure_turing_3d()?;
        if let (Some(rt), Some(rv)) = (rt_opt, rt_vram)
            && clear_rgba.is_none()
        {
            let was_bl = rt.active_bl.load(Ordering::Acquire);
            if bl_target.is_none()
                && was_bl
                && let Some(prev_bl) = rt.bl_vram.lock().ok().and_then(|g| *g)
            {
                st.dma_copy_bl_to_pitch_sync(
                    rv.gpu_va,
                    prev_bl.gpu_va,
                    rt.bl_row_stride,
                    rt.pitch_bytes,
                    rt.width * rt.bpp,
                    rt.height,
                )?;
            } else if let Some(dst_bl) = bl_target
                && !was_bl
            {
                st.dma_copy_pitch_to_bl_sync(
                    dst_bl.gpu_va,
                    rv.gpu_va,
                    rt.bl_row_stride,
                    rt.pitch_bytes,
                    rt.width * rt.bpp,
                    rt.height,
                )?;
            }
        }
        nvgpu_3d::emit_init_3d_context(&mut pb);
        if let Some(pool) = scratch {
            nvgpu_3d::emit_vertex_stream_substitute(&mut pb, pool.gpu_va + 16 * 1024);
        }
        if let Some((slm_va, slm_size, bytes_per_warp, bytes_per_tpc)) = slm_binding {
            nvgpu_3d::emit_bind_shader_local_memory(
                &mut pb,
                slm_va,
                slm_size,
                bytes_per_warp,
                bytes_per_tpc,
            );
        }
        GraphicsPipelineState {
            width: pass_w,
            height: pass_h,
            alpha_blend: false,
            depth_test: false,
            depth_write: false,
            msaa_mode: 0,
        }
        .emit_pushbuffer(&mut pb);
        match (rt_opt, rt_vram, bl_target) {
            (Some(rt), _, Some(bl)) => {
                rt.active_bl.store(true, Ordering::Release);
                nvgpu_3d::emit_bind_color_target_block_linear(
                    &mut pb, bl.gpu_va, rt.width, rt.height, rt.bpp, rt.bgra,
                );
                if let Some(rgba) = clear_rgba {
                    nvgpu_3d::emit_clear_color(&mut pb, rgba);
                }
            }
            (Some(rt), Some(rv), None) => {
                rt.active_bl.store(false, Ordering::Release);
                nvgpu_3d::emit_bind_color_target_pitch_bpp(
                    &mut pb,
                    rv.gpu_va,
                    rt.width,
                    rt.height,
                    rt.pitch_bytes,
                    rt.bpp,
                    rt.bgra,
                );
                if let Some(rgba) = clear_rgba {
                    nvgpu_3d::emit_clear_color(&mut pb, rgba);
                }
            }
            _ => nvgpu_3d::emit_disable_color_targets(&mut pb, pass_w, pass_h),
        }
        if let Some(dt) = depth_target
            && let (Some(dv), Some(dfmt)) = (dt.vram, dt.depth_format)
        {
            nvgpu_3d::emit_bind_depth_target(&mut pb, dv.gpu_va, dt.width, dt.height, dt.bpp, dfmt);
            if clear_depth.is_some() || clear_stencil.is_some() {
                nvgpu_3d::emit_clear_depth_stencil(&mut pb, clear_depth, clear_stencil);
            }
        } else {
            nvgpu_3d::emit_disable_depth_target(&mut pb);
        }
        nvgpu_3d::emit_invalidate_shaders(&mut pb);

        let mut streams: &[(u32, bool)] = &[];
        let mut topology = BEGIN_OP_TRIANGLES;
        let mut pipeline_ready = false;
        let mut bound_vbs: [Option<(u64, u32)>; 16] = [None; 16];
        let mut cbuf_cache = CbufBindingCache::new();
        let mut cur_viewport: Option<(f32, f32, f32, f32, f32, f32)> = None;
        let mut cur_scissor: Option<(u32, u32, u32, u32)> = None;
        let mut cur_pipe: Option<&CranosRenderPipeline> = None;
        let mut last_quad_tex: Option<Arc<TextureInner>> = None;
        let mut last_quad_uni: Option<cranos_runtime::quad_compositor::QuadCompositeUniform> = None;
        let mut last_u0: Option<(u64, u32)> = None;
        let mut last_vb0: Option<(u64, u32)> = None;
        let mut start = 0usize;
        let mut total_words = 0usize;
        loop {
            batch.begin_batch();
            let mut end = start;
            while end < cmds.len() {
                if let PassCmd::SetBindGroup {
                    group,
                    entries,
                    dyn_offsets,
                } = &cmds[end]
                {
                    let mut conflict = false;
                    let mut needs_ssbo = false;
                    let mut cached_tics: [Option<[u8; 32]>; 16] = [None; 16];
                    let mut cached_tscs: [Option<[u8; 32]>; 16] = [None; 16];
                    for (ei, e) in entries.iter().enumerate() {
                        match e {
                            BoundResource::Texture { binding, tex } => {
                                let slot = (*group as usize) * 16 + (*binding as usize);
                                if slot < 64
                                    && let Some(desc) = encode_tex_desc(tex)
                                {
                                    if ei < cached_tics.len() {
                                        cached_tics[ei] = Some(desc);
                                    }
                                    if batch.has_tic_conflict(slot, &desc) {
                                        conflict = true;
                                    }
                                }
                            }
                            BoundResource::Sampler { binding, tsc } => {
                                let slot = (*group as usize) * 16 + (*binding as usize);
                                if slot < 64 {
                                    let desc = tsc.to_bytes();
                                    if ei < cached_tscs.len() {
                                        cached_tscs[ei] = Some(desc);
                                    }
                                    if batch.has_tsc_conflict(slot, &desc) {
                                        conflict = true;
                                    }
                                }
                            }
                            BoundResource::Buffer { storage: true, .. } => needs_ssbo = true,
                            BoundResource::Buffer { .. } => {}
                        }
                    }
                    if end > start && (conflict || (needs_ssbo && !batch.can_fit_ssbo_snap())) {
                        break;
                    }
                    let mut touched_ssbo = false;
                    let mut dyn_cur = 0usize;
                    let offs = dyn_offsets.as_slice();
                    for (ei, e) in entries.iter().enumerate() {
                        match e {
                            BoundResource::Texture { binding, tex } => {
                                let slot = (*group as usize) * 16 + (*binding as usize);
                                if slot < 64 {
                                    let desc = if ei < cached_tics.len() {
                                        cached_tics[ei]
                                    } else {
                                        encode_tex_desc(tex)
                                    };
                                    if let Some(desc) = desc {
                                        batch.write_tic(slot, &desc);
                                    }
                                }
                            }
                            BoundResource::Sampler { binding, tsc } => {
                                let slot = (*group as usize) * 16 + (*binding as usize);
                                if slot < 64 {
                                    let desc = if ei < cached_tscs.len() {
                                        cached_tscs[ei].unwrap_or_else(|| tsc.to_bytes())
                                    } else {
                                        tsc.to_bytes()
                                    };
                                    batch.write_tsc(slot, &desc);
                                }
                            }
                            BoundResource::Buffer {
                                binding,
                                va,
                                buf_end,
                                size,
                                explicit_size,
                                storage: true,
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
                                let slot = (*group as usize) * 8 + (*binding as usize);
                                if batch.write_ssbo_entry(slot, rva, rsz) {
                                    touched_ssbo = true;
                                }
                            }
                            BoundResource::Buffer {
                                dynamic_offset: true,
                                ..
                            } => {
                                dyn_cur += 1;
                            }
                            BoundResource::Buffer { .. } => {}
                        }
                    }
                    let _ = batch.record_cmd_ssbo(end, touched_ssbo);
                }
                end += 1;
            }
            if let Some(pool) = scratch {
                if let Some(tic_range) = batch.dirty_tic_range() {
                    st.upload_bytes_to_vram(
                        pool.gpu_va + tic_range.start as u64,
                        &batch.tic_bytes()[tic_range],
                    )?;
                }
                if let Some(tsc_range) = batch.dirty_tsc_range() {
                    st.upload_bytes_to_vram(
                        pool.gpu_va + TEX_POOL_BYTES as u64 + tsc_range.start as u64,
                        &batch.tsc_bytes()[tsc_range],
                    )?;
                }
                if batch.has_dirty_tex_pools() {
                    nvgpu_3d::emit_bind_tex_pools(
                        &mut pb,
                        pool.gpu_va,
                        63,
                        pool.gpu_va + TEX_POOL_BYTES as u64,
                        63,
                    );
                }
                for (si, snap) in batch.ssbo_snaps().iter().enumerate() {
                    st.upload_bytes_to_vram(
                        pool.gpu_va + 4096 + (si * SSBO_SNAP_BYTES) as u64,
                        snap,
                    )?;
                }
            }
            for (ci, cmd) in cmds.iter().enumerate().take(end).skip(start) {
                match cmd {
                    PassCmd::SetPipeline(p) => {
                        if cur_pipe.is_some_and(|prev| Arc::ptr_eq(&prev.0, &p.0)) {
                            continue;
                        }
                        cur_pipe = Some(p);
                        let (live_vs, live_fs) = if p.owner_surface == device_surface {
                            authorize_stage_pair(p.vs_handle, p.fs_handle, device_surface)
                        } else {
                            record_cross_surface_denial();
                            (None, None)
                        };
                        pipeline_ready =
                            live_vs.is_some() && (rt_opt.is_none() || live_fs.is_some());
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
                        let zero_cb = scratch.map(|s| s.gpu_va + 16 * 1024);
                        if let Some(vs) = live_vs {
                            if vs.const_size > 0 {
                                if cbuf_cache.bind_vs(0, vs.const_va, vs.const_size) {
                                    nvgpu_3d::emit_bind_cbuf(
                                        &mut pb,
                                        BIND_GROUP_VERTEX,
                                        0,
                                        vs.const_va,
                                        vs.const_size,
                                    );
                                }
                            } else if let Some(zva) = zero_cb
                                && cbuf_cache.bind_vs(0, zva, 256)
                            {
                                nvgpu_3d::emit_bind_cbuf(&mut pb, BIND_GROUP_VERTEX, 0, zva, 256);
                            }
                            nvgpu_3d::emit_bind_shader_stage(
                                &mut pb,
                                SHADER_TYPE_VERTEX,
                                BIND_GROUP_VERTEX,
                                vs.hdr_va,
                                vs.num_gprs,
                            );
                        }
                        if let Some(fs) = live_fs {
                            if fs.const_size > 0 {
                                if cbuf_cache.bind_fs(0, fs.const_va, fs.const_size) {
                                    nvgpu_3d::emit_bind_cbuf(
                                        &mut pb,
                                        BIND_GROUP_PIXEL,
                                        0,
                                        fs.const_va,
                                        fs.const_size,
                                    );
                                }
                            } else if let Some(zva) = zero_cb
                                && cbuf_cache.bind_fs(0, zva, 256)
                            {
                                nvgpu_3d::emit_bind_cbuf(&mut pb, BIND_GROUP_PIXEL, 0, zva, 256);
                            }
                            nvgpu_3d::emit_bind_shader_stage(
                                &mut pb,
                                SHADER_TYPE_PIXEL,
                                BIND_GROUP_PIXEL,
                                fs.hdr_va,
                                fs.num_gprs,
                            );
                        } else {
                            nvgpu_3d::emit_disable_shader_stage(&mut pb, SHADER_TYPE_PIXEL);
                        }
                        for (slot, bound_vb) in bound_vbs.iter().enumerate() {
                            if let Some(&(stride, per_inst)) = streams.get(slot)
                                && let Some((va, size)) = *bound_vb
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
                        if cur_pipe.is_some_and(|p| p.quad_composite_blend.is_some()) {
                            let (qtex, quni) =
                                decode_quad_bind_group(entries, dyn_offsets.as_slice());
                            if qtex.is_some() {
                                last_quad_tex = qtex;
                            }
                            if quni.is_some() {
                                last_quad_uni = quni;
                            }
                        }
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
                                        last_u0 = Some((rva, rsz));
                                    }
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
                        if let (Some(pool), Some(si)) = (scratch, batch.cmd_ssbo_index(ci)) {
                            let table_va = pool.gpu_va + 4096 + (si * SSBO_SNAP_BYTES) as u64;
                            if cbuf_cache.bind_vs(15, table_va, SSBO_SNAP_BYTES as u32) {
                                nvgpu_3d::emit_bind_cbuf(
                                    &mut pb,
                                    BIND_GROUP_VERTEX,
                                    15,
                                    table_va,
                                    SSBO_SNAP_BYTES as u32,
                                );
                            }
                            if cbuf_cache.bind_fs(15, table_va, SSBO_SNAP_BYTES as u32) {
                                nvgpu_3d::emit_bind_cbuf(
                                    &mut pb,
                                    BIND_GROUP_PIXEL,
                                    15,
                                    table_va,
                                    SSBO_SNAP_BYTES as u32,
                                );
                            }
                        }
                    }
                    PassCmd::SetVertexBuffer { slot, va, size } => {
                        if *slot == 0 {
                            last_vb0 = Some((*va, *size));
                        }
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
                        if let Some(transparent) = cur_pipe.and_then(|p| p.quad_composite_blend) {
                            GLOBAL_STATS.gpu_quad_draws.fetch_add(1, Ordering::Relaxed);
                            if pipeline_ready {
                                nvgpu_3d::emit_draw_arrays_instanced(
                                    &mut pb,
                                    topology,
                                    *first,
                                    *count,
                                    *first_inst,
                                    *inst_count,
                                );
                            } else if let (Some(rt), Some(dst_vram), Some(src_tex), Some(uni)) =
                                (rt_opt, rt_vram, last_quad_tex.as_ref(), last_quad_uni)
                                && let Some(src_vram) = src_tex.vram
                            {
                                // Unpacked-shader VRAM fallback inside the scissored quad render pass:
                                // flush pending 3D methods then blend strictly inside `cur_scissor`
                                // directly in GDDR6 VRAM with zero PCIe readbacks and zero CPU loops.
                                if !pb.is_empty() {
                                    nvgpu_3d::emit_flush_wfi(&mut pb);
                                    total_words += pb.len();
                                    st.submit_gr_sync(&pb, 3000, "wgpu_quad_pre_flush")?;
                                    pb.clear();
                                }
                                if src_tex.active_bl.load(Ordering::Acquire)
                                    && let Some(bl) = src_tex.bl_vram.lock().ok().and_then(|g| *g)
                                {
                                    st.dma_copy_bl_to_pitch_sync(
                                        src_vram.gpu_va,
                                        bl.gpu_va,
                                        src_tex.bl_row_stride,
                                        src_tex.pitch_bytes,
                                        src_tex.width * src_tex.bpp,
                                        src_tex.height,
                                    )?;
                                }
                                let scissor = cur_scissor.map_or_else(
                                    || {
                                        cranos_runtime::compositor::PixelRect::new(
                                            0, 0, rt.width, rt.height,
                                        )
                                    },
                                    |(sx, sy, sw, sh)| {
                                        cranos_runtime::compositor::PixelRect::new(sx, sy, sw, sh)
                                    },
                                );
                                if let Some(dst_bounds) =
                                    cranos_runtime::compositor::PixelRect::clip_signed(
                                        uni.dst_x,
                                        uni.dst_y,
                                        uni.dst_x.saturating_add(uni.dst_w as i32),
                                        uni.dst_y.saturating_add(uni.dst_h as i32),
                                        rt.width,
                                        rt.height,
                                    )
                                    && let Some(vis) = dst_bounds.intersect(scissor)
                                {
                                    let sx =
                                        uni.src_x.saturating_add((vis.x as i32 - uni.dst_x) as u32);
                                    let sy =
                                        uni.src_y.saturating_add((vis.y as i32 - uni.dst_y) as u32);
                                    let _ = crate::nvgpu_ui::composite_vram_rect(
                                        dst_vram.gpu_va,
                                        rt.pitch_bytes / 4,
                                        src_vram.gpu_va,
                                        src_tex.pitch_bytes / 4,
                                        vis.x,
                                        vis.y,
                                        sx,
                                        sy,
                                        vis.width,
                                        vis.height,
                                        transparent,
                                        false,
                                        false,
                                        255,
                                    );
                                }
                            }
                        } else if pipeline_ready {
                            nvgpu_3d::emit_draw_arrays_instanced(
                                &mut pb,
                                topology,
                                *first,
                                *count,
                                *first_inst,
                                *inst_count,
                            );
                        }
                    }
                    PassCmd::DrawIndexed {
                        first,
                        count,
                        base_vertex,
                        first_inst,
                        inst_count,
                    } => {
                        if pipeline_ready {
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
            }
            nvgpu_3d::emit_flush_wfi(&mut pb);
            total_words += pb.len();
            if let Err(e) = st.submit_gr_sync(&pb, 3000, "wgpu_render_pass_0xc597") {
                let last_t0 = cmds[..end].iter().rev().find_map(|c| match c {
                    PassCmd::SetBindGroup { group, entries, .. } => {
                        entries.iter().rev().find_map(|e| match e {
                            BoundResource::Texture { binding, tex } => {
                                let bl = tex.active_bl.load(Ordering::Acquire);
                                let sl = if bl {
                                    tex.bl_vram.lock().ok().and_then(|g| *g).or(tex.vram)
                                } else {
                                    tex.vram
                                };
                                sl.map(|v| {
                                    (
                                        (*group as usize) * 16 + (*binding as usize),
                                        v.gpu_va,
                                        v.size,
                                        bl,
                                    )
                                })
                            }
                            _ => None,
                        })
                    }
                    _ => None,
                });
                return Err(format_pass_fault(
                    st,
                    &e,
                    rt_opt,
                    rt_vram,
                    bl_target,
                    depth_target,
                    (
                        pass_w,
                        pass_h,
                        max_slm,
                        slm_binding,
                        start,
                        end,
                        total_words,
                    ),
                    cur_pipe,
                    last_t0,
                    last_u0,
                    last_vb0,
                    scratch.map(|s| s.gpu_va),
                    batch.tic_bytes(),
                    batch.tsc_bytes(),
                    cmds,
                ));
            }
            pb.clear();
            if end >= cmds.len() {
                break;
            }
            start = end;
        }
        Ok(())
    });
    recycle_pb_vec(pb);
    recycle_batch_scratch(batch);
    if let Err(err) = res {
        GR_FAULTED.store(true, Ordering::Release);
        if let Ok(mut slot) = LAST_RENDER_ERR.lock()
            && slot.is_none()
        {
            *slot = Some(err);
        }
    }
}
