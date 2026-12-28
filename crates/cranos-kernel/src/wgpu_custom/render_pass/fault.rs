use alloc::string::String;
use core::sync::atomic::Ordering;

use crate::nvgpu_exec;
use crate::vram_arbiter::UiVramSlice;
use cranos_runtime::vr_livewin_gpucomp_hotpath::{push_pte_kv_into, push_pte_tslot_into};
use cranos_runtime::wgpu_batch::resolve_buffer_binding;

use super::super::encoder::PassCmd;
use super::super::resources::{BoundResource, CranosRenderPipeline, TextureInner};

pub(super) struct PassFaultContext<'a> {
    pub(super) rt_opt: Option<&'a TextureInner>,
    pub(super) rt_vram: Option<UiVramSlice>,
    pub(super) bl_target: Option<UiVramSlice>,
    pub(super) depth_target: Option<&'a TextureInner>,
    pub(super) pass_w: u32,
    pub(super) pass_h: u32,
    pub(super) max_slm: u32,
    pub(super) slm_binding: Option<(u64, u64, u32, u64)>,
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) total_words: usize,
    pub(super) cur_pipe: Option<&'a CranosRenderPipeline>,
    pub(super) last_u0: Option<(u64, u32)>,
    pub(super) last_vb0: Option<(u64, u32)>,
    pub(super) pool_va: Option<u64>,
    pub(super) tic_bytes: &'a [u8; 64 * 32],
    pub(super) tsc_bytes: &'a [u8; 64 * 32],
    pub(super) cmds: &'a [PassCmd],
}

#[cold]
pub(super) fn format_pass_fault(
    st: &nvgpu_exec::ComputeState,
    err: &str,
    ctx: &PassFaultContext<'_>,
) -> String {
    let last_t0 = find_last_bound_texture(&ctx.cmds[..ctx.end]);
    let dfmt = ctx.depth_target.and_then(|d| d.depth_format).unwrap_or(0);
    let rtp = ctx.rt_opt.map_or(0, |rt| rt.pitch_bytes);
    let rtva = ctx.rt_vram.map_or(0, |v| v.gpu_va);
    let rtsz = ctx.rt_vram.map_or(0, |v| v.size);
    let rtbgra = ctx.rt_opt.is_some_and(|rt| rt.bgra);
    let rd_words = |src: &[u8]| -> [u32; 8] {
        let mut w = [0u32; 8];
        for (i, slot) in w.iter_mut().enumerate() {
            *slot =
                u32::from_le_bytes([src[i * 4], src[i * 4 + 1], src[i * 4 + 2], src[i * 4 + 3]]);
        }
        w
    };
    let tslot = last_t0.map_or(0, |t| t.0).min(62);
    let tic0 = rd_words(&ctx.tic_bytes[tslot * 32..tslot * 32 + 32]);
    let tsc1 = rd_words(&ctx.tsc_bytes[(tslot + 1) * 32..(tslot + 1) * 32 + 32]);
    let mut out = String::with_capacity(1024);
    let _ = core::fmt::write(
        &mut out,
        format_args!(
            "{err} [rt={}x{}/p={rtp}/va={rtva:#x}/bgra={rtbgra}/bl={} depth={dfmt:#x} slm={}:{:#x?} cmds={}..{}/{} pb={} pipe=(",
            ctx.pass_w,
            ctx.pass_h,
            ctx.bl_target.is_some(),
            ctx.max_slm,
            ctx.slm_binding,
            ctx.start,
            ctx.end,
            ctx.cmds.len(),
            ctx.total_words,
        ),
    );
    match ctx.cur_pipe {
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
    if let Some((va, sz)) = ctx.last_u0 {
        add_pte("u", va);
        add_pte("uE", va.saturating_add((sz as u64).saturating_sub(1)));
    }
    if let Some((va, sz)) = ctx.last_vb0 {
        add_pte("vb0", va);
        add_pte("vb0E", va.saturating_add((sz as u64).saturating_sub(1)));
    }
    if let Some(p) = ctx.cur_pipe {
        if let Some(v) = p.vs {
            add_pte("vs", v.hdr_va);
        }
        if let Some(f) = p.fs {
            add_pte("fs", f.hdr_va);
            add_pte("fsE", f.hdr_va.saturating_add(128 + f.code_bytes as u64));
            add_pte("fsc", f.const_va);
        }
    }
    if let Some(pva) = ctx.pool_va {
        add_pte("pool", pva);
    }
    out.push_str(") trace=");
    describe_pass_cmds_into(&mut out, &ctx.cmds[0..ctx.end]);
    out.push(']');
    out
}

#[cold]
fn find_last_bound_texture(cmds: &[PassCmd]) -> Option<(usize, u64, u64, bool)> {
    cmds.iter().rev().find_map(|c| match c {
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
    })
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
