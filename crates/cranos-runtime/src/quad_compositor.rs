#![forbid(unsafe_code)]
//! Effect-agnostic GPU textured-quad compositor geometry, damage-rect planning,
//! upward damage propagation, uniform packing, and premultiplied-alpha reference rasterizer.
//!
//! Drives multi-window compositing through ordinary hardware-scissored `wgpu::RenderPass`
//! textured-quad draws backed by [`SurfaceDamageTracker`].

use alloc::vec::Vec;

use crate::backdrop_effect::MAX_CUMULATIVE_MARGIN_PX;
use crate::compositor::{
    PixelRect, SWAPCHAIN_SLOTS, SurfaceCompositePlan, SurfaceContentDirty, SurfaceDamageTracker,
    SurfaceLayerInput, composite_layer_rgba,
};

/// Canonical label attached to CranOS's trusted textured-quad compositor shader module.
pub const QUAD_COMPOSITE_SHADER_LABEL: &str = "cranos_quad_composite";

/// Size in bytes of [`QuadCompositeUniform`] (well within the 256-byte restricted uniform cap).
pub const QUAD_COMPOSITE_UNIFORM_BYTES: usize = 32;

/// Minimum dynamic uniform buffer stride required by WebGPU (`min_uniform_buffer_offset_alignment`).
pub const QUAD_COMPOSITE_UBO_STRIDE: u32 = 256;

/// Trusted read-only WGSL shader for ordinary GPU textured-quad compositing.
///
/// Strictly satisfies `ShaderCompilePolicy::Restricted` (`<= 256 B` uniform block,
/// zero storage writes, zero atomics, zero queries, zero readback).
pub const QUAD_COMPOSITE_WGSL: &str = r#"
struct QuadUniform {
    dst_rect: vec4<f32>,
    src_rect: vec4<f32>,
};
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_smp: sampler;
@group(0) @binding(2) var<uniform> quad: QuadUniform;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex fn quad_vs(@builtin(vertex_index) idx: u32) -> VsOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
    );
    let c = corners[idx];
    let ndc_x = quad.dst_rect.x + c.x * quad.dst_rect.z;
    let ndc_y = quad.dst_rect.y - c.y * quad.dst_rect.w;
    var out: VsOut;
    out.pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.uv = quad.src_rect.xy + c * quad.src_rect.zw;
    return out;
}

@fragment fn quad_fs(in: VsOut) -> @location(0) vec4<f32> {
    return textureSample(src_tex, src_smp, in.uv);
}
"#;

/// Packed 32-byte uniform block passed to each GPU textured-quad composite draw.
///
/// Stores destination placement in screen pixels (`dst_x, dst_y, dst_w, dst_h`) alongside
/// source sub-rectangle pixel extents (`src_x, src_y, src_w, src_h`) so both hardware
/// NDC/UV shader stages and the software shadow fallback decode identical geometry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QuadCompositeUniform {
    pub dst_x: i32,
    pub dst_y: i32,
    pub dst_w: u32,
    pub dst_h: u32,
    pub src_x: u32,
    pub src_y: u32,
    pub src_w: u32,
    pub src_h: u32,
}

impl QuadCompositeUniform {
    /// Encodes the 32-byte little-endian uniform payload for GPU upload.
    #[inline]
    pub fn to_le_bytes(self) -> [u8; QUAD_COMPOSITE_UNIFORM_BYTES] {
        let mut out = [0u8; QUAD_COMPOSITE_UNIFORM_BYTES];
        out[0..4].copy_from_slice(&self.dst_x.to_le_bytes());
        out[4..8].copy_from_slice(&self.dst_y.to_le_bytes());
        out[8..12].copy_from_slice(&self.dst_w.to_le_bytes());
        out[12..16].copy_from_slice(&self.dst_h.to_le_bytes());
        out[16..20].copy_from_slice(&self.src_x.to_le_bytes());
        out[20..24].copy_from_slice(&self.src_y.to_le_bytes());
        out[24..28].copy_from_slice(&self.src_w.to_le_bytes());
        out[28..32].copy_from_slice(&self.src_h.to_le_bytes());
        out
    }

    /// Decodes a 32-byte little-endian uniform payload.
    #[inline]
    pub fn from_le_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < QUAD_COMPOSITE_UNIFORM_BYTES {
            return None;
        }
        Some(Self {
            dst_x: i32::from_le_bytes(bytes[0..4].try_into().ok()?),
            dst_y: i32::from_le_bytes(bytes[4..8].try_into().ok()?),
            dst_w: u32::from_le_bytes(bytes[8..12].try_into().ok()?),
            dst_h: u32::from_le_bytes(bytes[12..16].try_into().ok()?),
            src_x: u32::from_le_bytes(bytes[16..20].try_into().ok()?),
            src_y: u32::from_le_bytes(bytes[20..24].try_into().ok()?),
            src_w: u32::from_le_bytes(bytes[24..28].try_into().ok()?),
            src_h: u32::from_le_bytes(bytes[28..32].try_into().ok()?),
        })
    }

    /// Encodes normalized device coordinates (`dst_rect`: `[ndc_x0, ndc_y0, ndc_w, ndc_h]`) and
    /// normalized texture coordinates (`src_rect`: `[u0, v0, du, dv]`) for `QUAD_COMPOSITE_WGSL`.
    pub fn to_ndc_uv_f32_bytes(
        self,
        target_w: u32,
        target_h: u32,
        tex_w: u32,
        tex_h: u32,
    ) -> [u8; QUAD_COMPOSITE_UNIFORM_BYTES] {
        let tw = target_w.max(1) as f32;
        let th = target_h.max(1) as f32;
        let sw = tex_w.max(1) as f32;
        let sh = tex_h.max(1) as f32;
        let vals = [
            (self.dst_x as f32 / tw) * 2.0 - 1.0,
            1.0 - (self.dst_y as f32 / th) * 2.0,
            (self.dst_w as f32 / tw) * 2.0,
            (self.dst_h as f32 / th) * 2.0,
            self.src_x as f32 / sw,
            self.src_y as f32 / sh,
            self.src_w as f32 / sw,
            self.src_h as f32 / sh,
        ];
        let mut out = [0u8; QUAD_COMPOSITE_UNIFORM_BYTES];
        for (i, v) in vals.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        out
    }
}

/// One hardware-scissored GPU textured-quad draw emitted for a composited frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuadCompositeDraw {
    /// `0` selects the primary desktop surface; non-zero selects a window surface ID.
    pub surface_id: u64,
    /// `true` binds the premultiplied-alpha blend pipeline; `false` binds opaque `REPLACE`.
    pub transparent: bool,
    /// Exact screen-space hardware scissor rectangle (`layer_bounds ∩ plan.damage`).
    pub scissor: PixelRect,
    /// Full placement and source extent uniform block for the textured quad.
    pub uniform: QuadCompositeUniform,
}

impl QuadCompositeDraw {
    /// Returns the 6-vertex two-triangle quad `[ndc_x, ndc_y, u, v]` matching WebGPU clip space.
    pub fn ndc_vertices(
        self,
        target_w: u32,
        target_h: u32,
        tex_w: u32,
        tex_h: u32,
    ) -> [[f32; 4]; 6] {
        let tw = target_w.max(1) as f32;
        let th = target_h.max(1) as f32;
        let sw = tex_w.max(1) as f32;
        let sh = tex_h.max(1) as f32;
        let x0 = (self.uniform.dst_x as f32 / tw) * 2.0 - 1.0;
        let x1 = ((self.uniform.dst_x as f32 + self.uniform.dst_w as f32) / tw) * 2.0 - 1.0;
        let y0 = 1.0 - (self.uniform.dst_y as f32 / th) * 2.0;
        let y1 = 1.0 - ((self.uniform.dst_y as f32 + self.uniform.dst_h as f32) / th) * 2.0;
        let u0 = self.uniform.src_x as f32 / sw;
        let u1 = (self.uniform.src_x + self.uniform.src_w) as f32 / sw;
        let v0 = self.uniform.src_y as f32 / sh;
        let v1 = (self.uniform.src_y + self.uniform.src_h) as f32 / sh;
        [
            [x0, y0, u0, v0],
            [x1, y0, u1, v0],
            [x0, y1, u0, v1],
            [x0, y1, u0, v1],
            [x1, y0, u1, v0],
            [x1, y1, u1, v1],
        ]
    }
}

/// Authoritative back-to-front surface descriptor passed to [`QuadDamageCompositor::sync_layers`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuadLayerDesc {
    pub id: u64,
    pub dst_x: i32,
    pub dst_y: i32,
    pub width: u32,
    pub height: u32,
    pub transparent: bool,
    /// Optional scoped backdrop sampling radius (clamped to [`MAX_CUMULATIVE_MARGIN_PX`]) for
    /// upward damage propagation across overlapping translucent layers.
    pub backdrop_margin_px: u32,
    pub content_dirty: SurfaceContentDirty,
}

/// Damage-clipped GPU textured-quad composition plan for one swapchain backbuffer slot.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct QuadFramePlan {
    pub back_slot: usize,
    pub damage: PixelRect,
    pub damage_epoch: u64,
    pub needs_primary: bool,
    pub total_layers: usize,
    pub culled_layers: usize,
    pub draws: Vec<QuadCompositeDraw>,
}

impl QuadFramePlan {
    /// Area in pixels covered by `self.damage`.
    #[inline]
    pub const fn damaged_pixels(&self) -> u64 {
        self.damage.area_px()
    }

    /// Number of GPU textured-quad draw calls emitted for this frame.
    #[inline]
    pub fn gpu_quad_draws(&self) -> usize {
        self.draws.len()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TrackedQuadLayer {
    id: u64,
    dst_x: i32,
    dst_y: i32,
    width: u32,
    height: u32,
    transparent: bool,
    backdrop_margin_px: u32,
}

impl TrackedQuadLayer {
    fn screen_bounds(self, screen_w: u32, screen_h: u32) -> Option<PixelRect> {
        if self.width == 0 || self.height == 0 {
            return None;
        }
        PixelRect::clip_signed(
            self.dst_x,
            self.dst_y,
            self.dst_x.saturating_add(self.width as i32),
            self.dst_y.saturating_add(self.height as i32),
            screen_w,
            screen_h,
        )
    }
}

/// Stateful damage-tracking GPU textured-quad compositor planner wrapping [`SurfaceDamageTracker`].
///
/// Tracks per-slot dirty regions, culls untouched and fully occluded surfaces, propagates
/// damage upward into overlapping translucent surfaces that carry a scoped backdrop margin,
/// and invalidates full frames cleanly on resize or topology change.
pub struct QuadDamageCompositor {
    tracker: SurfaceDamageTracker,
    tracked: Vec<TrackedQuadLayer>,
    surface_inputs_scratch: Vec<SurfaceLayerInput>,
    surface_plan_scratch: SurfaceCompositePlan,
}

impl QuadDamageCompositor {
    /// Creates a new quad damage compositor for a `screen_w x screen_h` swapchain.
    pub fn new(screen_w: u32, screen_h: u32) -> Self {
        Self {
            tracker: SurfaceDamageTracker::new(screen_w, screen_h),
            tracked: Vec::with_capacity(8),
            surface_inputs_scratch: Vec::with_capacity(8),
            surface_plan_scratch: SurfaceCompositePlan {
                layers: Vec::with_capacity(8),
                ..SurfaceCompositePlan::default()
            },
        }
    }

    pub const fn screen_size(&self) -> (u32, u32) {
        self.tracker.screen_size()
    }

    pub const fn damage_epoch(&self) -> u64 {
        self.tracker.damage_epoch()
    }

    /// Resizes the target swapchain dimensions, invalidating all swapchain slots to full damage.
    pub fn resize(&mut self, new_w: u32, new_h: u32) {
        if self.tracker.screen_size() == (new_w, new_h) {
            return;
        }
        self.tracker = SurfaceDamageTracker::new(new_w, new_h);
        self.tracked.clear();
    }

    pub fn mark_primary_dirty(&mut self, rect: Option<PixelRect>) {
        self.tracker.mark_primary_dirty(rect);
    }

    pub fn mark_full_damage(&mut self) {
        self.tracker.mark_full_damage();
    }

    pub fn commit_slot_rendered(&mut self, back_slot: usize, damage_epoch: u64) {
        self.tracker.commit_slot_rendered(back_slot, damage_epoch);
    }

    pub fn commit_slot_presented(&mut self, slot: usize) {
        self.tracker.commit_slot_presented(slot);
    }

    /// Synchronizes the authoritative back-to-front layer list and accumulates dirty rects.
    pub fn sync_layers(&mut self, layers: &[QuadLayerDesc]) -> Option<PixelRect> {
        let (sw, sh) = self.tracker.screen_size();
        self.surface_inputs_scratch.clear();
        self.surface_inputs_scratch.reserve(layers.len());
        let mut margin_damage: Option<PixelRect> = None;

        for layer in layers {
            let clamped_margin = layer.backdrop_margin_px.min(MAX_CUMULATIVE_MARGIN_PX);
            if let Some(prev) = self.tracked.iter().find(|t| t.id == layer.id)
                && prev.backdrop_margin_px != clamped_margin
                && let Some(bounds) = PixelRect::clip_signed(
                    layer.dst_x,
                    layer.dst_y,
                    layer.dst_x.saturating_add(layer.width as i32),
                    layer.dst_y.saturating_add(layer.height as i32),
                    sw,
                    sh,
                )
            {
                margin_damage = Some(match margin_damage {
                    Some(cur) => cur.union(bounds),
                    None => bounds,
                });
            }
            self.surface_inputs_scratch.push(SurfaceLayerInput {
                id: layer.id,
                dst_x: layer.dst_x,
                dst_y: layer.dst_y,
                width: layer.width,
                height: layer.height,
                transparent: layer.transparent,
                content_dirty: layer.content_dirty,
            });
        }

        let mut damage = self.tracker.sync_surfaces(&self.surface_inputs_scratch);
        if let Some(md) = margin_damage {
            self.tracker.mark_primary_dirty(Some(md));
            damage = Some(match damage {
                Some(cur) => cur.union(md),
                None => md,
            });
        }

        self.tracked.clear();
        self.tracked.reserve(layers.len());
        for layer in layers {
            self.tracked.push(TrackedQuadLayer {
                id: layer.id,
                dst_x: layer.dst_x,
                dst_y: layer.dst_y,
                width: layer.width,
                height: layer.height,
                transparent: layer.transparent,
                backdrop_margin_px: layer.backdrop_margin_px.min(MAX_CUMULATIVE_MARGIN_PX),
            });
        }
        damage
    }

    /// Plans the minimal hardware-scissored GPU textured-quad draws for `back_slot` into `out`
    /// without steady-state heap allocations.
    ///
    /// Returns `false` when zero damage requires compositing (idle frame skip).
    pub fn plan_quad_frame_into(&mut self, back_slot: usize, out: &mut QuadFramePlan) -> bool {
        out.draws.clear();
        if back_slot >= SWAPCHAIN_SLOTS {
            return false;
        }
        if !self
            .tracker
            .plan_slot_into(back_slot, false, &mut self.surface_plan_scratch)
        {
            return false;
        }

        let (sw, sh) = self.tracker.screen_size();
        let mut damage = self.surface_plan_scratch.damage;
        let damage_epoch = self.surface_plan_scratch.damage_epoch;

        // Bottom-to-top upward damage propagation through any overlapping translucent layer
        // that carries a scoped backdrop sampling margin.
        for layer in &self.tracked {
            let r = layer.backdrop_margin_px;
            if r == 0 {
                continue;
            }
            let Some(wb) = layer.screen_bounds(sw, sh) else {
                continue;
            };
            let Some(influence) = wb.expand_clamped(r, sw, sh) else {
                continue;
            };
            if influence.intersect(damage).is_some()
                && let Some(affected) = damage
                    .expand_clamped(r, sw, sh)
                    .and_then(|expanded| expanded.intersect(wb))
            {
                damage = damage.union(affected);
            }
        }

        // Highest full opaque occluder covering `damage` culls the primary surface and every
        // layer strictly below it.
        let mut occluder: Option<usize> = None;
        for (idx, layer) in self.tracked.iter().enumerate() {
            if !layer.transparent
                && let Some(sb) = layer.screen_bounds(sw, sh)
                && sb.contains_rect(damage)
            {
                occluder = Some(idx);
            }
        }

        let needs_primary = occluder.is_none();
        if needs_primary {
            out.draws.push(QuadCompositeDraw {
                surface_id: 0,
                transparent: false,
                scissor: damage,
                uniform: QuadCompositeUniform {
                    dst_x: 0,
                    dst_y: 0,
                    dst_w: sw,
                    dst_h: sh,
                    src_x: 0,
                    src_y: 0,
                    src_w: sw,
                    src_h: sh,
                },
            });
        }

        let start = occluder.unwrap_or(0);
        let mut drawn_layers = 0usize;
        for layer in &self.tracked[start..] {
            let Some(sb) = layer.screen_bounds(sw, sh) else {
                continue;
            };
            let Some(clip) = sb.intersect(damage) else {
                continue;
            };
            out.draws.push(QuadCompositeDraw {
                surface_id: layer.id,
                transparent: layer.transparent,
                scissor: clip,
                uniform: QuadCompositeUniform {
                    dst_x: layer.dst_x,
                    dst_y: layer.dst_y,
                    dst_w: layer.width,
                    dst_h: layer.height,
                    src_x: 0,
                    src_y: 0,
                    src_w: layer.width,
                    src_h: layer.height,
                },
            });
            drawn_layers += 1;
        }

        out.back_slot = back_slot;
        out.damage = damage;
        out.damage_epoch = damage_epoch;
        out.needs_primary = needs_primary;
        out.total_layers = self.tracked.len();
        out.culled_layers = self.tracked.len().saturating_sub(drawn_layers);
        true
    }
}

/// Rasterizes one hardware-scissored [`QuadCompositeDraw`] onto a tightly packed or
/// pitch-padded RGBA8/BGRA8 destination buffer, matching `BlendState::REPLACE` (opaque) and
/// `BlendState::PREMULTIPLIED_ALPHA_BLENDING` (translucent) bit-for-bit.
#[expect(clippy::too_many_arguments)]
pub fn rasterize_quad_draw_pitched_rgba(
    dst: &mut [u8],
    dst_w: u32,
    dst_h: u32,
    dst_pitch_bytes: usize,
    src: &[u8],
    src_w: u32,
    src_h: u32,
    src_pitch_bytes: usize,
    scissor: PixelRect,
    uniform: QuadCompositeUniform,
    transparent: bool,
) {
    if scissor.is_empty() || dst_w == 0 || dst_h == 0 || src_w == 0 || src_h == 0 {
        return;
    }
    let tight_dst = dst_w as usize * 4;
    let tight_src = src_w as usize * 4;
    if dst_pitch_bytes == tight_dst && src_pitch_bytes == tight_src {
        composite_layer_rgba(
            dst,
            dst_w,
            dst_h,
            scissor,
            src,
            src_w,
            src_h,
            PixelRect::new(uniform.src_x, uniform.src_y, uniform.src_w, uniform.src_h),
            uniform.dst_x,
            uniform.dst_y,
            255,
            transparent,
        );
        return;
    }

    let Some(dst_bounds) = PixelRect::clip_signed(
        uniform.dst_x,
        uniform.dst_y,
        uniform.dst_x.saturating_add(uniform.dst_w as i32),
        uniform.dst_y.saturating_add(uniform.dst_h as i32),
        dst_w,
        dst_h,
    ) else {
        return;
    };
    let Some(vis) = dst_bounds.intersect(scissor) else {
        return;
    };
    let sx0 = uniform
        .src_x
        .saturating_add((vis.x as i32 - uniform.dst_x) as u32);
    if sx0 >= src_w {
        return;
    }
    let max_row_px = vis.width.min(src_w - sx0) as usize;
    if max_row_px == 0 {
        return;
    }
    let sx0_bytes = sx0 as usize * 4;
    let dx0_bytes = vis.x as usize * 4;

    for y in vis.y..vis.bottom() {
        let sy = uniform
            .src_y
            .saturating_add((y as i32 - uniform.dst_y) as u32);
        if sy >= src_h {
            continue;
        }
        let s_off = sy as usize * src_pitch_bytes + sx0_bytes;
        let d_off = y as usize * dst_pitch_bytes + dx0_bytes;
        let avail_s = src.len().saturating_sub(s_off) / 4;
        let avail_d = dst.len().saturating_sub(d_off) / 4;
        let row_px = max_row_px.min(avail_s).min(avail_d);
        if row_px == 0 {
            continue;
        }
        let row_bytes = row_px * 4;
        if !transparent {
            dst[d_off..d_off + row_bytes].copy_from_slice(&src[s_off..s_off + row_bytes]);
        } else {
            let src_px = src[s_off..s_off + row_bytes].as_chunks::<4>().0;
            let dst_px = dst[d_off..d_off + row_bytes].as_chunks_mut::<4>().0;
            for (sp, dp) in src_px.iter().zip(dst_px.iter_mut()) {
                let sa = sp[3];
                if sa == 0 {
                    continue;
                }
                if sa == 255 {
                    *dp = *sp;
                    continue;
                }
                let inv = u32::from(255 - sa);
                for ch in 0..4 {
                    let prod = u32::from(dp[ch]) * inv + 127;
                    let div = (prod + 1 + (prod >> 8)) >> 8;
                    dp[ch] = (u32::from(sp[ch]) + div).min(255) as u8;
                }
            }
        }
    }
}
