//! GPU drop-shadow band cache, inline layer scratch buffer, and CPU shade painter over
//! [`cranos_ui_host::compositor`].

use alloc::vec::Vec;

use cranos_shell::edge;
use cranos_ui_host::compositor::{paint_shade_spans_via_hal, shade_visible_area};
use cranos_ui_host::geometry::SHADOW_LAYER;
use cranpose_core::NodeId;
use cranpose_render_pixels::PixelRect;

use super::cpu_host::CachedSurface;
use super::hal_adapter::KernelUiHal;
use super::managed::{ManagedWindow, to_host_rect};
use crate::fb;

#[derive(Default)]
pub(super) struct GpuShadows {
    items: Vec<GpuShadow>,
    scratch: edge::ShadowScratch,
    drawn: u64,
}

struct GpuShadow {
    window: NodeId,
    shape: ((i32, i32, i32, i32), u32),
    bands: [edge::ShadowBand; 4],
    rev: u64,
}

impl GpuShadows {
    pub(super) fn sync(
        &mut self,
        windows: &[ManagedWindow],
        surfaces: &[(NodeId, CachedSurface)],
        scale: f32,
    ) {
        self.items
            .retain(|item| windows.iter().any(|win| win.id == item.window));
        for win in windows.iter().filter(|win| win.shadow && !win.decorations) {
            let Some((_, surface)) = surfaces.iter().find(|(id, _)| *id == win.id) else {
                continue;
            };
            let shape = (surface.seen, surface.corners.radius());
            let old = self.items.iter().position(|item| item.window == win.id);
            if old.is_some_and(|i| self.items[i].shape == shape) {
                continue;
            }
            self.drawn += 1;
            let ((left, top, right, bottom), corner) = shape;
            let size = ((right - left) as u32, (bottom - top) as u32);
            match old {
                Some(i) => {
                    let item = &mut self.items[i];
                    edge::shadow_bands_into(
                        size.0,
                        size.1,
                        corner,
                        scale,
                        &mut self.scratch,
                        &mut item.bands,
                    );
                    item.shape = shape;
                    item.rev = self.drawn;
                }
                None => {
                    let mut bands = core::array::from_fn(|_| edge::ShadowBand::default());
                    edge::shadow_bands_into(
                        size.0,
                        size.1,
                        corner,
                        scale,
                        &mut self.scratch,
                        &mut bands,
                    );
                    self.items.push(GpuShadow {
                        window: win.id,
                        shape,
                        bands,
                        rev: self.drawn,
                    });
                }
            }
        }
    }

    pub(super) fn push<'a>(
        &'a self,
        win: &ManagedWindow,
        scale: f32,
        opacity: u8,
        layers: &mut LayerBuf<'a>,
    ) {
        let Some(item) = self.items.iter().find(|item| item.window == win.id) else {
            return;
        };
        let (x, y) = win.content_origin();
        let (left, top, ..) = item.shape.0;
        let (x, y) = (
            libm::roundf(x * scale) as i32 + left,
            libm::roundf(y * scale) as i32 + top,
        );
        for (part, band) in item.bands.iter().enumerate() {
            let id = SHADOW_LAYER | win.native_host_id.0 << 2 | part as u64;
            layers.push(crate::gpu_compositor::DesktopLayerInput {
                host_id: cranos_runtime::focus_contract::HostWindowId(id),
                node_id: id,
                dst_x: x + band.x,
                dst_y: y + band.y,
                width: band.width,
                height: band.height,
                content_rev: item.rev,
                visible: win.visible && win.shadow,
                translucent: true,
                opacity,
                backdrop_blur_radius: 0,
                rgba: &band.rgba,
            });
        }
    }
}

const INLINE_GPU_LAYERS: usize = 64;

pub(super) struct LayerBuf<'a> {
    inline: [crate::gpu_compositor::DesktopLayerInput<'a>; INLINE_GPU_LAYERS],
    len: usize,
    spill: Vec<crate::gpu_compositor::DesktopLayerInput<'a>>,
    using_spill: bool,
}

impl<'a> LayerBuf<'a> {
    const fn empty_layer() -> crate::gpu_compositor::DesktopLayerInput<'static> {
        crate::gpu_compositor::DesktopLayerInput {
            host_id: cranos_runtime::focus_contract::HostWindowId(0),
            node_id: 0,
            dst_x: 0,
            dst_y: 0,
            width: 0,
            height: 0,
            content_rev: 0,
            visible: false,
            translucent: false,
            opacity: 0,
            backdrop_blur_radius: 0,
            rgba: &[],
        }
    }

    pub(super) fn with_capacity(needed: usize) -> Self {
        let using_spill = needed > INLINE_GPU_LAYERS;
        Self {
            inline: [const { Self::empty_layer() }; INLINE_GPU_LAYERS],
            len: 0,
            spill: if using_spill {
                Vec::with_capacity(needed)
            } else {
                Vec::new()
            },
            using_spill,
        }
    }

    pub(super) fn push(&mut self, layer: crate::gpu_compositor::DesktopLayerInput<'a>) {
        if self.using_spill {
            self.spill.push(layer);
        } else if self.len < INLINE_GPU_LAYERS {
            self.inline[self.len] = layer;
            self.len += 1;
        } else {
            self.spill.reserve(self.len + 8);
            for slot in self.inline.iter_mut().take(self.len) {
                self.spill
                    .push(core::mem::replace(slot, Self::empty_layer()));
            }
            self.spill.push(layer);
            self.using_spill = true;
        }
    }

    pub(super) fn as_slice(&self) -> &[crate::gpu_compositor::DesktopLayerInput<'a>] {
        if self.using_spill {
            self.spill.as_slice()
        } else {
            &self.inline[..self.len]
        }
    }
}

#[derive(Default)]
pub(super) struct ShadePainter {
    across: Vec<u8>,
    down: Vec<u8>,
}

impl ShadePainter {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn paint(
        &mut self,
        hw_fb: &mut fb::Framebuffer,
        body: (i32, i32, i32, i32),
        corner: i32,
        reach: PixelRect,
        clip: PixelRect,
        scale: f32,
        strength: u32,
    ) {
        let Some(area) = shade_visible_area(body, corner, to_host_rect(reach), to_host_rect(clip))
        else {
            return;
        };
        let (left, top, right, bottom) = body;
        let (x0, x1) = (area.x as i32, (area.x + area.width) as i32);
        let (y0, y1) = (area.y as i32, (area.y + area.height) as i32);
        let drop = edge::drop_px(scale);
        edge::density(left, right, x0..x1, scale, &mut self.across);
        edge::density(top + drop, bottom + drop, y0..y1, scale, &mut self.down);
        let mut hal = KernelUiHal::new(hw_fb);
        paint_shade_spans_via_hal(
            &mut hal,
            body,
            corner,
            area,
            &self.across,
            &self.down,
            strength,
        );
    }
}
