use alloc::string::String;
use alloc::vec::Vec;
use std::sync::Arc;

use cranos_runtime::compositor::PixelRect;
use cranos_runtime::kernel_io_pass2_fs_hda_uefi_hotpath::{
    wgpu_host_union_damage_rects, write_wgpu_render_failed_err_into,
};
use cranpose::GpuContext;
use cranpose_core::NodeId;
use cranpose_render_common::Renderer;
use cranpose_render_wgpu::{
    FrameDamage, GpuTarget, RenderStatsSnapshot, WgpuRenderer, WgpuRendererError, WgpuTextSystem,
};

use super::pipelines::QuadCompositorPipelines;

pub(super) struct OffscreenTarget {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) texture: wgpu::Texture,
    pub(super) view: wgpu::TextureView,
    pub(super) quad_bg: Option<wgpu::BindGroup>,
    pub(super) rendered_once: bool,
    pub(super) force_redraw: bool,
}

impl OffscreenTarget {
    pub(super) fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        label: &'static str,
        width: u32,
        height: u32,
    ) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            width: w,
            height: h,
            texture,
            view,
            quad_bg: None,
            rendered_once: false,
            force_redraw: false,
        }
    }

    pub(super) fn bind_group<'a>(
        &'a mut self,
        device: &wgpu::Device,
        quad: &QuadCompositorPipelines,
        label: &'static str,
    ) -> &'a wgpu::BindGroup {
        let view = &self.view;
        self.quad_bg
            .get_or_insert_with(|| quad.create_surface_bind_group(device, view, label))
    }
}

pub(super) struct GpuWindowTarget {
    pub(super) id: NodeId,
    pub(super) target: OffscreenTarget,
}

impl GpuWindowTarget {
    pub(super) fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        id: NodeId,
        width: u32,
        height: u32,
    ) -> Self {
        Self {
            id,
            target: OffscreenTarget::new(device, format, "cranos_window_surface", width, height),
        }
    }
}

pub(super) fn ensure_window_target(
    win_targets: &mut Vec<GpuWindowTarget>,
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    id: NodeId,
    width: u32,
    height: u32,
) -> (usize, bool) {
    let w = width.max(1);
    let h = height.max(1);
    match win_targets.binary_search_by_key(&id.0, |wt| wt.id.0) {
        Ok(idx) => {
            if win_targets[idx].target.width != w || win_targets[idx].target.height != h {
                win_targets[idx] = GpuWindowTarget::new(device, format, id, w, h);
                return (idx, true);
            }
            (idx, false)
        }
        Err(idx) => {
            win_targets.insert(idx, GpuWindowTarget::new(device, format, id, w, h));
            (idx, true)
        }
    }
}

pub(super) fn new_wgpu_renderer(
    gpu: &GpuContext,
    text_system: &WgpuTextSystem,
    format: wgpu::TextureFormat,
    scale: f32,
    transparent: bool,
) -> WgpuRenderer {
    let mut renderer = WgpuRenderer::with_text_system(text_system.clone());
    renderer.set_root_scale(scale);
    renderer.set_transparent_background(transparent);
    renderer.init_gpu(GpuTarget::on_adapter(
        &gpu.adapter,
        Arc::clone(&gpu.device),
        Arc::clone(&gpu.queue),
        format,
    ));
    renderer
}

pub(super) fn extract_wgpu_damage_rect(
    stats: Option<RenderStatsSnapshot>,
    width: u32,
    height: u32,
) -> Option<PixelRect> {
    let FrameDamage::Part(rects) = stats?.damage else {
        return None;
    };
    wgpu_host_union_damage_rects(rects.rects(), width, height)
}

pub(super) fn format_wgpu_render_err(err: WgpuRendererError) -> String {
    match err {
        WgpuRendererError::Wgpu(inner) => {
            let mut out = String::with_capacity(40 + inner.len());
            write_wgpu_render_failed_err_into(&mut out, &inner);
            out
        }
    }
}
