//! Direct bare-metal GPU host pairing Cranpose's `AppShell<WgpuRenderer>` with
//! [`WindowRouter`] and CranOS's `wgpu::custom` backend, matching `desktop`,
//! `ios`, and `web` `WgpuRenderer` initialization directly.
//!
//! Multi-window composition retains each window (and the primary desktop when secondary
//! windows are active) in its own offscreen `wgpu::Texture` and tracks per-slot dirty
//! rectangles through [`QuadDamageCompositor`]:
//! - Every damaged frame composites back-to-front through one ordinary `wgpu::RenderPass`
//!   issuing hardware-scissored textured-quad draws (`BlendState::REPLACE` for opaque layers,
//!   `BlendState::PREMULTIPLIED_ALPHA_BLENDING` for translucent layers) with zero CPU
//!   pixel-blending loops and zero redundant renders or draws for culled/clean regions.
//! - When no Turing GPU is attached (QEMU / headless software framebuffer), the same
//!   `wgpu::RenderPass` textured-quad seam executes cleanly into the target shadow buffer
//!   with bit-exact premultiplied-alpha parity while retaining per-surface redraw and damage skips.

use alloc::string::String;
use alloc::vec::Vec;
use std::sync::Arc;

use cranos_runtime::compositor::{PixelRect, SWAPCHAIN_SLOTS, SurfaceContentDirty};
use cranos_runtime::kernel_io_pass2_fs_hda_uefi_hotpath::{
    wgpu_host_back_slot, wgpu_host_clamp_surface_dims, wgpu_host_union_damage_rects,
    write_wgpu_render_failed_err_into,
};
use cranos_runtime::quad_compositor::{
    QUAD_COMPOSITE_SHADER_LABEL, QUAD_COMPOSITE_UBO_STRIDE, QUAD_COMPOSITE_UNIFORM_BYTES,
    QUAD_COMPOSITE_WGSL, QuadDamageCompositor, QuadFramePlan, QuadLayerDesc,
};
use cranpose::GpuContext;
use cranpose::window_host::WindowHost;
use cranpose_app_shell::{AppShell, RootId, default_root_key};
use cranpose_core::NodeId;
use cranpose_foundation::{PointerButton, PointerSource};
use cranpose_render_common::{Renderer, text_fonts::TextFonts};
use cranpose_render_wgpu::{
    FrameDamage, GpuTarget, PresentOutcome, RenderStatsSnapshot, WgpuRenderer, WgpuRendererError,
    WgpuTextSystem,
};
use cranpose_services::{SystemTheme, set_platform_system_theme};
use cranpose_ui::{KeyEventType, Modifiers, Point};

use crate::cranpose_host::WindowRouter;
use crate::input::KeyCode;
use crate::nvgpu_ui::PresentStats;
use crate::wgpu_custom::{DoubleBufferedTarget, create_gpu_context};

/// Per-host compositing diagnostics for `CranposeWgpuHost`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WgpuCompositeStats {
    pub gpu_composites: u64,
    pub cpu_composites: u64,
    pub gpu_quad_draws: u64,
    pub cpu_fallback_blits: u64,
    pub damage_culled_layers: u64,
    pub layers_composited: u64,
    pub damaged_px: u64,
    pub zero_damage_skips: u64,
    pub last_damage: Option<PixelRect>,
}

struct QuadCompositorPipelines {
    bgl: wgpu::BindGroupLayout,
    opaque_pipeline: wgpu::RenderPipeline,
    premul_pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    ubo: wgpu::Buffer,
    ubo_capacity_slots: usize,
}

impl QuadCompositorPipelines {
    fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let shader = match naga::front::wgsl::parse_str(QUAD_COMPOSITE_WGSL) {
            Ok(module) => device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(QUAD_COMPOSITE_SHADER_LABEL),
                source: wgpu::ShaderSource::Naga(alloc::borrow::Cow::Owned(module)),
            }),
            Err(_) => device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(QUAD_COMPOSITE_SHADER_LABEL),
                source: wgpu::ShaderSource::Wgsl(alloc::borrow::Cow::Borrowed(QUAD_COMPOSITE_WGSL)),
            }),
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cranos_quad_comp_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: core::num::NonZeroU64::new(
                            QUAD_COMPOSITE_UNIFORM_BYTES as u64,
                        ),
                    },
                    count: None,
                },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cranos_quad_comp_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let make_pipe = |label, blend| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("quad_vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("quad_fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(blend),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let opaque_pipeline = make_pipe("cranos_quad_comp_opaque", wgpu::BlendState::REPLACE);
        let premul_pipeline = make_pipe(
            "cranos_quad_comp_premul",
            wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
        );
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("cranos_quad_comp_sampler"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let initial_slots = 16usize;
        let ubo = Self::alloc_ubo(device, initial_slots);
        Self {
            bgl,
            opaque_pipeline,
            premul_pipeline,
            sampler,
            ubo,
            ubo_capacity_slots: initial_slots,
        }
    }

    fn alloc_ubo(device: &wgpu::Device, slots: usize) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cranos_quad_comp_ubo"),
            size: (slots.max(1) as u64) * u64::from(QUAD_COMPOSITE_UBO_STRIDE),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn ensure_ubo_slots(&mut self, device: &wgpu::Device, needed: usize) -> bool {
        if needed <= self.ubo_capacity_slots {
            return false;
        }
        let next = needed.next_power_of_two().max(16);
        self.ubo = Self::alloc_ubo(device, next);
        self.ubo_capacity_slots = next;
        true
    }

    fn create_surface_bind_group(
        &self,
        device: &wgpu::Device,
        view: &wgpu::TextureView,
        label: &'static str,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.ubo,
                        offset: 0,
                        size: core::num::NonZeroU64::new(QUAD_COMPOSITE_UNIFORM_BYTES as u64),
                    }),
                },
            ],
        })
    }
}

struct OffscreenTarget {
    width: u32,
    height: u32,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    quad_bg: Option<wgpu::BindGroup>,
    rendered_once: bool,
    force_redraw: bool,
}

impl OffscreenTarget {
    fn new(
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

    fn bind_group<'a>(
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

struct GpuWindowTarget {
    id: NodeId,
    target: OffscreenTarget,
}

impl GpuWindowTarget {
    fn new(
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

fn new_wgpu_renderer(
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

fn extract_wgpu_damage_rect(
    stats: Option<RenderStatsSnapshot>,
    width: u32,
    height: u32,
) -> Option<PixelRect> {
    let FrameDamage::Part(rects) = stats?.damage else {
        return None;
    };
    wgpu_host_union_damage_rects(rects.rects(), width, height)
}

fn format_wgpu_render_err(err: WgpuRendererError) -> String {
    match err {
        WgpuRendererError::Wgpu(inner) => {
            let mut out = String::with_capacity(40 + inner.len());
            write_wgpu_render_failed_err_into(&mut out, &inner);
            out
        }
    }
}

/// Multi-window Cranpose GPU host backed directly by `AppShell<WgpuRenderer>` and `wgpu::custom`.
pub struct CranposeWgpuHost {
    shell: AppShell<WgpuRenderer>,
    router: WindowRouter,
    gpu: GpuContext,
    text_system: WgpuTextSystem,
    format: wgpu::TextureFormat,
    width_px: u32,
    height_px: u32,
    scale: f32,
    dirty: bool,
    target: DoubleBufferedTarget,
    primary_target: Option<OffscreenTarget>,
    win_targets: Vec<GpuWindowTarget>,
    quad_pipelines: Option<alloc::boxed::Box<QuadCompositorPipelines>>,
    damage: QuadDamageCompositor,
    layer_inputs: Vec<QuadLayerDesc>,
    plan_scratch: QuadFramePlan,
    stats: WgpuCompositeStats,
    last_gpu_active: bool,
    pending_flip: bool,
}

impl CranposeWgpuHost {
    pub fn new(
        width_px: u32,
        height_px: u32,
        scale: f32,
        theme: SystemTheme,
        fonts: &[&'static [u8]],
        content: impl FnMut() + 'static,
    ) -> Result<Self, String> {
        set_platform_system_theme(theme);
        let (w, h) = wgpu_host_clamp_surface_dims(width_px, height_px);
        let (instance, adapter, device, queue) = create_gpu_context()?;
        let format = wgpu::TextureFormat::Bgra8Unorm;
        let target = DoubleBufferedTarget::new(&device, w, h, format);
        let gpu = GpuContext {
            instance,
            adapter,
            device,
            queue,
        };
        let text_system = WgpuTextSystem::from_text_fonts(TextFonts::from_fonts_or_default(fonts));
        let renderer = new_wgpu_renderer(&gpu, &text_system, format, scale, false);
        let logical_w = w as f32 / scale;
        let logical_h = h as f32 / scale;
        let window_host = WindowHost::new();
        let router = WindowRouter::new(window_host, w, h, scale);
        let provided = gpu.clone().provide(content);
        let mut shell = router.in_scope(|| {
            AppShell::new_with_size_and_density(
                renderer,
                default_root_key(),
                provided,
                (w, h),
                (logical_w, logical_h),
                scale,
            )
        });
        shell.use_system_clipboard();
        {
            let mut primary = shell.primary();
            primary.set_pointer_source(PointerSource::Mouse);
            primary.set_screen_origin(Some(Point::ZERO));
            primary.set_cursor(logical_w * 0.5, logical_h * 0.5);
        }
        let mut host = Self {
            shell,
            router,
            gpu,
            text_system,
            format,
            width_px: w,
            height_px: h,
            scale,
            dirty: true,
            target,
            primary_target: None,
            win_targets: Vec::with_capacity(8),
            quad_pipelines: None,
            damage: QuadDamageCompositor::new(w, h),
            layer_inputs: Vec::with_capacity(8),
            plan_scratch: QuadFramePlan {
                draws: Vec::with_capacity(8),
                ..QuadFramePlan::default()
            },
            stats: WgpuCompositeStats::default(),
            last_gpu_active: crate::nvgpu_ui::is_ready(),
            pending_flip: false,
        };
        host.sync_window_surfaces();
        Ok(host)
    }

    pub fn mark_dirty(&mut self) {
        self.dirty = true;
        self.shell.mark_dirty();
    }

    pub fn modifiers(&self) -> Modifiers {
        self.router.modifiers()
    }

    pub fn set_modifiers(&mut self, modifiers: Modifiers) {
        self.router.set_modifiers(&mut self.shell, modifiers);
    }

    pub fn pointer_move(&mut self, lx: f32, ly: f32) -> bool {
        self.router.pointer_move(&mut self.shell, lx, ly)
    }

    pub fn pointer_button(&mut self, button: PointerButton, pressed: bool) -> bool {
        self.router.pointer_button(&mut self.shell, button, pressed)
    }

    pub fn pointer_wheel(&mut self, dx: f32, dy: f32, uptime_ms: u64) -> bool {
        self.router
            .pointer_wheel(&mut self.shell, dx, dy, uptime_ms)
    }

    pub fn key_event(&mut self, key: KeyCode, shortcut: KeyCode, event_type: KeyEventType) -> bool {
        self.router
            .key_event(&mut self.shell, key, shortcut, event_type)
    }

    #[allow(dead_code)]
    pub fn composite_stats(&self) -> WgpuCompositeStats {
        self.stats
    }

    pub fn sync_window_surfaces(&mut self) -> bool {
        let gpu = &self.gpu;
        let text_system = &self.text_system;
        let format = self.format;
        let scale = self.scale;
        let sync = self.router.sync_windows(
            &mut self.shell,
            |s| s,
            |s, id, px_size, logical_size, transparent| {
                let renderer = new_wgpu_renderer(gpu, text_system, format, scale, transparent);
                s.add_window_surface(id, renderer, px_size, logical_size);
            },
            |s, id| {
                let _ = s.remove_window_surface(id);
            },
        );
        if !sync.removed.is_empty() {
            self.win_targets.retain(|wt| !sync.removed.contains(&wt.id));
        }
        for (id, transparent) in sync.transparency_changed {
            if let Some(mut surface) = self.shell.surface(RootId::Window(id)) {
                surface.with_renderer(|r| r.set_transparent_background(transparent));
            }
            if let Ok(idx) = self.win_targets.binary_search_by_key(&id.0, |wt| wt.id.0) {
                self.win_targets[idx].target.force_redraw = true;
            }
        }
        sync.layout_changed
    }

    #[inline]
    fn current_back_slot(&self) -> usize {
        wgpu_host_back_slot(self.target.flips(), SWAPCHAIN_SLOTS)
    }

    fn ensure_window_target(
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

    fn composite_plan_quads(
        gpu: &GpuContext,
        gpu_active: bool,
        quad: &mut QuadCompositorPipelines,
        back_view: &wgpu::TextureView,
        primary_target: &mut OffscreenTarget,
        win_targets: &mut [GpuWindowTarget],
        plan: &QuadFramePlan,
    ) -> Result<u64, String> {
        let device = &gpu.device;
        let queue = &gpu.queue;
        if gpu_active && !crate::vram_arbiter::can_submit_ui_gpu() {
            return Err(String::from("wgpu_host: GPU busy with LLM compute"));
        }
        if plan.draws.is_empty() {
            return Ok(0);
        }
        if quad.ensure_ubo_slots(device, plan.draws.len()) {
            primary_target.quad_bg = None;
            for wt in win_targets.iter_mut() {
                wt.target.quad_bg = None;
            }
        }
        for (idx, draw) in plan.draws.iter().enumerate() {
            let bytes = draw.uniform.to_le_bytes();
            queue.write_buffer(
                &quad.ubo,
                (idx as u64) * u64::from(QUAD_COMPOSITE_UBO_STRIDE),
                &bytes,
            );
        }
        let _ = primary_target.bind_group(device, quad, "cranos_primary_quad_bg");
        for draw in &plan.draws {
            if draw.surface_id != 0
                && let Ok(idx) =
                    win_targets.binary_search_by_key(&draw.surface_id, |wt| wt.id.0 as u64)
            {
                let _ = win_targets[idx]
                    .target
                    .bind_group(device, quad, "cranos_window_quad_bg");
            }
        }

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cranos_wgpu_quad_composite"),
        });
        let mut drawn = 0u64;
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("cranos_wgpu_quad_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: back_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            for (idx, draw) in plan.draws.iter().enumerate() {
                let bg = if draw.surface_id == 0 {
                    primary_target.quad_bg.as_ref()
                } else {
                    win_targets
                        .binary_search_by_key(&draw.surface_id, |wt| wt.id.0 as u64)
                        .ok()
                        .and_then(|i| win_targets[i].target.quad_bg.as_ref())
                };
                let Some(bg) = bg else {
                    continue;
                };
                pass.set_pipeline(if draw.transparent {
                    &quad.premul_pipeline
                } else {
                    &quad.opaque_pipeline
                });
                pass.set_scissor_rect(
                    draw.scissor.x,
                    draw.scissor.y,
                    draw.scissor.width,
                    draw.scissor.height,
                );
                pass.set_bind_group(0, bg, &[(idx as u32) * QUAD_COMPOSITE_UBO_STRIDE]);
                pass.draw(0..6, 0..1);
                drawn += 1;
            }
        }
        queue.submit([enc.finish()]);
        Ok(drawn)
    }

    pub fn render_at_nanos(&mut self, now_nanos: Option<u64>, force: bool) -> Result<bool, String> {
        let (width, height) = (self.width_px, self.height_px);
        let explicit_dirty = self.dirty;
        let primary_dirty = self.router.in_scope(|| {
            self.shell.run_pending_tasks();
            match now_nanos {
                Some(ns) => {
                    let _ = self.shell.update_at_frame_time_nanos(ns);
                }
                None => {
                    let _ = self.shell.update();
                }
            }
            let owed = self.shell.take_frame_owed();
            self.dirty |= force || owed || self.shell.needs_redraw();
            self.dirty
        });
        let changed = self.sync_window_surfaces();
        if changed {
            self.router.in_scope(|| {
                let _ = self.shell.update_without_frame();
            });
            let _ = self.sync_window_surfaces();
        }
        let visible = self.router.visible_windows();

        // Single-surface fast path: render directly into the active swapchain slot with zero
        // extra texture allocation or copy overhead when no secondary windows exist.
        if visible.is_empty() && self.primary_target.is_none() {
            if !primary_dirty {
                self.stats.zero_damage_skips += 1;
                crate::gpu_compositor::record_wgpu_zero_damage_skip();
                return Ok(false);
            }
            let (tex, tv) = self.target.back();
            let outcome = self
                .router
                .in_scope(|| self.shell.renderer().render(tex, tv, width, height))
                .map_err(format_wgpu_render_err)?;
            match outcome {
                PresentOutcome::Presented => {
                    self.dirty = false;
                    return Ok(true);
                }
                PresentOutcome::Unchanged => {
                    self.dirty = false;
                    if force || explicit_dirty {
                        return Ok(true);
                    }
                    self.stats.zero_damage_skips += 1;
                    crate::gpu_compositor::record_wgpu_zero_damage_skip();
                    return Ok(false);
                }
                PresentOutcome::NotRun | PresentOutcome::Cancelled(_) => {
                    return Ok(false);
                }
            }
        }

        // Re-allocate retained offscreen textures cleanly across runtime GPU attach/detach.
        let gpu_active = crate::nvgpu_ui::is_ready();
        if gpu_active != self.last_gpu_active {
            self.last_gpu_active = gpu_active;
            self.primary_target = None;
            self.win_targets.clear();
            self.quad_pipelines = None;
            self.damage.mark_full_damage();
        }

        // Multi-window retained surface path: render only changed surfaces, then composite
        // strictly the damaged region onto the active swapchain backbuffer.
        let mut primary_created = false;
        if self.primary_target.is_none() {
            self.primary_target = Some(OffscreenTarget::new(
                &self.gpu.device,
                self.format,
                "cranos_primary_surface",
                width,
                height,
            ));
            primary_created = true;
            self.damage.mark_full_damage();
        }
        let need_primary_render = {
            let pt = self.primary_target.as_ref().unwrap();
            primary_dirty || primary_created || !pt.rendered_once
        };
        if need_primary_render {
            let pt = self.primary_target.as_mut().unwrap();
            let outcome = self
                .router
                .in_scope(|| {
                    self.shell
                        .renderer()
                        .render(&pt.texture, &pt.view, width, height)
                })
                .map_err(format_wgpu_render_err)?;
            match outcome {
                PresentOutcome::Presented => {
                    pt.rendered_once = true;
                    self.dirty = false;
                    let dirty_rect = if primary_created || force {
                        None
                    } else {
                        extract_wgpu_damage_rect(
                            self.shell.renderer().last_frame_stats(),
                            width,
                            height,
                        )
                    };
                    self.damage.mark_primary_dirty(dirty_rect);
                }
                PresentOutcome::Unchanged => {
                    self.dirty = false;
                    if primary_created || force {
                        pt.rendered_once = true;
                        self.damage.mark_primary_dirty(None);
                    }
                }
                PresentOutcome::NotRun | PresentOutcome::Cancelled(_) => {}
            }
        }

        self.layer_inputs.clear();
        for win in &visible {
            let (idx, recreated) = Self::ensure_window_target(
                &mut self.win_targets,
                &self.gpu.device,
                self.format,
                win.id,
                win.content_w_px,
                win.content_h_px,
            );
            let (owed, needs_redraw) = self.router.in_scope(|| {
                self.shell
                    .surface(RootId::Window(win.id))
                    .map_or((false, false), |mut s| {
                        (s.take_frame_owed(), s.needs_redraw())
                    })
            });
            let slot = &mut self.win_targets[idx];
            let need_win_render = recreated
                || !slot.target.rendered_once
                || slot.target.force_redraw
                || force
                || owed
                || needs_redraw;
            let mut content_dirty = SurfaceContentDirty::Clean;
            if need_win_render {
                let render_res = self.router.in_scope(|| {
                    let mut surface = self.shell.surface(RootId::Window(win.id))?;
                    let res = surface.renderer().render(
                        &slot.target.texture,
                        &slot.target.view,
                        slot.target.width,
                        slot.target.height,
                    );
                    let stats = surface.renderer().last_frame_stats();
                    Some((res, stats))
                });
                match render_res {
                    Some((Ok(PresentOutcome::Presented), stats)) => {
                        let was_first = recreated
                            || !slot.target.rendered_once
                            || slot.target.force_redraw
                            || force;
                        slot.target.rendered_once = true;
                        slot.target.force_redraw = false;
                        content_dirty = if was_first {
                            SurfaceContentDirty::Full
                        } else {
                            match extract_wgpu_damage_rect(
                                stats,
                                slot.target.width,
                                slot.target.height,
                            ) {
                                Some(r) => SurfaceContentDirty::Rect(r),
                                None => SurfaceContentDirty::Full,
                            }
                        };
                        self.router.mark_presented(win.id);
                    }
                    Some((Ok(PresentOutcome::Unchanged), _)) => {
                        slot.target.force_redraw = false;
                        if !slot.target.rendered_once {
                            slot.target.rendered_once = true;
                            content_dirty = SurfaceContentDirty::Full;
                        }
                        self.router.mark_presented(win.id);
                    }
                    Some((Ok(PresentOutcome::NotRun | PresentOutcome::Cancelled(_)), _))
                    | Some((Err(_), _)) => {
                        slot.target.force_redraw = true;
                    }
                    None => {}
                }
            }
            self.layer_inputs.push(QuadLayerDesc {
                id: win.id.0 as u64,
                dst_x: win.content_x_px,
                dst_y: win.content_y_px,
                width: slot.target.width,
                height: slot.target.height,
                transparent: win.transparent,
                backdrop_margin_px: 0,
                content_dirty,
            });
        }

        let _ = self.damage.sync_layers(&self.layer_inputs);
        if force {
            self.damage.mark_full_damage();
        }
        let back_slot = self.current_back_slot();
        if !self
            .damage
            .plan_quad_frame_into(back_slot, &mut self.plan_scratch)
        {
            self.stats.zero_damage_skips += 1;
            crate::gpu_compositor::record_wgpu_zero_damage_skip();
            return Ok(false);
        }

        let (_, back_view) = self.target.back();
        let format = self.format;
        let gpu = &self.gpu;
        let quad = self.quad_pipelines.get_or_insert_with(|| {
            alloc::boxed::Box::new(QuadCompositorPipelines::new(&gpu.device, format))
        });
        let primary_target = self.primary_target.as_mut().unwrap();
        let damaged_px = self.plan_scratch.damaged_pixels();
        let drawn = Self::composite_plan_quads(
            gpu,
            gpu_active,
            quad,
            back_view,
            primary_target,
            &mut self.win_targets,
            &self.plan_scratch,
        )?;
        let layers_composited = self
            .plan_scratch
            .total_layers
            .saturating_sub(self.plan_scratch.culled_layers) as u64;
        if gpu_active {
            self.stats.gpu_composites += 1;
        } else {
            self.stats.cpu_composites += 1;
        }
        self.stats.gpu_quad_draws = self.stats.gpu_quad_draws.saturating_add(drawn);
        self.stats.damage_culled_layers = self
            .stats
            .damage_culled_layers
            .saturating_add(self.plan_scratch.culled_layers as u64);
        self.stats.layers_composited += layers_composited;
        self.stats.damaged_px = self.stats.damaged_px.saturating_add(damaged_px);
        self.stats.last_damage = Some(self.plan_scratch.damage);
        crate::gpu_compositor::record_wgpu_composite(gpu_active, damaged_px, layers_composited);
        self.damage
            .commit_slot_rendered(back_slot, self.plan_scratch.damage_epoch);
        Ok(true)
    }

    pub fn render_frame(&mut self) -> Result<bool, String> {
        self.render_at_nanos(None, false)
    }

    fn flip_paced_tracked(
        &mut self,
        present_gop: bool,
        pace_vsync: bool,
    ) -> Result<Option<PresentStats>, String> {
        let slot = self.current_back_slot();
        let flips_before = self.target.flips();
        let res = self.target.flip_paced(present_gop, pace_vsync)?;
        if self.target.flips() > flips_before {
            self.damage.commit_slot_presented(slot);
        }
        Ok(res)
    }

    pub fn flip(&mut self, present_gop: bool) -> Result<Option<PresentStats>, String> {
        self.flip_paced_tracked(present_gop, false)
    }

    #[cfg_attr(not(feature = "desktop-demo"), allow(dead_code))]
    pub fn flips(&self) -> u64 {
        self.target.flips()
    }

    #[cfg_attr(not(feature = "desktop-demo"), allow(dead_code))]
    pub fn readback_front_pixels(&self) -> Vec<u8> {
        self.target.readback_front_pixels()
    }

    pub fn tick(&mut self) -> bool {
        if self.pending_flip {
            match self.flip_paced_tracked(true, true) {
                Ok(Some(ps)) => {
                    self.pending_flip = ps.skipped_busy;
                    return !ps.skipped_busy;
                }
                Ok(None) => {
                    self.pending_flip = false;
                    return false;
                }
                Err(_) => {
                    // Keep `pending_flip = true` and visible front intact to retry next tick.
                    return false;
                }
            }
        }
        if let Ok(true) = self.render_frame() {
            match self.flip_paced_tracked(true, true) {
                Ok(Some(ps)) => {
                    self.pending_flip = ps.skipped_busy;
                    return !ps.skipped_busy;
                }
                Ok(None) => return false,
                Err(_) => {
                    self.pending_flip = true;
                    return false;
                }
            }
        }
        false
    }
}
