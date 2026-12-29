use alloc::string::String;

use cranos_runtime::quad_compositor::{QUAD_COMPOSITE_UBO_STRIDE, QuadFramePlan};
use cranpose::GpuContext;

use super::pipelines::QuadCompositorPipelines;
use super::targets::{GpuWindowTarget, OffscreenTarget};

pub(super) fn composite_plan_quads(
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
            && let Ok(idx) = win_targets.binary_search_by_key(&draw.surface_id, |wt| wt.id.0 as u64)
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
