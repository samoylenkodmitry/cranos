use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::format_debug_err;

use super::super::state::GLOBAL_STATS;

pub(super) struct DeniedVectorResults {
    pub(super) readback_denied: bool,
    pub(super) laundering_copy_denied: bool,
    pub(super) compute_exfil_denied: bool,
    pub(super) query_denied: bool,
}

pub(super) struct BackdropProbeRefs<'a> {
    pub(super) device: &'a wgpu::Device,
    pub(super) queue: &'a wgpu::Queue,
    pub(super) ping_tex: &'a wgpu::Texture,
    pub(super) pong_view: &'a wgpu::TextureView,
    pub(super) bg_ping: &'a wgpu::BindGroup,
    pub(super) pipe1: &'a wgpu::RenderPipeline,
}

fn verify_readback_denied(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    ping_tex: &wgpu::Texture,
) -> Result<bool, String> {
    // Denied vector 1: direct CPU readback via copy_texture_to_buffer must fail closed.
    let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bd-readback-attempt"),
        size: 32 * 32 * 4,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let rb_denied_before = GLOBAL_STATS
        .backdrop_readback_denied
        .load(Ordering::Relaxed);
    let mut enc_rb = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    enc_rb.copy_texture_to_buffer(
        ping_tex.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback_buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(32 * 4),
                rows_per_image: Some(32),
            },
        },
        wgpu::Extent3d {
            width: 32,
            height: 32,
            depth_or_array_layers: 1,
        },
    );
    let _ = queue.submit([enc_rb.finish()]);
    let slice = readback_buf.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    let view_bytes = slice
        .get_mapped_range()
        .map_err(|e| format_debug_err("map: ", &e))?;
    let all_zero = view_bytes.iter().all(|&b| b == 0);
    drop(view_bytes);
    readback_buf.unmap();
    Ok(all_zero
        && GLOBAL_STATS
            .backdrop_readback_denied
            .load(Ordering::Relaxed)
            > rb_denied_before)
}

fn verify_laundering_copy_denied(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    ping_tex: &wgpu::Texture,
    plain_tex: &wgpu::Texture,
) -> bool {
    // Denied vector 2: laundering copy_texture_to_texture into an ordinary texture must fail closed.
    let launder_before = GLOBAL_STATS
        .backdrop_readback_denied
        .load(Ordering::Relaxed);
    let mut enc_l = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    enc_l.copy_texture_to_texture(
        ping_tex.as_image_copy(),
        plain_tex.as_image_copy(),
        wgpu::Extent3d {
            width: 32,
            height: 32,
            depth_or_array_layers: 1,
        },
    );
    let _ = queue.submit([enc_l.finish()]);
    GLOBAL_STATS
        .backdrop_readback_denied
        .load(Ordering::Relaxed)
        > launder_before
}

fn verify_compute_exfil_denied(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    bg_ping: &wgpu::BindGroup,
) -> bool {
    // Denied vector 3: compute pass binding a scoped backdrop texture must drop dispatches.
    let comp_before = GLOBAL_STATS.compute_dispatches.load(Ordering::Relaxed);
    let comp_den_before = GLOBAL_STATS
        .backdrop_readback_denied
        .load(Ordering::Relaxed);
    let mut enc_c = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut cp = enc_c.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        cp.set_bind_group(0, bg_ping, &[]);
        cp.dispatch_workgroups(1, 1, 1);
    }
    let _ = queue.submit([enc_c.finish()]);
    GLOBAL_STATS.compute_dispatches.load(Ordering::Relaxed) == comp_before
        && GLOBAL_STATS
            .backdrop_readback_denied
            .load(Ordering::Relaxed)
            > comp_den_before
}

fn verify_query_denied(refs: &BackdropProbeRefs<'_>, plain_view: &wgpu::TextureView) -> bool {
    // Denied vector 4: timestamp & occlusion queries on passes touching scoped backdrop textures.
    let qset_ts = refs.device.create_query_set(&wgpu::QuerySetDescriptor {
        label: Some("bd-ts-query"),
        ty: wgpu::QueryType::Timestamp,
        count: 2,
    });
    let qset_occ = refs.device.create_query_set(&wgpu::QuerySetDescriptor {
        label: Some("bd-occ-query"),
        ty: wgpu::QueryType::Occlusion,
        count: 1,
    });
    let q_den_before = GLOBAL_STATS.backdrop_query_denied.load(Ordering::Relaxed);
    let rp_q_before = GLOBAL_STATS.render_passes.load(Ordering::Relaxed);
    let mut enc_q = refs
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut p = enc_q.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("bd-query-target"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: refs.pong_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: Some(wgpu::RenderPassTimestampWrites {
                query_set: &qset_ts,
                beginning_of_pass_write_index: Some(0),
                end_of_pass_write_index: Some(1),
            }),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        p.set_pipeline(refs.pipe1);
        p.draw(0..3, 0..1);
    }
    {
        let mut p = enc_q.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("bd-query-sampled"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: plain_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: Some(&qset_occ),
            multiview_mask: None,
        });
        p.set_pipeline(refs.pipe1);
        p.set_bind_group(0, refs.bg_ping, &[]);
        p.draw(0..3, 0..1);
    }
    let _ = refs.queue.submit([enc_q.finish()]);
    GLOBAL_STATS.render_passes.load(Ordering::Relaxed) == rp_q_before
        && GLOBAL_STATS.backdrop_query_denied.load(Ordering::Relaxed) >= q_den_before + 2
}

pub(super) fn run_denied_vector_checks(
    refs: &BackdropProbeRefs<'_>,
) -> Result<DeniedVectorResults, String> {
    let readback_denied = verify_readback_denied(refs.device, refs.queue, refs.ping_tex)?;
    let plain_tex = refs.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("bd-launder-target"),
        size: wgpu::Extent3d {
            width: 32,
            height: 32,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let laundering_copy_denied =
        verify_laundering_copy_denied(refs.device, refs.queue, refs.ping_tex, &plain_tex);
    let compute_exfil_denied = verify_compute_exfil_denied(refs.device, refs.queue, refs.bg_ping);
    let plain_view = plain_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let query_denied = verify_query_denied(refs, &plain_view);

    Ok(DeniedVectorResults {
        readback_denied,
        laundering_copy_denied,
        compute_exfil_denied,
        query_denied,
    })
}
