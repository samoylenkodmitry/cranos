use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use crate::nvgpu_3d::fnv1a64;
use crate::nvgpu_3d_shaders;
use crate::nvgpu_ui;
use crate::nvgpu_ui_kernels;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::format_debug_err;
use cranos_runtime::vulkan::{
    CommandBuffer, RecordedCmd, VK_BUFFER_USAGE_INDEX_BUFFER, VK_BUFFER_USAGE_UNIFORM_BUFFER,
    VK_BUFFER_USAGE_VERTEX_BUFFER, VkAttachmentLoadOp, VkBuffer, VkDescriptorSet, VkDeviceMemory,
    VkImage, VkPipeline, VkPipelineBindPoint, VkSampler, VkSemaphore,
};

use super::super::state::{LAST_COMPUTE_US, LAST_RENDER_US, NativeVulkanDevice};

pub(super) const BENCH_W: u32 = 256;
pub(super) const BENCH_H: u32 = 256;
pub(super) const CENTER_OFF: usize = ((BENCH_H / 2) * BENCH_W + (BENCH_W / 2)) as usize * 4;

pub(super) struct GfxStageOutcome {
    pub(super) vb: VkBuffer,
    pub(super) vb_mem: VkDeviceMemory,
    pub(super) ib: VkBuffer,
    pub(super) ib_mem: VkDeviceMemory,
    pub(super) ubo: VkBuffer,
    pub(super) ubo_mem: VkDeviceMemory,
    pub(super) sampler: VkSampler,
    pub(super) desc_set: VkDescriptorSet,
    pub(super) gfx_pipe: VkPipeline,
    pub(super) render_3d_us: u64,
    pub(super) corner_px: [u8; 4],
    pub(super) center_px: [u8; 4],
    pub(super) rt_fnv: u64,
    pub(super) rt_readback: Vec<u8>,
    pub(super) gfx_ok: bool,
}

pub(super) struct ComputeStageOutcome {
    pub(super) comp_pipe: VkPipeline,
    pub(super) compute_us: u64,
    pub(super) comp_fnv: u64,
    pub(super) comp_readback: Vec<u8>,
    pub(super) comp_ok: bool,
}

pub(super) fn run_gfx_stage(
    dev: &mut NativeVulkanDevice,
    rt_img: VkImage,
    rt_mem: VkDeviceMemory,
    rt_bytes: u64,
    comp_img: VkImage,
    timeline: VkSemaphore,
) -> Result<GfxStageOutcome, String> {
    // 4-vertex indexed quad rendered via 6 u16 indices (`vkCmdBindIndexBuffer` + `vkCmdDrawIndexed`).
    let verts: [f32; 24] = [
        -1.0, -1.0, 1.0, 0.15, 0.2, 1.0, // v0 bottom-left red
        1.0, -1.0, 0.15, 1.0, 0.3, 1.0, // v1 bottom-right green
        1.0, 1.0, 0.2, 0.4, 1.0, 1.0, // v2 top-right blue
        -1.0, 1.0, 1.0, 0.85, 0.2, 1.0, // v3 top-left gold
    ];
    let mut vb_bytes = [0u8; 96];
    for (i, f) in verts.iter().enumerate() {
        vb_bytes[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
    }
    let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
    let mut ib_bytes = [0u8; 12];
    for (i, idx) in indices.iter().enumerate() {
        ib_bytes[i * 2..i * 2 + 2].copy_from_slice(&idx.to_le_bytes());
    }
    let vb = dev
        .state
        .create_buffer(vb_bytes.len() as u64, VK_BUFFER_USAGE_VERTEX_BUFFER)
        .map_err(|r| format_debug_err("create_buffer vb failed: ", &r))?;
    let vb_mem = dev.alloc_vram(256, 256)?;
    dev.state
        .bind_buffer_memory(vb, vb_mem, 0)
        .map_err(|r| format_debug_err("bind_buffer_memory vb failed: ", &r))?;
    dev.upload_memory(vb_mem, 0, &vb_bytes)?;

    let ib = dev
        .state
        .create_buffer(ib_bytes.len() as u64, VK_BUFFER_USAGE_INDEX_BUFFER)
        .map_err(|r| format_debug_err("create_buffer ib failed: ", &r))?;
    let ib_mem = dev.alloc_vram(256, 256)?;
    dev.state
        .bind_buffer_memory(ib, ib_mem, 0)
        .map_err(|r| format_debug_err("bind_buffer_memory ib failed: ", &r))?;
    dev.upload_memory(ib_mem, 0, &ib_bytes)?;

    let mut ubo_bytes = [0u8; 256];
    for (i, f) in [0.75f32, 0.75, 0.0, 0.0].iter().enumerate() {
        ubo_bytes[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
    }
    let ubo = dev
        .state
        .create_buffer(256, VK_BUFFER_USAGE_UNIFORM_BUFFER)
        .map_err(|r| format_debug_err("create_buffer ubo failed: ", &r))?;
    let ubo_mem = dev.alloc_vram(256, 256)?;
    dev.state
        .bind_buffer_memory(ubo, ubo_mem, 0)
        .map_err(|r| format_debug_err("bind_buffer_memory ubo failed: ", &r))?;
    dev.upload_memory(ubo_mem, 0, &ubo_bytes)?;

    let sampler = dev.state.create_sampler(true, true);
    let desc_set = dev
        .state
        .create_descriptor_set(Some((2, ubo, 0, 256)), Some((comp_img, sampler)));

    let gfx_pipe = dev.create_graphics_pipeline(
        &nvgpu_3d_shaders::VB_UBO_VS_HDR,
        nvgpu_3d_shaders::VB_UBO_VS_CODE,
        nvgpu_3d_shaders::VB_UBO_VS_NUM_GPRS,
        &nvgpu_3d_shaders::TRI_FS_HDR,
        nvgpu_3d_shaders::TRI_FS_CODE,
        nvgpu_3d_shaders::TRI_FS_NUM_GPRS,
        false,
    )?;

    let mut cb_gfx = CommandBuffer::new();
    cb_gfx.begin();
    let _ = cb_gfx.push(RecordedCmd::BeginRenderPass {
        color_image: rt_img,
        load_op: VkAttachmentLoadOp::Clear,
        clear_rgba: [16.0 / 255.0, 24.0 / 255.0, 48.0 / 255.0, 1.0],
        width: BENCH_W,
        height: BENCH_H,
        depth_image: None,
        clear_depth: None,
    });
    let _ = cb_gfx.push(RecordedCmd::BindPipeline {
        bind_point: VkPipelineBindPoint::Graphics,
        pipeline: gfx_pipe,
    });
    let _ = cb_gfx.push(RecordedCmd::BindVertexBuffer {
        binding: 0,
        buffer: vb,
        offset: 0,
        stride: 24,
    });
    let _ = cb_gfx.push(RecordedCmd::BindIndexBuffer {
        buffer: ib,
        offset: 0,
        is_u32: false,
    });
    let _ = cb_gfx.push(RecordedCmd::BindDescriptorSet {
        pixel_stage: false,
        descriptor_set: desc_set,
    });
    let _ = cb_gfx.push(RecordedCmd::DrawIndexed {
        index_count: 6,
        instance_count: 1,
        first_index: 0,
        vertex_offset: 0,
        first_instance: 0,
    });
    let _ = cb_gfx.push(RecordedCmd::EndRenderPass);
    let _ = cb_gfx.end();

    let render_3d_us = dev.queue_submit(&cb_gfx, Some((timeline, 1)), None)?;
    LAST_RENDER_US.store(render_3d_us, Ordering::Relaxed);

    let mut rt_readback = vec![0u8; rt_bytes as usize];
    dev.download_memory(rt_mem, 0, &mut rt_readback)?;
    let corner_px = [
        rt_readback[0],
        rt_readback[1],
        rt_readback[2],
        rt_readback[3],
    ];
    let center_px = [
        rt_readback[CENTER_OFF],
        rt_readback[CENTER_OFF + 1],
        rt_readback[CENTER_OFF + 2],
        rt_readback[CENTER_OFF + 3],
    ];
    let rt_fnv = fnv1a64(&rt_readback);
    let gfx_ok = corner_px == [16, 24, 48, 255]
        && center_px != corner_px
        && center_px[3] == 255
        && (center_px[0] > 40 || center_px[1] > 40 || center_px[2] > 40);

    Ok(GfxStageOutcome {
        vb,
        vb_mem,
        ib,
        ib_mem,
        ubo,
        ubo_mem,
        sampler,
        desc_set,
        gfx_pipe,
        render_3d_us,
        corner_px,
        center_px,
        rt_fnv,
        rt_readback,
        gfx_ok,
    })
}

pub(super) fn run_compute_stage(
    dev: &mut NativeVulkanDevice,
    comp_va: u64,
    comp_mem: VkDeviceMemory,
    comp_bytes: u64,
    timeline: VkSemaphore,
) -> Result<ComputeStageOutcome, String> {
    // ---- 2. Compute Pipeline into Swapchain Image 1 (256x256 on TURING_COMPUTE_A 0xC5C0) ----
    let is_bgrx = nvgpu_ui::gop_geometry().is_none_or(|(_, _, _, bgrx)| bgrx);
    let mut comp_params = [0u8; 28];
    comp_params[0..8].copy_from_slice(&comp_va.to_le_bytes());
    comp_params[8..12].copy_from_slice(&BENCH_W.to_le_bytes());
    comp_params[12..16].copy_from_slice(&BENCH_H.to_le_bytes());
    comp_params[16..20].copy_from_slice(&BENCH_W.to_le_bytes());
    comp_params[20..24].copy_from_slice(&42u32.to_le_bytes());
    comp_params[24..28].copy_from_slice(&u32::from(is_bgrx).to_le_bytes());
    let comp_pipe =
        dev.create_compute_pipeline(&nvgpu_ui_kernels::K_UI_AURORA_1080P, &comp_params, 256)?;

    let mut cb_comp = CommandBuffer::new();
    cb_comp.begin();
    let _ = cb_comp.push(RecordedCmd::BindPipeline {
        bind_point: VkPipelineBindPoint::Compute,
        pipeline: comp_pipe,
    });
    let _ = cb_comp.push(RecordedCmd::Dispatch {
        group_x: (BENCH_W * BENCH_H).div_ceil(256),
        group_y: 1,
        group_z: 1,
    });
    let _ = cb_comp.push(RecordedCmd::PipelineBarrier {
        src_stage_mask: 0x800,
        dst_stage_mask: 0x1000,
    });
    let _ = cb_comp.end();

    let compute_us = dev.queue_submit(&cb_comp, Some((timeline, 2)), None)?;
    LAST_COMPUTE_US.store(compute_us, Ordering::Relaxed);

    let mut comp_readback = vec![0u8; comp_bytes as usize];
    dev.download_memory(comp_mem, 0, &mut comp_readback)?;
    let comp_fnv = fnv1a64(&comp_readback);
    let comp_ok = comp_readback[0..4] != [0, 0, 0, 0]
        && comp_readback[0..4] != comp_readback[CENTER_OFF..CENTER_OFF + 4];

    Ok(ComputeStageOutcome {
        comp_pipe,
        compute_us,
        comp_fnv,
        comp_readback,
        comp_ok,
    })
}
