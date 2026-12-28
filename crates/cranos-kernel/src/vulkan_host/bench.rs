use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use crate::cpu;
use crate::nvgpu_3d::fnv1a64;
use crate::nvgpu_3d_shaders;
use crate::nvgpu_exec;
use crate::nvgpu_ui;
use crate::nvgpu_ui_kernels;
use crate::vram_arbiter;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::format_debug_err;
use cranos_runtime::live_surface_batch::{decode_hex_into, write_hex_lower};
use cranos_runtime::vr_livewin_gpucomp_hotpath::{
    VulkanSelfTestSnapshot, VulkanStatusSnapshot, write_venus_exec_json_prefix_into,
    write_vulkan_selftest_json_into, write_vulkan_status_json_into,
};
use cranos_runtime::vulkan::{
    CommandBuffer, DisplayRect, RecordedCmd, SurfaceSlotTable, SwapchainSurfaceTarget,
    VK_API_VERSION_1_2, VK_BUFFER_USAGE_INDEX_BUFFER, VK_BUFFER_USAGE_TRANSFER_DST,
    VK_BUFFER_USAGE_TRANSFER_SRC, VK_BUFFER_USAGE_UNIFORM_BUFFER, VK_BUFFER_USAGE_VERTEX_BUFFER,
    VN_CMD_FLAG_GENERATE_REPLY, VenusCommand, VenusSession, VkAttachmentLoadOp, VkFormat,
    VkPipelineBindPoint, VkResult, decode_venus_replies, encode_venus_command,
};

use super::state::{
    BENCH_BUSY, LAST_COMPUTE_US, LAST_DMA_US, LAST_PRESENT_US, LAST_RENDER_US, LAST_VENUS_US,
    NativeVulkanDevice, TOTAL_COMPUTE_DISPATCHES, TOTAL_DMA_COPIES, TOTAL_RENDER_PASSES,
    TOTAL_SUBMITS, TOTAL_VENUS_CMDS, TOTAL_ZERO_COPY_PRESENTS, VULKAN_SLAB, ensure_turing_ready,
    gpu_leased_to_vm,
};

pub fn status_json() -> String {
    let gop = nvgpu_ui::gop_geometry();
    let head = nvgpu_ui::raster_head_pos();
    let slab_mib = VULKAN_SLAB.lock().map_or(0, |s| s.size >> 20);
    let mut out = String::with_capacity(384);
    write_vulkan_status_json_into(
        &mut out,
        &VulkanStatusSnapshot {
            ready: nvgpu_exec::is_compute_ready() && nvgpu_ui::is_ready(),
            gpu_service_active: gpu_leased_to_vm(),
            vram_mode: vram_arbiter::mode().as_str(),
            slab_mib,
            gop_dims: gop.map(|(w, h, _, _)| (w, h)),
            pdisp_vline: head.map_or(0, |p| p.vline),
            total_submits: TOTAL_SUBMITS.load(Ordering::Relaxed),
            total_render_passes: TOTAL_RENDER_PASSES.load(Ordering::Relaxed),
            total_compute_dispatches: TOTAL_COMPUTE_DISPATCHES.load(Ordering::Relaxed),
            total_dma_copies: TOTAL_DMA_COPIES.load(Ordering::Relaxed),
            total_zero_copy_presents: TOTAL_ZERO_COPY_PRESENTS.load(Ordering::Relaxed),
            total_venus_cmds: TOTAL_VENUS_CMDS.load(Ordering::Relaxed),
            last_render_us: LAST_RENDER_US.load(Ordering::Relaxed),
            last_compute_us: LAST_COMPUTE_US.load(Ordering::Relaxed),
            last_dma_us: LAST_DMA_US.load(Ordering::Relaxed),
            last_present_us: LAST_PRESENT_US.load(Ordering::Relaxed),
            last_venus_us: LAST_VENUS_US.load(Ordering::Relaxed),
        },
    );
    out
}

/// Runs a full bare-metal CranOS Vulkan 1.2 hardware proof on the live RTX 2070 (`TU106M`)
/// with ZERO Linux VMs:
/// 1. `TURING_A (0xC597)` 256×256 3D Graphics Render Pass (vertex buffer + UBO + shaders)
/// 2. `TURING_COMPUTE_A (0xC5C0)` 256×256 Compute Pipeline (`ui_aurora_1080p` SASS)
/// 3. `TURING_DMA_COPY_A (0xC5B5)` 1 MiB VRAM-to-VRAM `vkCmdCopyBuffer` + byte-exact check
/// 4. Zero-copy VRAM-to-PDISP `vkQueuePresentKHR` straight to UEFI GOP scanout VRAM
/// 5. Native VirtIO-GPU Venus 13-command binary wire stream decode & execute roundtrip.
pub fn run_vulkan_hardware_bench(present_to_screen: bool) -> Result<String, String> {
    if BENCH_BUSY.swap(true, Ordering::AcqRel) {
        return Err(String::from("Vulkan hardware benchmark already running"));
    }
    struct BusyReset;
    impl Drop for BusyReset {
        fn drop(&mut self) {
            BENCH_BUSY.store(false, Ordering::Release);
        }
    }
    let _busy = BusyReset;

    let init_us = ensure_turing_ready()?;
    let mut dev = NativeVulkanDevice::create()?;
    let timeline = dev.state.create_semaphore(0);
    let fence = dev.state.create_fence(false);

    // ---- 1. Double-Buffered Swapchain + Indexed 3D Quad Render Pass (0xC597) ----
    const W: u32 = 256;
    const H: u32 = 256;
    let (swapchain, sc_pairs) = dev.create_swapchain_vram(W, H, VkFormat::R8G8B8A8Unorm, 2)?;
    let (sc_idx0, rt_img) = dev
        .state
        .acquire_next_image(swapchain)
        .map_err(|r| format_debug_err("acquire_next_image 0 failed: ", &r))?;
    let (sc_idx1, comp_img) = dev
        .state
        .acquire_next_image(swapchain)
        .map_err(|r| format_debug_err("acquire_next_image 1 failed: ", &r))?;
    let rt_mem = sc_pairs[sc_idx0 as usize].1;
    let comp_mem = sc_pairs[sc_idx1 as usize].1;
    let rt_bytes = dev.state.image_byte_size(rt_img).unwrap();
    let comp_bytes = dev.state.image_byte_size(comp_img).unwrap();
    let comp_va = dev.state.image_gpu_va(comp_img).unwrap().0;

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
        width: W,
        height: H,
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
    let center_off = ((H / 2) * W + (W / 2)) as usize * 4;
    let center_px = [
        rt_readback[center_off],
        rt_readback[center_off + 1],
        rt_readback[center_off + 2],
        rt_readback[center_off + 3],
    ];
    let rt_fnv = fnv1a64(&rt_readback);
    let gfx_ok = corner_px == [16, 24, 48, 255]
        && center_px != corner_px
        && center_px[3] == 255
        && (center_px[0] > 40 || center_px[1] > 40 || center_px[2] > 40);

    // ---- 2. Compute Pipeline into Swapchain Image 1 (256x256 on TURING_COMPUTE_A 0xC5C0) ----
    let is_bgrx = nvgpu_ui::gop_geometry().is_none_or(|(_, _, _, bgrx)| bgrx);
    let mut comp_params = [0u8; 28];
    comp_params[0..8].copy_from_slice(&comp_va.to_le_bytes());
    comp_params[8..12].copy_from_slice(&W.to_le_bytes());
    comp_params[12..16].copy_from_slice(&H.to_le_bytes());
    comp_params[16..20].copy_from_slice(&W.to_le_bytes());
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
        group_x: (W * H).div_ceil(256),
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
        && comp_readback[0..4] != comp_readback[center_off..center_off + 4];

    // ---- 3. 1 MiB VRAM-to-VRAM Transfer Queue (`vkCmdCopyBuffer` on 0xC5B5) ----
    const COPY_BYTES: usize = 1024 * 1024;
    let src_buf = dev
        .state
        .create_buffer(COPY_BYTES as u64, VK_BUFFER_USAGE_TRANSFER_SRC)
        .map_err(|r| format_debug_err("create_buffer src failed: ", &r))?;
    let dst_buf = dev
        .state
        .create_buffer(COPY_BYTES as u64, VK_BUFFER_USAGE_TRANSFER_DST)
        .map_err(|r| format_debug_err("create_buffer dst failed: ", &r))?;
    let src_mem = dev.alloc_vram(COPY_BYTES as u64, 4096)?;
    let dst_mem = dev.alloc_vram(COPY_BYTES as u64, 4096)?;
    dev.state
        .bind_buffer_memory(src_buf, src_mem, 0)
        .map_err(|r| format_debug_err("bind src failed: ", &r))?;
    dev.state
        .bind_buffer_memory(dst_buf, dst_mem, 0)
        .map_err(|r| format_debug_err("bind dst failed: ", &r))?;
    let mut pattern = vec![0u8; COPY_BYTES];
    for (i, b) in pattern.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(31) ^ (i >> 8)) & 0xFF) as u8;
    }
    dev.upload_memory(src_mem, 0, &pattern)?;

    let mut cb_copy = CommandBuffer::new();
    cb_copy.begin();
    let _ = cb_copy.push(RecordedCmd::CopyBuffer {
        src: src_buf,
        src_offset: 0,
        dst: dst_buf,
        dst_offset: 0,
        size: COPY_BYTES as u64,
    });
    let _ = cb_copy.end();

    let dma_1mib_us = dev.queue_submit(&cb_copy, Some((timeline, 3)), Some(fence))?;
    LAST_DMA_US.store(dma_1mib_us, Ordering::Relaxed);
    let mut copied = vec![0u8; COPY_BYTES];
    dev.download_memory(dst_mem, 0, &mut copied)?;
    let dma_ok = copied == pattern;

    // ---- 4. Zero-Copy Swapchain VRAM-to-PDISP Direct Scanout & Generation-Guarded Composite ----
    let (present_us, present_seq, present_ok) = if present_to_screen {
        let p1 = dev.queue_present_swapchain(swapchain, sc_idx0, 64, 64, false)?;
        let (gw, gh) = nvgpu_ui::gop_geometry().map_or((1920, 1080), |(w, h, _, _)| (w, h));
        let mut p_slots = SurfaceSlotTable::new();
        let p_bind = p_slots.open_slot(1, SwapchainSurfaceTarget::direct(336, 64, gw, gh));
        let p2 = dev.present_swapchain_to_surface(swapchain, sc_idx1, p_bind, &p_slots, false)?;
        p_slots.close_slot(1);
        let closed_rejected = dev
            .present_swapchain_to_surface(swapchain, sc_idx1, p_bind, &p_slots, false)
            .is_err();
        let us = p1.elapsed_us.saturating_add(p2.elapsed_us);
        LAST_PRESENT_US.store(us, Ordering::Relaxed);
        (
            us,
            p2.present_seq,
            !p1.skipped_busy && !p2.skipped_busy && closed_rejected,
        )
    } else {
        (0, 0, true)
    };

    // Exercise GPU multi-rect occluded composite (`composite_swapchain_to_vram`, stride in pixels)
    // and direct zero-copy stereo VR swapchain submission (`StereoSwapchain`), freeing both right
    // away to verify full VRAM reclamation.
    let comp_dst_mem = dev.alloc_vram(rt_bytes, 4096)?;
    let comp_dst_va = dev.state.memories.get(&comp_dst_mem).unwrap().gpu_va;
    comp_readback.resize(rt_bytes as usize, 0);
    comp_readback.fill(0xAA);
    dev.upload_memory(comp_dst_mem, 0, &comp_readback)?;
    let mut comp_slots = SurfaceSlotTable::new();
    let comp_bind = comp_slots.open_slot(
        2,
        SwapchainSurfaceTarget::direct(0, 0, W, H).with_occluders(vec![DisplayRect {
            x: 0,
            y: 100,
            width: W,
            height: 56,
        }]),
    );
    let comp_passes = dev.composite_swapchain_to_vram(
        swapchain,
        sc_idx0,
        comp_dst_va,
        W,
        comp_bind,
        &comp_slots,
    )?;
    dev.download_memory(comp_dst_mem, 0, &mut comp_readback)?;
    let _ = dev.free_vram(comp_dst_mem);
    let below_off = (200 * W + (W / 2)) as usize * 4;
    let composite_ok = comp_passes == 2
        && comp_readback[0..4] == corner_px
        && comp_readback[center_off..center_off + 4] == [0xAA, 0xAA, 0xAA, 0xAA]
        && comp_readback[below_off..below_off + 4] == rt_readback[below_off..below_off + 4];

    let (left_sc, left_pairs) = dev.create_swapchain_vram(64, 64, VkFormat::R8G8B8A8Unorm, 2)?;
    let (right_sc, right_pairs) = dev.create_swapchain_vram(64, 64, VkFormat::R8G8B8A8Unorm, 2)?;
    let mut stereo = dev.create_stereo_swapchain(left_sc, right_sc)?;
    let eye_pair = dev.acquire_stereo_pair(&mut stereo)?;
    let stereo_frame =
        dev.submit_stereo_pair(&mut stereo, eye_pair.left_index, eye_pair.right_index)?;
    let stereo_ok = stereo_frame.seq == 1
        && stereo_frame.left_va != stereo_frame.right_va
        && stereo_frame.pitch_bytes == 64 * 4;
    dev.destroy_swapchain_vram(left_sc, &left_pairs);
    dev.destroy_swapchain_vram(right_sc, &right_pairs);

    // ---- 5. Native Bare-Metal VirtIO-GPU Venus Wire Roundtrip (0 Linux VMs!) ----
    let mut venus_cs = Vec::with_capacity(256);
    for cmd in [
        VenusCommand::CreateInstance {
            instance_id: 1,
            api_version: VK_API_VERSION_1_2,
        },
        VenusCommand::EnumeratePhysicalDevices { instance_id: 1 },
        VenusCommand::GetPhysicalDeviceProperties { phys_dev_id: 1 },
        VenusCommand::GetPhysicalDeviceMemoryProperties { phys_dev_id: 1 },
        VenusCommand::CreateDevice {
            phys_dev_id: 1,
            device_id: 10,
        },
        VenusCommand::AllocateMemory {
            device_id: 10,
            memory_id: 20,
            size_bytes: 65536,
            memory_type_index: 0,
        },
        VenusCommand::CreateBuffer {
            device_id: 10,
            buffer_id: 30,
            size_bytes: 4096,
            usage: VK_BUFFER_USAGE_VERTEX_BUFFER,
        },
        VenusCommand::BindBufferMemory {
            device_id: 10,
            buffer_id: 30,
            memory_id: 20,
            offset: 0,
        },
        VenusCommand::CreateSemaphore {
            device_id: 10,
            semaphore_id: 40,
            initial_value: 0,
        },
        VenusCommand::CreateFence {
            device_id: 10,
            fence_id: 50,
            signaled: false,
        },
        VenusCommand::QueueSubmit {
            queue_id: 1,
            fence_id: 50,
            signal_semaphore_id: 40,
            signal_value: 7,
        },
        VenusCommand::WaitForFences {
            device_id: 10,
            fence_id: 50,
        },
        VenusCommand::DeviceWaitIdle { device_id: 10 },
    ] {
        encode_venus_command(&mut venus_cs, VN_CMD_FLAG_GENERATE_REPLY, cmd);
    }
    let t_v0 = cpu::now_nanos();
    let (venus_cmds, venus_reply_bytes) = dev.execute_venus_stream(&venus_cs)?;
    let venus_us = cpu::now_nanos().saturating_sub(t_v0) / 1000;
    LAST_VENUS_US.store(venus_us, Ordering::Relaxed);
    let venus_replies = decode_venus_replies(&venus_reply_bytes).map_err(String::from)?;
    let venus_all_success = venus_replies.len() == venus_cmds
        && venus_replies
            .iter()
            .all(|&(_, res, _)| res == VkResult::Success.as_i32());

    let sem_val = dev.state.semaphore_value(timeline).unwrap_or(0);
    let fence_sig = dev.state.fences.get(&fence).is_some_and(|f| f.signaled);

    let peak_slab_used_kib = dev.vram_used_bytes() >> 10;

    // Clean teardown of all bench handles and VRAM inside `dev`.
    let _ = dev.destroy_pipeline(gfx_pipe);
    let _ = dev.destroy_pipeline(comp_pipe);
    dev.destroy_swapchain_vram(swapchain, &sc_pairs);
    let _ = dev.state.destroy_descriptor_set(desc_set);
    let _ = dev.state.destroy_sampler(sampler);
    let _ = dev.state.destroy_semaphore(timeline);
    let _ = dev.state.destroy_fence(fence);
    let _ = dev.state.destroy_buffer(vb);
    let _ = dev.state.destroy_buffer(ib);
    let _ = dev.state.destroy_buffer(ubo);
    let _ = dev.state.destroy_buffer(src_buf);
    let _ = dev.state.destroy_buffer(dst_buf);
    let _ = dev.free_vram(vb_mem);
    let _ = dev.free_vram(ib_mem);
    let _ = dev.free_vram(ubo_mem);
    let _ = dev.free_vram(src_mem);
    let _ = dev.free_vram(dst_mem);
    let vram_reclaimed = dev.vram_used_bytes() == 0 && dev.state.live_object_count() == 0;

    let all_ok = gfx_ok
        && comp_ok
        && dma_ok
        && present_ok
        && composite_ok
        && stereo_ok
        && venus_all_success
        && vram_reclaimed
        && sem_val == 3
        && fence_sig;
    let dma_mbs = 1_000_000u64.checked_div(dma_1mib_us).unwrap_or(0);
    let head_vline = nvgpu_ui::raster_head_pos().map_or(0, |p| p.vline);

    let mut out = String::with_capacity(768);
    write_vulkan_selftest_json_into(
        &mut out,
        &VulkanSelfTestSnapshot {
            all_ok,
            device_name: &dev.props.device_name,
            vram_mode: vram_arbiter::mode().as_str(),
            init_us,
            composite_ok,
            composite_passes: comp_passes,
            stereo_ok,
            gfx_ok,
            render_3d_us,
            corner_px,
            center_px,
            rt_fnv,
            comp_ok,
            compute_us,
            comp_fnv,
            dma_ok,
            dma_1mib_us,
            dma_mbs,
            present_ok,
            present_us,
            present_seq,
            head_vline,
            venus_ok: venus_all_success,
            venus_cmds,
            venus_replies: venus_replies.len(),
            venus_us,
            sem_val,
            fence_sig,
            peak_slab_used_kib,
            vram_reclaimed,
        },
    );
    Ok(out)
}

/// Decodes a hex-encoded VirtIO-GPU Venus wire stream and executes it natively on bare-metal
/// CranOS Vulkan (`NativeVulkanDevice`) with zero Linux `gpu-service` VM.
pub fn execute_venus_hex(hex: &str) -> Result<String, String> {
    let mut bytes = Vec::with_capacity(hex.len() / 2);
    decode_hex_into(hex, 131_072, &mut bytes).map_err(String::from)?;
    let _ = ensure_turing_ready()?;
    let mut dev = NativeVulkanDevice::create()?;
    let mut session = VenusSession::new();
    let mut reply_bytes = core::mem::take(&mut dev.venus_replies_scratch);
    let t0 = cpu::now_nanos();
    let res = dev.execute_venus_session_stream_into(&mut session, &bytes, None, &mut reply_bytes);
    dev.teardown_venus_session(&mut session);
    let cmds = res?;
    let us = cpu::now_nanos().saturating_sub(t0) / 1000;
    let mut out = String::with_capacity(112 + reply_bytes.len().saturating_mul(2));
    write_venus_exec_json_prefix_into(&mut out, cmds, reply_bytes.len(), us);
    write_hex_lower(&mut out, &reply_bytes);
    out.push_str("\"}\n");
    Ok(out)
}

/// Returns live paravirtual Vulkan-over-`vsock` (`PVVK` v1) cooperative GPU sharing status.
pub fn pv_vsock_status_json() -> String {
    let mut out = String::with_capacity(288);
    let leased = gpu_leased_to_vm();
    let mode = vram_arbiter::mode().as_str();
    let ui_slice = vram_arbiter::vulkan_slab_bytes();
    let llm_active = !leased && !vram_arbiter::can_submit_ui_gpu();
    cranos_runtime::pv_vulkan_vsock::write_pv_vulkan_status_json_into(
        &mut out, mode, ui_slice, llm_active, leased,
    );
    out
}

/// Runs the in-kernel clean-room paravirtual Vulkan-over-`vsock` + shared-memory present ring +
/// `overlayfs`/`9p` post-init snapshot restore self-test without disturbing active display state.
pub fn run_pv_vsock_selftest_json() -> String {
    let leased = gpu_leased_to_vm();
    let ui_slice = vram_arbiter::vulkan_slab_bytes();
    let llm_active = !leased && !vram_arbiter::can_submit_ui_gpu();
    let report =
        cranos_runtime::pv_vulkan_vsock::run_pv_vulkan_vsock_selftest(ui_slice, 0, llm_active);
    let mut out = String::with_capacity(384);
    cranos_runtime::pv_vulkan_vsock::write_pv_vulkan_selftest_json_into(&mut out, &report);
    out
}
