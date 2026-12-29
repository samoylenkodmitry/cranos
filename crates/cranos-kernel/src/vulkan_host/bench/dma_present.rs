use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use crate::nvgpu_ui;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::format_debug_err;
use cranos_runtime::vulkan::{
    CommandBuffer, DisplayRect, RecordedCmd, SurfaceSlotTable, SwapchainSurfaceTarget,
    VK_BUFFER_USAGE_TRANSFER_DST, VK_BUFFER_USAGE_TRANSFER_SRC, VkBuffer, VkDeviceMemory, VkFence,
    VkFormat, VkSemaphore, VkSwapchain,
};

use super::super::state::{LAST_DMA_US, LAST_PRESENT_US, NativeVulkanDevice};
use super::gfx_compute::{BENCH_H, BENCH_W, CENTER_OFF};

pub(super) struct DmaStageOutcome {
    pub(super) src_buf: VkBuffer,
    pub(super) dst_buf: VkBuffer,
    pub(super) src_mem: VkDeviceMemory,
    pub(super) dst_mem: VkDeviceMemory,
    pub(super) dma_1mib_us: u64,
    pub(super) dma_ok: bool,
}

pub(super) struct PresentCompositeInput<'a> {
    pub(super) swapchain: VkSwapchain,
    pub(super) sc_idx0: u32,
    pub(super) sc_idx1: u32,
    pub(super) rt_bytes: u64,
    pub(super) corner_px: [u8; 4],
    pub(super) rt_readback: &'a [u8],
    pub(super) present_to_screen: bool,
}

pub(super) struct PresentCompositeOutcome {
    pub(super) present_us: u64,
    pub(super) present_seq: u64,
    pub(super) present_ok: bool,
    pub(super) comp_passes: usize,
    pub(super) composite_ok: bool,
    pub(super) stereo_ok: bool,
}

pub(super) fn run_dma_stage(
    dev: &mut NativeVulkanDevice,
    timeline: VkSemaphore,
    fence: VkFence,
) -> Result<DmaStageOutcome, String> {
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

    Ok(DmaStageOutcome {
        src_buf,
        dst_buf,
        src_mem,
        dst_mem,
        dma_1mib_us,
        dma_ok,
    })
}

pub(super) fn run_present_composite_stereo_stage(
    dev: &mut NativeVulkanDevice,
    input: &PresentCompositeInput<'_>,
    comp_readback: &mut Vec<u8>,
) -> Result<PresentCompositeOutcome, String> {
    // ---- 4. Zero-Copy Swapchain VRAM-to-PDISP Direct Scanout & Generation-Guarded Composite ----
    let (present_us, present_seq, present_ok) = if input.present_to_screen {
        let p1 = dev.queue_present_swapchain(input.swapchain, input.sc_idx0, 64, 64, false)?;
        let (gw, gh) = nvgpu_ui::gop_geometry().map_or((1920, 1080), |(w, h, _, _)| (w, h));
        let mut p_slots = SurfaceSlotTable::new();
        let p_bind = p_slots.open_slot(1, SwapchainSurfaceTarget::direct(336, 64, gw, gh));
        let p2 = dev.present_swapchain_to_surface(
            input.swapchain,
            input.sc_idx1,
            p_bind,
            &p_slots,
            false,
        )?;
        p_slots.close_slot(1);
        let closed_rejected = dev
            .present_swapchain_to_surface(input.swapchain, input.sc_idx1, p_bind, &p_slots, false)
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
    let comp_dst_mem = dev.alloc_vram(input.rt_bytes, 4096)?;
    let comp_dst_va = dev.state.memories.get(&comp_dst_mem).unwrap().gpu_va;
    comp_readback.resize(input.rt_bytes as usize, 0);
    comp_readback.fill(0xAA);
    dev.upload_memory(comp_dst_mem, 0, comp_readback)?;
    let mut comp_slots = SurfaceSlotTable::new();
    let comp_bind = comp_slots.open_slot(
        2,
        SwapchainSurfaceTarget::direct(0, 0, BENCH_W, BENCH_H).with_occluders(vec![DisplayRect {
            x: 0,
            y: 100,
            width: BENCH_W,
            height: 56,
        }]),
    );
    let comp_passes = dev.composite_swapchain_to_vram(
        input.swapchain,
        input.sc_idx0,
        comp_dst_va,
        BENCH_W,
        comp_bind,
        &comp_slots,
    )?;
    dev.download_memory(comp_dst_mem, 0, comp_readback)?;
    let _ = dev.free_vram(comp_dst_mem);
    let below_off = (200 * BENCH_W + (BENCH_W / 2)) as usize * 4;
    let composite_ok = comp_passes == 2
        && comp_readback[0..4] == input.corner_px
        && comp_readback[CENTER_OFF..CENTER_OFF + 4] == [0xAA, 0xAA, 0xAA, 0xAA]
        && comp_readback[below_off..below_off + 4] == input.rt_readback[below_off..below_off + 4];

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

    Ok(PresentCompositeOutcome {
        present_us,
        present_seq,
        present_ok,
        comp_passes,
        composite_ok,
        stereo_ok,
    })
}
