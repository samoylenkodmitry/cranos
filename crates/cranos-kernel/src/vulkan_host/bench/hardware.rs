use alloc::string::String;
use core::sync::atomic::Ordering;

use crate::nvgpu_ui;
use crate::vram_arbiter;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::format_debug_err;
use cranos_runtime::vr_livewin_gpucomp_hotpath::{
    VulkanSelfTestSnapshot, write_vulkan_selftest_json_into,
};
use cranos_runtime::vulkan::VkFormat;

use super::super::state::{BENCH_BUSY, NativeVulkanDevice, ensure_turing_ready};
use super::dma_present::{
    PresentCompositeInput, run_dma_stage, run_present_composite_stereo_stage,
};
use super::gfx_compute::{BENCH_H, BENCH_W, run_compute_stage, run_gfx_stage};
use super::venus_probe::run_venus_roundtrip;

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
    let (swapchain, sc_pairs) =
        dev.create_swapchain_vram(BENCH_W, BENCH_H, VkFormat::R8G8B8A8Unorm, 2)?;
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

    let gfx = run_gfx_stage(&mut dev, rt_img, rt_mem, rt_bytes, comp_img, timeline)?;
    let mut comp = run_compute_stage(&mut dev, comp_va, comp_mem, comp_bytes, timeline)?;
    let dma = run_dma_stage(&mut dev, timeline, fence)?;
    let pres = run_present_composite_stereo_stage(
        &mut dev,
        &PresentCompositeInput {
            swapchain,
            sc_idx0,
            sc_idx1,
            rt_bytes,
            corner_px: gfx.corner_px,
            rt_readback: &gfx.rt_readback,
            present_to_screen,
        },
        &mut comp.comp_readback,
    )?;
    let venus = run_venus_roundtrip(&mut dev)?;

    let sem_val = dev.state.semaphore_value(timeline).unwrap_or(0);
    let fence_sig = dev.state.fences.get(&fence).is_some_and(|f| f.signaled);

    let peak_slab_used_kib = dev.vram_used_bytes() >> 10;

    // Clean teardown of all bench handles and VRAM inside `dev`.
    let _ = dev.destroy_pipeline(gfx.gfx_pipe);
    let _ = dev.destroy_pipeline(comp.comp_pipe);
    dev.destroy_swapchain_vram(swapchain, &sc_pairs);
    let _ = dev.state.destroy_descriptor_set(gfx.desc_set);
    let _ = dev.state.destroy_sampler(gfx.sampler);
    let _ = dev.state.destroy_semaphore(timeline);
    let _ = dev.state.destroy_fence(fence);
    let _ = dev.state.destroy_buffer(gfx.vb);
    let _ = dev.state.destroy_buffer(gfx.ib);
    let _ = dev.state.destroy_buffer(gfx.ubo);
    let _ = dev.state.destroy_buffer(dma.src_buf);
    let _ = dev.state.destroy_buffer(dma.dst_buf);
    let _ = dev.free_vram(gfx.vb_mem);
    let _ = dev.free_vram(gfx.ib_mem);
    let _ = dev.free_vram(gfx.ubo_mem);
    let _ = dev.free_vram(dma.src_mem);
    let _ = dev.free_vram(dma.dst_mem);
    let vram_reclaimed = dev.vram_used_bytes() == 0 && dev.state.live_object_count() == 0;

    let all_ok = gfx.gfx_ok
        && comp.comp_ok
        && dma.dma_ok
        && pres.present_ok
        && pres.composite_ok
        && pres.stereo_ok
        && venus.venus_all_success
        && vram_reclaimed
        && sem_val == 3
        && fence_sig;
    let dma_mbs = 1_000_000u64.checked_div(dma.dma_1mib_us).unwrap_or(0);
    let head_vline = nvgpu_ui::raster_head_pos().map_or(0, |p| p.vline);

    let mut out = String::with_capacity(768);
    write_vulkan_selftest_json_into(
        &mut out,
        &VulkanSelfTestSnapshot {
            all_ok,
            device_name: &dev.props.device_name,
            vram_mode: vram_arbiter::mode().as_str(),
            init_us,
            composite_ok: pres.composite_ok,
            composite_passes: pres.comp_passes,
            stereo_ok: pres.stereo_ok,
            gfx_ok: gfx.gfx_ok,
            render_3d_us: gfx.render_3d_us,
            corner_px: gfx.corner_px,
            center_px: gfx.center_px,
            rt_fnv: gfx.rt_fnv,
            comp_ok: comp.comp_ok,
            compute_us: comp.compute_us,
            comp_fnv: comp.comp_fnv,
            dma_ok: dma.dma_ok,
            dma_1mib_us: dma.dma_1mib_us,
            dma_mbs,
            present_ok: pres.present_ok,
            present_us: pres.present_us,
            present_seq: pres.present_seq,
            head_vline,
            venus_ok: venus.venus_all_success,
            venus_cmds: venus.venus_cmds,
            venus_replies: venus.venus_replies_len,
            venus_us: venus.venus_us,
            sem_val,
            fence_sig,
            peak_slab_used_kib,
            vram_reclaimed,
        },
    );
    Ok(out)
}
