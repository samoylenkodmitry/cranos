use alloc::string::String;
use core::sync::atomic::Ordering;

use crate::nvgpu_ui;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::format_debug_err;
use cranos_runtime::vulkan::{
    BandPresentOutcome, SurfaceBinding, SurfaceSlotTable, VkResult, VkSwapchain,
    execute_direct_dma_bands, plan_composite_rects_into, plan_present_subrects_into,
};

use super::super::state::{NativeVulkanDevice, TOTAL_ZERO_COPY_PRESENTS};

impl NativeVulkanDevice {
    /// Presents one acquired swapchain image directly from VRAM to PDISP GOP scanout (`0` CPU copy).
    pub fn queue_present_swapchain(
        &mut self,
        swapchain: VkSwapchain,
        image_index: u32,
        dst_x: u32,
        dst_y: u32,
        pace_vsync: bool,
    ) -> Result<nvgpu_ui::PresentStats, String> {
        let img = self
            .state
            .record_swapchain_present(swapchain, image_index)
            .map_err(|r| format_debug_err("swapchain present failed: ", &r))?;
        self.queue_present_khr(img, dst_x, dst_y, pace_vsync)
    }

    /// Presents one acquired swapchain image across all unoccluded visible sub-rectangles of a
    /// generation-bound compositor surface slot straight from VRAM to PDISP GOP scanout (`0` CPU
    /// bytes copied). Rejects closed windows or reused slots without painting.
    pub fn present_swapchain_to_surface(
        &mut self,
        swapchain: VkSwapchain,
        image_index: u32,
        binding: SurfaceBinding,
        slots: &SurfaceSlotTable,
        pace_vsync: bool,
    ) -> Result<nvgpu_ui::PresentStats, String> {
        let target = slots
            .resolve(binding)
            .ok_or_else(|| String::from("surface lost or generation mismatch"))?;
        let img = self
            .state
            .swapchains
            .get(&swapchain)
            .ok_or_else(|| String::from("invalid swapchain"))?
            .images
            .get(image_index as usize)
            .copied()
            .ok_or_else(|| String::from("swapchain image index out of range"))?;
        let (src_va, desc) = self
            .state
            .image_gpu_va(img)
            .ok_or_else(|| String::from("unbound swapchain VkImage"))?;
        let mut calls = core::mem::take(&mut self.present_calls_scratch);
        let res = (|| -> Result<nvgpu_ui::PresentStats, String> {
            plan_present_subrects_into(src_va, desc, target, &mut calls)
                .map_err(|r| format_debug_err("plan_present_subrects failed: ", &r))?;
            let cur_seq = TOTAL_ZERO_COPY_PRESENTS.load(Ordering::Acquire);
            if calls.is_empty() {
                let _ = self
                    .state
                    .record_swapchain_present(swapchain, image_index)
                    .map_err(|r| format_debug_err("swapchain present failed: ", &r))?;
                self.state.total_presents = self.state.total_presents.saturating_add(1);
                return Ok(nvgpu_ui::PresentStats {
                    elapsed_us: 0,
                    skipped_busy: false,
                    present_seq: cur_seq,
                });
            }
            let mut last_err: Option<String> = None;
            let band_res = execute_direct_dma_bands(&calls, pace_vsync, cur_seq, |call, pace| {
                match nvgpu_ui::present_vram_subrect(
                    call.src_va,
                    call.src_stride_bytes,
                    call.src_x,
                    call.src_y,
                    call.dst_x,
                    call.dst_y,
                    call.width,
                    call.height,
                    pace,
                ) {
                    Ok(s) => Ok(BandPresentOutcome {
                        elapsed_us: s.elapsed_us,
                        skipped_busy: s.skipped_busy,
                        present_seq: s.present_seq,
                    }),
                    Err(e) => {
                        last_err = Some(e);
                        Err(VkResult::ErrorDeviceLost)
                    }
                }
            });
            match band_res {
                Ok(stats) => {
                    let _ = self
                        .state
                        .record_swapchain_present(swapchain, image_index)
                        .map_err(|r| format_debug_err("swapchain present failed: ", &r))?;
                    self.state.total_presents = self.state.total_presents.saturating_add(1);
                    TOTAL_ZERO_COPY_PRESENTS.fetch_add(1, Ordering::Relaxed);
                    Ok(nvgpu_ui::PresentStats {
                        elapsed_us: stats.elapsed_us,
                        skipped_busy: false,
                        present_seq: stats.present_seq,
                    })
                }
                Err((VkResult::NotReady, partial)) => Ok(nvgpu_ui::PresentStats {
                    elapsed_us: partial.elapsed_us,
                    skipped_busy: true,
                    present_seq: partial.present_seq,
                }),
                Err((r, _)) => {
                    Err(last_err.unwrap_or_else(|| format_debug_err("present failed: ", &r)))
                }
            }
        })();
        calls.clear();
        if calls.capacity() <= 128 {
            self.present_calls_scratch = calls;
        }
        res
    }

    /// Composites an acquired swapchain image across all unoccluded visible sub-rectangles of a
    /// generation-bound compositor surface slot into a target `DEVICE_LOCAL` desktop VRAM surface
    /// via `sm_75` `ui_composite_rect` (stride in **pixels**, `0` CPU bytes copied).
    pub fn composite_swapchain_to_vram(
        &mut self,
        swapchain: VkSwapchain,
        image_index: u32,
        dst_va: u64,
        dst_pitch_px: u32,
        binding: SurfaceBinding,
        slots: &SurfaceSlotTable,
    ) -> Result<usize, String> {
        let target = slots
            .resolve(binding)
            .ok_or_else(|| String::from("surface lost or generation mismatch"))?;
        let img = self
            .state
            .swapchains
            .get(&swapchain)
            .ok_or_else(|| String::from("invalid swapchain"))?
            .images
            .get(image_index as usize)
            .copied()
            .ok_or_else(|| String::from("swapchain image index out of range"))?;
        let (src_va, desc) = self
            .state
            .image_gpu_va(img)
            .ok_or_else(|| String::from("unbound swapchain VkImage"))?;
        let mut calls = core::mem::take(&mut self.composite_calls_scratch);
        let res = (|| -> Result<usize, String> {
            plan_composite_rects_into(src_va, desc, target, &mut calls)
                .map_err(|r| format_debug_err("plan_composite_rects failed: ", &r))?;
            for call in &calls {
                nvgpu_ui::composite_vram_rect(
                    dst_va,
                    dst_pitch_px,
                    call.src_va,
                    call.src_pitch_px,
                    call.dst_x,
                    call.dst_y,
                    call.src_x,
                    call.src_y,
                    call.width,
                    call.height,
                    call.blend,
                    call.swap_rb,
                    call.straight_alpha,
                    call.opacity,
                )?;
            }
            let _ = self
                .state
                .record_swapchain_present(swapchain, image_index)
                .map_err(|r| format_debug_err("swapchain present failed: ", &r))?;
            self.state.total_presents = self.state.total_presents.saturating_add(1);
            if !calls.is_empty() {
                TOTAL_ZERO_COPY_PRESENTS.fetch_add(1, Ordering::Relaxed);
            }
            Ok(calls.len())
        })();
        calls.clear();
        if calls.capacity() <= 128 {
            self.composite_calls_scratch = calls;
        }
        res
    }
}
