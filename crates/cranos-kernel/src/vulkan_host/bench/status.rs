use alloc::string::String;
use core::sync::atomic::Ordering;

use crate::nvgpu_exec;
use crate::nvgpu_ui;
use crate::vram_arbiter;
use cranos_runtime::vr_livewin_gpucomp_hotpath::{
    VulkanStatusSnapshot, write_vulkan_status_json_into,
};

use super::super::state::{
    LAST_COMPUTE_US, LAST_DMA_US, LAST_PRESENT_US, LAST_RENDER_US, LAST_VENUS_US,
    TOTAL_COMPUTE_DISPATCHES, TOTAL_DMA_COPIES, TOTAL_RENDER_PASSES, TOTAL_SUBMITS,
    TOTAL_VENUS_CMDS, TOTAL_ZERO_COPY_PRESENTS, VULKAN_SLAB, gpu_leased_to_vm,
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
