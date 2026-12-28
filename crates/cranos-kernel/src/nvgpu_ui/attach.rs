use alloc::string::String;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{Ordering, fence};

use cranos_runtime::kernel_comp_fb_nvgpu_vr_hotpath::{
    write_ui_attach_msg_into, write_ui_avx2_fallback_into, write_ui_corner_xor_err_into,
    write_ui_gop_range_err_into, write_ui_readback_mismatch_err_into,
};

use crate::fb;
use crate::kprintln;
use crate::nvgpu;
use crate::nvgpu_exec;

use super::state::{READBACK_BUF, UI_GPU, UI_GPU_READY, UiGpuState};
use super::vsync::probe_active_head;

/// Attaches the RTX 2070 UI DMA presenter to the live UEFI GOP framebuffer after `init_gsp()`.
/// Runs a non-destructive 4-scanline + 1-corner-pixel XOR readback test before enabling DMA.
pub fn attach() -> String {
    detach();
    if !fb::bar1_writes_allowed() {
        return String::from("bar1-suspended");
    }
    let Some(info) = fb::live_fb_info() else {
        return String::from("no-live-fb");
    };
    let Some(bar1_base) = nvgpu::gpu_bar1_phys() else {
        return String::from("no-bar1");
    };
    let fb_bytes = (info.stride as u64)
        .saturating_mul(info.height as u64)
        .saturating_mul(4);
    let shadow_bytes = (info.shadow_len_px as u64).saturating_mul(4);
    if fb_bytes == 0 || shadow_bytes == 0 || info.width == 0 || info.height == 0 {
        return String::from("empty-fb");
    }
    let Some(vram_off) = info.bar1_ptr.checked_sub(bar1_base) else {
        kprintln!(
            "[nvgpu-ui] GOP {:#x} outside BAR1 {:#x}; keeping AVX2 WC",
            info.bar1_ptr,
            bar1_base
        );
        return String::from("off-bar1(avx2)");
    };
    let res = nvgpu_exec::with_compute(|st| {
        let layout = st.vram_layout();
        if !layout.covers_fixed_ui_range(vram_off, fb_bytes) {
            let mut err = String::with_capacity(80);
            write_ui_gop_range_err_into(&mut err, vram_off, fb_bytes, layout.pt_vram_base);
            return Err(err);
        }
        let gop_va = st.map_vram_fixed(vram_off, fb_bytes, true)?;
        // Map the transient per-frame scratch `[gop_scratch_base .. gop_scratch_end)` strictly
        // disjoint from persistent UI textures in `[ui_pool_base .. ui_pool_end)`.
        let scratch_phys = layout.gop_scratch_base;
        let scratch_bytes = layout.gop_scratch_bytes();
        let scratch_va = if scratch_bytes > 0 {
            st.map_vram_fixed(scratch_phys, scratch_bytes, false)?
        } else {
            0
        };
        let ui_pool_phys = layout.ui_pool_base;
        let ui_pool_bytes = layout.ui_pool_bytes();
        let ui_pool_va = if ui_pool_bytes > 0 {
            st.map_vram_fixed(ui_pool_phys, ui_pool_bytes, false)?
        } else {
            0
        };
        let sh_page = info.shadow_ptr & !0xFFFu64;
        let sh_off = info.shadow_ptr & 0xFFFu64;
        let sh_map_va = st.map_sysmem_existing_ro(sh_page, sh_off + shadow_bytes)?;
        let shadow_va = sh_map_va + sh_off;
        st.flush_tlb();

        // 1. Verify 4 corner/mid pixels via GPU DMA readback match live BAR1 framebuffer.
        let sample_coords = [
            (0u32, 0u32),
            (info.width / 2, info.height / 4),
            (info.width / 3, info.height / 2),
            (info.width - 1, info.height - 1),
        ];
        for (sx, sy) in sample_coords {
            let px_idx = (sy as u64) * (info.stride as u64) + (sx as u64);
            let bar1_px =
                unsafe { read_volatile((info.bar1_ptr as *const u32).add(px_idx as usize)) };
            let mut buf = [0u8; 4];
            st.download_bytes_from_vram(gop_va + px_idx * 4, &mut buf)?;
            let gpu_px = u32::from_le_bytes(buf);
            if gpu_px != bar1_px {
                let mut err = String::with_capacity(72);
                write_ui_readback_mismatch_err_into(&mut err, sx, sy, bar1_px, gpu_px);
                return Err(err);
            }
        }

        // 2. Non-destructive 1-pixel XOR proof on bottom-right corner pixel (~10 us, restored immediately).
        let last_idx =
            ((info.height - 1) as u64) * (info.stride as u64) + ((info.width - 1) as u64);
        let corner_ptr = unsafe { (info.bar1_ptr as *mut u32).add(last_idx as usize) };
        let orig = unsafe { read_volatile(corner_ptr) };
        let probe = (orig ^ 0x005A_A53C) & 0x00FF_FFFF;
        unsafe { write_volatile(corner_ptr, probe) };
        fence(Ordering::SeqCst);
        let mut rd = [0u8; 4];
        let dl_res = st.download_bytes_from_vram(gop_va + last_idx * 4, &mut rd);
        unsafe { write_volatile(corner_ptr, orig) };
        fence(Ordering::SeqCst);
        dl_res?;
        let got = u32::from_le_bytes(rd) & 0x00FF_FFFF;
        if got != probe {
            let mut err = String::with_capacity(64);
            write_ui_corner_xor_err_into(&mut err, probe, got);
            return Err(err);
        }

        let active_head = probe_active_head(st.bar0());
        Ok(UiGpuState {
            layout,
            gop_va,
            scratch_phys,
            scratch_va,
            scratch_bytes,
            ui_pool_phys,
            ui_pool_va,
            ui_pool_bytes,
            shadow_va,
            width: info.width,
            height: info.height,
            stride_px: info.stride,
            is_bgrx: info.is_bgrx,
            aurora_prog: st.kernels.ui_aurora_1080p,
            composite_rect_prog: st.kernels.ui_composite_rect,
            frost_box_h_prog: st.kernels.ui_frost_box_h,
            frost_box_v_masked_prog: st.kernels.ui_frost_box_v_masked,
            glass_blur_h_prog: st.kernels.ui_glass_blur_h,
            glass_blur_v_prog: st.kernels.ui_glass_blur_v_tint,
            vram_off,
            active_head,
        })
    });

    match res {
        Ok(ui) => {
            let mut msg = String::with_capacity(88);
            write_ui_attach_msg_into(
                &mut msg,
                ui.width,
                ui.height,
                ui.vram_off,
                ui.scratch_bytes,
                ui.ui_pool_bytes,
            );
            kprintln!("[nvgpu-ui] attached: {} (0 MiB model VRAM)", msg);
            let pool_info = (ui.ui_pool_phys, ui.ui_pool_va, ui.ui_pool_bytes);
            unsafe {
                UI_GPU = Some(ui);
            }
            UI_GPU_READY.store(true, Ordering::Release);
            crate::vram_arbiter::init_persistent_ui_pool(pool_info.0, pool_info.1, pool_info.2);
            msg
        }
        Err(e) => {
            kprintln!("[nvgpu-ui] fallback to AVX2 WC: {}", e);
            let mut out = String::with_capacity(16 + e.len());
            write_ui_avx2_fallback_into(&mut out, &e);
            out
        }
    }
}

/// Detaches GPU UI DMA presenter cleanly (must run before `nvgpu_exec::teardown()`).
pub fn detach() {
    UI_GPU_READY.store(false, Ordering::Release);
    crate::gpu_compositor::on_gpu_detach();
    crate::vram_arbiter::reset_persistent_ui_pool();
    crate::vulkan_host::reset_slab();
    let _ = core::mem::take(&mut *READBACK_BUF.lock());
    unsafe {
        UI_GPU = None;
    }
}
