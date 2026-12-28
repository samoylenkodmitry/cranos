use alloc::string::String;

use cranos_runtime::kernel_desk_winhost_llmsess_hotpath::{
    compute_ui_bench_cpu_rates, compute_ui_bench_gpu_rates,
};
use cranos_runtime::nvgpu_host_hotpath::{UiBenchSnapshot, write_ui_bench_json_into};

use crate::cpu;
use crate::fb;
use crate::kprintln;
use crate::nvgpu;
use crate::nvgpu_exec;

use super::shaders::launch_aurora;
use super::state::{UI_GPU, is_ready};

/// Paired live full-screen UI present & shader benchmark (`POST /gpu/ui_bench`).
/// Compares CPU Scalar BAR1, CPU AVX2 WC (`vmovntdq`), RTX 2070 2D-pitch DMA, and
/// `sm_75` `ui_aurora_1080p`, then restores the exact original `fb::shadow` frame to GOP.
pub fn run_ui_bench() -> Result<String, String> {
    let info = fb::live_fb_info().ok_or_else(|| String::from("no live framebuffer"))?;
    let bytes = (info.width as u64) * (info.height as u64) * 4;
    let (scalar_us, avx2_us) = fb::bench_cpu_present_bar1(4)
        .ok_or_else(|| String::from("CPU framebuffer bench failed"))?;
    let cpu_rates = compute_ui_bench_cpu_rates(bytes, scalar_us, avx2_us);
    let sc_mbs = cpu_rates.scalar_mbs;
    let av_mbs = cpu_rates.avx2_mbs;
    let sp_avx2_x10 = cpu_rates.speedup_avx2_x10;

    let (mut gpu_dma_us, mut gpu_dma_mbs, mut sp_dma_x10) = (0u64, 0u64, 0u64);
    let (mut aurora_us, mut aurora_fps, mut aurora_gbs_x10) = (0u64, 0u64, 0u64);
    let gpu_attached = is_ready();

    if gpu_attached && let Some(ui) = unsafe { (*core::ptr::addr_of!(UI_GPU)).as_ref() } {
        let src_pitch = ui.width * 4;
        let dst_pitch = ui.stride_px * 4;
        let line_bytes = ui.width * 4;
        let line_count = ui.height;
        // Ensure any pre-init cached shadow pixels are visible in RAM before GPU DMA reads shadow.
        nvgpu::flush_dma_pub(info.shadow_ptr, info.shadow_len_px * 4);
        nvgpu_exec::with_compute(|st| {
            // Warmup + 6 iterations of TURING_DMA_COPY_A present (shadow -> GOP VRAM).
            st.dma_copy_2d_sync(
                ui.gop_va,
                dst_pitch,
                ui.shadow_va,
                src_pitch,
                line_bytes,
                line_count,
            )?;
            let iters_d = 6u64;
            let td = cpu::now_nanos();
            for _ in 0..iters_d {
                st.dma_copy_2d_sync(
                    ui.gop_va,
                    dst_pitch,
                    ui.shadow_va,
                    src_pitch,
                    line_bytes,
                    line_count,
                )?;
            }
            st.fb_flush();
            let dt_d_ns = cpu::now_nanos().saturating_sub(td).max(1);

            // Warmup + 20 iterations of live sm_75 ui_aurora_1080p directly in GOP GDDR6.
            launch_aurora(st, ui, 0)?;
            let iters_a = 20u64;
            let ta = cpu::now_nanos();
            for i in 1..=iters_a {
                launch_aurora(st, ui, i as u32)?;
            }
            let dt_a_ns = cpu::now_nanos().saturating_sub(ta).max(1);
            let gpu_rates =
                compute_ui_bench_gpu_rates(bytes, scalar_us, iters_d, dt_d_ns, iters_a, dt_a_ns);
            gpu_dma_us = gpu_rates.dma_us;
            gpu_dma_mbs = gpu_rates.dma_mbs;
            sp_dma_x10 = gpu_rates.speedup_dma_x10;
            aurora_us = gpu_rates.aurora_us;
            aurora_fps = gpu_rates.aurora_fps;
            aurora_gbs_x10 = gpu_rates.aurora_gbs_x10;

            // Restore exact original desktop frame from shadow to GOP VRAM!
            st.dma_copy_2d_sync(
                ui.gop_va,
                dst_pitch,
                ui.shadow_va,
                src_pitch,
                line_bytes,
                line_count,
            )?;
            st.fb_flush();
            Ok(())
        })?;
    }

    let st_now = fb::ui_present_stats();
    let snap = UiBenchSnapshot {
        mode: st_now.mode,
        gpu_attached,
        avx2: fb::has_avx2(),
        width: info.width,
        height: info.height,
        bytes,
        scalar_us,
        scalar_mbs: sc_mbs,
        avx2_us,
        avx2_mbs: av_mbs,
        speedup_avx2_x10: sp_avx2_x10,
        gpu_dma_us,
        gpu_dma_mbs,
        speedup_dma_x10: sp_dma_x10,
        aurora_us,
        aurora_fps,
        aurora_gbs_x10,
        last_us: st_now.last_us,
        avg_us: st_now.avg_us,
        gpu_blits: st_now.gpu_blits,
        cpu_blits: st_now.cpu_blits,
    };
    let mut json = String::with_capacity(448);
    write_ui_bench_json_into(&mut json, &snap);
    kprintln!(
        "[nvgpu-ui-bench] {}x{} ({}B): scalar={}us ({}MB/s) avx2={}us ({}MB/s) dma={}us ({}MB/s) aurora={}us ({} FPS, {}.{}GB/s)",
        info.width,
        info.height,
        bytes,
        scalar_us,
        sc_mbs,
        avx2_us,
        av_mbs,
        gpu_dma_us,
        gpu_dma_mbs,
        aurora_us,
        aurora_fps,
        aurora_gbs_x10 / 10,
        aurora_gbs_x10 % 10,
    );
    Ok(json)
}
