use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_wregs_gsp_nvbg_vrb_hotpath::{
    WgpuDemoProbeView, summarize_bgra_frame, write_wgpu_demo_probe_json_into,
};

use crate::wgpu_host::CranposeWgpuHost;
use cranpose_services::SystemTheme;
use desktop_app::{DEMO_FONTS, EmbeddedDemoApp};

use super::backends::install_platform_backends;
use super::session::parse_tab;

struct WgpuDemoCapture {
    w: u32,
    h: u32,
    hw: bool,
    drew_frames: u32,
    flips: u64,
    present_us: u64,
    present_seq: u64,
    skipped_busy: bool,
    elapsed_ms: u64,
    pack_entries: usize,
    pack_source: &'static str,
    shaders: u64,
    naga_shaders: u64,
    pipelines: u64,
    render_passes: u64,
    draws: u64,
    pack_hits: u64,
    pack_misses: u64,
    misses: Vec<String>,
    render_err: String,
    bgra: Vec<u8>,
}

fn capture_wgpu_demo(
    tab_slug: Option<&str>,
    width: u32,
    height: u32,
    present_gop: bool,
) -> Result<WgpuDemoCapture, String> {
    install_platform_backends();
    let w = width.clamp(64, 1920);
    let h = height.clamp(64, 1080);
    let initial_tab = tab_slug.and_then(parse_tab);
    let (pack_entries, pack_source) =
        crate::wgpu_custom::load_shader_pack_auto().unwrap_or((0, "none"));
    crate::wgpu_custom::clear_pack_miss_log();
    crate::wgpu_custom::clear_last_render_err();
    let (hits0, misses0, naga0, _) = crate::wgpu_custom::shader_pack_telemetry();
    let (sh0, pipe0, pass0, draw0, _) = crate::wgpu_custom::stats_counters();

    let hw = crate::nvgpu_exec::is_compute_ready();
    let t0 = crate::cpu::now_nanos();
    let mut host = CranposeWgpuHost::new(w, h, 1.0, SystemTheme::Dark, DEMO_FONTS, move || {
        EmbeddedDemoApp(initial_tab);
    })?;

    let mut drew_frames = 0u32;
    let mut present_us = 0u64;
    let mut present_seq = 0u64;
    let mut skipped_busy = false;
    for _ in 0..2 {
        host.mark_dirty();
        if host.render_frame()? {
            drew_frames += 1;
            if let Some(ps) = host.flip(present_gop)? {
                present_us = ps.elapsed_us;
                present_seq = ps.present_seq;
                skipped_busy = ps.skipped_busy;
            }
        }
    }
    let elapsed_ms = crate::cpu::now_nanos().saturating_sub(t0) / 1_000_000;
    let bgra = host.readback_front_pixels();
    let (hits1, misses1, naga1, misses) = crate::wgpu_custom::shader_pack_telemetry();
    let (sh1, pipe1, pass1, draw1, render_err) = crate::wgpu_custom::stats_counters();
    Ok(WgpuDemoCapture {
        w,
        h,
        hw,
        drew_frames,
        flips: host.flips(),
        present_us,
        present_seq,
        skipped_busy,
        elapsed_ms,
        pack_entries,
        pack_source,
        shaders: sh1.saturating_sub(sh0),
        naga_shaders: naga1.saturating_sub(naga0),
        pipelines: pipe1.saturating_sub(pipe0),
        render_passes: pass1.saturating_sub(pass0),
        draws: draw1.saturating_sub(draw0),
        pack_hits: hits1.saturating_sub(hits0),
        pack_misses: misses1.saturating_sub(misses0),
        misses,
        render_err,
        bgra,
    })
}

/// Renders `desktop-app` through direct `CranposeWgpuHost` (`AppShell<WgpuRenderer>`) as a 24-bit top-down BMP.
pub fn render_wgpu_demo_bmp(
    tab_slug: Option<&str>,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    let cap = capture_wgpu_demo(tab_slug, width, height, false)?;
    Ok(crate::fb::encode_topdown_bmp(cap.w, cap.h, &cap.bgra, true))
}

/// Renders `desktop-app`'s `EmbeddedDemoApp` through direct `CranposeWgpuHost` (`AppShell<WgpuRenderer>`)
/// backed by CranOS's `wgpu::custom` Turing (`0xC597`) stack, a `CRNP` v1 shader archive,
/// and a double-buffered offscreen target (`DoubleBufferedTarget`).
pub fn run_wgpu_demo_probe(
    tab_slug: Option<&str>,
    width: u32,
    height: u32,
    present_gop: bool,
) -> Result<String, String> {
    let cap = capture_wgpu_demo(tab_slug, width, height, present_gop)?;
    let frame = summarize_bgra_frame(&cap.bgra, cap.w, cap.h);
    let hash = crate::nvgpu_3d::fnv1a64(&cap.bgra);
    let ok = cap.drew_frames > 0 && cap.render_err.is_empty();
    let view = WgpuDemoProbeView {
        ok,
        hw: cap.hw,
        tab_slug,
        w: cap.w,
        h: cap.h,
        drew_frames: cap.drew_frames,
        flips: cap.flips,
        present_gop,
        present_us: cap.present_us,
        present_seq: cap.present_seq,
        skipped_busy: cap.skipped_busy,
        elapsed_ms: cap.elapsed_ms,
        pack_entries: cap.pack_entries,
        pack_source: cap.pack_source,
        shaders: cap.shaders,
        naga_shaders: cap.naga_shaders,
        pipelines: cap.pipelines,
        render_passes: cap.render_passes,
        draws: cap.draws,
        pack_hits: cap.pack_hits,
        pack_misses: cap.pack_misses,
        frame,
        fnv1a64: hash,
        render_err: &cap.render_err,
    };
    let mut out = String::with_capacity(512 + cap.render_err.len() + cap.misses.len() * 32);
    write_wgpu_demo_probe_json_into(&mut out, &view, &cap.misses);
    Ok(out)
}
