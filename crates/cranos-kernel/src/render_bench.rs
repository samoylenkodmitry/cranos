//! Synthetic multi-key `RenderEffect::runtime_shader` A/B benchmark isolating:
//! - `full_*`: full direct `CranposeWgpuHost` (`AppShell<WgpuRenderer>` over `wgpu::custom`),
//! - `raw_wgpu` / `raw_wgpu_rebind`: direct `wgpu::CommandEncoder` submission over `wgpu::custom`,
//! - `direct_0xc597`: inline Turing `0xC597` pushbuffer emission with zero `wgpu::custom` layer.

use alloc::format;
use alloc::rc::Rc;
use alloc::string::String;
use core::cell::Cell;

use cranpose::prelude::*;
use cranpose_core::MutableState;
use cranpose_services::SystemTheme;
use cranpose_ui_graphics::alpha_mask::rounded_alpha_mask_effect;

use crate::wgpu_custom::{
    BenchLegStats, bench_direct_0xc597_keys, bench_raw_wgpu_keys, set_dry_run_pb_encode,
    stats_counters, take_dry_run_pb_words,
};
use crate::wgpu_host::CranposeWgpuHost;

struct DryRunGuard;
impl Drop for DryRunGuard {
    fn drop(&mut self) {
        set_dry_run_pb_encode(false);
    }
}

struct KeyBenchReport {
    hw_0xc597: bool,
    keys: usize,
    full_cold: BenchLegStats,
    full_static: BenchLegStats,
    recompose_anim: BenchLegStats,
    uniform_anim: BenchLegStats,
    raw_wgpu: BenchLegStats,
    raw_wgpu_rebind: BenchLegStats,
    direct_0xc597: BenchLegStats,
}

fn build_key_grid_host(
    keys: usize,
    read_phase_in_layer: bool,
) -> Result<(CranposeWgpuHost, Rc<Cell<Option<MutableState<f32>>>>), String> {
    let phase_cell = Rc::new(Cell::new(None::<MutableState<f32>>));
    let phase_ref = Rc::clone(&phase_cell);
    let cols = 10usize;
    let rows = keys.div_ceil(cols);
    let host = CranposeWgpuHost::new(800, 320, 1.0, SystemTheme::Dark, &[], move || {
        let phase = cranpose::rememberMutableStateOf(|| 0.0f32);
        phase_ref.set(Some(phase));
        let root_phase = if read_phase_in_layer { 0.0 } else { phase.get() };
        Column(
            Modifier::empty()
                .fill_max_size()
                .background(Color::from_rgb_u8(12, 16, 24))
                .padding(12.0),
            ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(4.0)),
            move || {
                for r in 0..rows {
                    Row(
                        Modifier::empty(),
                        RowSpec::default()
                            .horizontal_arrangement(LinearArrangement::spaced_by(4.0)),
                        move || {
                            for c in 0..cols {
                                let idx = r * cols + c;
                                if idx >= keys {
                                    break;
                                }
                                let base_radius = 6.0 + ((idx % 5) as f32);
                                let bg = Color::from_rgb_u8(
                                    (40 + (idx * 5) % 140) as u8,
                                    (60 + (idx * 7) % 120) as u8,
                                    (110 + (idx * 3) % 120) as u8,
                                );
                                Box(
                                    Modifier::empty()
                                        .size_points(72.0, 56.0)
                                        .graphics_layer_block(move |layer| {
                                            let p = if read_phase_in_layer {
                                                phase.get()
                                            } else {
                                                root_phase
                                            };
                                            layer.render_effect = Some(rounded_alpha_mask_effect(
                                                72.0,
                                                56.0,
                                                base_radius + p,
                                                1.5,
                                            ));
                                        })
                                        .background(bg),
                                    BoxSpec::default(),
                                    || {},
                                );
                            }
                        },
                    );
                }
            },
        );
    })?;
    Ok((host, phase_cell))
}

fn measure_host_frames(
    host: &mut CranposeWgpuHost,
    frames: usize,
    mut step: impl FnMut(usize) -> u64,
) -> Result<BenchLegStats, String> {
    let _ = take_dry_run_pb_words();
    let (a0, b0) = crate::mem::alloc_counters();
    let (_, _, p0, d0, _) = stats_counters();
    let t0 = crate::cpu::now_nanos();
    for i in 0..frames {
        let ts = step(i);
        host.mark_dirty();
        let _ = host.render_at_nanos(Some(ts), true)?;
    }
    let total_ns = crate::cpu::now_nanos().saturating_sub(t0);
    let (a1, b1) = crate::mem::alloc_counters();
    let (_, _, p1, d1, _) = stats_counters();
    let words = take_dry_run_pb_words();
    let n = frames.max(1) as u64;
    Ok(BenchLegStats {
        frames: n,
        total_ns,
        allocs_per_frame: a1.saturating_sub(a0) / n,
        bytes_per_frame: b1.saturating_sub(b0) / n,
        passes_per_frame: p1.saturating_sub(p0) / n,
        draws_per_frame: d1.saturating_sub(d0) / n,
        pb_words_per_frame: words / n,
    })
}

fn run(keys: usize, frames: usize) -> Result<KeyBenchReport, String> {
    let hw_0xc597 = crate::nvgpu_exec::is_compute_ready();
    let _guard = if !hw_0xc597 {
        set_dry_run_pb_encode(true);
        Some(DryRunGuard)
    } else {
        None
    };

    let (mut host, phase_cell) = build_key_grid_host(keys, false)?;
    let base_ns = crate::cpu::now_nanos();
    let full_cold = measure_host_frames(&mut host, 1, |_| base_ns)?;
    let full_static = measure_host_frames(&mut host, frames, |i| {
        base_ns + ((i + 1) as u64) * 16_000_000
    })?;
    let recompose_anim = measure_host_frames(&mut host, frames, |i| {
        if let Some(st) = phase_cell.get() {
            st.set(((i + 1) as f32) * 0.25);
        }
        base_ns + ((frames + i + 2) as u64) * 16_000_000
    })?;
    let (mut layer_host, layer_phase) = build_key_grid_host(keys, true)?;
    let _ = measure_host_frames(&mut layer_host, 1, |_| base_ns)?;
    let uniform_anim = measure_host_frames(&mut layer_host, frames, |i| {
        if let Some(st) = layer_phase.get() {
            st.set(((i + 1) as f32) * 0.25);
        }
        base_ns + ((i + 1) as u64) * 16_000_000
    })?;
    let raw_wgpu = bench_raw_wgpu_keys(keys, frames, false)?;
    let raw_wgpu_rebind = bench_raw_wgpu_keys(keys, frames, true)?;
    let direct_0xc597 = bench_direct_0xc597_keys(keys, frames);

    Ok(KeyBenchReport {
        hw_0xc597,
        keys,
        full_cold,
        full_static,
        recompose_anim,
        uniform_anim,
        raw_wgpu,
        raw_wgpu_rebind,
        direct_0xc597,
    })
}

fn fmt_us(s: BenchLegStats) -> u64 {
    s.total_ns / s.frames.max(1) / 1_000
}

fn fmt_leg_json(s: BenchLegStats) -> String {
    format!(
        "{{\"frames\":{},\"us_per_frame\":{},\"ns_per_frame\":{},\"allocs_per_frame\":{},\"bytes_per_frame\":{},\"passes_per_frame\":{},\"draws_per_frame\":{},\"pb_words_per_frame\":{}}}",
        s.frames,
        fmt_us(s),
        s.total_ns / s.frames.max(1),
        s.allocs_per_frame,
        s.bytes_per_frame,
        s.passes_per_frame,
        s.draws_per_frame,
        s.pb_words_per_frame,
    )
}

fn fmt_leg_line(name: &str, s: BenchLegStats) -> String {
    format!(
        "{}={}us({}alloc/{}B/{}p/{}d/{}w)",
        name,
        fmt_us(s),
        s.allocs_per_frame,
        s.bytes_per_frame,
        s.passes_per_frame,
        s.draws_per_frame,
        s.pb_words_per_frame,
    )
}

pub fn run_json(keys: usize, frames: usize) -> Result<String, String> {
    let r = run(keys, frames)?;
    Ok(format!(
        "{{\"ok\":true,\"hw_0xc597\":{},\"keys\":{},\"full_cold\":{},\"full_static\":{},\"recompose_anim\":{},\"uniform_anim\":{},\"raw_wgpu\":{},\"raw_wgpu_rebind\":{},\"direct_0xc597\":{}}}\n",
        r.hw_0xc597,
        r.keys,
        fmt_leg_json(r.full_cold),
        fmt_leg_json(r.full_static),
        fmt_leg_json(r.recompose_anim),
        fmt_leg_json(r.uniform_anim),
        fmt_leg_json(r.raw_wgpu),
        fmt_leg_json(r.raw_wgpu_rebind),
        fmt_leg_json(r.direct_0xc597),
    ))
}

pub fn log_default() {
    match run(40, 8) {
        Ok(r) => crate::kprintln!(
            "[bench] render_keys ok=true hw={} keys={} {} {} {} {} {} {} {}",
            r.hw_0xc597,
            r.keys,
            fmt_leg_line("full_cold", r.full_cold),
            fmt_leg_line("full_static", r.full_static),
            fmt_leg_line("recompose_anim", r.recompose_anim),
            fmt_leg_line("uniform_anim", r.uniform_anim),
            fmt_leg_line("raw_wgpu", r.raw_wgpu),
            fmt_leg_line("raw_rebind", r.raw_wgpu_rebind),
            fmt_leg_line("direct_0xc597", r.direct_0xc597),
        ),
        Err(err) => crate::kprintln!("[bench] render_keys ok=false err={}", err),
    }
}
