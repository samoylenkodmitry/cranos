use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::alloc::System;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::compositor::{
    CompositorScene, CompositorScratch, PixelRect, PlannedLayer, WindowMapSpec, WindowProvider,
    composite_layer_rgba, frost_backdrop_from_rgba, frost_backdrop_from_rgba_with_scratch,
    frost_backdrop_rgba, frost_backdrop_rgba_with_scratch, rebuild_damaged_rect,
    rebuild_damaged_rect_with_scratch,
};
use cranos_runtime::focus_contract::{HostWindowId, RunId};

struct CountingAlloc;

static TRACKED_ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static TRACKED_ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

std::thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK_THIS_THREAD.with(|active| {
            if active.get() {
                TRACKED_ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
                TRACKED_ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        TRACK_THIS_THREAD.with(|active| {
            if active.get() {
                TRACKED_ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
                TRACKED_ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_COUNTING_ALLOC: CountingAlloc = CountingAlloc;

#[allow(clippy::too_many_arguments)]
fn reference_composite_layer_rgba(
    dst: &mut [u8],
    dst_w: u32,
    dst_h: u32,
    clip: PixelRect,
    src: &[u8],
    src_w: u32,
    src_h: u32,
    src_crop: PixelRect,
    dst_x: i32,
    dst_y: i32,
    opacity: u8,
    translucent: bool,
) {
    if opacity == 0 || clip.is_empty() || src_crop.is_empty() || dst_w == 0 || dst_h == 0 {
        return;
    }
    let Some(dst_bounds) = PixelRect::clip_signed(
        dst_x,
        dst_y,
        dst_x.saturating_add(src_crop.width as i32),
        dst_y.saturating_add(src_crop.height as i32),
        dst_w,
        dst_h,
    ) else {
        return;
    };
    let Some(vis) = dst_bounds.intersect(clip) else {
        return;
    };
    let d_stride = dst_w as usize * 4;
    let s_stride = src_w as usize * 4;
    let op = opacity as u32;
    let blend = translucent || opacity < 255;

    for y in vis.y..vis.bottom() {
        let sy = src_crop.y + (y as i32 - dst_y) as u32;
        if sy >= src_h {
            continue;
        }
        let s_row = sy as usize * s_stride;
        let d_row = y as usize * d_stride;
        for x in vis.x..vis.right() {
            let sx = src_crop.x + (x as i32 - dst_x) as u32;
            if sx >= src_w {
                continue;
            }
            let so = s_row + sx as usize * 4;
            let doff = d_row + x as usize * 4;
            if so + 4 > src.len() || doff + 4 > dst.len() {
                continue;
            }
            let sp = &src[so..so + 4];
            let dp = &mut dst[doff..doff + 4];
            if !blend {
                dp.copy_from_slice(sp);
                continue;
            }
            let (sr, sg, sb, sa) = if op == 255 {
                (sp[0] as u32, sp[1] as u32, sp[2] as u32, sp[3] as u32)
            } else {
                (
                    (sp[0] as u32 * op + 127) / 255,
                    (sp[1] as u32 * op + 127) / 255,
                    (sp[2] as u32 * op + 127) / 255,
                    (sp[3] as u32 * op + 127) / 255,
                )
            };
            if sa == 255 {
                dp[0] = sr as u8;
                dp[1] = sg as u8;
                dp[2] = sb as u8;
                dp[3] = 255;
            } else if sa > 0 {
                let inv = 255 - sa;
                dp[0] = (sr + (dp[0] as u32 * inv + 127) / 255).min(255) as u8;
                dp[1] = (sg + (dp[1] as u32 * inv + 127) / 255).min(255) as u8;
                dp[2] = (sb + (dp[2] as u32 * inv + 127) / 255).min(255) as u8;
                dp[3] = (sa + (dp[3] as u32 * inv + 127) / 255).min(255) as u8;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn reference_frost_backdrop_from_rgba(
    backdrop_src: &[u8],
    dst: &mut [u8],
    buf_w: u32,
    buf_h: u32,
    src: &[u8],
    src_w: u32,
    src_h: u32,
    src_crop: PixelRect,
    dst_x: i32,
    dst_y: i32,
    opacity: u8,
    radius: u8,
) {
    if radius == 0 || opacity == 0 || src_crop.is_empty() || buf_w == 0 || buf_h == 0 {
        return;
    }
    let Some(vis) = PixelRect::clip_signed(
        dst_x,
        dst_y,
        dst_x.saturating_add(src_crop.width as i32),
        dst_y.saturating_add(src_crop.height as i32),
        buf_w,
        buf_h,
    ) else {
        return;
    };
    let r = usize::from(radius);
    let bw = buf_w as usize;
    let bh = buf_h as usize;
    let d_stride = bw * 4;
    let s_stride = src_w as usize * 4;
    let op = u32::from(opacity);

    let hy0 = (vis.y as usize).saturating_sub(r);
    let hy1 = (vis.bottom() as usize + r).min(bh);
    let vw = vis.width as usize;
    let hh = hy1 - hy0;
    let mut horiz = vec![0u8; vw * hh * 4];

    for (hrow, y) in (hy0..hy1).enumerate() {
        let row_off = y * d_stride;
        let out_row = hrow * vw * 4;
        for col in 0..vw {
            let x = vis.x as usize + col;
            let x0 = x.saturating_sub(r);
            let x1 = (x + r + 1).min(bw);
            let cnt = (x1 - x0) as u32;
            let mut sr = 0u32;
            let mut sg = 0u32;
            let mut sb = 0u32;
            let mut sa = 0u32;
            for sx in x0..x1 {
                let p = row_off + sx * 4;
                sr += u32::from(backdrop_src[p]);
                sg += u32::from(backdrop_src[p + 1]);
                sb += u32::from(backdrop_src[p + 2]);
                sa += u32::from(backdrop_src[p + 3]);
            }
            let half = cnt / 2;
            let o = out_row + col * 4;
            horiz[o] = ((sr + half) / cnt) as u8;
            horiz[o + 1] = ((sg + half) / cnt) as u8;
            horiz[o + 2] = ((sb + half) / cnt) as u8;
            horiz[o + 3] = ((sa + half) / cnt) as u8;
        }
    }

    for y in vis.y..vis.bottom() {
        let sy = src_crop.y + (y as i32 - dst_y) as u32;
        if sy >= src_h {
            continue;
        }
        let s_row = sy as usize * s_stride;
        let d_row = y as usize * d_stride;
        let vy0 = (y as usize).saturating_sub(r) - hy0;
        let vy1 = ((y as usize) + r + 1).min(bh) - hy0;
        let cnt = (vy1 - vy0) as u32;
        let half = cnt / 2;
        for col in 0..vw {
            let x = vis.x + col as u32;
            let sx = src_crop.x + (x as i32 - dst_x) as u32;
            if sx >= src_w {
                continue;
            }
            let so = s_row + sx as usize * 4;
            if so + 4 > src.len() {
                continue;
            }
            let raw_a = u32::from(src[so + 3]);
            let eff_a = if op == 255 {
                raw_a
            } else {
                (raw_a * op + 127) / 255
            };
            if eff_a == 0 || eff_a == 255 {
                continue;
            }
            let mut sr = 0u32;
            let mut sg = 0u32;
            let mut sb = 0u32;
            let mut sa = 0u32;
            for hy in vy0..vy1 {
                let ho = (hy * vw + col) * 4;
                sr += u32::from(horiz[ho]);
                sg += u32::from(horiz[ho + 1]);
                sb += u32::from(horiz[ho + 2]);
                sa += u32::from(horiz[ho + 3]);
            }
            let doff = d_row + x as usize * 4;
            dst[doff] = ((sr + half) / cnt) as u8;
            dst[doff + 1] = ((sg + half) / cnt) as u8;
            dst[doff + 2] = ((sb + half) / cnt) as u8;
            dst[doff + 3] = ((sa + half) / cnt) as u8;
        }
    }
}

fn pattern_rgba(w: u32, h: u32, seed: u32, alpha_mode: u8) -> Vec<u8> {
    let mut out = vec![0u8; (w as usize) * (h as usize) * 4];
    let alphas: [u8; 8] = [0, 1, 64, 127, 128, 200, 254, 255];
    for y in 0..h {
        for x in 0..w {
            let idx = ((y * w + x) as usize) * 4;
            let hash = x
                .wrapping_mul(374_761_393)
                .wrapping_add(y.wrapping_mul(668_265_263))
                .wrapping_add(seed.wrapping_mul(1_442_695_041));
            let a = match alpha_mode {
                0 => 255,
                1 => alphas[(hash as usize) & 7],
                2 => {
                    // Realistic rounded/glass UI window: 20% transparent border, 60% opaque, 20% glass.
                    let m = (x + y * 3) % 10;
                    if m < 2 {
                        0
                    } else if m < 8 {
                        255
                    } else {
                        160
                    }
                }
                _ => 180,
            };
            let r = ((hash >> 8) as u8).min(a);
            let g = ((hash >> 16) as u8).min(a);
            let b = ((hash >> 24) as u8).min(a);
            out[idx] = r;
            out[idx + 1] = g;
            out[idx + 2] = b;
            out[idx + 3] = a;
        }
    }
    out
}

#[test]
fn bit_exact_composite_layer_across_all_edge_alphas_opacities_and_odd_sizes() {
    for &(dst_w, dst_h) in &[(1u32, 1u32), (17, 13), (63, 41), (129, 77)] {
        let base_dst = pattern_rgba(dst_w, dst_h, 7, 0);
        for &(src_w, src_h) in &[(1u32, 1u32), (19, 15), (71, 53)] {
            let src = pattern_rgba(src_w, src_h, 42, 1);
            for &opacity in &[0u8, 1, 64, 127, 128, 254, 255] {
                for &translucent in &[false, true] {
                    for &(dx, dy) in &[(-5i32, -3i32), (0, 0), (7, 5), (dst_w as i32 - 6, 4)] {
                        let crop = PixelRect::new(
                            1.min(src_w - 1),
                            1.min(src_h - 1),
                            src_w.saturating_sub(1).max(1),
                            src_h.saturating_sub(1).max(1),
                        );
                        let clip = PixelRect::new(
                            2.min(dst_w - 1),
                            1.min(dst_h - 1),
                            dst_w.saturating_sub(3).max(1),
                            dst_h.saturating_sub(2).max(1),
                        );
                        let mut got = base_dst.clone();
                        let mut expected = base_dst.clone();
                        composite_layer_rgba(
                            &mut got,
                            dst_w,
                            dst_h,
                            clip,
                            &src,
                            src_w,
                            src_h,
                            crop,
                            dx,
                            dy,
                            opacity,
                            translucent,
                        );
                        reference_composite_layer_rgba(
                            &mut expected,
                            dst_w,
                            dst_h,
                            clip,
                            &src,
                            src_w,
                            src_h,
                            crop,
                            dx,
                            dy,
                            opacity,
                            translucent,
                        );
                        assert_eq!(
                            got, expected,
                            "composite mismatch dst={dst_w}x{dst_h} src={src_w}x{src_h} op={opacity} tr={translucent} pos=({dx},{dy})"
                        );
                    }
                }
            }
        }
    }

    // Verify exact exhaustive coverage of every single (channel, alpha/opacity) pair 0..=255 x 0..=255!
    let mut dst_all = vec![0u8; 256 * 256 * 4];
    let mut src_all = vec![0u8; 256 * 256 * 4];
    for a in 0..256usize {
        for v in 0..256usize {
            let o = (a * 256 + v) * 4;
            dst_all[o] = v as u8;
            dst_all[o + 1] = (255 - v) as u8;
            dst_all[o + 2] = ((v ^ a) & 0xFF) as u8;
            dst_all[o + 3] = 255;
            src_all[o] = (v as u8).min(a as u8);
            src_all[o + 1] = ((v * 3) as u8).min(a as u8);
            src_all[o + 2] = (a as u8) / 2;
            src_all[o + 3] = a as u8;
        }
    }
    for &op in &[1u8, 127, 128, 254, 255] {
        let mut got = dst_all.clone();
        let mut expected = dst_all.clone();
        let full = PixelRect::new(0, 0, 256, 256);
        composite_layer_rgba(
            &mut got, 256, 256, full, &src_all, 256, 256, full, 0, 0, op, true,
        );
        reference_composite_layer_rgba(
            &mut expected,
            256,
            256,
            full,
            &src_all,
            256,
            256,
            full,
            0,
            0,
            op,
            true,
        );
        assert_eq!(
            got, expected,
            "exhaustive 256x256 blend mismatch at op={op}"
        );
    }
}

#[test]
fn bit_exact_frost_backdrop_sliding_window_across_radii_edges_and_opacities() {
    let mut scratch = CompositorScratch::new();
    for &(bw, bh) in &[(1u32, 1u32), (11, 9), (67, 53), (131, 97)] {
        let bg = pattern_rgba(bw, bh, 19, 0);
        let src = pattern_rgba(bw, bh, 91, 1);
        for &radius in &[1u8, 2, 3, 7, 15, 16, 24, 32, 64] {
            for &opacity in &[1u8, 127, 128, 200, 255] {
                for &(dx, dy, cw, ch) in &[
                    (0i32, 0i32, bw, bh),
                    (-4, -3, (bw / 2).max(1), (bh / 2).max(1)),
                    (
                        3,
                        2,
                        bw.saturating_sub(6).max(1),
                        bh.saturating_sub(4).max(1),
                    ),
                    (
                        (bw as i32 - 5).max(0),
                        (bh as i32 - 4).max(0),
                        bw.min(9),
                        bh.min(8),
                    ),
                ] {
                    let crop = PixelRect::new(0, 0, cw.min(bw), ch.min(bh));
                    let mut expected = bg.clone();
                    reference_frost_backdrop_from_rgba(
                        &bg,
                        &mut expected,
                        bw,
                        bh,
                        &src,
                        bw,
                        bh,
                        crop,
                        dx,
                        dy,
                        opacity,
                        radius,
                    );

                    // 1. Standalone frost_backdrop_from_rgba
                    let mut got_from = bg.clone();
                    frost_backdrop_from_rgba(
                        &bg,
                        &mut got_from,
                        bw,
                        bh,
                        &src,
                        bw,
                        bh,
                        crop,
                        dx,
                        dy,
                        opacity,
                        radius,
                    );
                    assert_eq!(
                        got_from, expected,
                        "frost_from mismatch bw={bw}x{bh} r={radius} op={opacity} rect=({dx},{dy},{cw},{ch})"
                    );

                    // 2. Standalone in-place frost_backdrop_rgba (zero snapshot clone!)
                    let mut got_inplace = bg.clone();
                    frost_backdrop_rgba(
                        &mut got_inplace,
                        bw,
                        bh,
                        &src,
                        bw,
                        bh,
                        crop,
                        dx,
                        dy,
                        opacity,
                        radius,
                    );
                    assert_eq!(
                        got_inplace, expected,
                        "frost_inplace mismatch bw={bw}x{bh} r={radius} op={opacity} rect=({dx},{dy},{cw},{ch})"
                    );

                    // 3. Reusable scratch variants
                    let mut got_scratch = bg.clone();
                    frost_backdrop_rgba_with_scratch(
                        &mut got_scratch,
                        bw,
                        bh,
                        &src,
                        bw,
                        bh,
                        crop,
                        dx,
                        dy,
                        opacity,
                        radius,
                        &mut scratch,
                    );
                    assert_eq!(got_scratch, expected);

                    let mut got_from_scratch = bg.clone();
                    frost_backdrop_from_rgba_with_scratch(
                        &bg,
                        &mut got_from_scratch,
                        bw,
                        bh,
                        &src,
                        bw,
                        bh,
                        crop,
                        dx,
                        dy,
                        opacity,
                        radius,
                        &mut scratch,
                    );
                    assert_eq!(got_from_scratch, expected);
                }
            }
        }
    }
}

#[test]
fn steady_state_liquid_glass_drag_rebuilds_zero_allocations_and_bit_exact() {
    let (sw, sh) = (320u32, 240u32);
    let bg = pattern_rgba(sw, sh, 3, 0);
    let prot_px = pattern_rgba(120, 90, 11, 0);
    let glass_px = pattern_rgba(140, 100, 29, 3);

    let mut scene = CompositorScene::new(sw, sh);
    let w_prot = HostWindowId(1);
    let w_glass = HostWindowId(2);
    assert!(scene.map_window(WindowMapSpec {
        id: w_prot,
        run_id: RunId(1),
        menu_owner: None,
        provider: WindowProvider::Native { node_id: 1 },
        title: String::from("vault"),
        dst_x: 30,
        dst_y: 30,
        width: 120,
        height: 90,
        translucent: false,
        opacity: 255,
        backdrop_blur_radius: 0,
    }));
    assert!(scene.set_window_protected(w_prot, true));
    assert!(scene.map_window(WindowMapSpec {
        id: w_glass,
        run_id: RunId(2),
        menu_owner: None,
        provider: WindowProvider::Native { node_id: 2 },
        title: String::from("glass"),
        dst_x: 80,
        dst_y: 50,
        width: 140,
        height: 100,
        translucent: true,
        opacity: 230,
        backdrop_blur_radius: 12,
    }));

    let mut scratch = CompositorScratch::new();
    let mut planned: Vec<PlannedLayer> = Vec::with_capacity(8);
    let mut slots = [bg.clone(), bg.clone(), bg.clone()];

    // Warm up scratch buffers and all 3 swapchain slots with full-frame initial rebuilds.
    for step in 0..4 {
        scene.move_window(w_glass, 80 + step, 50 + step);
        if let Some(sub) = scene.begin_frame_into(&mut planned) {
            assert!(scene.mark_queued(sub));
            let mut ref_buf = slots[sub.back_slot].clone();
            rebuild_damaged_rect(
                &mut ref_buf,
                sw,
                sh,
                sub.damage,
                sub.read_bounds,
                &bg,
                &planned,
                |id, _| match id {
                    x if x == w_prot => Some((&prot_px, 120, 90)),
                    x if x == w_glass => Some((&glass_px, 140, 100)),
                    _ => None,
                },
            );
            rebuild_damaged_rect_with_scratch(
                &mut slots[sub.back_slot],
                sw,
                sh,
                sub.damage,
                sub.read_bounds,
                &bg,
                &planned,
                |id, _| match id {
                    x if x == w_prot => Some((&prot_px, 120, 90)),
                    x if x == w_glass => Some((&glass_px, 140, 100)),
                    _ => None,
                },
                &mut scratch,
            );
            assert_eq!(slots[sub.back_slot], ref_buf);
            let _ = scene.on_gpu_fence_complete(sub.gpu_fence);
            assert!(scene.commit_present(sub, true));
        }
    }

    // Touch thread-local storage before activating strict zero-allocation tracking.
    TRACK_THIS_THREAD.with(|active| active.set(false));
    let before_calls = TRACKED_ALLOC_CALLS.load(Ordering::SeqCst);
    let before_bytes = TRACKED_ALLOC_BYTES.load(Ordering::SeqCst);

    // 100 consecutive Liquid Glass window-drag frames with protected-surface redaction: 0 heap allocs!
    TRACK_THIS_THREAD.with(|active| active.set(true));
    let mut frames_rendered = 0u32;
    for step in 0i32..100 {
        let nx = 80 + (step % 20);
        let ny = 50 + ((step / 20) * 4);
        scene.move_window(w_glass, nx, ny);
        if let Some(sub) = scene.begin_frame_into(&mut planned) {
            assert!(scene.mark_queued(sub));
            rebuild_damaged_rect_with_scratch(
                &mut slots[sub.back_slot],
                sw,
                sh,
                sub.damage,
                sub.read_bounds,
                &bg,
                &planned,
                |id, _| match id {
                    x if x == w_prot => Some((&prot_px, 120, 90)),
                    x if x == w_glass => Some((&glass_px, 140, 100)),
                    _ => None,
                },
                &mut scratch,
            );
            let _ = scene.on_gpu_fence_complete(sub.gpu_fence);
            assert!(scene.commit_present(sub, true));
            frames_rendered += 1;
        }
    }
    TRACK_THIS_THREAD.with(|active| active.set(false));

    let alloc_calls = TRACKED_ALLOC_CALLS.load(Ordering::SeqCst) - before_calls;
    let alloc_bytes = TRACKED_ALLOC_BYTES.load(Ordering::SeqCst) - before_bytes;
    assert_eq!(frames_rendered, 100);
    assert_eq!(
        alloc_calls, 0,
        "steady-state Liquid Glass drag loop allocated {alloc_calls} times ({alloc_bytes} bytes)"
    );
    assert_eq!(alloc_bytes, 0);
}

#[test]
#[ignore = "manual paired ABAB --release performance measurement"]
fn bench_compositor_hotpaths_abab() {
    let (w, h) = (1920u32, 1080u32);
    let bg = pattern_rgba(w, h, 5, 0);
    let win_mixed = pattern_rgba(w, h, 17, 2);
    let glass_w = 1200u32;
    let glass_h = 800u32;
    let glass_src = pattern_rgba(glass_w, glass_h, 31, 3);
    let full = PixelRect::new(0, 0, w, h);
    let glass_crop = PixelRect::new(0, 0, glass_w, glass_h);

    let mut dst_a = bg.clone();
    let mut dst_b = bg.clone();
    let mut scratch = CompositorScratch::new();

    // Warm up scratch once.
    frost_backdrop_rgba_with_scratch(
        &mut dst_b,
        w,
        h,
        &glass_src,
        glass_w,
        glass_h,
        glass_crop,
        360,
        140,
        220,
        32,
        &mut scratch,
    );

    fn measure_pair<FA, FB>(label: &str, iters: usize, mut baseline: FA, mut opt: FB)
    where
        FA: FnMut(),
        FB: FnMut(),
    {
        let mut a_us = [0u128; 2];
        let mut b_us = [0u128; 2];
        for pair in 0..2 {
            let t0 = Instant::now();
            for _ in 0..iters {
                baseline();
            }
            a_us[pair] = t0.elapsed().as_micros();

            let t1 = Instant::now();
            for _ in 0..iters {
                opt();
            }
            b_us[pair] = t1.elapsed().as_micros();
        }
        let a_avg = (a_us[0] + a_us[1]) as f64 / (2.0 * iters as f64);
        let b_avg = (b_us[0] + b_us[1]) as f64 / (2.0 * iters as f64);
        let speedup = a_avg / b_avg.max(0.001);
        println!(
            "{label}: baseline={a_avg:.1} us/frame (pairs={a_us:?}) -> opt={b_avg:.1} us/frame (pairs={b_us:?}) => {speedup:.2}x"
        );
    }

    measure_pair(
        "1920x1080 opaque composite",
        20,
        || {
            reference_composite_layer_rgba(
                black_box(&mut dst_a),
                w,
                h,
                full,
                black_box(&win_mixed),
                w,
                h,
                full,
                0,
                0,
                255,
                false,
            );
        },
        || {
            composite_layer_rgba(
                black_box(&mut dst_b),
                w,
                h,
                full,
                black_box(&win_mixed),
                w,
                h,
                full,
                0,
                0,
                255,
                false,
            );
        },
    );
    assert_eq!(dst_a, dst_b);

    dst_a.copy_from_slice(&bg);
    dst_b.copy_from_slice(&bg);
    measure_pair(
        "1920x1080 mixed translucent composite (op=255)",
        20,
        || {
            reference_composite_layer_rgba(
                black_box(&mut dst_a),
                w,
                h,
                full,
                black_box(&win_mixed),
                w,
                h,
                full,
                0,
                0,
                255,
                true,
            );
        },
        || {
            composite_layer_rgba(
                black_box(&mut dst_b),
                w,
                h,
                full,
                black_box(&win_mixed),
                w,
                h,
                full,
                0,
                0,
                255,
                true,
            );
        },
    );
    assert_eq!(dst_a, dst_b);

    dst_a.copy_from_slice(&bg);
    dst_b.copy_from_slice(&bg);
    measure_pair(
        "1920x1080 faded translucent composite (op=200)",
        20,
        || {
            reference_composite_layer_rgba(
                black_box(&mut dst_a),
                w,
                h,
                full,
                black_box(&win_mixed),
                w,
                h,
                full,
                0,
                0,
                200,
                true,
            );
        },
        || {
            composite_layer_rgba(
                black_box(&mut dst_b),
                w,
                h,
                full,
                black_box(&win_mixed),
                w,
                h,
                full,
                0,
                0,
                200,
                true,
            );
        },
    );
    assert_eq!(dst_a, dst_b);

    dst_a.copy_from_slice(&bg);
    dst_b.copy_from_slice(&bg);
    measure_pair(
        "1200x800 Liquid Glass frost r=16 (with scratch)",
        5,
        || {
            let snap = dst_a.to_vec();
            reference_frost_backdrop_from_rgba(
                black_box(&snap),
                black_box(&mut dst_a),
                w,
                h,
                black_box(&glass_src),
                glass_w,
                glass_h,
                glass_crop,
                360,
                140,
                220,
                16,
            );
        },
        || {
            frost_backdrop_rgba_with_scratch(
                black_box(&mut dst_b),
                w,
                h,
                black_box(&glass_src),
                glass_w,
                glass_h,
                glass_crop,
                360,
                140,
                220,
                16,
                &mut scratch,
            );
        },
    );
    assert_eq!(dst_a, dst_b);

    dst_a.copy_from_slice(&bg);
    dst_b.copy_from_slice(&bg);
    measure_pair(
        "1200x800 Liquid Glass frost r=32 (with scratch)",
        3,
        || {
            let snap = dst_a.to_vec();
            reference_frost_backdrop_from_rgba(
                black_box(&snap),
                black_box(&mut dst_a),
                w,
                h,
                black_box(&glass_src),
                glass_w,
                glass_h,
                glass_crop,
                360,
                140,
                220,
                32,
            );
        },
        || {
            frost_backdrop_rgba_with_scratch(
                black_box(&mut dst_b),
                w,
                h,
                black_box(&glass_src),
                glass_w,
                glass_h,
                glass_crop,
                360,
                140,
                220,
                32,
                &mut scratch,
            );
        },
    );
    assert_eq!(dst_a, dst_b);

    // Full 1200x800 Liquid Glass window-drag dirty-rect rebuild (frost r=16 + SrcOver blend).
    let clip = PixelRect::new(360, 140, glass_w, glass_h);
    let read_bounds = clip.expand_clamped(16, w, h).unwrap();
    let glass_layer = PlannedLayer {
        window_id: HostWindowId(1),
        backing_gen: 1,
        content_rev: 1,
        needs_upload: false,
        dst_x: 360,
        dst_y: 140,
        src_crop: glass_crop,
        opacity: 220,
        translucent: true,
        backdrop_blur_radius: 16,
        protected: false,
        has_backdrop_effect: true,
        backdrop_margin_px: 16,
        protected_fallback_rgba: [24, 28, 36, 255],
        substitutes_protected: false,
    };
    dst_a.copy_from_slice(&bg);
    dst_b.copy_from_slice(&bg);
    measure_pair(
        "1200x800 Liquid Glass drag rebuild r=16 (with scratch vs scalar+alloc baseline)",
        5,
        || {
            let rb = read_bounds.union(clip);
            let work_w = rb.width;
            let work_h = rb.height;
            let work_stride = work_w as usize * 4;
            let stride = w as usize * 4;
            let mut work = vec![0u8; work_stride * work_h as usize];
            for wy in 0..work_h {
                let sy = (rb.y + wy) as usize * stride + rb.x as usize * 4;
                let dy = wy as usize * work_stride;
                work[dy..dy + work_stride].copy_from_slice(&bg[sy..sy + work_stride]);
            }
            let lx = glass_layer.dst_x - rb.x as i32;
            let ly = glass_layer.dst_y - rb.y as i32;
            let snap = work.clone();
            reference_frost_backdrop_from_rgba(
                &snap, &mut work, work_w, work_h, &glass_src, glass_w, glass_h, glass_crop, lx, ly,
                220, 16,
            );
            reference_composite_layer_rgba(
                &mut work,
                work_w,
                work_h,
                PixelRect::new(0, 0, work_w, work_h),
                &glass_src,
                glass_w,
                glass_h,
                glass_crop,
                lx,
                ly,
                220,
                true,
            );
            let copy_x_off = (clip.x - rb.x) as usize * 4;
            let copy_bytes = clip.width as usize * 4;
            for y in clip.y..clip.bottom() {
                let wy = (y - rb.y) as usize;
                let src_off = wy * work_stride + copy_x_off;
                let dst_off = y as usize * stride + clip.x as usize * 4;
                dst_a[dst_off..dst_off + copy_bytes]
                    .copy_from_slice(&work[src_off..src_off + copy_bytes]);
            }
        },
        || {
            rebuild_damaged_rect_with_scratch(
                black_box(&mut dst_b),
                w,
                h,
                clip,
                read_bounds,
                black_box(&bg),
                core::slice::from_ref(&glass_layer),
                |_, _| Some((&glass_src, glass_w, glass_h)),
                &mut scratch,
            );
        },
    );
    assert_eq!(dst_a, dst_b);
}
