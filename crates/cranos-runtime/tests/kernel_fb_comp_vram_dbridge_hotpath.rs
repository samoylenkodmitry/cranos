#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::compositor::PixelRect;
use cranos_runtime::desktop_host_openai_hotpath::LiveContainerView;
use cranos_runtime::gpu_hal_arch::GpuArch;
use cranos_runtime::host_desktop::{BridgeStatus, DisplayRectPx, MAX_SNAPSHOT_BYTES};
use cranos_runtime::kernel_core_loop_hotpath::GpuHalDeviceRow;
use cranos_runtime::kernel_fb_comp_vram_dbridge_hotpath::{
    DisplayPipelineTelemetryView, GpuHalDeviceRowBuf, LOCK_SCREEN_CLOCK_INTERVAL_NS,
    LiveContainerViewBuf, append_display_pipeline_telemetry_fields_into,
    desktop_bridge_fallback_live_bounds, desktop_bridge_validate_display_capture,
    desktop_bridge_validate_native_crop, fb_clip_signed_rect_i32, fb_clip_signed_rect_i64,
    fb_darken_shadow_row_u32, fb_step_live_pointer, fb_ui_present_avg_us,
    gpu_comp_aligned_rect_bytes, gpu_comp_clamp_backdrop_radius, gpu_comp_clip_layer_blit,
    gpu_comp_plan_work_scratch, gpu_hal_cbuf0_size, gpu_hal_clamp_launch_dim,
    lock_screen_enter_enabled, lock_screen_logical_area, lock_screen_next_clock_deadline,
    lock_screen_should_poll_clock, remote_window_copy_rgba_into, remote_window_elapsed_us,
    remote_window_is_valid_input_kind, remote_window_validate_frame_payload,
    vram_align_alloc_request, vram_clamp_chunk_deadline_us, vram_compositor_is_recent,
    vram_ewma_us_per_token, vram_gpu_step_budget_ns,
};
use cranos_runtime::surface::Binding;

#[allow(unsafe_code)]
mod alloc_impl {
    use super::*;

    thread_local! {
        static COUNTING: Cell<bool> = const { Cell::new(false) };
        static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
        static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
    }

    pub struct CountingAlloc;

    #[global_allocator]
    static GLOBAL: CountingAlloc = CountingAlloc;

    unsafe impl GlobalAlloc for CountingAlloc {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let ptr = unsafe { System.alloc(layout) };
            let _ = COUNTING.try_with(|c| {
                if c.get() {
                    let _ = ALLOC_COUNT.try_with(|n| n.set(n.get() + 1));
                    let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size()));
                }
            });
            ptr
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) };
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            let out = unsafe { System.realloc(ptr, layout, new_size) };
            let _ = COUNTING.try_with(|c| {
                if c.get() {
                    let _ = ALLOC_COUNT.try_with(|n| n.set(n.get() + 1));
                    let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + new_size));
                }
            });
            out
        }
    }

    pub fn touch_tls() {
        COUNTING.with(|c| c.set(false));
        ALLOC_COUNT.with(|n| n.set(0));
        ALLOC_BYTES.with(|b| b.set(0));
    }

    pub fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
        touch_tls();
        COUNTING.with(|c| c.set(true));
        let res = f();
        COUNTING.with(|c| c.set(false));
        let count = ALLOC_COUNT.with(Cell::get);
        let bytes = ALLOC_BYTES.with(Cell::get);
        (res, count, bytes)
    }
}

use alloc_impl::measure_allocs;

#[inline]
fn mix_u64(mut acc: u64, v: u64) -> u64 {
    acc ^= v.wrapping_add(0x9E37_79B9_7F4A_7C15);
    acc = acc.rotate_left(27).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    acc ^ (acc >> 31)
}

#[inline]
fn mix_bytes(mut acc: u64, bytes: &[u8]) -> u64 {
    let (chunks, rem) = bytes.as_chunks::<8>();
    for c in chunks {
        acc = mix_u64(acc, u64::from_le_bytes(*c));
    }
    if !rem.is_empty() {
        let mut tail = [0u8; 8];
        tail[..rem.len()].copy_from_slice(rem);
        acc = mix_u64(acc, u64::from_le_bytes(tail));
    }
    mix_u64(acc, bytes.len() as u64)
}

#[inline]
fn mix_u32_slice(mut acc: u64, words: &[u32]) -> u64 {
    let (chunks, rem) = words.as_chunks::<2>();
    for c in chunks {
        let packed = (c[0] as u64) | ((c[1] as u64) << 32);
        acc = mix_u64(acc, packed);
    }
    for &w in rem {
        acc = mix_u64(acc, w as u64);
    }
    mix_u64(acc, words.len() as u64)
}

fn scalar_darken_shadow_row_ref(row: &mut [u32], cover: &[u8], strength: u32) {
    let n = row.len().min(cover.len());
    for (px, &c) in row[..n].iter_mut().zip(&cover[..n]) {
        let keep =
            256u32.saturating_sub((u32::from(c).saturating_mul(strength).saturating_add(127)) >> 8);
        let outer = ((*px & 0x00FF_00FF).wrapping_mul(keep) >> 8) & 0x00FF_00FF;
        let inner = ((*px & 0x0000_FF00).wrapping_mul(keep) >> 8) & 0x0000_FF00;
        *px = outer | inner;
    }
}

fn make_gpu_row(idx: u8) -> GpuHalDeviceRow {
    let arch = match idx % 4 {
        0 => GpuArch::TuringSm75,
        1 => GpuArch::AmpereSm86,
        2 => GpuArch::AdaSm89,
        _ => GpuArch::Other,
    };
    GpuHalDeviceRow {
        bus: idx.wrapping_add(1),
        dev: idx & 31,
        func: idx & 7,
        vendor_id: 0x10DE,
        device_id: 0x1F15u16.wrapping_add(idx as u16),
        arch,
        classes: arch.classes(),
        compute_driver_ready: arch == GpuArch::TuringSm75,
    }
}

fn make_live_view(idx: usize) -> LiveContainerView {
    LiveContainerView {
        app_index: Some(idx % 7),
        binding: Binding {
            instance: (idx as u64) + 1,
            surface: ((idx as u64) * 3) + 2,
        },
    }
}

fn format_telemetry_fields_ref(view: &DisplayPipelineTelemetryView) -> String {
    format!(
        "\"fb_avg_us\":{},\"fb_gpu_blits\":{},\"fb_cpu_blits\":{},\"comp_work_scratch\":{},\"vram_chunk_deadline_us\":{},\"vram_measured_us_per_tok\":{},\"remote_frames\":{},\"bridge_snapshots_served\":{},\"lock_covers_desktop\":{}",
        view.fb_avg_us,
        view.fb_gpu_blits,
        view.fb_cpu_blits,
        view.comp_work_scratch,
        view.vram_chunk_deadline_us,
        view.vram_measured_us_per_tok,
        view.remote_frames,
        view.bridge_snapshots_served,
        view.lock_covers_desktop,
    )
}

#[test]
fn fb_darken_clip_pointer_bit_exact_parity() {
    for len in 0..=67usize {
        let mut base = Vec::with_capacity(len);
        let mut cov = Vec::with_capacity(len);
        for i in 0..len {
            let r = ((i * 37 + 11) & 0xFF) as u32;
            let g = ((i * 73 + 29) & 0xFF) as u32;
            let b = ((i * 19 + 101) & 0xFF) as u32;
            base.push((r << 16) | (g << 8) | b);
            cov.push(if i % 7 < 3 {
                0
            } else {
                ((i * 53 + 7) & 0xFF) as u8
            });
        }
        for &strength in &[0u32, 1, 42, 128, 255] {
            let mut fast = base.clone();
            let mut slow = base.clone();
            fb_darken_shadow_row_u32(&mut fast, &cov, strength);
            scalar_darken_shadow_row_ref(&mut slow, &cov, strength);
            assert_eq!(fast, slow, "mismatch len={len} strength={strength}");
        }
    }

    assert_eq!(
        fb_clip_signed_rect_i32(-10, -5, 40, 30, 1920, 1080),
        Some((0, 0, 30, 25))
    );
    assert_eq!(
        fb_clip_signed_rect_i32(1900, 1070, 50, 50, 1920, 1080),
        Some((1900, 1070, 1920, 1080))
    );
    assert_eq!(fb_clip_signed_rect_i32(1920, 0, 10, 10, 1920, 1080), None);
    assert_eq!(fb_clip_signed_rect_i32(10, 10, 0, 10, 1920, 1080), None);

    assert_eq!(
        fb_clip_signed_rect_i64(-100, 20, 300, 100, 1920, 1080),
        Some((0, 20, 200, 120))
    );
    assert_eq!(
        fb_clip_signed_rect_i64(i64::MAX - 10, 0, 100, 50, 1920, 1080),
        None
    );

    assert_eq!(
        fb_step_live_pointer(100, 200, -150, 1000, None, 1920, 1080),
        (0, 1079)
    );
    assert_eq!(
        fb_step_live_pointer(0, 0, 0, 0, Some((16_384, 32_767)), 1920, 1080),
        (959, 1079)
    );
    assert_eq!(fb_ui_present_avg_us(12_000, 10, 2), 1_000);
    assert_eq!(fb_ui_present_avg_us(12_000, 0, 0), 0);
}

#[test]
fn gpu_compositor_work_scratch_layer_clip_and_radius_parity() {
    let dmg = PixelRect::new(100, 100, 200, 150);
    let rb = PixelRect::new(80, 80, 240, 190);
    let aligned = gpu_comp_aligned_rect_bytes(rb.width, rb.height);
    assert_eq!(aligned, ((240u64 * 190 * 4) + 4095) & !4095);

    let plan_fit = gpu_comp_plan_work_scratch(
        rb,
        dmg,
        0x1000_0000,
        1920,
        Some((0x2000_0000, aligned * 2 + 4096)),
    );
    assert!(plan_fit.fits_work_scratch);
    assert!(plan_fit.use_work_scratch);
    assert_eq!(plan_fit.target_va, 0x2000_0000 + aligned + 4096);
    assert_eq!(plan_fit.target_pitch_px, 240);
    assert_eq!((plan_fit.offset_x, plan_fit.offset_y), (80, 80));
    assert_eq!(
        (
            plan_fit.bounds_x0,
            plan_fit.bounds_y0,
            plan_fit.bounds_x1,
            plan_fit.bounds_y1
        ),
        (0, 0, 240, 190)
    );

    let plan_same = gpu_comp_plan_work_scratch(
        dmg,
        dmg,
        0x1000_0000,
        1920,
        Some((0x2000_0000, 8 * 1024 * 1024)),
    );
    assert!(!plan_same.use_work_scratch);
    assert_eq!(plan_same.target_va, 0x1000_0000);
    assert_eq!(plan_same.target_pitch_px, 1920);
    assert_eq!((plan_same.bounds_x0, plan_same.bounds_y0), (100, 100));
    assert_eq!((plan_same.bounds_x1, plan_same.bounds_y1), (300, 250));

    let plan_nofit =
        gpu_comp_plan_work_scratch(rb, dmg, 0x1000_0000, 1920, Some((0x2000_0000, aligned)));
    assert!(!plan_nofit.fits_work_scratch);
    assert!(!plan_nofit.use_work_scratch);

    let blit = gpu_comp_clip_layer_blit(
        60,
        70,
        PixelRect::new(4, 6, 300, 200),
        1920,
        1080,
        rb,
        plan_fit.offset_x,
        plan_fit.offset_y,
    )
    .expect("visible layer blit");
    assert_eq!(blit.src_x, 4 + 20);
    assert_eq!(blit.src_y, 6 + 10);
    assert_eq!(blit.target_x, 0);
    assert_eq!(blit.target_y, 0);
    assert_eq!((blit.width, blit.height), (240, 190));

    assert_eq!(gpu_comp_clamp_backdrop_radius(12, 24, 48), 24);
    assert_eq!(gpu_comp_clamp_backdrop_radius(64, 16, 48), 48);
    assert_eq!(gpu_comp_clamp_backdrop_radius(500, 200, 300), 255);
}

#[test]
fn gpu_hal_vram_remote_dbridge_lock_parity_and_inline_buffers() {
    let (len_inline, allocs_inline, bytes_inline) = measure_allocs(|| {
        let mut buf = GpuHalDeviceRowBuf::new();
        for i in 0..8u8 {
            buf.push(make_gpu_row(i));
        }
        buf.len()
    });
    assert_eq!(len_inline, 8);
    assert_eq!((allocs_inline, bytes_inline), (0, 0));

    let mut gpu_buf = GpuHalDeviceRowBuf::new();
    for i in 0..14u8 {
        gpu_buf.push(make_gpu_row(i));
    }
    assert_eq!(gpu_buf.len(), 14);
    for i in 0..14u8 {
        assert_eq!(gpu_buf.as_slice()[i as usize].bus, i + 1);
    }
    gpu_buf.clear();
    assert!(gpu_buf.is_empty());
    assert_eq!(gpu_hal_clamp_launch_dim(0), 1);
    assert_eq!(gpu_hal_clamp_launch_dim(128), 128);
    assert_eq!(gpu_hal_cbuf0_size(0x80), 0x180);
    assert_eq!(gpu_hal_cbuf0_size(0x400), 0x400);

    assert_eq!(vram_clamp_chunk_deadline_us(0, 8_000, 1_000, 64_000), 8_000);
    assert_eq!(
        vram_clamp_chunk_deadline_us(500, 8_000, 1_000, 64_000),
        1_000
    );
    assert_eq!(
        vram_clamp_chunk_deadline_us(99_999, 8_000, 1_000, 64_000),
        64_000
    );
    assert_eq!(vram_ewma_us_per_token(0, 0, 500), None);
    assert_eq!(vram_ewma_us_per_token(0, 4, 8_000), Some(2_000));
    assert_eq!(vram_ewma_us_per_token(2_000, 4, 16_000), Some(2_500));
    assert_eq!(vram_gpu_step_budget_ns(8_000), 8_000_000);
    assert_eq!(vram_gpu_step_budget_ns(30_000), 12_000_000);
    assert_eq!(vram_align_alloc_request(100, 64, 0), Some((256, 256)));
    assert_eq!(vram_align_alloc_request(100, 64, 6), Some((4096, 4096)));
    assert_eq!(vram_align_alloc_request(5000, 4096, 0), Some((8192, 4096)));
    assert_eq!(vram_align_alloc_request(u64::MAX, 4096, 0), None);
    assert!(vram_compositor_is_recent(1_000, 900, 250));
    assert!(!vram_compositor_is_recent(1_000, 0, 250));

    assert!(remote_window_validate_frame_payload(4096, 4096));
    assert!(!remote_window_validate_frame_payload(4095, 4096));
    assert!(remote_window_is_valid_input_kind(2));
    assert!(remote_window_is_valid_input_kind(3));
    assert!(remote_window_is_valid_input_kind(4));
    assert!(!remote_window_is_valid_input_kind(1));
    assert!(!remote_window_is_valid_input_kind(5));
    assert_eq!(remote_window_elapsed_us(10_000, 25_500), 15);
    assert_eq!(remote_window_elapsed_us(25_500, 10_000), 0);

    let (views_inline, v_allocs, v_bytes) = measure_allocs(|| {
        let mut views = LiveContainerViewBuf::new();
        for i in 0..16 {
            views.push(make_live_view(i));
        }
        views.len()
    });
    assert_eq!(views_inline, 16);
    assert_eq!((v_allocs, v_bytes), (0, 0));

    let mut spill_views = LiveContainerViewBuf::new();
    for i in 0..24 {
        spill_views.push(make_live_view(i));
    }
    assert_eq!(spill_views.len(), 24);
    assert_eq!(spill_views.as_slice()[23].binding.instance, 24);

    assert_eq!(
        desktop_bridge_fallback_live_bounds(2560, 1440, 1920, 1080, 32),
        DisplayRectPx {
            x: 0,
            y: 32,
            width: 1920,
            height: 1080,
        }
    );
    assert_eq!(
        desktop_bridge_validate_display_capture(1920, 1080, MAX_SNAPSHOT_BYTES, MAX_SNAPSHOT_BYTES),
        Ok(1920 * 1080 * 4)
    );
    assert_eq!(
        desktop_bridge_validate_display_capture(1920, 1080, 1024, MAX_SNAPSHOT_BYTES),
        Err(BridgeStatus::BufferTooSmall)
    );
    assert_eq!(
        desktop_bridge_validate_native_crop(
            DisplayRectPx {
                x: 10,
                y: 20,
                width: 640,
                height: 480,
            },
            1920,
            1080,
            1920 * 1080,
            MAX_SNAPSHOT_BYTES,
            MAX_SNAPSHOT_BYTES,
        ),
        Ok((640 * 4, 640 * 480 * 4))
    );

    assert!(lock_screen_should_poll_clock(100, 100, false));
    assert!(!lock_screen_should_poll_clock(99, 100, false));
    assert!(lock_screen_should_poll_clock(99, 100, true));
    assert_eq!(
        lock_screen_next_clock_deadline(500),
        500 + LOCK_SCREEN_CLOCK_INTERVAL_NS
    );
    assert_eq!(lock_screen_logical_area(1920, 1080, 1.5), (1280.0, 720.0));
    assert_eq!(
        lock_screen_logical_area(1920, 1080, f32::NAN),
        (1920.0, 1080.0)
    );
    assert!(lock_screen_enter_enabled(true, false, 6));
    assert!(!lock_screen_enter_enabled(true, true, 6));
    assert!(!lock_screen_enter_enabled(true, false, 0));
    assert!(!lock_screen_enter_enabled(false, false, 6));
}

#[test]
fn embedded_telemetry_append_preserves_prefix_and_is_bit_exact() {
    let view = DisplayPipelineTelemetryView {
        fb_avg_us: 412,
        fb_gpu_blits: 12_345,
        fb_cpu_blits: 67,
        comp_work_scratch: true,
        vram_chunk_deadline_us: 8_000,
        vram_measured_us_per_tok: 2_350,
        remote_frames: 98,
        bridge_snapshots_served: 421,
        lock_covers_desktop: false,
    };
    let expected_suffix = format_telemetry_fields_ref(&view);
    let mut out = String::with_capacity(512);
    out.push_str("{\"section\":\"display\",");
    let (_, allocs, bytes) = measure_allocs(|| {
        append_display_pipeline_telemetry_fields_into(&mut out, &view);
    });
    assert_eq!((allocs, bytes), (0, 0));
    assert!(
        out.starts_with("{\"section\":\"display\","),
        "non-clearing append must preserve prefix"
    );
    assert_eq!(out, format!("{{\"section\":\"display\",{expected_suffix}"));
}

#[test]
fn adversarial_720_probes_fail_closed_zero_panics() {
    let mut probes = 0usize;
    let mut row = [0x00AB_CDEFu32; 19];
    let mut cov = [0u8; 23];

    let edge_i32 = [i32::MIN, -1_000_000, -1, 0, 1, 100, i32::MAX];
    let edge_u32 = [0u32, 1, 64, 1920, u32::MAX / 2, u32::MAX];
    for &x in &edge_i32 {
        for &w in &edge_i32 {
            for &fw in &edge_u32 {
                let _ = fb_clip_signed_rect_i32(x, x, w, w, fw, fw);
                let _ = fb_clip_signed_rect_i64(
                    x as i64 * 1000,
                    x as i64,
                    w as i64 * 1000,
                    w as i64,
                    fw,
                    fw,
                );
                probes += 2;
            }
        }
    }

    for i in 0..120u32 {
        cov[(i as usize) % cov.len()] = (i * 31) as u8;
        let strength = match i % 5 {
            0 => 0,
            1 => 255,
            2 => 256,
            3 => 10_000,
            _ => u32::MAX,
        };
        fb_darken_shadow_row_u32(&mut row, &cov, strength);
        let _ = fb_step_live_pointer(
            i.wrapping_mul(99_999),
            u32::MAX - i,
            if i % 2 == 0 { i32::MAX } else { i32::MIN },
            if i % 3 == 0 { i32::MIN } else { 42 },
            if i % 4 == 0 {
                Some((u16::MAX, (i & 0xFFFF) as u16))
            } else {
                None
            },
            if i % 7 == 0 { 0 } else { 3840 },
            if i % 9 == 0 { 0 } else { 2160 },
        );
        let rb = PixelRect::new(i * 17, i * 13, i * 100, i * 100);
        let dmg = PixelRect::new(i * 19, i * 11, i * 50, i * 50);
        let plan = gpu_comp_plan_work_scratch(
            rb,
            dmg,
            u64::MAX - i as u64,
            1920,
            if i % 2 == 0 {
                Some((u64::MAX - 4096, 8192))
            } else {
                None
            },
        );
        let _ = gpu_comp_clip_layer_blit(
            if i % 2 == 0 {
                i32::MIN
            } else {
                (i as i32) * 10
            },
            if i % 3 == 0 {
                i32::MAX
            } else {
                -(i as i32) * 10
            },
            PixelRect::new(u32::MAX - 10, 0, i * 5, i * 7),
            if i % 5 == 0 { 0 } else { 3840 },
            2160,
            rb,
            plan.offset_x,
            plan.offset_y,
        );
        let _ = gpu_comp_clamp_backdrop_radius(u32::MAX, (i & 0xFF) as u8, i * 7);
        let align = if i % 6 == 0 {
            (1u64 << 63) + 1
        } else if i % 6 == 1 {
            0
        } else {
            1u64 << (i % 20)
        };
        let sz = if i % 5 == 0 {
            u64::MAX
        } else {
            (i as u64) * 4097
        };
        let _ = vram_align_alloc_request(sz, align, (i % 3) as u8);
        let _ = vram_ewma_us_per_token(u64::MAX, i as usize, u64::MAX);
        let _ = vram_gpu_step_budget_ns(u64::MAX);
        let _ = desktop_bridge_validate_display_capture(
            if i % 4 == 0 { u32::MAX } else { i * 16 },
            if i % 3 == 0 { u32::MAX } else { i * 9 },
            (i as usize) * 4096,
            MAX_SNAPSHOT_BYTES,
        );
        let _ = desktop_bridge_validate_native_crop(
            DisplayRectPx {
                x: if i % 5 == 0 { u32::MAX } else { i },
                y: i,
                width: if i % 7 == 0 { u32::MAX } else { i * 8 },
                height: i * 4,
            },
            1920,
            1080,
            if i % 2 == 0 { 100 } else { 1920 * 1080 },
            (i as usize) * 4096,
            MAX_SNAPSHOT_BYTES,
        );
        let bad_scale = match i % 5 {
            0 => 0.0,
            1 => -2.0,
            2 => f32::NAN,
            3 => f32::INFINITY,
            _ => f32::NEG_INFINITY,
        };
        let (lw, lh) = lock_screen_logical_area(1920, 1080, bad_scale);
        assert!(lw.is_finite() && lh.is_finite());
        probes += 10;
    }

    assert!(
        probes >= 720,
        "expected >= 720 adversarial probes, ran {probes}"
    );
}

#[test]
fn steady_state_12k_zero_alloc_canary_all_domains() {
    let mut row = [0x0088_99AAu32; 128];
    let mut cover = [0u8; 128];
    for (i, c) in cover.iter_mut().enumerate() {
        *c = if i % 4 == 0 {
            0
        } else {
            ((i * 17) & 0xFF) as u8
        };
    }
    let src_rgba = vec![0x5Au8; 64 * 4];
    let mut dst_rgba = Vec::with_capacity(64 * 4);
    let mut json = String::with_capacity(512);
    let mut gpu_buf = GpuHalDeviceRowBuf::new();
    let mut view_buf = LiveContainerViewBuf::new();
    let dmg = PixelRect::new(100, 100, 400, 300);
    let rb = PixelRect::new(80, 80, 440, 340);

    let (checksum, allocs, bytes) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0..12_000u64 {
            fb_darken_shadow_row_u32(&mut row, &cover, 160);
            if let Some((x0, y0, x1, y1)) =
                fb_clip_signed_rect_i32((i as i32) & 63, -8, 640, 480, 1920, 1080)
            {
                acc = acc.wrapping_add((x0 ^ y0 ^ x1 ^ y1) as u64);
            }
            if let Some((x0, _, x1, _)) =
                fb_clip_signed_rect_i64(-10, (i as i64) & 31, 800, 600, 1920, 1080)
            {
                acc = acc.wrapping_add((x0 + x1) as u64);
            }
            let (px, py) = fb_step_live_pointer(500, 400, 3, -2, None, 1920, 1080);
            acc = acc.wrapping_add((px as u64) ^ (py as u64));
            acc = acc.wrapping_add(fb_ui_present_avg_us(i * 500, i + 1, 2));

            let plan = gpu_comp_plan_work_scratch(
                rb,
                dmg,
                0x1000_0000,
                1920,
                Some((0x2000_0000, 8 * 1024 * 1024)),
            );
            if let Some(blit) = gpu_comp_clip_layer_blit(
                120,
                120,
                PixelRect::new(0, 0, 320, 240),
                1920,
                1080,
                rb,
                plan.offset_x,
                plan.offset_y,
            ) {
                acc = acc.wrapping_add((blit.width as u64) + (blit.target_x as u64));
            }
            acc = acc.wrapping_add(gpu_comp_clamp_backdrop_radius(16, 24, 48) as u64);

            gpu_buf.clear();
            for g in 0..4u8 {
                gpu_buf.push(make_gpu_row(g));
            }
            acc = acc.wrapping_add(gpu_buf.len() as u64);
            acc = acc.wrapping_add(gpu_hal_cbuf0_size(0x100) as u64);
            acc = acc.wrapping_add(gpu_hal_clamp_launch_dim(0) as u64);

            let dl = vram_clamp_chunk_deadline_us(8_000, 8_000, 1_000, 64_000);
            let ewma = vram_ewma_us_per_token(2_000, 4, 8_400).unwrap_or(0);
            acc = acc.wrapping_add(vram_gpu_step_budget_ns(dl) ^ ewma);
            if let Some((sz, al)) = vram_align_alloc_request(65_536, 4096, 0) {
                acc = acc.wrapping_add(sz ^ al);
            }
            if vram_compositor_is_recent(10_000_000, 9_900_000, 250_000_000) {
                acc = acc.wrapping_add(1);
            }

            if remote_window_validate_frame_payload(256, 256)
                && remote_window_is_valid_input_kind(2)
            {
                remote_window_copy_rgba_into(&mut dst_rgba, &src_rgba);
                acc = acc.wrapping_add(remote_window_elapsed_us(1000, 4000));
            }

            view_buf.clear();
            for v in 0..8 {
                view_buf.push(make_live_view(v));
            }
            let fb_bounds = desktop_bridge_fallback_live_bounds(1280, 720, 1920, 1080, 32);
            acc = acc.wrapping_add((view_buf.len() as u64) + (fb_bounds.width as u64));
            if let Ok(len) = desktop_bridge_validate_display_capture(
                1920,
                1080,
                MAX_SNAPSHOT_BYTES,
                MAX_SNAPSHOT_BYTES,
            ) {
                acc = acc.wrapping_add(len as u64);
            }
            if let Ok((rb_len, tot)) = desktop_bridge_validate_native_crop(
                DisplayRectPx {
                    x: 16,
                    y: 32,
                    width: 640,
                    height: 480,
                },
                1920,
                1080,
                1920 * 1080,
                MAX_SNAPSHOT_BYTES,
                MAX_SNAPSHOT_BYTES,
            ) {
                acc = acc.wrapping_add((rb_len ^ tot) as u64);
            }

            if lock_screen_should_poll_clock(i, i, false) {
                acc = acc.wrapping_add(lock_screen_next_clock_deadline(i));
            }
            let (lw, _) = lock_screen_logical_area(1920, 1080, 1.5);
            if lock_screen_enter_enabled(true, false, 8) {
                acc = acc.wrapping_add(lw as u64);
            }

            json.clear();
            json.push_str("{\"k\":1,");
            append_display_pipeline_telemetry_fields_into(
                &mut json,
                &DisplayPipelineTelemetryView {
                    fb_avg_us: 320,
                    fb_gpu_blits: i,
                    fb_cpu_blits: 4,
                    comp_work_scratch: plan.use_work_scratch,
                    vram_chunk_deadline_us: dl,
                    vram_measured_us_per_tok: ewma,
                    remote_frames: i & 63,
                    bridge_snapshots_served: i & 127,
                    lock_covers_desktop: false,
                },
            );
            acc = acc.wrapping_add(json.len() as u64);
        }
        acc
    });

    assert_ne!(checksum, 0);
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "steady-state 12k canary across all 7 domains must allocate 0 bytes"
    );
}

#[test]
fn paired_abab_benchmarks_display_comp_vram_dbridge_lock() {
    fn run_abab<F1, F2>(name: &str, rounds: usize, mut slow: F1, mut fast: F2)
    where
        F1: FnMut() -> u64,
        F2: FnMut() -> u64,
    {
        // Warmup both legs once.
        let warm_s = black_box(slow());
        let warm_f = black_box(fast());
        assert_eq!(warm_s, warm_f, "{name}: warmup hash mismatch");

        let mut slow_ns = Vec::with_capacity(rounds);
        let mut fast_ns = Vec::with_capacity(rounds);
        let mut total_slow_allocs = 0usize;
        let mut total_slow_bytes = 0usize;
        let mut total_fast_allocs = 0usize;
        let mut total_fast_bytes = 0usize;

        for r in 0..rounds {
            if r % 2 == 0 {
                let t0 = Instant::now();
                let (hs, sa, sb) = measure_allocs(|| black_box(slow()));
                slow_ns.push(t0.elapsed().as_nanos() as u64);
                total_slow_allocs += sa;
                total_slow_bytes += sb;

                let t1 = Instant::now();
                let (hf, fa, fb) = measure_allocs(|| black_box(fast()));
                fast_ns.push(t1.elapsed().as_nanos() as u64);
                total_fast_allocs += fa;
                total_fast_bytes += fb;
                assert_eq!(hs, hf, "{name}: round {r} hash mismatch");
            } else {
                let t1 = Instant::now();
                let (hf, fa, fb) = measure_allocs(|| black_box(fast()));
                fast_ns.push(t1.elapsed().as_nanos() as u64);
                total_fast_allocs += fa;
                total_fast_bytes += fb;

                let t0 = Instant::now();
                let (hs, sa, sb) = measure_allocs(|| black_box(slow()));
                slow_ns.push(t0.elapsed().as_nanos() as u64);
                total_slow_allocs += sa;
                total_slow_bytes += sb;
                assert_eq!(hs, hf, "{name}: round {r} hash mismatch");
            }
        }

        slow_ns.sort_unstable();
        fast_ns.sort_unstable();
        let med_s = slow_ns[rounds / 2].max(1);
        let med_f = fast_ns[rounds / 2].max(1);
        let speedup = (med_s as f64) / (med_f as f64);
        println!(
            "ABAB {name}: slow_med={}us fast_med={}us speedup={:.2}x | allocs {} -> {} | bytes {} -> {}",
            med_s / 1_000,
            med_f / 1_000,
            speedup,
            total_slow_allocs / rounds,
            total_fast_allocs / rounds,
            total_slow_bytes / rounds,
            total_fast_bytes / rounds,
        );
        assert_eq!(
            total_fast_allocs, 0,
            "{name}: fast path must allocate 0 times"
        );
        assert_eq!(
            total_fast_bytes, 0,
            "{name}: fast path must allocate 0 bytes"
        );
    }

    // 1. 60 Hz Drop-Shadow Row Darkening (1920px typical window shadow with sparse borders).
    let mut row_init = vec![0u32; 1920];
    let mut cover = vec![0u8; 1920];
    for i in 0..1920usize {
        row_init[i] = (((i * 29) & 0xFF) << 16 | ((i * 53) & 0xFF) << 8 | ((i * 97) & 0xFF)) as u32;
        cover[i] = if (200..236).contains(&i) || (1684..1720).contains(&i) {
            (((i * 19) & 0x7F) + 64) as u8
        } else {
            0
        };
    }
    let mut row_s = row_init.clone();
    let mut row_f = row_init.clone();
    run_abab(
        "fb_darken_shadow_row_1920px",
        7,
        || {
            row_s.copy_from_slice(&row_init);
            for _ in 0..400 {
                scalar_darken_shadow_row_ref(&mut row_s, &cover, 144);
            }
            mix_u32_slice(0, &row_s)
        },
        || {
            row_f.copy_from_slice(&row_init);
            for _ in 0..400 {
                fb_darken_shadow_row_u32(&mut row_f, &cover, 144);
            }
            mix_u32_slice(0, &row_f)
        },
    );

    // 2. Stack-Inline GPU HAL + Live Container Buffers vs Per-Call Heap Vecs.
    let rows_in: [GpuHalDeviceRow; 4] = core::array::from_fn(|i| make_gpu_row(i as u8));
    let views_in: [LiveContainerView; 8] = core::array::from_fn(make_live_view);
    run_abab(
        "gpu_hal_and_dbridge_stack_bufs",
        7,
        || {
            let mut acc = 0u64;
            for _ in 0..15_000 {
                let mut g = Vec::new();
                for r in rows_in {
                    g.push(r);
                }
                let mut v = Vec::new();
                for item in views_in {
                    v.push(item);
                }
                acc = mix_u64(acc, (g.len() as u64) << 16 | (v.len() as u64));
                acc = mix_u64(acc, g[3].device_id as u64 ^ v[7].binding.surface);
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for _ in 0..15_000 {
                let mut g = GpuHalDeviceRowBuf::new();
                for r in rows_in {
                    g.push(r);
                }
                let mut v = LiveContainerViewBuf::new();
                for item in views_in {
                    v.push(item);
                }
                let gs = g.as_slice();
                let vs = v.as_slice();
                acc = mix_u64(acc, (gs.len() as u64) << 16 | (vs.len() as u64));
                acc = mix_u64(acc, gs[3].device_id as u64 ^ vs[7].binding.surface);
            }
            acc
        },
    );

    // 3. Remote Window Steady-State RGBA Present Reuse vs Per-Frame Vec Clone (64x64 RGBA tile).
    let frame_rgba = vec![0xA5u8; 64 * 64 * 4];
    let mut reused_present = Vec::with_capacity(frame_rgba.len());
    run_abab(
        "remote_window_copy_rgba_reuse",
        7,
        || {
            let mut acc = 0u64;
            for _ in 0..8_000 {
                let cloned = frame_rgba.clone();
                acc = mix_u64(acc, cloned.len() as u64);
                acc = mix_bytes(acc, &cloned[..64]);
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for _ in 0..8_000 {
                remote_window_copy_rgba_into(&mut reused_present, &frame_rgba);
                acc = mix_u64(acc, reused_present.len() as u64);
                acc = mix_bytes(acc, &reused_present[..64]);
            }
            acc
        },
    );

    // 4. Non-Clearing Embedded Display Telemetry JSON Append vs format! Allocation.
    let mut json_buf = String::with_capacity(512);
    run_abab(
        "display_pipeline_telemetry_append",
        7,
        || {
            let mut acc = 0u64;
            for i in 0..10_000u64 {
                let view = DisplayPipelineTelemetryView {
                    fb_avg_us: 300 + (i & 63),
                    fb_gpu_blits: 10_000 + i,
                    fb_cpu_blits: 12,
                    comp_work_scratch: (i & 1) == 0,
                    vram_chunk_deadline_us: 8_000,
                    vram_measured_us_per_tok: 2_100 + (i & 31),
                    remote_frames: i & 255,
                    bridge_snapshots_served: i,
                    lock_covers_desktop: false,
                };
                let mut s = String::from("{\"k\":1,");
                s.push_str(&format_telemetry_fields_ref(&view));
                acc = mix_bytes(acc, s.as_bytes());
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for i in 0..10_000u64 {
                let view = DisplayPipelineTelemetryView {
                    fb_avg_us: 300 + (i & 63),
                    fb_gpu_blits: 10_000 + i,
                    fb_cpu_blits: 12,
                    comp_work_scratch: (i & 1) == 0,
                    vram_chunk_deadline_us: 8_000,
                    vram_measured_us_per_tok: 2_100 + (i & 31),
                    remote_frames: i & 255,
                    bridge_snapshots_served: i,
                    lock_covers_desktop: false,
                };
                json_buf.clear();
                json_buf.push_str("{\"k\":1,");
                append_display_pipeline_telemetry_fields_into(&mut json_buf, &view);
                acc = mix_bytes(acc, json_buf.as_bytes());
            }
            acc
        },
    );

    // 5. 60 Hz Lock Screen Click Drain Swap Reuse vs Per-Click mem::take Reallocation.
    let mut click_queue_s: Vec<u8> = Vec::new();
    let mut click_queue_f: Vec<u8> = Vec::with_capacity(8);
    let mut click_drain_f: Vec<u8> = Vec::with_capacity(8);
    run_abab(
        "lock_screen_click_drain_swap",
        7,
        || {
            let mut acc = 0u64;
            for i in 0..25_000u64 {
                click_queue_s.push((i & 7) as u8);
                click_queue_s.push(((i + 1) & 7) as u8);
                let pending = core::mem::take(&mut click_queue_s);
                for c in pending {
                    acc = mix_u64(acc, c as u64);
                }
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for i in 0..25_000u64 {
                click_queue_f.push((i & 7) as u8);
                click_queue_f.push(((i + 1) & 7) as u8);
                click_drain_f.clear();
                core::mem::swap(&mut click_queue_f, &mut click_drain_f);
                for c in click_drain_f.drain(..) {
                    acc = mix_u64(acc, c as u64);
                }
            }
            acc
        },
    );
}
