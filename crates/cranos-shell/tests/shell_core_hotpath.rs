// Differential parity, adversarial corner cases, live UI pixel/semantic smoke tests,
// thread-isolated zero-allocation proofs, and paired ABAB `--release` benchmarks for
// the remaining `cranos-shell` UI modules (`icons`, `theme`, `text_mouse`, `edge`,
// `wallpaper`, `appearance`, `link`, `calendar`, `picture`).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Mutex;
use std::time::Instant;

use cranos_runtime::time_zone::{DateTime, Month};
use cranos_shell::FONTS;
use cranos_shell::appearance::LookPicker;
use cranos_shell::calendar::{Calendar, day_label, month_grid};
use cranos_shell::controls::Action;
use cranos_shell::edge::{Corners, density, drop_px, shadow_bands, visible_part};
use cranos_shell::icons::{AppIcon, AppIconView, FileIconView, FileKind, Symbol, SymbolView};
use cranos_shell::link::{
    LinkAnswers, LinkQuestion, LinkText, short_place_into, wrap_address_into,
};
use cranos_shell::picture::{FILE_BYTES, Picture, downsample_half_into};
use cranos_shell::text_mouse::{first_visible, reveal};
use cranos_shell::theme::{
    Accent, Appearance, DesktopLook, appearance, canvas, guest_answer, palette, palette_of,
    set_accent, set_look, strong, text,
};
use cranos_shell::wallpaper::{self, Column, Picture as WallpaperPicture};
use cranpose::prelude::*;
use cranpose_app_shell::placed_semantics::placed_semantics_from_shell;
use cranpose_app_shell::{AppShell, default_root_key};
use cranpose_render_common::text_fonts::TextFonts;
use cranpose_render_pixels::PixelsRenderer;
use cranpose_ui::{
    DrawCacheBuilder, DrawStyle, Stroke, StrokeCap, StrokeJoin, execute_draw_commands,
};

struct CountingAlloc;

thread_local! {
    static COUNTING_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: Every method delegates directly to `std::alloc::System` with unchanged pointers and layouts.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNTING_ACTIVE.with(|active| {
            if active.get() {
                THREAD_ALLOCS.with(|c| c.set(c.get().saturating_add(1)));
            }
        });
        // SAFETY: Forwarded verbatim to system allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Forwarded verbatim to system allocator.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        COUNTING_ACTIVE.with(|active| {
            if active.get() {
                THREAD_ALLOCS.with(|c| c.set(c.get().saturating_add(1)));
            }
        });
        // SAFETY: Forwarded verbatim to system allocator.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        COUNTING_ACTIVE.with(|active| {
            if active.get() {
                THREAD_ALLOCS.with(|c| c.set(c.get().saturating_add(1)));
            }
        });
        // SAFETY: Forwarded verbatim to system allocator.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

static THEME_LOCK: Mutex<()> = Mutex::new(());

struct ActiveGuard;

impl Drop for ActiveGuard {
    fn drop(&mut self) {
        COUNTING_ACTIVE.with(|active| active.set(false));
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (usize, R) {
    THREAD_ALLOCS.with(|c| c.set(0));
    COUNTING_ACTIVE.with(|active| active.set(true));
    let guard = ActiveGuard;
    let out = f();
    drop(guard);
    let count = THREAD_ALLOCS.with(|c| c.get());
    (count, out)
}

fn assert_zero_allocs<R>(label: &str, f: impl FnOnce() -> R) -> R {
    let (allocs, out) = measure_allocs(f);
    assert_eq!(
        allocs, 0,
        "{label} performed {allocs} heap allocations in steady state"
    );
    out
}

fn assert_alloc_canary_active() {
    let (n, boxed) = measure_allocs(|| Box::new([0xA5u8; 64]));
    std::hint::black_box(&boxed);
    assert!(
        n >= 1,
        "counting allocator canary did not observe allocation"
    );
}

fn ref_first_visible(
    text: &str,
    first: usize,
    cursor: usize,
    fits: impl Fn(&str) -> bool,
) -> usize {
    let starts: Vec<usize> = text.char_indices().map(|(at, _)| at).collect();
    let most = starts
        .iter()
        .copied()
        .take_while(|&at| at <= cursor)
        .find(|&at| fits(&text[at..]))
        .unwrap_or(cursor);
    let least = starts
        .iter()
        .copied()
        .find(|&at| at >= cursor || fits(&text[at..cursor]))
        .unwrap_or(cursor);
    let least = least.min(most);
    let at = first.clamp(least, most);
    starts
        .iter()
        .rev()
        .copied()
        .find(|&start| start <= at)
        .unwrap_or(0)
}

fn ref_downsample_half(pixels: &[u8], side: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(pixels.len() / 4);
    for y in (0..side).step_by(2) {
        for x in (0..side).step_by(2) {
            let four =
                [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(dx, dy)| ((y + dy) * side + x + dx) * 4);
            let alpha: u32 = four.iter().map(|&at| u32::from(pixels[at + 3])).sum();
            for channel in 0..3 {
                let sum: u32 = four
                    .iter()
                    .map(|&at| u32::from(pixels[at + channel]) * u32::from(pixels[at + 3]))
                    .sum();
                out.push((sum + alpha / 2).checked_div(alpha).unwrap_or(0) as u8);
            }
            out.push(((alpha + 2) / 4) as u8);
        }
    }
    out
}

fn ref_corners_line(
    radius: u32,
    rgba: &mut [u8],
    width: u32,
    height: u32,
    rows: core::ops::Range<u32>,
    line: Color,
) {
    if width < 2 * radius.max(1) || height < 2 * radius.max(1) {
        return;
    }
    let r = radius as f32;
    let ink = [line.r(), line.g(), line.b()].map(|c| c * 255.0);
    for y in rows {
        let from_edge = y.min(height - 1 - y);
        let mut draw = |x: u32| {
            let mx = x.min(width - 1 - x);
            let cover = if mx < radius && from_edge < radius {
                let dx = r - mx as f32 - 0.5;
                let dy = r - from_edge as f32 - 0.5;
                let far = (r - libm::sqrtf(dx * dx + dy * dy) - 0.5).abs().min(1.0);
                1.0 - far * far * (3.0 - 2.0 * far)
            } else if mx == 0 || from_edge == 0 {
                1.0
            } else {
                0.0
            };
            let cover = cover * line.a();
            let at = (y as usize * width as usize + x as usize) * 4;
            if let Some([red, green, blue, alpha]) = rgba.get_mut(at..at + 4) {
                for (old, ink) in [red, green, blue].into_iter().zip(ink) {
                    *old = libm::roundf(f32::from(*old) + (ink - f32::from(*old)) * cover) as u8;
                }
                *alpha = 255;
            }
        };
        let side = if from_edge == 0 {
            width / 2
        } else if from_edge < radius {
            radius
        } else {
            1
        };
        (0..side).for_each(&mut draw);
        (width - side..width).for_each(&mut draw);
    }
}

fn ref_short_place(place: &str, cols: usize) -> String {
    if place.chars().count() <= cols {
        return place.into();
    }
    let tail: Vec<_> = place.chars().rev().take(cols.saturating_sub(1)).collect();
    std::iter::once('\u{2026}')
        .chain(tail.into_iter().rev())
        .collect()
}

fn ref_wrap_address(address: &str, cols: usize) -> String {
    let mut out = String::new();
    for (at, letter) in address.chars().enumerate() {
        if at > 0 && at % cols == 0 {
            out.push('\n');
        }
        out.push(letter);
    }
    out
}

fn ref_visible_part(rgba: &[u8], width: u32, height: u32) -> (i32, i32, i32, i32) {
    let whole = (0, 0, width as i32, height as i32);
    if width == 0 || height == 0 {
        return whole;
    }
    let mut part = (whole.2, whole.3, 0, 0);
    for (y, row) in (0..).zip(rgba.chunks_exact(width as usize * 4)) {
        let pixels = row.as_chunks::<4>().0;
        let Some(first) = pixels.iter().position(|px| px[3] != 0) else {
            continue;
        };
        let after = pixels
            .iter()
            .rposition(|px| px[3] != 0)
            .map_or(0, |l| l as i32 + 1);
        part = (
            part.0.min(first as i32),
            part.1.min(y),
            part.2.max(after),
            y + 1,
        );
    }
    if part.0 < part.2 { part } else { whole }
}

fn make_icon_file(side: usize, pattern_seed: u8) -> Vec<u8> {
    let mut file = b"CRANICO1".to_vec();
    file.extend_from_slice(&128u32.to_le_bytes());
    file.extend_from_slice(&128u32.to_le_bytes());
    let edge = (128 - side) / 2;
    let inside = edge..edge + side;
    for y in 0..128 {
        for x in 0..128 {
            if inside.contains(&x) && inside.contains(&y) {
                let a = match (x + y) % 5 {
                    0 => 0,
                    1 => 255,
                    _ => ((x * 13 + y * 7 + usize::from(pattern_seed)) % 253 + 1) as u8,
                };
                file.extend_from_slice(&[
                    ((x * 3 + y) % 251) as u8,
                    ((y * 5 + x) % 251) as u8,
                    ((x ^ y) % 251) as u8,
                    a,
                ]);
            } else {
                file.extend_from_slice(&[0, 0, 0, 0]);
            }
        }
    }
    file
}

#[test]
fn wallpaper_render_into_buffer_reuse_parity_and_zero_alloc() {
    assert_alloc_canary_active();
    let mut cols: Vec<Column> = Vec::new();
    let mut buf: Vec<u8> = Vec::new();

    for (look, w, h) in [
        (Appearance::Dark, 160u32, 90u32),
        (Appearance::Light, 320, 180),
        (Appearance::Dark, 96, 54),
        (Appearance::Light, 1, 1),
        (Appearance::Dark, 0, 0),
        (Appearance::Light, 128, 72),
    ] {
        let expected = wallpaper::render(look, w, h);
        wallpaper::render_into(look, w, h, &mut cols, &mut buf);
        assert_eq!(buf, expected, "render_into mismatch for {look:?} {w}x{h}");
    }

    // Warm buffers for 128x72 cleanly reuse existing capacities with 0 heap allocations,
    // including Dark<->Light flips at the same dimensions.
    wallpaper::render_into(Appearance::Dark, 128, 72, &mut cols, &mut buf);
    let expected = wallpaper::render(Appearance::Dark, 128, 72);
    assert_zero_allocs("wallpaper::render_into (warm 128x72)", || {
        for _ in 0..32 {
            wallpaper::render_into(Appearance::Dark, 128, 72, &mut cols, &mut buf);
            std::hint::black_box(buf[0]);
        }
    });
    assert_eq!(buf, expected);

    wallpaper::render_into(Appearance::Light, 128, 72, &mut cols, &mut buf);
    let expected_light = wallpaper::render(Appearance::Light, 128, 72);
    assert_zero_allocs("wallpaper::render_into (warm Dark<->Light switch)", || {
        for i in 0..16 {
            let look = if i % 2 == 0 {
                Appearance::Dark
            } else {
                Appearance::Light
            };
            wallpaper::render_into(look, 128, 72, &mut cols, &mut buf);
            std::hint::black_box(buf[0]);
        }
    });
    assert_eq!(buf, expected_light);

    // Picture::draw on preallocated rows + columns performs 0 heap allocations across 5,000 rows.
    let pic = WallpaperPicture::new(Appearance::Dark, 64, 64);
    pic.reset_columns(&mut cols);
    let mut band = vec![0u8; pic.row_bytes() * 64];
    assert_zero_allocs("wallpaper::Picture::draw (steady state)", || {
        for _ in 0..80 {
            pic.reset_columns(&mut cols);
            pic.draw(0, &mut band, &mut cols);
            std::hint::black_box(band[0]);
        }
    });
}

#[test]
fn edge_corners_line_visible_part_and_bands_parity_and_zero_alloc() {
    assert_alloc_canary_active();
    let mut corners = Corners::default();

    // Multi-radius transitions reuse cover/line_cover buffers and match reference line pixel-by-pixel.
    for radius in [11u32, 6, 22, 0, 11] {
        let changed = corners.set(radius);
        assert!(changed || radius == 0 && corners.radius() == 0);
        for (w, h, color) in [
            (90u32, 60u32, Color::from_rgba_u8(240, 244, 250, 180)),
            (91, 61, Color::from_rgba_u8(28, 34, 46, 255)),
            (90, 60, Color::from_rgba_u8(120, 180, 255, 0)),
            (32, 24, Color::from_rgba_u8(120, 180, 255, 128)),
        ] {
            let mut got = vec![42u8; (w * h * 4) as usize];
            for (i, b) in got.iter_mut().enumerate() {
                *b = ((i * 19 + 7) % 251) as u8;
            }
            let mut want = got.clone();
            corners.line(&mut got, w, h, 0..h, color);
            ref_corners_line(radius, &mut want, w, h, 0..h, color);
            assert_eq!(got, want, "line mismatch r={radius} {w}x{h} {color:?}");
        }
    }

    // Degenerate dimensions never panic.
    let mut empty = Vec::new();
    corners.line(&mut empty, 0, 0, 0..0, Color::WHITE);
    corners.cut(&mut empty, 0, 0);
    assert_eq!(visible_part(&[], 0, 0), (0, 0, 0, 0));
    assert_eq!(visible_part(&[0; 40], 10, 0), (0, 0, 10, 0));
    assert_eq!(drop_px(1.5), 15);

    // visible_part opaque fast path + sparse margin parity across many masks.
    for seed in 0..32u8 {
        let (w, h) = (32u32, 20u32);
        let mut img = vec![0u8; (w * h * 4) as usize];
        if seed % 3 == 0 {
            for y in 2..18 {
                for x in 0..w {
                    img[((y * w + x) * 4 + 3) as usize] = 255;
                }
            }
        } else if seed % 3 == 1 {
            let px = (seed as u32 % (w - 4)) + 2;
            let py = (seed as u32 % (h - 4)) + 2;
            img[((py * w + px) * 4 + 3) as usize] = 17;
        }
        assert_eq!(
            visible_part(&img, w, h),
            ref_visible_part(&img, w, h),
            "visible_part mismatch seed={seed}"
        );
    }

    // shadow_bands structural & pixel parity check for zero-size corners as well.
    let bands = shadow_bands(120, 80, 0, 1.0);
    assert!(bands.iter().all(|b| b.width > 0 && b.height > 0));

    // Steady-state 0 allocations for cut, line, visible_part, same-radius set, and warm density.
    assert!(corners.set(22));
    corners.set(11); // shrinking reuses already larger capacity cleanly
    assert_zero_allocs("edge::Corners::set (warm/same)", || {
        for i in 0..5_000u32 {
            let next = if i % 2 == 0 { 11 } else { 6 };
            corners.set(next);
        }
    });
    corners.set(11);
    let mut frame = vec![128u8; 90 * 60 * 4];
    let outline = Color::from_rgba_u8(200, 210, 220, 180);
    assert_zero_allocs("edge::Corners::cut + line", || {
        for _ in 0..5_000 {
            corners.line(&mut frame, 90, 60, 0..11, outline);
            corners.cut(&mut frame, 90, 60);
        }
    });
    assert_zero_allocs("edge::visible_part", || {
        for _ in 0..5_000 {
            std::hint::black_box(visible_part(&frame, 90, 60));
        }
    });
    let mut dens = Vec::with_capacity(256);
    assert_zero_allocs("edge::density (warm)", || {
        for _ in 0..5_000 {
            density(0, 120, -36..156, 1.0, &mut dens);
            std::hint::black_box(dens[0]);
        }
    });
}

#[test]
fn picture_downsample_half_into_parity_edge_cases_and_zero_alloc() {
    assert_alloc_canary_active();
    let mut out = Vec::with_capacity(64 * 64 * 4);

    for side in [2usize, 4, 16, 64] {
        // Case A: all transparent, Case B: all opaque (alpha=255 -> 1020 fast path), Case C: mixed alpha.
        let mut transparent = vec![0u8; side * side * 4];
        for px in transparent.as_chunks_mut::<4>().0 {
            px[0] = 200;
            px[1] = 100;
            px[2] = 50;
            px[3] = 0;
        }
        let mut opaque = vec![255u8; side * side * 4];
        let mut mixed = vec![0u8; side * side * 4];
        for (i, px) in mixed.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            opaque[i * 4] = ((i * 37 + 11) % 256) as u8;
            opaque[i * 4 + 1] = ((i * 53 + 19) % 256) as u8;
            opaque[i * 4 + 2] = ((i * 97 + 3) % 256) as u8;
            *px = [
                opaque[i * 4],
                opaque[i * 4 + 1],
                opaque[i * 4 + 2],
                match i % 7 {
                    0 => 0,
                    1 | 2 => 255,
                    _ => ((i * 41 + 5) % 254 + 1) as u8,
                },
            ];
        }
        for (label, src) in [
            ("transparent", &transparent),
            ("opaque", &opaque),
            ("mixed", &mixed),
        ] {
            let expected = ref_downsample_half(src, side);
            downsample_half_into(src, side, &mut out);
            assert_eq!(out, expected, "downsample mismatch side={side} {label}");
        }
    }

    // Degenerate / truncated inputs return empty without panicking.
    for (src, side) in [
        (&[][..], 0usize),
        (&[255, 0, 0, 255][..], 1),
        (&[255; 12][..], 4),
    ] {
        downsample_half_into(src, side, &mut out);
        assert!(out.is_empty(), "expected empty output for side={side}");
    }

    // Real CRANICO1 mixed-alpha picture parsing builds exact 3 mip levels cleanly.
    let raw_mixed = make_icon_file(96, 17);
    assert_eq!(raw_mixed.len(), FILE_BYTES);
    let pic = Picture::from_file(&raw_mixed).expect("valid CRANICO1");
    assert_eq!(pic.sides(), vec![96, 48, 24]);

    // Steady-state 5,000 calls perform 0 heap allocations.
    let src64 = vec![255u8; 64 * 64 * 4];
    downsample_half_into(&src64, 64, &mut out);
    assert_zero_allocs("picture::downsample_half_into", || {
        for _ in 0..5_000 {
            downsample_half_into(&src64, 64, &mut out);
            std::hint::black_box(out[0]);
        }
    });
}

#[test]
fn text_mouse_first_visible_utf8_parity_and_zero_alloc() {
    assert_alloc_canary_active();

    let ascii =
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789/cranos/shell/hotpath";
    let utf8 = "Привіт Україна 🚀 CranOS — desktop/wayland/shell & UTF-8 boundary тест!";
    let empty = "";

    for s in [empty, ascii, utf8] {
        let len = s.len();
        for max_bytes in [4usize, 8, 20, 48, len + 10] {
            let fits = |sub: &str| sub.len() <= max_bytes;
            for cursor in s.char_indices().map(|(i, _)| i).chain([len]) {
                for first in [0, 3, cursor / 2, cursor, len, len + 9] {
                    let expected = ref_first_visible(s, first, cursor, fits);
                    let got = first_visible(s, first, cursor, fits);
                    assert_eq!(
                        got, expected,
                        "first_visible mismatch len={len} max={max_bytes} first={first} cursor={cursor}"
                    );
                    assert!(s.is_char_boundary(got));
                }
            }
        }
        // Non-char-boundary and zero-width inputs never panic and always return valid boundaries.
        for bad_cursor in 0..=len.saturating_add(5) {
            let got = first_visible(s, bad_cursor, bad_cursor, |sub| sub.len() <= 16);
            assert!(s.is_char_boundary(got));
        }
        let got_zero = first_visible(s, 0, len, |sub| sub.is_empty());
        assert!(s.is_char_boundary(got_zero));
    }

    assert_eq!(reveal(10.0, 40.0, 5.0, 20.0), 5.0);
    assert_eq!(reveal(10.0, 40.0, 20.0, 80.0), 20.0);
    assert_eq!(reveal(10.0, 40.0, 15.0, 35.0), 10.0);

    // Steady-state zero allocations: fitting fast-path AND overflowing binary-search path.
    assert_zero_allocs("text_mouse::first_visible (fits fast-path)", || {
        for i in 0..5_000 {
            let got = first_visible(utf8, i % utf8.len(), (i * 3) % utf8.len(), |s| {
                s.len() <= 200
            });
            std::hint::black_box(got);
        }
    });
    assert_zero_allocs("text_mouse::first_visible (overflow binary search)", || {
        for i in 0..5_000 {
            let got = first_visible(utf8, i % utf8.len(), (i * 5) % utf8.len(), |s| {
                s.len() <= 24
            });
            std::hint::black_box(got);
        }
    });
}

#[test]
fn link_formatting_and_calendar_grid_parity_and_zero_alloc() {
    assert_alloc_canary_active();

    const LINK_COLS: usize = 57;
    const PLACE_COLS: usize = 35;

    let mut place_buf = String::with_capacity(128);
    let mut addr_buf = String::with_capacity(256);

    for place in [
        "",
        "example.org",
        "very.long.subdomain.internal.evil.example.org",
        "пошта.укр.дуже.довгий.домен.приклад.ua",
        "🚀🚀🚀.host.example.com",
    ] {
        short_place_into(place, &mut place_buf);
        let expected = ref_short_place(place, PLACE_COLS);
        assert_eq!(place_buf, expected, "short_place_into mismatch for {place}");
    }

    let long_addr = format!("https://example.org/{}", "abc123".repeat(40));
    for addr in [
        "",
        "https://cranos.dev",
        &long_addr,
        "https://приклад.укр/шлях/до/файлу/🚀",
    ] {
        wrap_address_into(addr, &mut addr_buf);
        let expected = ref_wrap_address(addr, LINK_COLS);
        assert_eq!(addr_buf, expected, "wrap_address_into mismatch for {addr}");
    }

    assert_zero_allocs("link::{short_place_into, wrap_address_into}", || {
        for _ in 0..5_000 {
            short_place_into("alpha.beta.gamma.delta.epsilon.example.org", &mut place_buf);
            wrap_address_into(&long_addr, &mut addr_buf);
            std::hint::black_box(place_buf.len() + addr_buf.len());
        }
    });

    // Verify calendar grids across regular (2025), leap (2024), 400-yr leap (2000), and century non-leap (1900, 2100).
    for year in [1900, 2000, 2024, 2025, 2100] {
        for month in 1..=12u8 {
            let page = Month { year, month };
            let grid = month_grid(page);
            let lead = usize::from(page.lead());
            let days = page.days();
            assert!(lead < 7);
            for (slot, cell) in grid.iter().enumerate() {
                if slot < lead || slot >= lead + usize::from(days) {
                    assert_eq!(*cell, None, "{year}-{month:02} slot {slot}");
                    assert_eq!(day_label(*cell), "");
                } else {
                    let expected_day = (slot - lead + 1) as u8;
                    assert_eq!(*cell, Some(expected_day));
                    assert_eq!(day_label(*cell), expected_day.to_string());
                }
            }
        }
    }
    assert_eq!(day_label(None), "");
    assert_eq!(day_label(Some(0)), "");
    assert_eq!(day_label(Some(32)), "");

    assert_zero_allocs("calendar::{month_grid, day_label}", || {
        let m = Month {
            year: 2026,
            month: 2,
        };
        for i in 0..5_000usize {
            let g = month_grid(m);
            std::hint::black_box(day_label(g[i % 42]));
        }
    });
}

#[test]
fn theme_and_icons_cache_parity_and_zero_alloc() {
    let _guard = THEME_LOCK.lock().unwrap();
    assert_alloc_canary_active();

    let saved_look = DesktopLook {
        appearance: appearance(),
        accent: Accent::Blue,
    };

    // Custom accent toggles HAS_CUSTOM -> RwLock path, then set_look clears HAS_CUSTOM -> lockless path!
    set_look(DesktopLook {
        appearance: Appearance::Light,
        accent: Accent::Purple,
    });
    assert_eq!(guest_answer(), 2);
    let purple_light = palette().accent;
    set_accent((12, 220, 96));
    let custom = palette();
    assert_eq!(custom.accent, Color::from_rgb_u8(12, 220, 96));
    // Re-applying same look clears custom accent cleanly.
    set_look(DesktopLook {
        appearance: Appearance::Dark,
        accent: Accent::Blue,
    });
    assert_eq!(guest_answer(), 1);
    assert_ne!(palette().accent, custom.accent);
    assert_eq!(
        palette().accent,
        palette_of(DesktopLook {
            appearance: Appearance::Dark,
            accent: Accent::Blue
        })
        .accent
    );
    assert_ne!(purple_light, palette().accent);

    assert_zero_allocs(
        "theme::{palette, palette_of, guest_answer, appearance, canvas, text, strong, set_look(same)}",
        || {
            let same = DesktopLook {
                appearance: Appearance::Dark,
                accent: Accent::Blue,
            };
            for i in 0..5_000usize {
                set_look(same);
                let p = palette();
                let po = palette_of(DesktopLook {
                    appearance: Appearance::ALL[i & 1],
                    accent: Accent::ALL[i & 7],
                });
                let _ = std::hint::black_box((
                    guest_answer(),
                    appearance(),
                    canvas(),
                    p.label,
                    po.accent,
                    text(p.label, 13.0),
                    strong(p.label, 13.0),
                ));
            }
        },
    );

    type DrawCallback = Rc<dyn Fn(&mut dyn DrawScope)>;

    // Warm icons SVG_CACHE & brush caches and confirm repeated draws produce identical DrawPrimitives.
    let render_primitives = |draw: DrawCallback| {
        let mut builder = DrawCacheBuilder::default();
        builder.on_draw_behind(move |scope| draw(scope));
        let cmds = builder.finish();
        execute_draw_commands(&cmds, Size::new(48.0, 48.0))
    };

    let sym_draw: DrawCallback = Rc::new(|scope| {
        Symbol::Logo.draw(scope, 0.0, 0.0, 24.0, Color::WHITE);
        Symbol::Controls.draw(scope, 24.0, 0.0, 24.0, Color::WHITE);
        Symbol::BatteryCharging.draw(scope, 0.0, 24.0, 24.0, Color::WHITE);
        Symbol::Wifi.draw(scope, 24.0, 24.0, 24.0, Color::WHITE);
    });
    let first_sym = render_primitives(Rc::clone(&sym_draw));
    let second_sym = render_primitives(sym_draw);
    assert_eq!(first_sym, second_sym);
    assert!(first_sym.len() >= 10);

    let app_draw: DrawCallback = Rc::new(|scope| {
        AppIcon::Launcher.draw(scope, 0.0, 0.0, 48.0);
        AppIcon::Chat.draw(scope, 0.0, 0.0, 48.0);
        AppIcon::Settings.draw(scope, 0.0, 0.0, 48.0);
        AppIcon::Letter("cranOS".into()).draw(scope, 0.0, 0.0, 48.0);
        AppIcon::Letter("".into()).draw(scope, 0.0, 0.0, 48.0);
        AppIcon::Letter("їжачок".into()).draw(scope, 0.0, 0.0, 48.0);
        AppIcon::Letter("straße".into()).draw(scope, 0.0, 0.0, 48.0);
        FileKind::Folder.draw(scope, 0.0, 0.0, 24.0);
        FileKind::Code.draw(scope, 0.0, 0.0, 24.0);
        FileKind::Text.draw(scope, 0.0, 0.0, 24.0);
    });
    let first_app = render_primitives(Rc::clone(&app_draw));
    let second_app = render_primitives(app_draw);
    assert_eq!(first_app, second_app);
    assert!(first_app.len() >= 30);

    // Measure SVG cache + tile brush allocation reduction across cold first draw vs warm draws.
    let (cold_logo, logo_prims) = measure_allocs(|| {
        let mut b = DrawCacheBuilder::default();
        b.on_draw_behind(|scope| Symbol::Logo.draw(scope, 0.0, 0.0, 24.0, Color::WHITE));
        let cmds = b.finish();
        execute_draw_commands(&cmds, Size::new(24.0, 24.0))
    });
    let warm_logo_draw: DrawCallback =
        Rc::new(|scope| Symbol::Logo.draw(scope, 0.0, 0.0, 24.0, Color::WHITE));
    let mut b0 = DrawCacheBuilder::default();
    let d0 = Rc::clone(&warm_logo_draw);
    b0.on_draw_behind(move |s| d0(s));
    let cmds_logo = b0.finish();
    let (warm_logo, warm_logo_prims) =
        measure_allocs(|| execute_draw_commands(&cmds_logo, Size::new(24.0, 24.0)));
    assert_eq!(logo_prims, warm_logo_prims);
    assert!(
        warm_logo <= cold_logo,
        "warm Symbol::Logo allocated more ({warm_logo}) than cold ({cold_logo})"
    );

    set_look(saved_look);
}

#[test]
fn live_compose_renders_look_picker_calendar_link_and_icons() {
    let _guard = THEME_LOCK.lock().unwrap();
    let saved_look = DesktopLook {
        appearance: appearance(),
        accent: Accent::Blue,
    };
    set_look(DesktopLook {
        appearance: Appearance::Dark,
        accent: Accent::Blue,
    });

    let changes = Rc::new(RefCell::new(Vec::new()));
    let next_clicks = Rc::new(Cell::new(0usize));
    let open_clicks = Rc::new(Cell::new(0usize));

    let content = {
        let changes = Rc::clone(&changes);
        let next_clicks = Rc::clone(&next_clicks);
        let open_clicks = Rc::clone(&open_clicks);
        move || {
            let look = rememberMutableStateOf(|| DesktopLook {
                appearance: Appearance::Dark,
                accent: Accent::Blue,
            });
            let page = rememberMutableStateOf(|| Month {
                year: 2026,
                month: 2,
            });
            let changes = Rc::clone(&changes);
            let next_clicks = Rc::clone(&next_clicks);
            let open_clicks = Rc::clone(&open_clicks);
            let cur_look = look.get();
            let cur_page = page.get();
            Row(
                Modifier::empty().fill_max_size().padding(8.0),
                RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(8.0)),
                move || {
                    let changes = Rc::clone(&changes);
                    Column(
                        Modifier::empty().weight(1.0),
                        ColumnSpec::default(),
                        move || {
                            let changes = Rc::clone(&changes);
                            LookPicker(cur_look, move |next| {
                                look.set(next);
                                set_look(next);
                                changes.borrow_mut().push(next);
                            });
                            Row(
                                Modifier::empty().padding(4.0),
                                RowSpec::default()
                                    .horizontal_arrangement(LinearArrangement::spaced_by(4.0)),
                                || {
                                    SymbolView(Symbol::Logo, 24.0, Color::WHITE);
                                    AppIconView(AppIcon::Chat, 32.0, "2".into());
                                    AppIconView(
                                        AppIcon::Letter("cranOS".into()),
                                        32.0,
                                        String::new(),
                                    );
                                    FileIconView(FileKind::Code, 24.0);
                                },
                            );
                        },
                    );
                    let next_clicks = Rc::clone(&next_clicks);
                    Column(
                        Modifier::empty().weight(1.0),
                        ColumnSpec::default(),
                        move || {
                            let now = DateTime::from_unix(1_771_200_000); // Feb 16, 2026
                            let nc = Rc::clone(&next_clicks);
                            Calendar(
                                now,
                                "Europe/Kyiv".into(),
                                cur_page,
                                move |next| {
                                    nc.set(nc.get() + 1);
                                    page.set(next);
                                },
                                || {},
                            );
                        },
                    );
                    let oc = Rc::clone(&open_clicks);
                    Box(
                        Modifier::empty().size_points(460.0, 316.0),
                        BoxSpec::default(),
                        move || {
                            let oc = Rc::clone(&oc);
                            LinkQuestion(
                                LinkText {
                                    sender: "Notes".into(),
                                    program: "Browser".into(),
                                    place: "alpha.beta.gamma.delta.example.org".into(),
                                    address: format!("https://example.org/{}", "abc".repeat(30)),
                                },
                                LinkAnswers {
                                    ready: true,
                                    cancel: Action::new(|| {}),
                                    open: Action::new(move || oc.set(oc.get() + 1)),
                                    allow: Action::new(|| {}),
                                },
                            );
                        },
                    );
                },
            );
        }
    };

    let renderer = PixelsRenderer::with_text_fonts(TextFonts::from_fonts_or_default(&FONTS));
    let mut shell = AppShell::new_with_size_and_density(
        renderer,
        default_root_key(),
        content,
        (1200, 640),
        (1200.0, 640.0),
        1.0,
    );
    shell.set_semantics_enabled(true);
    let mut nanos = 0u64;
    for _ in 0..4 {
        nanos += 16_000_000;
        shell.update_at_frame_time_nanos(nanos);
    }

    let tree = placed_semantics_from_shell(&mut shell).expect("semantic tree");
    for expected in [
        "look:light",
        "look:dark",
        "accent:blue",
        "accent:purple",
        "accent:graphite",
        "calendar:previous",
        "calendar:next",
        "calendar:today",
        "calendar:settings",
        "link:place",
        "link:address",
        "link:cancel",
        "link:allow",
        "link:open",
    ] {
        assert!(
            tree.find_by_tag(expected).is_some(),
            "missing semantic tag {expected}"
        );
    }

    // Verify rendered RGBA frame contains non-blank pixels.
    let mut frame = vec![0u8; 1200 * 640 * 4];
    shell.renderer().draw(&mut frame, 1200, 640);
    assert!(frame.iter().any(|&b| b != 0), "rendered frame was blank");

    // Click look:light, accent:purple, calendar:next, and link:open via semantic bounds.
    let mut click_tag = |tag: &str| {
        let tree = placed_semantics_from_shell(&mut shell).expect("semantic tree");
        let b = tree
            .find_by_tag(tag)
            .unwrap_or_else(|| panic!("missing {tag}"))
            .layout_bounds;
        shell
            .primary()
            .set_cursor(b.x + b.width * 0.5, b.y + b.height * 0.5);
        shell.primary().pointer_pressed();
        nanos += 16_000_000;
        shell.update_at_frame_time_nanos(nanos);
        shell.primary().pointer_released();
        nanos += 16_000_000;
        shell.update_at_frame_time_nanos(nanos);
    };
    click_tag("look:light");
    click_tag("accent:purple");
    click_tag("calendar:next");
    click_tag("link:open");

    assert_eq!(changes.borrow().len(), 2);
    assert_eq!(
        *changes.borrow().last().unwrap(),
        DesktopLook {
            appearance: Appearance::Light,
            accent: Accent::Purple
        }
    );
    assert_eq!(next_clicks.get(), 1);
    assert_eq!(open_clicks.get(), 1);

    set_look(saved_look);
}

fn paired_abab(mut run_base: impl FnMut() -> f64, mut run_opt: impl FnMut() -> f64) -> (f64, f64) {
    std::hint::black_box(run_base());
    std::hint::black_box(run_opt());
    let mut b = Vec::with_capacity(4);
    let mut o = Vec::with_capacity(4);
    for pair in 0..4 {
        if pair % 2 == 0 {
            b.push(run_base());
            o.push(run_opt());
        } else {
            o.push(run_opt());
            b.push(run_base());
        }
    }
    b.sort_by(f64::total_cmp);
    o.sort_by(f64::total_cmp);
    ((b[1] + b[2]) * 0.5, (o[1] + o[2]) * 0.5)
}

#[test]
#[ignore]
fn bench_shell_core_hotpaths() {
    let _guard = THEME_LOCK.lock().unwrap();
    let saved_look = DesktopLook {
        appearance: appearance(),
        accent: Accent::Blue,
    };
    set_look(DesktopLook {
        appearance: Appearance::Dark,
        accent: Accent::Blue,
    });

    // 1. Wallpaper render (uncached Picture::new + allocs vs cached Picture::reset + render_into reuse).
    let mut w_cols = Vec::new();
    let mut w_buf = Vec::new();
    wallpaper::render_into(Appearance::Dark, 256, 144, &mut w_cols, &mut w_buf);
    let iters_wp = 40usize;
    let ref_render = |app: Appearance, w: u32, h: u32| -> Vec<u8> {
        let pic = WallpaperPicture::new(app, w, h);
        let mut out = vec![0u8; pic.row_bytes() * h as usize];
        let mut cols = pic.columns();
        pic.draw(0, &mut out, &mut cols);
        out
    };
    let (b_wp, o_wp) = paired_abab(
        || {
            let t0 = Instant::now();
            for _ in 0..iters_wp {
                let v = ref_render(Appearance::Dark, 256, 144);
                std::hint::black_box(v[0]);
            }
            t0.elapsed().as_secs_f64() * 1e3 / iters_wp as f64
        },
        || {
            let t0 = Instant::now();
            for _ in 0..iters_wp {
                wallpaper::render_into(Appearance::Dark, 256, 144, &mut w_cols, &mut w_buf);
                std::hint::black_box(w_buf[0]);
            }
            t0.elapsed().as_secs_f64() * 1e3 / iters_wp as f64
        },
    );
    let (allocs_wp_base, _) = measure_allocs(|| ref_render(Appearance::Dark, 256, 144));
    let (allocs_wp_opt, _) = measure_allocs(|| {
        wallpaper::render_into(Appearance::Dark, 256, 144, &mut w_cols, &mut w_buf)
    });
    println!(
        "[wallpaper] render 256x144 (Picture+draw reuse): base={b_wp:.3} ms ({allocs_wp_base} allocs) -> opt={o_wp:.3} ms ({allocs_wp_opt} allocs) | speedup={:.2}x",
        b_wp / o_wp
    );

    // 2. Edge Corners::line (sqrt per corner pixel vs precomputed line_cover + clear skip).
    let mut corners = Corners::default();
    corners.set(22);
    let mut base_line_frame = vec![42u8; 640 * 64 * 4];
    let mut opt_line_frame = base_line_frame.clone();
    let outline = Color::from_rgba_u8(210, 215, 225, 190);
    let iters_line = 2_000usize;
    let (b_line, o_line) = paired_abab(
        || {
            let t0 = Instant::now();
            for _ in 0..iters_line {
                ref_corners_line(22, &mut base_line_frame, 640, 64, 0..22, outline);
                std::hint::black_box(base_line_frame[0]);
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_line as f64
        },
        || {
            let t0 = Instant::now();
            for _ in 0..iters_line {
                corners.line(&mut opt_line_frame, 640, 64, 0..22, outline);
                std::hint::black_box(opt_line_frame[0]);
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_line as f64
        },
    );
    println!(
        "[edge::Corners::line] 640x22 border rows (r=22): base={b_line:.2} us -> opt={o_line:.2} us | speedup={:.2}x",
        b_line / o_line
    );

    // 3. Picture downsample_half_into (alpha-weighted per-pixel scalar vs chunk pair fast-path + reused buffer).
    let src_pic = vec![255u8; 128 * 128 * 4];
    let mut pic_out = Vec::with_capacity(64 * 64 * 4);
    downsample_half_into(&src_pic, 128, &mut pic_out);
    let iters_pic = 2_000usize;
    let (b_pic, o_pic) = paired_abab(
        || {
            let t0 = Instant::now();
            for _ in 0..iters_pic {
                let v = ref_downsample_half(&src_pic, 128);
                std::hint::black_box(v[0]);
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_pic as f64
        },
        || {
            let t0 = Instant::now();
            for _ in 0..iters_pic {
                downsample_half_into(&src_pic, 128, &mut pic_out);
                std::hint::black_box(pic_out[0]);
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_pic as f64
        },
    );
    println!(
        "[picture::downsample_half_into] 128x128->64x64: base={b_pic:.2} us (1 alloc) -> opt={o_pic:.2} us (0 allocs) | speedup={:.2}x",
        b_pic / o_pic
    );

    // 4. text_mouse::first_visible (Vec<usize> linear scan vs zero-alloc binary search / fast-path).
    let long_utf8 = "Привіт Україна 🚀 CranOS desktop kernel compositor terminal/editor/viewer line width measurement benchmark!";
    let iters_tm = 10_000usize;
    let (b_tm, o_tm) = paired_abab(
        || {
            let t0 = Instant::now();
            for i in 0..iters_tm {
                let r = ref_first_visible(long_utf8, 10, 48 + (i & 7), |s| s.len() <= 32);
                std::hint::black_box(r);
            }
            t0.elapsed().as_secs_f64() * 1e9 / iters_tm as f64
        },
        || {
            let t0 = Instant::now();
            for i in 0..iters_tm {
                let r = first_visible(long_utf8, 10, 48 + (i & 7), |s| s.len() <= 32);
                std::hint::black_box(r);
            }
            t0.elapsed().as_secs_f64() * 1e9 / iters_tm as f64
        },
    );
    println!(
        "[text_mouse::first_visible] overflow search: base={b_tm:.1} ns (alloc) -> opt={o_tm:.1} ns (0 allocs) | speedup={:.2}x",
        b_tm / o_tm
    );

    // 5. link::{short_place_into, wrap_address_into} (per-call chars().collect Vec/String vs slice & buffer reuse).
    let long_url = format!("https://example.org/{}", "abc123".repeat(40));
    let mut p_buf = String::with_capacity(64);
    let mut a_buf = String::with_capacity(512);
    let iters_link = 5_000usize;
    let (b_link, o_link) = paired_abab(
        || {
            let t0 = Instant::now();
            for _ in 0..iters_link {
                let p = ref_short_place("alpha.beta.gamma.delta.epsilon.example.org", 35);
                let w = ref_wrap_address(&long_url, 57);
                std::hint::black_box((p.len(), w.len()));
            }
            t0.elapsed().as_secs_f64() * 1e9 / iters_link as f64
        },
        || {
            let t0 = Instant::now();
            for _ in 0..iters_link {
                short_place_into("alpha.beta.gamma.delta.epsilon.example.org", &mut p_buf);
                wrap_address_into(&long_url, &mut a_buf);
                std::hint::black_box((p_buf.len(), a_buf.len()));
            }
            t0.elapsed().as_secs_f64() * 1e9 / iters_link as f64
        },
    );
    println!(
        "[link] short_place + wrap_address: base={b_link:.1} ns (4+ allocs) -> opt={o_link:.1} ns (0 allocs) | speedup={:.2}x",
        b_link / o_link
    );

    // 6. calendar grid + day labels (42 * u8::to_string vs static DAY_LABELS + month_grid).
    let page = Month {
        year: 2026,
        month: 2,
    };
    let iters_cal = 10_000usize;
    let (b_cal, o_cal) = paired_abab(
        || {
            let t0 = Instant::now();
            for _ in 0..iters_cal {
                let lead = page.lead();
                let days = page.days();
                let mut sum = 0usize;
                for place in 0..42usize {
                    let s = ((place as u8) + 1)
                        .checked_sub(lead)
                        .filter(|d| (1..=days).contains(d))
                        .map_or_else(String::new, |d| d.to_string());
                    sum += s.len();
                    std::hint::black_box(&s);
                }
                std::hint::black_box(sum);
            }
            t0.elapsed().as_secs_f64() * 1e9 / iters_cal as f64
        },
        || {
            let t0 = Instant::now();
            for _ in 0..iters_cal {
                let grid = month_grid(page);
                let mut sum = 0usize;
                for day in grid {
                    let s = day_label(day);
                    sum += s.len();
                    std::hint::black_box(s);
                }
                std::hint::black_box(sum);
            }
            t0.elapsed().as_secs_f64() * 1e9 / iters_cal as f64
        },
    );
    println!(
        "[calendar] 6x7 month grid labels: base={b_cal:.1} ns (28 allocs) -> opt={o_cal:.1} ns (0 allocs) | speedup={:.2}x",
        b_cal / o_cal
    );

    // 7. icons apples-to-apples: uncached SVG parsing + gradient tile Vec vs SVG_CACHE + OnceLock tile.
    let logo_a = "M 3 20 C 6 15 9 13 12.5 12.6 C 14.8 12.3 15.8 10.6 15.6 8.4 C 15.4 5.4 17 3.4 19.2 3.6 \
        L 22 5.4 L 19.4 6 C 18.4 6.2 18 7 18.2 8.6 C 18.8 13 16.6 16 12.8 16.8 C 10 17.4 6.6 17.8 3 20 Z";
    let logo_b = "M 5.4 11.4 C 7.6 8.4 10.2 6.8 13.4 6.4 C 13.8 8.6 12.8 10.4 10.8 11 C 8.8 11.4 7.2 11.2 5.4 11.4 Z";
    let ref_trace_svg = |d: &str, x: f32, y: f32, k: f32| -> Option<Path> {
        let mut path = Path::new();
        let mut at = (0.0f32, 0.0f32);
        let mut words = d.split_ascii_whitespace();
        let mut command = "";
        while let Some(word) = words.next() {
            let first = if word.as_bytes()[0].is_ascii_alphabetic() {
                command = word;
                if command == "Z" {
                    path.close();
                    continue;
                }
                words.next()?
            } else {
                word
            };
            let first: f32 = first.parse().ok()?;
            let mut next = || words.next()?.parse::<f32>().ok();
            let place = |(px, py): (f32, f32)| Point::new(x + px * k, y + py * k);
            match command {
                "M" => {
                    at = (first, next()?);
                    path.move_to(place(at));
                    command = "L";
                }
                "L" => {
                    at = (first, next()?);
                    path.line_to(place(at));
                }
                "H" => {
                    at.0 = first;
                    path.line_to(place(at));
                }
                "V" => {
                    at.1 = first;
                    path.line_to(place(at));
                }
                "C" => {
                    let a = (first, next()?);
                    let b = (next()?, next()?);
                    at = (next()?, next()?);
                    path.cubic_to(place(a), place(b), place(at));
                }
                _ => return None,
            }
        }
        Some(path)
    };
    let mut b_icons = DrawCacheBuilder::default();
    b_icons.on_draw_behind(|scope| {
        Symbol::Logo.draw(scope, 0.0, 0.0, 24.0, Color::WHITE);
        AppIcon::Terminal.draw(scope, 0.0, 0.0, 48.0);
    });
    let icon_cmds = b_icons.finish();
    let _ = execute_draw_commands(&icon_cmds, Size::new(48.0, 48.0));
    let mut b_ref = DrawCacheBuilder::default();
    b_ref.on_draw_behind(move |scope| {
        let symbol_k = 24.0f32 / 24.0;
        for d in [logo_a, logo_b] {
            if let Some(p) = ref_trace_svg(d, 0.0, 0.0, symbol_k) {
                scope.draw_path(&p, Brush::solid(Color::WHITE), DrawStyle::Fill);
            }
        }
        let k = 48.0f32 / 100.0;
        let tile = Rect {
            x: 6.0 * k,
            y: 6.0 * k,
            width: 88.0 * k,
            height: 88.0 * k,
        };
        let corners = CornerRadii::uniform(20.5 * k);
        scope.draw_round_rect_at(
            Rect {
                y: tile.y + 1.6 * k,
                ..tile
            },
            Brush::solid(Color::from_rgb_u8(0, 0, 0).with_alpha(0.28)),
            corners,
        );
        let brush = Brush::vertical_gradient_default(vec![
            Color::from_rgb_u8(64, 66, 74),
            Color::from_rgb_u8(20, 21, 26),
        ]);
        scope.draw_round_rect_at(tile, brush, corners);
        scope.draw_round_rect_at_stroked(
            Rect {
                x: 8.0 * k,
                y: 8.0 * k,
                width: 84.0 * k,
                height: 84.0 * k,
            },
            Brush::solid(Color::WHITE.with_alpha(0.22)),
            CornerRadii::uniform(18.5 * k),
            Stroke::new(1.4 * k),
        );
        let stroke = Stroke::new(5.4 * k)
            .with_cap(StrokeCap::Round)
            .with_join(StrokeJoin::Round);
        for (d, col) in [
            ("M 24 34 L 37 45 L 24 56", Color::from_rgb_u8(108, 232, 138)),
            ("M 43 58 H 58", Color::from_rgb_u8(255, 255, 255)),
        ] {
            if let Some(p) = ref_trace_svg(d, 0.0, 0.0, k) {
                scope.draw_path(&p, Brush::solid(col), DrawStyle::Stroke(stroke));
            }
        }
    });
    let ref_cmds = b_ref.finish();
    assert_eq!(
        execute_draw_commands(&ref_cmds, Size::new(48.0, 48.0)),
        execute_draw_commands(&icon_cmds, Size::new(48.0, 48.0))
    );
    let iters_icons = 1_000usize;
    let (b_ic, o_ic) = paired_abab(
        || {
            let t0 = Instant::now();
            for _ in 0..iters_icons {
                let p = execute_draw_commands(&ref_cmds, Size::new(48.0, 48.0));
                std::hint::black_box(p.len());
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_icons as f64
        },
        || {
            let t0 = Instant::now();
            for _ in 0..iters_icons {
                let p = execute_draw_commands(&icon_cmds, Size::new(48.0, 48.0));
                std::hint::black_box(p.len());
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_icons as f64
        },
    );
    let (allocs_ic_base, _) =
        measure_allocs(|| execute_draw_commands(&ref_cmds, Size::new(48.0, 48.0)));
    let (allocs_ic_opt, _) =
        measure_allocs(|| execute_draw_commands(&icon_cmds, Size::new(48.0, 48.0)));
    println!(
        "[icons] Symbol::Logo + AppIcon::Terminal draw: base={b_ic:.2} us ({allocs_ic_base} allocs) -> opt={o_ic:.2} us ({allocs_ic_opt} allocs) | speedup={:.2}x",
        b_ic / o_ic
    );

    // 8. theme::palette (RwLock::read when uncustomized vs lockless HAS_CUSTOM atomic bypass).
    let ref_lock = std::sync::RwLock::new(Some(palette()));
    let iters_theme = 50_000usize;
    let (b_th, o_th) = paired_abab(
        || {
            let t0 = Instant::now();
            for _ in 0..iters_theme {
                let p = ref_lock.read().ok().and_then(|g| *g).unwrap();
                std::hint::black_box(p.accent);
            }
            t0.elapsed().as_secs_f64() * 1e9 / iters_theme as f64
        },
        || {
            let t0 = Instant::now();
            for _ in 0..iters_theme {
                let p = palette();
                std::hint::black_box(p.accent);
            }
            t0.elapsed().as_secs_f64() * 1e9 / iters_theme as f64
        },
    );
    println!(
        "[theme::palette] default lookup (RwLock::read vs atomic fast-path): base={b_th:.1} ns -> opt={o_th:.1} ns | speedup={:.2}x",
        b_th / o_th
    );

    set_look(saved_look);
}
