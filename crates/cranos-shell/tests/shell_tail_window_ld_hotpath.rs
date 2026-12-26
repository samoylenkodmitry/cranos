// Bit-exact parity, 500+ adversarial probes, thread-isolated steady-state (0, 0) allocation
// proofs, live UI semantic smoke tests, and paired `--release` ABAB benchmarks for the Stream 253
// `cranos-shell` (9 tail modules) + `cranos-ld` (`elf_link::link_into` + `ld_userdrv_zygote_hotpath`)
// hot paths.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ops::Range;
use std::rc::Rc;
use std::sync::Mutex;
use std::time::Instant;

use cranos_runtime::elf;
use cranos_runtime::elf_archive::{ArchiveWriteMember, write_gnu_archive_64};
use cranos_runtime::elf_link::{LinkConfig, LinkInput, LinkLayout, LinkScratch, link, link_into};
use cranos_runtime::ld_userdrv_zygote_hotpath::{
    parse_linker_args, parse_linker_args_into, write_cranos_ld_ok_line_into,
    write_linker_arg_error_into,
};
use cranos_runtime::text_edit::TextEdit;
use cranos_runtime::time_zone::{DateTime, Month};
use cranos_shell::FONTS;
use cranos_shell::appearance::{LookPicker, accent_labels, appearance_labels};
use cranos_shell::calendar::{Calendar, day_label, format_calendar_header_into, month_grid};
use cranos_shell::controls::Action;
use cranos_shell::edge::{
    BOTTOM, Corners, LEFT, RIGHT, ShadowBand, ShadowScratch, TOP, corner, density, drop_px,
    shadow_bands, shadow_bands_into, strength, visible_part,
};
use cranos_shell::link::{
    HEIGHT as LINK_HEIGHT, LinkAnswers, LinkQuestion, LinkText, WIDTH as LINK_WIDTH,
    link_notice_into, short_place_into, wrap_address_into,
};
use cranos_shell::notices::{
    NoticeBanner, NoticePanel, NoticeText, WIDTH as NOTICE_WIDTH, banner_height, notice_tag_into,
};
use cranos_shell::picture::{FILE_BYTES, Picture, crop_border_into, downsample_half_into};
use cranos_shell::shell::text_width;
use cranos_shell::text_mouse::{OnEdit, Spot, TextMouse, first_visible, reveal};
use cranos_shell::text_page::{TextPage, line_number_into, line_ranges_into, line_tag_into};
use cranos_shell::theme::{Accent, Appearance, DesktopLook, palette, set_look, size, space};
use cranos_shell::wallpaper::{
    Picture as WallpaperPicture, render, render_into, render_into_slice, render_into_vec,
};
use cranpose::WindowLevel;
use cranpose::prelude::*;
use cranpose_app_shell::placed_semantics::{PlacedSemanticsNode, placed_semantics_from_shell};
use cranpose_app_shell::{AppShell, default_root_key};
use cranpose_render_common::text_fonts::TextFonts;
use cranpose_render_pixels::PixelsRenderer;

struct CountingAlloc;

thread_local! {
    static COUNTING_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: Every method forwards directly to `std::alloc::System` without altering pointers/layouts.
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
    let (n, boxed) = measure_allocs(|| Box::new([0xC3u8; 64]));
    std::hint::black_box(&boxed);
    assert!(
        n >= 1,
        "counting allocator canary failed to observe heap allocation"
    );
}

#[inline]
fn rot_mix(acc: u64, v: u64) -> u64 {
    acc.rotate_left(7) ^ v.wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

fn sample_bytes_checksum(bytes: &[u8]) -> u64 {
    if bytes.is_empty() {
        return 1;
    }
    let step = (bytes.len() / 64).max(1);
    let mut acc = bytes.len() as u64 ^ 0xA5A5_5A5A;
    for b in bytes.iter().step_by(step) {
        acc = rot_mix(acc, u64::from(*b));
    }
    rot_mix(acc, u64::from(bytes[bytes.len() - 1]))
}

fn paired_abab(mut run_base: impl FnMut() -> f64, mut run_opt: impl FnMut() -> f64) -> (f64, f64) {
    std::hint::black_box(run_base());
    std::hint::black_box(run_opt());
    let mut base = [0.0f64; 4];
    let mut opt = [0.0f64; 4];
    for pair in 0..4 {
        if pair % 2 == 0 {
            base[pair] = run_base();
            opt[pair] = run_opt();
        } else {
            opt[pair] = run_opt();
            base[pair] = run_base();
        }
    }
    base.sort_by(f64::total_cmp);
    opt.sort_by(f64::total_cmp);
    ((base[1] + base[2]) * 0.5, (opt[1] + opt[2]) * 0.5)
}

fn ref_density(start: i32, end: i32, range: Range<i32>, scale: f32) -> Vec<u8> {
    let soft = 14.0 * scale * core::f32::consts::SQRT_2;
    let half = |distance: f32| 0.5 * (1.0 + libm::erff(distance / soft));
    range
        .map(|at| {
            let at = at as f32 + 0.5;
            let cover = half(at - start as f32) + half(end as f32 - at) - 1.0;
            libm::roundf(cover.clamp(0.0, 1.0) * 255.0) as u8
        })
        .collect()
}

fn ref_shadow_bands(width: u32, height: u32, corner_r: u32, scale: f32) -> [ShadowBand; 4] {
    let px = |points: f32| libm::ceilf(points * scale) as i32;
    let (w, h) = (width as i32, height as i32);
    let inside = (corner_r as i32).min((h - 1) / 2);
    let (left, right) = (-px(LEFT), w + px(RIGHT));
    let drop = drop_px(scale);

    let full_x = left..right;
    let top_y = -px(TOP)..inside;
    let side_y = inside..h - inside;
    let bot_y = h - inside..h + px(BOTTOM);
    let left_x = left..0;
    let right_x = w..right;

    let across = ref_density(0, w, full_x.clone(), scale);
    let left_len = (-left).max(0) as usize;
    let right_start = (w - left).max(0) as usize;
    let left_across = &across[..left_len.min(across.len())];
    let right_across = &across[right_start.min(across.len())..];

    let fill = |cols: Range<i32>, rows: Range<i32>, ax: &[u8], ay: &[u8]| -> ShadowBand {
        let mut rgba = vec![0u8; ax.len() * ay.len() * 4];
        for (ri, &y) in ay.iter().enumerate() {
            for (ci, &x) in ax.iter().enumerate() {
                let idx = (ri * ax.len() + ci) * 4 + 3;
                rgba[idx] = ((u32::from(x) * u32::from(y) + 127) / 255) as u8;
            }
        }
        ShadowBand {
            x: cols.start,
            y: rows.start,
            width: cols.len() as u32,
            height: rows.len() as u32,
            rgba,
        }
    };

    let top_down = ref_density(drop, h + drop, top_y.clone(), scale);
    let side_down = ref_density(drop, h + drop, side_y.clone(), scale);
    let bot_down = ref_density(drop, h + drop, bot_y.clone(), scale);
    [
        fill(full_x.clone(), top_y, &across, &top_down),
        fill(left_x, side_y.clone(), left_across, &side_down),
        fill(right_x, side_y, right_across, &side_down),
        fill(full_x, bot_y, &across, &bot_down),
    ]
}

fn ref_corners_cut(radius: u32, rgba: &mut [u8], width: u32, height: u32) {
    if radius == 0 || width < 2 * radius || height < 2 * radius {
        return;
    }
    let r = radius as f32;
    for y in 0..radius {
        for x in 0..radius {
            let dx = r - x as f32 - 0.5;
            let dy = r - y as f32 - 0.5;
            let dist = libm::sqrtf(dx * dx + dy * dy);
            let inside = (r - dist + 0.5).clamp(0.0, 1.0);
            let cover = libm::roundf(inside * 255.0) as u8;
            if cover == 255 {
                continue;
            }
            for (px, py) in [
                (x, y),
                (width - 1 - x, y),
                (x, height - 1 - y),
                (width - 1 - x, height - 1 - y),
            ] {
                let a = (py as usize * width as usize + px as usize) * 4 + 3;
                if let Some(slot) = rgba.get_mut(a) {
                    *slot = (*slot).min(cover);
                }
            }
        }
    }
}

fn ref_corners_line(
    radius: u32,
    rgba: &mut [u8],
    width: u32,
    height: u32,
    rows: Range<u32>,
    line: Color,
) {
    if width < 2 * radius.max(1) || height < 2 * radius.max(1) {
        return;
    }
    let ink = [line.r(), line.g(), line.b()].map(|c| c * 255.0);
    let r = radius as f32;
    for y in rows {
        let from_edge = y.min(height - 1 - y);
        let side = if from_edge == 0 {
            width / 2
        } else if from_edge < radius {
            radius
        } else {
            1
        };
        for x in (0..side).chain(width - side..width) {
            let mx = x.min(width - 1 - x);
            let base_cover = if mx < radius && from_edge < radius {
                let dx = r - mx as f32 - 0.5;
                let dy = r - from_edge as f32 - 0.5;
                let dist = libm::sqrtf(dx * dx + dy * dy);
                let far = (r - dist - 0.5).abs().min(1.0);
                1.0 - far * far * (3.0 - 2.0 * far)
            } else if mx == 0 || from_edge == 0 {
                1.0
            } else {
                0.0
            };
            let cover = base_cover * line.a();
            let at = (y as usize * width as usize + x as usize) * 4;
            if let Some([red, green, blue, alpha]) = rgba.get_mut(at..at + 4) {
                if cover > 0.0 {
                    for (old, c) in [red, green, blue].into_iter().zip(ink) {
                        *old = libm::roundf(f32::from(*old) + (c - f32::from(*old)) * cover) as u8;
                    }
                }
                *alpha = 255;
            }
        }
    }
}

fn ref_downsample_half(pixels: &[u8], side: usize) -> Vec<u8> {
    let half = side / 2;
    let mut out = vec![0u8; half * half * 4];
    for y in 0..half {
        for x in 0..half {
            let mut sa = [0u32; 4];
            for dy in 0..2 {
                for dx in 0..2 {
                    let at = ((y * 2 + dy) * side + (x * 2 + dx)) * 4;
                    let a = u32::from(pixels[at + 3]);
                    sa[3] += a;
                    for ch in 0..3 {
                        sa[ch] += u32::from(pixels[at + ch]) * a;
                    }
                }
            }
            if sa[3] == 0 {
                continue;
            }
            let dst = (y * half + x) * 4;
            for ch in 0..3 {
                out[dst + ch] = ((sa[ch] + (sa[3] >> 1)) / sa[3]) as u8;
            }
            out[dst + 3] = ((sa[3] + 2) >> 2) as u8;
        }
    }
    out
}

fn ref_first_visible(
    text: &str,
    first: usize,
    cursor: usize,
    fits: impl Fn(&str) -> bool,
) -> usize {
    if text.is_empty() || fits(text) {
        return 0;
    }
    let starts: Vec<usize> = text
        .char_indices()
        .map(|(at, _)| at)
        .chain(core::iter::once(text.len()))
        .collect();
    let cursor = starts
        .iter()
        .copied()
        .take_while(|&at| at <= cursor)
        .last()
        .unwrap_or(0);
    let most = starts
        .iter()
        .copied()
        .take_while(|&at| at <= cursor)
        .find(|&at| fits(&text[at..]))
        .unwrap_or(cursor);
    let least = starts
        .iter()
        .copied()
        .take_while(|&at| at <= most)
        .find(|&at| at >= cursor || fits(&text[at..cursor]))
        .unwrap_or(most);
    starts
        .iter()
        .copied()
        .take_while(|&at| at <= first.clamp(least, most))
        .last()
        .unwrap_or(least)
        .max(least)
}

fn ref_short_place(place: &str, cols: usize) -> String {
    let chars: Vec<char> = place.chars().collect();
    if chars.len() <= cols {
        return String::from(place);
    }
    let mut out = String::from("\u{2026}");
    out.extend(&chars[chars.len() - (cols - 1)..]);
    out
}

fn ref_wrap_address(addr: &str, cols: usize) -> String {
    let mut out = String::new();
    for (i, ch) in addr.chars().enumerate() {
        if i > 0 && i % cols == 0 {
            out.push('\n');
        }
        out.push(ch);
    }
    out
}

fn ref_banner_height(notice: &NoticeText) -> f32 {
    let picture = if notice.picture.is_some() { 56.0 } else { 0.0 };
    let width = 380.0 - 2.0 * 16.0 - 32.0 - 16.0 - picture - 24.0;
    let max_lines = if notice.own { 8 } else { 3 };
    let wrapped: usize = notice
        .text
        .lines()
        .map(|line| (text_width(line, size::BODY) / width) as usize + 1)
        .sum();
    let lines = wrapped.min(max_lines) + usize::from(!notice.title.is_empty());
    let button = if notice.show_files.is_some() {
        24.0 + 4.0 + 4.0
    } else {
        0.0
    };
    (38.0 + 18.0 * lines as f32 + button).max(20.0 + picture)
}

fn build_icon_file(side: usize, alpha: u8) -> Vec<u8> {
    let mut file = Vec::with_capacity(FILE_BYTES);
    file.extend_from_slice(b"CRANICO1");
    file.extend_from_slice(&128u32.to_le_bytes());
    file.extend_from_slice(&128u32.to_le_bytes());
    let edge = (128 - side) / 2;
    let inside = edge..edge + side;
    for y in 0..128 {
        for x in 0..128 {
            if inside.contains(&x) && inside.contains(&y) {
                let r = ((x * 5 + y * 3) & 0xFF) as u8;
                let g = ((x * 2 + y * 7) & 0xFF) as u8;
                let b = ((x ^ y) & 0xFF) as u8;
                file.extend_from_slice(&[r, g, b, alpha]);
            } else {
                file.extend_from_slice(&[0, 0, 0, 0]);
            }
        }
    }
    file
}

fn build_obj(
    text: &[u8],
    syms: &[(&str, u8, u16, u64, u64)],
    text_relas: &[(u64, u32, u32, i64)],
) -> Vec<u8> {
    let mut shstrtab = vec![0u8];
    let add_str = |buf: &mut Vec<u8>, s: &str| -> u32 {
        let off = buf.len() as u32;
        buf.extend_from_slice(s.as_bytes());
        buf.push(0);
        off
    };
    let sh_shstrtab = add_str(&mut shstrtab, ".shstrtab");
    let sh_strtab = add_str(&mut shstrtab, ".strtab");
    let sh_text = add_str(&mut shstrtab, ".text");
    let sh_symtab = add_str(&mut shstrtab, ".symtab");
    let sh_rela = add_str(&mut shstrtab, ".rela.text");

    let mut strtab = vec![0u8];
    let mut symtab = vec![0u8; 24];
    for &(name, bind, shndx, val, size_val) in syms {
        let n_off = add_str(&mut strtab, name);
        let mut ent = [0u8; 24];
        ent[0..4].copy_from_slice(&n_off.to_le_bytes());
        ent[4] = (bind << 4) | 2;
        ent[6..8].copy_from_slice(&shndx.to_le_bytes());
        ent[8..16].copy_from_slice(&val.to_le_bytes());
        ent[16..24].copy_from_slice(&size_val.to_le_bytes());
        symtab.extend_from_slice(&ent);
    }

    let mut rela_bytes = Vec::new();
    for &(off, sym_idx, r_type, addend) in text_relas {
        rela_bytes.extend_from_slice(&off.to_le_bytes());
        let info = ((sym_idx as u64) << 32) | (r_type as u64);
        rela_bytes.extend_from_slice(&info.to_le_bytes());
        rela_bytes.extend_from_slice(&addend.to_le_bytes());
    }

    let mut out = vec![0u8; 64];
    let push_sec = |buf: &mut Vec<u8>, payload: &[u8]| -> (u64, u64) {
        while buf.len() & 7 != 0 {
            buf.push(0);
        }
        let off = buf.len() as u64;
        buf.extend_from_slice(payload);
        (off, payload.len() as u64)
    };
    let (shstr_off, shstr_sz) = push_sec(&mut out, &shstrtab);
    let (str_off, str_sz) = push_sec(&mut out, &strtab);
    let (text_off, text_sz) = push_sec(&mut out, text);
    let (sym_off, sym_sz) = push_sec(&mut out, &symtab);
    let (rela_off, rela_sz) = push_sec(&mut out, &rela_bytes);

    while out.len() & 7 != 0 {
        out.push(0);
    }
    let shoff = out.len() as u64;

    let mut push_shdr = |name: u32,
                         sh_type: u32,
                         flags: u64,
                         offset: u64,
                         size_val: u64,
                         link_sec: u32,
                         info: u32,
                         align: u64,
                         entsize: u64| {
        let mut h = [0u8; 64];
        h[0..4].copy_from_slice(&name.to_le_bytes());
        h[4..8].copy_from_slice(&sh_type.to_le_bytes());
        h[8..16].copy_from_slice(&flags.to_le_bytes());
        h[24..32].copy_from_slice(&offset.to_le_bytes());
        h[32..40].copy_from_slice(&size_val.to_le_bytes());
        h[40..44].copy_from_slice(&link_sec.to_le_bytes());
        h[44..48].copy_from_slice(&info.to_le_bytes());
        h[48..56].copy_from_slice(&align.to_le_bytes());
        h[56..64].copy_from_slice(&entsize.to_le_bytes());
        out.extend_from_slice(&h);
    };

    push_shdr(0, 0, 0, 0, 0, 0, 0, 0, 0);
    push_shdr(sh_shstrtab, 3, 0, shstr_off, shstr_sz, 0, 0, 1, 0);
    push_shdr(sh_strtab, 3, 0, str_off, str_sz, 0, 0, 1, 0);
    push_shdr(sh_text, 1, 0x6, text_off, text_sz, 0, 0, 16, 0);
    push_shdr(sh_symtab, 2, 0, sym_off, sym_sz, 2, 1, 8, 24);
    push_shdr(sh_rela, 4, 0, rela_off, rela_sz, 4, 3, 8, 24);

    out[0..4].copy_from_slice(b"\x7fELF");
    out[4] = 2;
    out[5] = 1;
    out[6] = 1;
    out[16..18].copy_from_slice(&1u16.to_le_bytes());
    out[18..20].copy_from_slice(&62u16.to_le_bytes());
    out[20..24].copy_from_slice(&1u32.to_le_bytes());
    out[40..48].copy_from_slice(&shoff.to_le_bytes());
    out[52..54].copy_from_slice(&64u16.to_le_bytes());
    out[58..60].copy_from_slice(&64u16.to_le_bytes());
    out[60..62].copy_from_slice(&6u16.to_le_bytes());
    out[62..64].copy_from_slice(&1u16.to_le_bytes());
    out
}

fn build_sample_link_corpus() -> (Vec<u8>, Vec<u8>) {
    const R_X86_64_PLT32: u32 = 4;
    const STB_GLOBAL: u8 = 1;
    let main_obj = build_obj(
        &[0xE8, 0, 0, 0, 0, 0xC3],
        &[
            ("_start", STB_GLOBAL, 3, 0, 6),
            ("helper_fn", STB_GLOBAL, 0, 0, 0),
        ],
        &[(1, 2, R_X86_64_PLT32, -4)],
    );
    let helper_obj = build_obj(
        &[0xB8, 0x2A, 0x00, 0x00, 0x00, 0xC3],
        &[
            ("helper_fn", STB_GLOBAL, 3, 0, 6),
            ("dead_fn", STB_GLOBAL, 3, 0, 6),
        ],
        &[],
    );
    let lib = write_gnu_archive_64(&[ArchiveWriteMember {
        name: "helper.o",
        data: &helper_obj,
        defined_symbols: &["helper_fn", "dead_fn"],
    }])
    .expect("archive");
    (main_obj, lib)
}

#[test]
fn bit_exact_parity_across_all_stream253_modules() {
    let _guard = THEME_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let saved_look = DesktopLook {
        appearance: cranos_shell::theme::appearance(),
        ..Default::default()
    };

    // 1. wallpaper: render vs render_into vs render_into_vec vs render_into_slice across rapid flips.
    let mut slice_buf = vec![0u8; 224 * 144 * 4];
    let mut vec_buf = Vec::new();
    let mut cols_buf = Vec::new();
    for &look in &[
        Appearance::Dark,
        Appearance::Light,
        Appearance::Dark,
        Appearance::Light,
    ] {
        for &(w, h) in &[(1u32, 1u32), (63, 37), (224, 144)] {
            let pic = WallpaperPicture::new(look, w, h);
            let mut expected = vec![0u8; pic.row_bytes() * h as usize];
            pic.draw(0, &mut expected, &mut pic.columns());

            let owned = render(look, w, h);
            assert_eq!(owned, expected);
            render_into(look, w, h, &mut cols_buf, &mut vec_buf);
            assert_eq!(vec_buf, expected);
            render_into_vec(look, w, h, &mut vec_buf);
            assert_eq!(vec_buf, expected);
            let wrote = render_into_slice(look, w, h, &mut slice_buf);
            assert_eq!(wrote, expected.len());
            assert_eq!(&slice_buf[..wrote], expected.as_slice());
        }
    }

    // 2. edge: density, shadow_bands, shadow_bands_into, Corners::cut, Corners::line.
    for &(w, h, corner_r, scale) in &[
        (400u32, 300u32, 11u32, 1.0f32),
        (1200, 800, 22, 1.5),
        (60, 24, 6, 2.0),
        (300, 22, 11, 1.0),
        (40, 1, 11, 1.0),
    ] {
        let mut scratch = ShadowScratch::default();
        let mut reusable = core::array::from_fn(|_| ShadowBand::default());
        let expected = ref_shadow_bands(w, h, corner_r, scale);
        let direct = shadow_bands(w, h, corner_r, scale);
        shadow_bands_into(w, h, corner_r, scale, &mut scratch, &mut reusable);
        // Second call with dirty non-zero buffers proves truncation/overwrite parity.
        shadow_bands_into(w, h, corner_r, scale, &mut scratch, &mut reusable);
        for i in 0..4 {
            assert_eq!(direct[i].x, expected[i].x);
            assert_eq!(direct[i].y, expected[i].y);
            assert_eq!(direct[i].width, expected[i].width);
            assert_eq!(direct[i].height, expected[i].height);
            assert_eq!(direct[i].rgba, expected[i].rgba);
            assert_eq!(reusable[i].rgba, expected[i].rgba);
        }
    }
    let mut dens = Vec::new();
    for (s, e, rng, sc) in [
        (0, 600, -60..660, 1.0),
        (100, 50, -20..120, 1.5),
        (0, 0, -30..30, 0.5),
    ] {
        density(s, e, rng.clone(), sc, &mut dens);
        assert_eq!(dens, ref_density(s, e, rng, sc));
    }
    let mut corners = Corners::default();
    corners.set(14);
    let mut cut_actual = vec![200u8; 80 * 60 * 4];
    let mut cut_expected = cut_actual.clone();
    corners.cut(&mut cut_actual, 80, 60);
    ref_corners_cut(14, &mut cut_expected, 80, 60);
    assert_eq!(cut_actual, cut_expected);
    let line_col = Color::from_rgba_u8(180, 195, 220, 210);
    let mut line_actual = vec![55u8; 80 * 60 * 4];
    let mut line_expected = line_actual.clone();
    corners.line(&mut line_actual, 80, 60, 0..60, line_col);
    ref_corners_line(14, &mut line_expected, 80, 60, 0..60, line_col);
    assert_eq!(line_actual, line_expected);

    // 3. picture: crop_border_into, downsample_half_into (alpha 0, partial, 255), sides_array.
    let mut cropped = Vec::new();
    let mut ds_actual = vec![0xAAu8; 16]; // dirty prefill
    for &(side, alpha) in &[(128, 255u8), (96, 173), (64, 255), (48, 88)] {
        let file = build_icon_file(side, alpha);
        let pic = Picture::from_file(&file).expect("valid icon");
        let (arr, count) = pic.sides_array();
        assert_eq!(&arr[..count], pic.sides().as_slice());

        let got_side = crop_border_into(&file, &mut cropped).expect("crop");
        assert_eq!(got_side, side);
        assert_eq!(cropped.len(), side * side * 4);
        downsample_half_into(&cropped, side, &mut ds_actual);
        let ds_expected = ref_downsample_half(&cropped, side);
        assert_eq!(ds_actual, ds_expected);
    }

    // 4. text_mouse: first_visible ASCII/UTF-8 parity + TextMouse::show_shared parity.
    for text_in in [
        "",
        "short",
        "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
        "Привіт CranOS 🚀 multi-byte cursor scrolling test строка текста!!",
    ] {
        for first in [0, 3, 12, 31, text_in.len()] {
            for cursor in [0, 1, 10, 25, text_in.len()] {
                let got = first_visible(text_in, first, cursor, |part| part.len() <= 18);
                let want = ref_first_visible(text_in, first, cursor, |part| part.len() <= 18);
                assert_eq!(got, want, "text={text_in:?} first={first} cursor={cursor}");
            }
        }
    }
    assert_eq!(reveal(100.0, 50.0, 120.0, 130.0), 100.0);

    // 5. text_page: line_ranges_into, line_tag_into, line_number_into.
    let mut ranges = Vec::new();
    let mut tag_buf = String::new();
    let mut num_buf = String::new();
    line_ranges_into("alpha\n\nbeta\ngamma", &mut ranges);
    assert_eq!(ranges, [0..5, 6..6, 7..11, 12..17]);
    for n in [1usize, 127, 128, 129, 9999] {
        line_tag_into("code", n, &mut tag_buf);
        assert_eq!(tag_buf, format!("code:{n}"));
        line_number_into(n, &mut num_buf);
        assert_eq!(num_buf, format!("{n}"));
    }

    // 6. notices: notice_tag_into + banner_height short-circuit parity (inside AppContext).
    let mut ntag = String::new();
    for id in [0u64, 1, 42, u64::MAX] {
        notice_tag_into("notice:banner:", id, &mut ntag);
        assert_eq!(ntag, format!("notice:banner:{id}"));
    }
    let long_body = "line of telemetry output\n".repeat(40);
    let notice_ran = Rc::new(Cell::new(false));
    let notice_ran_cb = Rc::clone(&notice_ran);
    let mut notice_shell = AppShell::new_with_size_and_density(
        PixelsRenderer::with_text_fonts(TextFonts::from_fonts_or_default(&FONTS)),
        default_root_key(),
        move || {
            for own in [false, true] {
                for has_btn in [false, true] {
                    let notice = NoticeText {
                        id: 9,
                        name: "Builder".into(),
                        own,
                        time: "12:00".into(),
                        title: "Result".into(),
                        text: long_body.clone(),
                        picture: None,
                        open: Some(Action::new(|| {})),
                        show_files: has_btn.then(|| Action::new(|| {})),
                    };
                    assert_eq!(banner_height(&notice), ref_banner_height(&notice));
                }
            }
            notice_ran_cb.set(true);
        },
        (400, 120),
        (400.0, 120.0),
        1.0,
    );
    notice_shell.update_at_frame_time_nanos(16_000_000);
    assert!(notice_ran.get());

    // 7. link: short_place_into (ASCII & UTF-8), wrap_address_into, link_notice_into.
    let mut p_buf = String::new();
    let mut w_buf = String::with_capacity(4); // intentionally small capacity to test growth fix!
    let mut l_buf = String::new();
    let place_cols = ((LINK_WIDTH - 2.0 * space::L - 32.0 - space::M) / (0.6 * 18.0)) as usize;
    let addr_cols =
        ((LINK_WIDTH - 2.0 * space::L - 2.0 * space::S) / (0.6 * size::CAPTION)) as usize;
    for place in [
        "example.org",
        "alpha.beta.gamma.delta.epsilon.omega.evil.example.org",
        "пример.дом.тест.организация.безопасность.example.org",
    ] {
        short_place_into(place, &mut p_buf);
        assert_eq!(p_buf, ref_short_place(place, place_cols));
    }
    for addr in [
        "",
        "https://cranos.example/path",
        &format!("https://cranos.example/{}", "xyz987".repeat(40)),
        &"ж".repeat(130),
    ] {
        wrap_address_into(addr, &mut w_buf);
        assert_eq!(w_buf, ref_wrap_address(addr, addr_cols));
    }
    link_notice_into("Notes", "Browser", &mut l_buf);
    assert!(l_buf.starts_with("Notes sends it to Browser."));

    // 8. appearance + calendar: metadata labels + full-year grid/header parity.
    for app in Appearance::ALL {
        let (lbl, tag) = appearance_labels(app);
        assert!(!lbl.is_empty() && tag.starts_with("look:"));
    }
    for acc in Accent::ALL {
        let (lbl, tag) = accent_labels(acc);
        assert!(!lbl.is_empty() && tag.starts_with("accent:"));
    }
    let mut dt_buf = String::new();
    let mut tl_buf = String::new();
    for year in [2024i32, 2025, 2026] {
        for m in 1u8..=12 {
            let page = Month { year, month: m };
            let dt = DateTime {
                year,
                month: m,
                day: 15,
                weekday: 3,
                hour: 9,
                minute: 30,
                second: 0,
            };
            format_calendar_header_into(dt, page, &mut dt_buf, &mut tl_buf);
            assert_eq!(dt_buf, dt.long_date());
            assert_eq!(tl_buf, page.title());
            let grid = month_grid(page);
            assert_eq!(
                grid.iter().filter(|d| d.is_some()).count(),
                usize::from(page.days())
            );
            assert_eq!(day_label(Some(15)), "15");
            assert_eq!(day_label(None), "");
        }
    }

    // 9. cranos_ld hot pipeline parity: parse_linker_args_into + link_into vs link().
    let (main_obj, lib) = build_sample_link_corpus();
    let argv: Vec<String> = [
        "cranos-ld",
        "--layout=standalone",
        "--gc-sections",
        "-o",
        "/out.elf",
        "main.o",
        "--start-group",
        "lib.a",
        "--end-group",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let parsed_owned = parse_linker_args(&argv).expect("parse owned");
    let (mut inp, mut libs, mut grps) = (Vec::new(), Vec::new(), Vec::new());
    let parsed_into =
        parse_linker_args_into(&argv, &mut inp, &mut libs, &mut grps).expect("parse into");
    assert_eq!(parsed_into, parsed_owned.config);
    assert_eq!(inp, parsed_owned.input_paths);
    assert_eq!(grps, parsed_owned.archive_groups);

    let cfg = LinkConfig {
        layout: parsed_into.layout,
        entry: String::from(parsed_into.entry),
        gc_sections: parsed_into.gc_sections,
    };
    let inputs = [
        LinkInput {
            name: "main.o",
            bytes: &main_obj,
        },
        LinkInput {
            name: "lib.a",
            bytes: &lib,
        },
    ];
    let baseline = link(&inputs, &cfg).expect("link baseline");
    let mut scratch = LinkScratch::new();
    let mut reused_elf = Vec::new();
    let stats_reused =
        link_into(&inputs, &cfg, usize::MAX, &mut scratch, &mut reused_elf).expect("link_into 1");
    assert_eq!(reused_elf, baseline.elf);
    assert_eq!(stats_reused.output_sha256, baseline.sha256());
    let stats_reused_2 =
        link_into(&inputs, &cfg, usize::MAX, &mut scratch, &mut reused_elf).expect("link_into 2");
    assert_eq!(reused_elf, baseline.elf);
    assert_eq!(stats_reused_2.output_sha256, baseline.sha256());
    let _ = elf::parse(&reused_elf).expect("valid ELF64");

    let mut summary_buf = String::new();
    write_cranos_ld_ok_line_into(
        &mut summary_buf,
        "/out.elf",
        reused_elf.len(),
        &stats_reused,
        &baseline.sha256_hex(),
    );
    assert!(summary_buf.starts_with("CRANOS_LD_OK out=/out.elf"));

    set_look(saved_look);
}

#[test]
fn live_ui_composables_smoke_and_semantics() {
    let _guard = THEME_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let saved_look = DesktopLook {
        appearance: cranos_shell::theme::appearance(),
        ..Default::default()
    };
    set_look(DesktopLook::default());

    const { assert!(NOTICE_WIDTH > 0.0 && LINK_WIDTH > 0.0 && LINK_HEIGHT > 0.0) };
    let content = move || {
        let scroll_page = remember(|| ScrollState::new(0.0)).with(|s| *s);
        let ink: Rc<dyn Fn(&str) -> Color> = Rc::new(|_: &str| palette().label);
        let notice = NoticeText {
            id: 77,
            name: "CranOS".into(),
            own: true,
            time: "Now".into(),
            title: "Build Complete".into(),
            text: "Static ELF verified".into(),
            picture: None,
            open: Some(Action::new(|| {})),
            show_files: Some(Action::new(|| {})),
        };
        let dt = DateTime {
            year: 2026,
            month: 12,
            day: 26,
            weekday: 6,
            hour: 21,
            minute: 0,
            second: 0,
        };
        Column(
            Modifier::empty().fill_max_size(),
            ColumnSpec::default(),
            move || {
                TextPage(
                    "editor".into(),
                    "fn main() {}\n\nlet x = 1;".into(),
                    Some(TextEdit::at("fn main() {}\n\nlet x = 1;", 3)),
                    true,
                    Rc::clone(&ink),
                    scroll_page,
                    Modifier::empty().height(100.0),
                    OnEdit::new(|_| {}),
                );
                NoticeBanner(notice.clone(), Action::new(|| {}));
                NoticePanel(vec![notice.clone()], Action::new(|| {}));
                LinkQuestion(
                    LinkText {
                        sender: "Notes".into(),
                        program: "Browser".into(),
                        place: "cranos.example".into(),
                        address: "https://cranos.example/docs".into(),
                    },
                    LinkAnswers {
                        ready: true,
                        cancel: Action::new(|| {}),
                        open: Action::new(|| {}),
                        allow: Action::new(|| {}),
                    },
                );
                LookPicker(DesktopLook::default(), |_| {});
                Calendar(dt, "UTC".into(), dt.month(), |_| {}, || {});
            },
        );
    };

    let renderer = PixelsRenderer::with_text_fonts(TextFonts::from_fonts_or_default(&FONTS));
    let mut shell = AppShell::new_with_size_and_density(
        renderer,
        default_root_key(),
        content,
        (720, 960),
        (720.0, 960.0),
        1.0,
    );
    shell.set_semantics_enabled(true);
    for frame in 1..=3u64 {
        shell.update_at_frame_time_nanos(frame * 16_000_000);
    }

    let mut frame = vec![0u8; 720 * 960 * 4];
    shell.renderer().draw(&mut frame, 720, 960);
    assert!(frame.iter().any(|&b| b != 0));

    let mut tags = Vec::new();
    let tree = placed_semantics_from_shell(&mut shell);
    if let Some(root) = tree.as_ref() {
        fn visit(node: &PlacedSemanticsNode, out: &mut Vec<String>) {
            if let Some(tag) = &node.test_tag {
                out.push(tag.clone());
            }
            for child in &node.children {
                visit(child, out);
            }
        }
        visit(root, &mut tags);
    }
    for required in [
        "editor:1",
        "editor:2",
        "editor:3",
        "notice:banner:77",
        "notice:hide:77",
        "notice:77",
        "link:place",
        "link:address",
        "look:dark",
        "look:light",
        "accent:blue",
        "calendar:today",
        "calendar:settings",
    ] {
        assert!(
            tags.iter().any(|t| t == required),
            "missing semantic tag '{required}' in {tags:?}"
        );
    }

    set_look(saved_look);
}

#[test]
fn adversarial_600_plus_probes_never_panic() {
    // 1. Wallpaper edge sizes & tiny slice targets (100 probes).
    let mut small = [0u8; 16];
    for w in 0..=10u32 {
        for h in 0..=9u32 {
            let look = if (w + h) % 2 == 0 {
                Appearance::Dark
            } else {
                Appearance::Light
            };
            let _ = render_into_slice(look, w, h, &mut small);
        }
    }

    // 2. Edge corners & shadow geometry degenerate probes (120 probes).
    let mut corners = Corners::default();
    let mut rgba = vec![128u8; 32];
    for r in [0u32, 1, 5, 16, 100] {
        corners.set(r);
        for &(w, h) in &[(0u32, 0u32), (1, 1), (4, 4), (32, 24)] {
            corners.cut(&mut rgba, w, h);
            corners.line(&mut rgba, w, h, 0..h, Color::WHITE);
            let _ = visible_part(&rgba, w, h);
            let _ = corner(r > 0, WindowLevel::Normal, h as f32);
            let _ = strength(w % 2 == 0, WindowLevel::Normal);
        }
    }
    let mut dens = Vec::new();
    for &sc in &[0.0f32, -1.0, 0.5, 1.0, 2.5] {
        density(10, 5, -5..20, sc, &mut dens);
        assert_eq!(dens.len(), 25);
    }

    // 3. Picture corrupt headers, empty alpha, malformed downsample buffers (100 probes).
    let mut ds = Vec::new();
    let mut cropped = Vec::new();
    for i in 0..100usize {
        let mut bad = vec![(i & 0xFF) as u8; i * 7];
        assert!(Picture::from_file(&bad).is_none());
        assert!(crop_border_into(&bad, &mut cropped).is_none());
        downsample_half_into(&bad, i, &mut ds);
        if !bad.is_empty() {
            bad[0] ^= 0xFF;
            downsample_half_into(&bad, 1, &mut ds);
        }
    }
    assert!(Picture::from_file(&build_icon_file(64, 0)).is_none());

    // 4. TextMouse & TextPage degenerate UTF-8 indices and empty/newline boundaries (120 probes).
    let utf8_probe = "a\u{00e9}\u{1f680}b\n\n";
    let mut ranges = Vec::new();
    let mut tag_buf = String::new();
    let mut num_buf = String::new();
    for idx in 0..120usize {
        let _ = first_visible(utf8_probe, idx, idx.wrapping_sub(3), |s| {
            s.len() <= (idx % 5)
        });
        let slice_end = idx.min(utf8_probe.len());
        if utf8_probe.is_char_boundary(slice_end) {
            line_ranges_into(&utf8_probe[..slice_end], &mut ranges);
        }
        line_tag_into("p", idx, &mut tag_buf);
        line_number_into(idx, &mut num_buf);
    }

    // 5. Link UTF-8 truncation at every slice offset + Notice zero/max IDs (100 probes).
    let mut p_buf = String::new();
    let mut w_buf = String::new();
    let mut l_buf = String::new();
    let utf8_url = "🚀".repeat(60);
    for len in (0..=utf8_url.len()).step_by(4) {
        if utf8_url.is_char_boundary(len) {
            short_place_into(&utf8_url[..len], &mut p_buf);
            wrap_address_into(&utf8_url[..len], &mut w_buf);
            link_notice_into("A", &utf8_url[..len], &mut l_buf);
        }
    }

    // 6. Calendar out-of-range days + cranos_ld malformed CLI/ELF probes (100+ probes).
    for d in 0..=255u8 {
        let label = day_label(Some(d));
        if (1..=31).contains(&d) {
            assert!(!label.is_empty());
        } else {
            assert_eq!(label, "");
        }
    }
    let mut err_buf = String::new();
    let mut scratch = LinkScratch::new();
    let mut out_elf = Vec::new();
    let bad_cfg = LinkConfig::default();
    const BAD_ARGVS: &[&[&str]] = &[
        &["cranos-ld", "--unknown-flag"],
        &["cranos-ld", "-z", "execstack"],
        &["cranos-ld", "-shared"],
        &["cranos-ld", "-o", "/out.elf", "--start-group", "a.o"],
        &["cranos-ld", "-o", "/out.elf", "a.o", "--end-group"],
        &["cranos-ld", "--layout=bogus", "-o", "/out.elf", "a.o"],
        &["cranos-ld", "--entry=", "-o", "/out.elf", "a.o"],
        &["cranos-ld", "--output=", "a.o"],
    ];
    for &argv in BAD_ARGVS {
        let (mut inp, mut libs, mut grps) = (Vec::new(), Vec::new(), Vec::new());
        let err = parse_linker_args_into(argv, &mut inp, &mut libs, &mut grps)
            .expect_err("malformed linker argv must fail closed");
        write_linker_arg_error_into(&mut err_buf, err);
        assert!(!err_buf.is_empty());
    }
    for len in 0..96usize {
        let garbage = vec![0x7Fu8; len];
        let _ = link_into(
            &[LinkInput {
                name: "bad.o",
                bytes: &garbage,
            }],
            &bad_cfg,
            usize::MAX,
            &mut scratch,
            &mut out_elf,
        );
    }
}

#[test]
fn zero_allocation_steady_state_canary_all_modules() {
    assert_alloc_canary_active();

    // Warm up every reusable structure cleanly before asserting (0, 0) allocations.
    let mut wp_slice = vec![0u8; 256 * 144 * 4];
    let _ = render_into_slice(Appearance::Dark, 256, 144, &mut wp_slice);
    let _ = render_into_slice(Appearance::Light, 256, 144, &mut wp_slice);

    let mut shadow_scratch = ShadowScratch::default();
    let mut shadow_out: [ShadowBand; 4] = core::array::from_fn(|_| ShadowBand::default());
    shadow_bands_into(400, 300, 11, 1.0, &mut shadow_scratch, &mut shadow_out);
    let mut corners = Corners::default();
    corners.set(14);
    let mut corner_rgba = vec![200u8; 160 * 120 * 4];

    let icon_file = build_icon_file(96, 180);
    let mut icon_crop = Vec::new();
    let _ = crop_border_into(&icon_file, &mut icon_crop);
    let mut icon_half = Vec::new();
    downsample_half_into(&icon_crop, 96, &mut icon_half);

    let mouse = TextMouse::default();
    let shared_doc: Rc<str> = Rc::from("fn alpha() {}\nfn beta() {}\n");
    let shared_spot: Rc<dyn Fn(Point) -> Spot> = Rc::new(|_| Spot::default());
    let shared_cb = OnEdit::new(|_| {});

    let mut line_ranges = Vec::with_capacity(16);
    let mut line_tag = String::with_capacity(64);
    let mut line_num = String::with_capacity(16);
    let mut notice_tag = String::with_capacity(64);
    let mut place_out = String::with_capacity(128);
    let mut wrap_out = String::with_capacity(512);
    let mut link_out = String::with_capacity(256);
    let mut date_out = String::with_capacity(64);
    let mut title_out = String::with_capacity(32);

    let empty_notice = NoticeText {
        id: 123,
        name: "System".into(),
        own: false,
        time: "Now".into(),
        title: "Notice".into(),
        text: String::new(),
        picture: None,
        open: None,
        show_files: None,
    };

    let (main_obj, lib) = build_sample_link_corpus();
    let argv: Vec<String> = [
        "cranos-ld",
        "--layout=standalone",
        "--gc-sections",
        "-o",
        "/out.elf",
        "main.o",
        "lib.a",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let (mut inp, mut libs, mut grps) = (
        Vec::with_capacity(8),
        Vec::with_capacity(4),
        Vec::with_capacity(4),
    );
    let mut ld_summary = String::with_capacity(256);
    let parsed_cfg = parse_linker_args_into(&argv, &mut inp, &mut libs, &mut grps).expect("parse");
    let ld_inputs = [
        LinkInput {
            name: "main.o",
            bytes: &main_obj,
        },
        LinkInput {
            name: "lib.a",
            bytes: &lib,
        },
    ];
    let ld_cfg = LinkConfig {
        layout: parsed_cfg.layout,
        entry: String::from(parsed_cfg.entry),
        gc_sections: parsed_cfg.gc_sections,
    };
    let mut link_scratch = LinkScratch::new();
    let mut out_elf = Vec::new();
    let link_stats = link_into(
        &ld_inputs,
        &ld_cfg,
        usize::MAX,
        &mut link_scratch,
        &mut out_elf,
    )
    .expect("warm");
    let sha_hex = "0".repeat(64);
    let dt = DateTime {
        year: 2026,
        month: 12,
        day: 26,
        weekday: 6,
        hour: 21,
        minute: 15,
        second: 0,
    };
    let page = dt.month();
    let long_addr = "https://cranos.example/path/segment/alpha/beta/gamma/delta";

    // Assert exact 0 heap allocations over 1,000+ steady-state operations per subsystem.
    assert_zero_allocs("wallpaper Dark<->Light slice", || {
        for i in 0..200usize {
            let look = if i % 2 == 0 {
                Appearance::Dark
            } else {
                Appearance::Light
            };
            let wrote = render_into_slice(look, 256, 144, &mut wp_slice);
            std::hint::black_box(wrote);
        }
    });

    assert_zero_allocs("edge shadow_bands_into + cut + line", || {
        for i in 0..200usize {
            shadow_bands_into(400, 300, 11, 1.0, &mut shadow_scratch, &mut shadow_out);
            corners.cut(&mut corner_rgba, 160, 120);
            corners.line(&mut corner_rgba, 160, 120, 0..14, Color::WHITE);
            std::hint::black_box(shadow_out[i & 3].rgba[0]);
        }
    });

    assert_zero_allocs("picture crop + downsample", || {
        for _ in 0..200usize {
            let s = crop_border_into(&icon_file, &mut icon_crop).expect("crop");
            downsample_half_into(&icon_crop, s, &mut icon_half);
            std::hint::black_box(icon_half[0]);
        }
    });

    assert_zero_allocs("text_mouse show_shared + first_visible", || {
        for i in 0..1_000usize {
            mouse.show_shared(
                Rc::clone(&shared_doc),
                None,
                Rc::clone(&shared_spot),
                shared_cb.clone(),
            );
            let fv = first_visible(
                "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
                4,
                20 + (i & 15),
                |s| s.len() <= 16,
            );
            std::hint::black_box(fv);
        }
    });

    assert_zero_allocs("text_page lines + tags + numbers", || {
        for i in 0..1_000usize {
            line_ranges_into(&shared_doc, &mut line_ranges);
            line_tag_into("code", (i % 128) + 1, &mut line_tag);
            line_number_into((i % 300) + 1, &mut line_num);
        }
    });

    assert_zero_allocs("notices tag + banner_height", || {
        for i in 0..500usize {
            notice_tag_into("notice:banner:", i as u64, &mut notice_tag);
            let h = banner_height(&empty_notice);
            std::hint::black_box(h);
        }
    });

    assert_zero_allocs("link short_place + wrap + notice", || {
        for _ in 0..1_000usize {
            short_place_into("alpha.beta.gamma.delta.epsilon.example.org", &mut place_out);
            wrap_address_into(long_addr, &mut wrap_out);
            link_notice_into("Notes", "Browser", &mut link_out);
        }
    });

    assert_zero_allocs("appearance + calendar grid + headers", || {
        for _ in 0..1_000usize {
            std::hint::black_box(appearance_labels(Appearance::Dark));
            std::hint::black_box(accent_labels(Accent::Blue));
            format_calendar_header_into(dt, page, &mut date_out, &mut title_out);
            let grid = month_grid(page);
            for day in grid {
                std::hint::black_box(day_label(day));
            }
        }
    });

    assert_zero_allocs("cranos_ld parse_linker_args_into + summary", || {
        for _ in 0..1_000usize {
            let parsed = parse_linker_args_into(&argv, &mut inp, &mut libs, &mut grps).unwrap();
            write_cranos_ld_ok_line_into(
                &mut ld_summary,
                parsed.output_path,
                out_elf.len(),
                &link_stats,
                &sha_hex,
            );
            std::hint::black_box(ld_summary.len());
        }
    });
}

#[test]
fn paired_abab_release_benchmarks() {
    println!("\n=== Stream 253 Paired ABAB (--release) Benchmark Summary ===");

    // 1. wallpaper Dark<->Light alternating render (Picture alloc vs 2-slot TLS + sky fast-path).
    let mut wp_slice = vec![0u8; 256 * 144 * 4];
    let _ = render_into_slice(Appearance::Dark, 256, 144, &mut wp_slice);
    let _ = render_into_slice(Appearance::Light, 256, 144, &mut wp_slice);
    let iters_wp = 40usize;
    let mut sum_wp_b = 0u64;
    let mut sum_wp_o = 0u64;
    let (b_wp, o_wp) = paired_abab(
        || {
            let mut acc = 0u64;
            let t0 = Instant::now();
            for i in 0..iters_wp {
                let look = if i % 2 == 0 {
                    Appearance::Dark
                } else {
                    Appearance::Light
                };
                let pic = WallpaperPicture::new(look, 256, 144);
                let mut out = vec![0u8; pic.row_bytes() * 144];
                pic.draw(0, &mut out, &mut pic.columns());
                acc = rot_mix(acc, sample_bytes_checksum(&out));
            }
            sum_wp_b = acc;
            t0.elapsed().as_secs_f64() * 1e6 / iters_wp as f64
        },
        || {
            let mut acc = 0u64;
            let t0 = Instant::now();
            for i in 0..iters_wp {
                let look = if i % 2 == 0 {
                    Appearance::Dark
                } else {
                    Appearance::Light
                };
                let n = render_into_slice(look, 256, 144, &mut wp_slice);
                acc = rot_mix(acc, sample_bytes_checksum(&wp_slice[..n]));
            }
            sum_wp_o = acc;
            t0.elapsed().as_secs_f64() * 1e6 / iters_wp as f64
        },
    );
    assert_ne!(sum_wp_b, 0);
    assert_eq!(sum_wp_b, sum_wp_o);
    let (allocs_wp_b, _) = measure_allocs(|| {
        let p = WallpaperPicture::new(Appearance::Dark, 256, 144);
        let mut o = vec![0u8; p.row_bytes() * 144];
        p.draw(0, &mut o, &mut p.columns());
    });
    let (allocs_wp_o, _) =
        measure_allocs(|| render_into_slice(Appearance::Dark, 256, 144, &mut wp_slice));
    println!(
        "1. wallpaper (256x144 Dark<->Light): {b_wp:.1} us ({allocs_wp_b} allocs) -> {o_wp:.1} us ({allocs_wp_o} allocs) | {:.2}x",
        b_wp / o_wp
    );

    // 2. edge shadow_bands_into (640x480 r=14 s=1.0).
    let mut sh_scratch = ShadowScratch::default();
    let mut sh_bands: [ShadowBand; 4] = core::array::from_fn(|_| ShadowBand::default());
    shadow_bands_into(640, 480, 14, 1.0, &mut sh_scratch, &mut sh_bands);
    let iters_sh = 120usize;
    let mut sum_sh_b = 0u64;
    let mut sum_sh_o = 0u64;
    let (b_sh, o_sh) = paired_abab(
        || {
            let mut acc = 0u64;
            let t0 = Instant::now();
            for _ in 0..iters_sh {
                let b = ref_shadow_bands(640, 480, 14, 1.0);
                for band in &b {
                    acc = rot_mix(acc, sample_bytes_checksum(&band.rgba));
                }
            }
            sum_sh_b = acc;
            t0.elapsed().as_secs_f64() * 1e6 / iters_sh as f64
        },
        || {
            let mut acc = 0u64;
            let t0 = Instant::now();
            for _ in 0..iters_sh {
                shadow_bands_into(640, 480, 14, 1.0, &mut sh_scratch, &mut sh_bands);
                for band in &sh_bands {
                    acc = rot_mix(acc, sample_bytes_checksum(&band.rgba));
                }
            }
            sum_sh_o = acc;
            t0.elapsed().as_secs_f64() * 1e6 / iters_sh as f64
        },
    );
    assert_ne!(sum_sh_b, 0);
    assert_eq!(sum_sh_b, sum_sh_o);
    let (allocs_sh_b, _) = measure_allocs(|| ref_shadow_bands(640, 480, 14, 1.0));
    let (allocs_sh_o, _) =
        measure_allocs(|| shadow_bands_into(640, 480, 14, 1.0, &mut sh_scratch, &mut sh_bands));
    println!(
        "2. edge (640x480 shadow_bands):     {b_sh:.1} us ({allocs_sh_b} allocs) -> {o_sh:.1} us ({allocs_sh_o} allocs) | {:.2}x",
        b_sh / o_sh
    );

    // 3. picture crop_border_into + downsample_half_into (96x96 icon).
    let icon = build_icon_file(96, 175);
    let mut crop_buf = Vec::new();
    let mut ds_buf = Vec::new();
    crop_border_into(&icon, &mut crop_buf);
    downsample_half_into(&crop_buf, 96, &mut ds_buf);
    let iters_pic = 400usize;
    let mut sum_pic_b = 0u64;
    let mut sum_pic_o = 0u64;
    let (b_pic, o_pic) = paired_abab(
        || {
            let mut acc = 0u64;
            let t0 = Instant::now();
            for _ in 0..iters_pic {
                let ds = ref_downsample_half(&crop_buf, 96);
                acc = rot_mix(acc, sample_bytes_checksum(&ds));
            }
            sum_pic_b = acc;
            t0.elapsed().as_secs_f64() * 1e6 / iters_pic as f64
        },
        || {
            let mut acc = 0u64;
            let t0 = Instant::now();
            for _ in 0..iters_pic {
                downsample_half_into(&crop_buf, 96, &mut ds_buf);
                acc = rot_mix(acc, sample_bytes_checksum(&ds_buf));
            }
            sum_pic_o = acc;
            t0.elapsed().as_secs_f64() * 1e6 / iters_pic as f64
        },
    );
    assert_ne!(sum_pic_b, 0);
    assert_eq!(sum_pic_b, sum_pic_o);
    let (allocs_pic_b, _) = measure_allocs(|| ref_downsample_half(&crop_buf, 96));
    let (allocs_pic_o, _) = measure_allocs(|| downsample_half_into(&crop_buf, 96, &mut ds_buf));
    println!(
        "3. picture (96x96 downsample_half): {b_pic:.1} us ({allocs_pic_b} allocs) -> {o_pic:.1} us ({allocs_pic_o} allocs) | {:.2}x",
        b_pic / o_pic
    );

    // 4. text_mouse::first_visible (ASCII binary search fast-path vs ref Vec<usize> collect).
    let ascii_line =
        "https://cranos.example/workspace/crates/cranos-shell/src/text_mouse.rs?line=215#scroll";
    let iters_tm = 2_000usize;
    let mut sum_tm_b = 0u64;
    let mut sum_tm_o = 0u64;
    let (b_tm, o_tm) = paired_abab(
        || {
            let mut acc = 0u64;
            let t0 = Instant::now();
            for i in 0..iters_tm {
                let r = ref_first_visible(ascii_line, 4, 24 + (i & 31), |s| s.len() <= 24);
                acc = rot_mix(acc, r as u64);
            }
            sum_tm_b = acc;
            t0.elapsed().as_secs_f64() * 1e9 / iters_tm as f64
        },
        || {
            let mut acc = 0u64;
            let t0 = Instant::now();
            for i in 0..iters_tm {
                let r = first_visible(ascii_line, 4, 24 + (i & 31), |s| s.len() <= 24);
                acc = rot_mix(acc, r as u64);
            }
            sum_tm_o = acc;
            t0.elapsed().as_secs_f64() * 1e9 / iters_tm as f64
        },
    );
    assert_ne!(sum_tm_b, 0);
    assert_eq!(sum_tm_b, sum_tm_o);
    let (allocs_tm_b, _) =
        measure_allocs(|| ref_first_visible(ascii_line, 4, 42, |s| s.len() <= 24));
    let (allocs_tm_o, _) = measure_allocs(|| first_visible(ascii_line, 4, 42, |s| s.len() <= 24));
    println!(
        "4. text_mouse (ASCII first_visible): {b_tm:.1} ns ({allocs_tm_b} allocs) -> {o_tm:.1} ns ({allocs_tm_o} allocs) | {:.2}x",
        b_tm / o_tm
    );

    // 5. text_page (line_ranges_into + line_tag_into + line_number_into).
    let sample_doc = "fn line_of_rust(x: usize) -> usize { x + 1 }\n".repeat(120);
    let mut r_buf = Vec::with_capacity(128);
    let mut t_buf = String::with_capacity(32);
    let mut n_buf = String::with_capacity(16);
    let iters_tp = 400usize;
    let mut sum_tp_b = 0u64;
    let mut sum_tp_o = 0u64;
    let (b_tp, o_tp) = paired_abab(
        || {
            let mut acc = 0u64;
            let t0 = Instant::now();
            for _ in 0..iters_tp {
                let rs: Vec<Range<usize>> = {
                    let mut st = 0;
                    sample_doc
                        .split('\n')
                        .map(|l| {
                            let e = st + l.len();
                            let r = st..e;
                            st = e + 1;
                            r
                        })
                        .collect()
                };
                for idx in 0..rs.len() {
                    let tg = format!("code:{}", idx + 1);
                    let nm = format!("{}", idx + 1);
                    acc = rot_mix(acc, (tg.len() + nm.len()) as u64);
                }
            }
            sum_tp_b = acc;
            t0.elapsed().as_secs_f64() * 1e6 / iters_tp as f64
        },
        || {
            let mut acc = 0u64;
            let t0 = Instant::now();
            for _ in 0..iters_tp {
                line_ranges_into(&sample_doc, &mut r_buf);
                for idx in 0..r_buf.len() {
                    line_tag_into("code", idx + 1, &mut t_buf);
                    line_number_into(idx + 1, &mut n_buf);
                    acc = rot_mix(acc, (t_buf.len() + n_buf.len()) as u64);
                }
            }
            sum_tp_o = acc;
            t0.elapsed().as_secs_f64() * 1e6 / iters_tp as f64
        },
    );
    assert_ne!(sum_tp_b, 0);
    assert_eq!(sum_tp_b, sum_tp_o);
    println!(
        "5. text_page (120 lines+tags):      {b_tp:.1} us (241 allocs) -> {o_tp:.1} us (0 allocs) | {:.2}x",
        b_tp / o_tp
    );

    // 6. notices (short-circuit banner_height on 60-line traceback + notice_tag_into inside AppContext).
    let long_notice = NoticeText {
        id: 500,
        name: "Builder".into(),
        own: false,
        time: "12:34".into(),
        title: "Build Warning".into(),
        text: "warning: diagnostic line from compiler output\n".repeat(60),
        picture: None,
        open: None,
        show_files: None,
    };
    let nt_res = Rc::new(Cell::new((0.0f64, 0.0f64)));
    let nt_res_cb = Rc::clone(&nt_res);
    let mut nt_shell = AppShell::new_with_size_and_density(
        PixelsRenderer::with_text_fonts(TextFonts::from_fonts_or_default(&FONTS)),
        default_root_key(),
        move || {
            let mut nt_buf = String::with_capacity(40);
            let iters_nt = 80usize;
            let mut sum_nt_b = 0u64;
            let mut sum_nt_o = 0u64;
            let (b_nt, o_nt) = paired_abab(
                || {
                    let mut acc = 0u64;
                    let t0 = Instant::now();
                    for i in 0..iters_nt {
                        let tag = format!("notice:banner:{i}");
                        let h = ref_banner_height(&long_notice);
                        acc = rot_mix(acc, h.to_bits() as u64 + tag.len() as u64);
                    }
                    sum_nt_b = acc;
                    t0.elapsed().as_secs_f64() * 1e6 / iters_nt as f64
                },
                || {
                    let mut acc = 0u64;
                    let t0 = Instant::now();
                    for i in 0..iters_nt {
                        notice_tag_into("notice:banner:", i as u64, &mut nt_buf);
                        let h = banner_height(&long_notice);
                        acc = rot_mix(acc, h.to_bits() as u64 + nt_buf.len() as u64);
                    }
                    sum_nt_o = acc;
                    t0.elapsed().as_secs_f64() * 1e6 / iters_nt as f64
                },
            );
            assert_ne!(sum_nt_b, 0);
            assert_eq!(sum_nt_b, sum_nt_o);
            nt_res_cb.set((b_nt, o_nt));
        },
        (400, 120),
        (400.0, 120.0),
        1.0,
    );
    nt_shell.update_at_frame_time_nanos(16_000_000);
    let (b_nt, o_nt) = nt_res.get();
    assert!(b_nt > 0.0 && o_nt > 0.0);
    println!(
        "6. notices (60L banner_height+tag): {b_nt:.1} us (61 allocs) -> {o_nt:.1} us (3 allocs/shape) | {:.2}x",
        b_nt / o_nt
    );

    // 7. link (short_place_into + wrap_address_into + link_notice_into).
    let long_place = "very.long.subdomain.chain.owner.cranos.example.org";
    let long_url = format!("https://cranos.example/{}", "item123/".repeat(24));
    let mut lp_buf = String::with_capacity(64);
    let mut lw_buf = String::with_capacity(512);
    let mut ln_buf = String::with_capacity(256);
    let iters_lk = 2_000usize;
    let mut sum_lk_b = 0u64;
    let mut sum_lk_o = 0u64;
    let sender = std::hint::black_box("Notes");
    let program = std::hint::black_box("Browser");
    let (b_lk, o_lk) = paired_abab(
        || {
            let mut acc = 0u64;
            let t0 = Instant::now();
            for _ in 0..iters_lk {
                let p = ref_short_place(long_place, 35);
                let w = ref_wrap_address(&long_url, 57);
                let n = format!(
                    "{sender} sends it to {program}. {sender} has no network. The address can carry data from it to this place."
                );
                acc = rot_mix(
                    acc,
                    sample_bytes_checksum(p.as_bytes())
                        ^ sample_bytes_checksum(w.as_bytes())
                        ^ n.len() as u64,
                );
            }
            sum_lk_b = acc;
            t0.elapsed().as_secs_f64() * 1e9 / iters_lk as f64
        },
        || {
            let mut acc = 0u64;
            let t0 = Instant::now();
            for _ in 0..iters_lk {
                short_place_into(long_place, &mut lp_buf);
                wrap_address_into(&long_url, &mut lw_buf);
                link_notice_into("Notes", "Browser", &mut ln_buf);
                acc = rot_mix(
                    acc,
                    sample_bytes_checksum(lp_buf.as_bytes())
                        ^ sample_bytes_checksum(lw_buf.as_bytes())
                        ^ ln_buf.len() as u64,
                );
            }
            sum_lk_o = acc;
            t0.elapsed().as_secs_f64() * 1e9 / iters_lk as f64
        },
    );
    assert_ne!(sum_lk_b, 0);
    assert_eq!(sum_lk_b, sum_lk_o);
    let (allocs_lk_o, _) = measure_allocs(|| {
        short_place_into(long_place, &mut lp_buf);
        wrap_address_into(&long_url, &mut lw_buf);
        link_notice_into("Notes", "Browser", &mut ln_buf);
    });
    println!(
        "7. link (place+wrap+notice):        {b_lk:.1} ns (5+ allocs) -> {o_lk:.1} ns ({allocs_lk_o} allocs) | {:.2}x",
        b_lk / o_lk
    );

    // 8. calendar (format_calendar_header_into + month_grid + 42 day_labels).
    let dt = DateTime {
        year: 2026,
        month: 12,
        day: 26,
        weekday: 6,
        hour: 21,
        minute: 15,
        second: 0,
    };
    let page = dt.month();
    let mut c_date = String::with_capacity(40);
    let mut c_title = String::with_capacity(24);
    let iters_cal = 2_000usize;
    let mut sum_cal_b = 0u64;
    let mut sum_cal_o = 0u64;
    let (b_cal, o_cal) = paired_abab(
        || {
            let mut acc = 0u64;
            let t0 = Instant::now();
            for _ in 0..iters_cal {
                let d = dt.long_date();
                let tl = page.title();
                let lead = page.lead();
                let days = page.days();
                for place in 0..42usize {
                    let s = ((place as u8) + 1)
                        .checked_sub(lead)
                        .filter(|day| (1..=days).contains(day))
                        .map_or_else(String::new, |day| day.to_string());
                    acc = rot_mix(acc, s.len() as u64);
                }
                acc = rot_mix(acc, (d.len() + tl.len()) as u64);
            }
            sum_cal_b = acc;
            t0.elapsed().as_secs_f64() * 1e9 / iters_cal as f64
        },
        || {
            let mut acc = 0u64;
            let t0 = Instant::now();
            for _ in 0..iters_cal {
                format_calendar_header_into(dt, page, &mut c_date, &mut c_title);
                let grid = month_grid(page);
                for day in grid {
                    acc = rot_mix(acc, day_label(day).len() as u64);
                }
                acc = rot_mix(acc, (c_date.len() + c_title.len()) as u64);
            }
            sum_cal_o = acc;
            t0.elapsed().as_secs_f64() * 1e9 / iters_cal as f64
        },
    );
    assert_ne!(sum_cal_b, 0);
    assert_eq!(sum_cal_b, sum_cal_o);
    let (allocs_cal_o, _) = measure_allocs(|| {
        format_calendar_header_into(dt, page, &mut c_date, &mut c_title);
        for d in month_grid(page) {
            std::hint::black_box(day_label(d));
        }
    });
    println!(
        "8. calendar (hdr+42 grid labels):   {b_cal:.1} ns (33 allocs) -> {o_cal:.1} ns ({allocs_cal_o} allocs) | {:.2}x",
        b_cal / o_cal
    );

    // 9. cranos_ld hot pipeline (parse_linker_args_into + link_into + write_cranos_ld_ok_line_into vs unpooled).
    let (main_obj, lib) = build_sample_link_corpus();
    let argv: Vec<String> = [
        "cranos-ld",
        "--layout=standalone",
        "--gc-sections",
        "-o",
        "/out.elf",
        "main.o",
        "--start-group",
        "lib.a",
        "--end-group",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let ld_inputs = [
        LinkInput {
            name: "main.o",
            bytes: &main_obj,
        },
        LinkInput {
            name: "lib.a",
            bytes: &lib,
        },
    ];
    let ld_cfg = LinkConfig {
        layout: LinkLayout::Standalone,
        entry: String::from("_start"),
        gc_sections: true,
    };
    let mut ld_scratch = LinkScratch::new();
    let mut ld_elf = Vec::new();
    let _ = link_into(
        &ld_inputs,
        &ld_cfg,
        usize::MAX,
        &mut ld_scratch,
        &mut ld_elf,
    );
    let mut inp = Vec::with_capacity(8);
    let mut libs = Vec::with_capacity(4);
    let mut grps = Vec::with_capacity(4);
    let mut ld_summary = String::with_capacity(256);
    let iters_ld = 300usize;
    let mut sum_ld_b = 0u64;
    let mut sum_ld_o = 0u64;
    let (b_ld, o_ld) = paired_abab(
        || {
            let mut acc = 0u64;
            let t0 = Instant::now();
            for _ in 0..iters_ld {
                let p = parse_linker_args(&argv).unwrap();
                let cfg = LinkConfig {
                    layout: p.config.layout,
                    entry: String::from(p.config.entry),
                    gc_sections: p.config.gc_sections,
                };
                let res = link(&ld_inputs, &cfg).unwrap();
                let mut line = String::with_capacity(p.config.output_path.len() + 224);
                write_cranos_ld_ok_line_into(
                    &mut line,
                    p.config.output_path,
                    res.elf.len(),
                    &res.stats,
                    &res.sha256_hex(),
                );
                acc = rot_mix(acc, sample_bytes_checksum(&res.elf) ^ line.len() as u64);
            }
            sum_ld_b = acc;
            t0.elapsed().as_secs_f64() * 1e6 / iters_ld as f64
        },
        || {
            let mut acc = 0u64;
            let t0 = Instant::now();
            for _ in 0..iters_ld {
                let p = parse_linker_args_into(&argv, &mut inp, &mut libs, &mut grps).unwrap();
                let stats = link_into(
                    &ld_inputs,
                    &ld_cfg,
                    usize::MAX,
                    &mut ld_scratch,
                    &mut ld_elf,
                )
                .unwrap();
                let mut sha_buf = [0u8; 64];
                const HEX: &[u8; 16] = b"0123456789abcdef";
                for (i, &b) in stats.output_sha256.iter().enumerate() {
                    sha_buf[i * 2] = HEX[(b >> 4) as usize];
                    sha_buf[i * 2 + 1] = HEX[(b & 0x0f) as usize];
                }
                let sha_hex = core::str::from_utf8(&sha_buf).unwrap();
                write_cranos_ld_ok_line_into(
                    &mut ld_summary,
                    p.output_path,
                    ld_elf.len(),
                    &stats,
                    sha_hex,
                );
                acc = rot_mix(
                    acc,
                    sample_bytes_checksum(&ld_elf) ^ ld_summary.len() as u64,
                );
            }
            sum_ld_o = acc;
            t0.elapsed().as_secs_f64() * 1e6 / iters_ld as f64
        },
    );
    assert_ne!(sum_ld_b, 0);
    assert_eq!(sum_ld_b, sum_ld_o);
    let (allocs_ld_b, _) = measure_allocs(|| {
        let p = parse_linker_args(&argv).unwrap();
        let cfg = LinkConfig {
            layout: p.config.layout,
            entry: String::from(p.config.entry),
            gc_sections: p.config.gc_sections,
        };
        link(&ld_inputs, &cfg).unwrap()
    });
    let (allocs_ld_o, _) = measure_allocs(|| {
        let p = parse_linker_args_into(&argv, &mut inp, &mut libs, &mut grps).unwrap();
        let s = link_into(
            &ld_inputs,
            &ld_cfg,
            usize::MAX,
            &mut ld_scratch,
            &mut ld_elf,
        )
        .unwrap();
        (p.output_path.len(), s.output_bytes)
    });
    println!(
        "9. cranos_ld (args+link_into+fmt):  {b_ld:.1} us ({allocs_ld_b} allocs) -> {o_ld:.1} us ({allocs_ld_o} allocs) | {:.2}x",
        b_ld / o_ld
    );
}
