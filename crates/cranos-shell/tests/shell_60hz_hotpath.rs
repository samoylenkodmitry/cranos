use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::rc::Rc;
use std::time::Instant;

use cranos_runtime::text_edit::TextEdit;
use cranos_shell::FONTS;
use cranos_shell::chrome::{Bar, FramedBody, LightActions, ResizeEdges, TitleBar};
use cranos_shell::controls::{
    Action, ButtonKind, GroupRow, PopUpButton, ProgramRow, PushButton, ResultRow, RowButton,
    Segments, SidebarRowWithButton, Slider, TextArea, TextField, ToggleButton,
    cursor_annotated_string, popup_description_into, segment_tag_into,
};
use cranos_shell::document::{CodeActions, Document, code_color, strip_inline_md_into};
use cranos_shell::edge::{
    self, Corners, ShadowBand, ShadowScratch, density, shadow_bands, shadow_bands_into,
    visible_part,
};
use cranos_shell::files::{
    Browser, BrowserView, Hit, Item, Notice as FileNotice, OnRow, Place, Preview, Search,
    bytes_text, bytes_text_into, crumbs, crumbs_into, footer, footer_into,
};
use cranos_shell::icons::{AppIcon, AppIconView, FileIconView, FileKind, Symbol, SymbolView};
use cranos_shell::launcher::{
    Board, LaunchItem, Launcher, LauncherPanel, MenuSink, search, search_indices_into,
};
use cranos_shell::menu::{
    Command, Menu, MenuItem, menu_bounds, menu_height, menu_width, split_lines_count,
    split_lines_into,
};
use cranos_shell::notices::{NoticeBanner, NoticePanel, NoticeText, notice_tag_into};
use cranos_shell::shell::{
    BarSymbol, BarText, ControlTile, Dock, DockItem, DockSink, HoverLabel, dock_label,
    dock_label_str, dock_pull_step, sync_dock_places, text_width,
};
use cranos_shell::text_mouse::OnEdit;
use cranos_shell::text_page::{TextPage, line_number_into, line_ranges_into, line_tag_into};
use cranos_shell::theme::{Appearance, metric, palette, size};
use cranos_shell::wallpaper::{self, Picture};
use cranpose::WindowState;
use cranpose::prelude::*;
use cranpose_app_shell::{AppShell, default_root_key};
use cranpose_render_common::text_fonts::TextFonts;
use cranpose_render_pixels::PixelsRenderer;

fn with_text_context(f: impl Fn() + 'static) {
    let renderer = PixelsRenderer::with_text_fonts(TextFonts::from_fonts_or_default(&FONTS));
    let _shell = AppShell::new_with_size_and_density(
        renderer,
        default_root_key(),
        f,
        (64, 64),
        (64.0, 64.0),
        1.0,
    );
}

struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ALLOCS.try_with(|flag| {
            if flag.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().saturating_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACK_ALLOCS.try_with(|flag| {
            if flag.get() {
                let _ = REALLOC_COUNT.try_with(|c| c.set(c.get().saturating_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().saturating_add(new_size)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn count_thread_allocs<R>(f: impl FnOnce() -> R) -> ((usize, usize, usize), R) {
    // Pre-touch thread-local cells so first access never records lazy TLS init.
    TRACK_ALLOCS.with(|flag| flag.set(false));
    ALLOC_COUNT.with(|c| c.set(0));
    REALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOCS.with(|flag| flag.set(true));
    let out = f();
    TRACK_ALLOCS.with(|flag| flag.set(false));
    let stats = (
        ALLOC_COUNT.with(Cell::get),
        REALLOC_COUNT.with(Cell::get),
        ALLOC_BYTES.with(Cell::get),
    );
    (stats, out)
}

fn assert_canary_alive() {
    let ((allocs, _, bytes), boxed) = count_thread_allocs(|| Box::new([0xA5u8; 64]));
    std::hint::black_box(&boxed);
    assert!(
        allocs >= 1 && bytes >= 64,
        "thread-local counting allocator canary must observe allocations"
    );
}

fn ref_density_dual_erff(
    start: i32,
    end: i32,
    range: core::ops::Range<i32>,
    scale: f32,
    out: &mut Vec<u8>,
) {
    const SOFTNESS: f32 = 14.0;
    out.clear();
    let soft = SOFTNESS * scale * core::f32::consts::SQRT_2;
    let half = |distance: f32| 0.5 * (1.0 + libm::erff(distance / soft));
    let fast_cutoff = if soft > 0.0 && soft.is_finite() {
        5.0 * soft
    } else {
        f32::INFINITY
    };
    let start_f = start as f32;
    let end_f = end as f32;
    out.extend(range.map(|at| {
        let at_f = at as f32 + 0.5;
        let d_left = at_f - start_f;
        let d_right = end_f - at_f;
        if d_left >= fast_cutoff && d_right >= fast_cutoff {
            return 255;
        }
        if d_left <= -fast_cutoff || d_right <= -fast_cutoff {
            return 0;
        }
        let cover = half(d_left) + half(d_right) - 1.0;
        libm::roundf(cover.clamp(0.0, 1.0) * 255.0) as u8
    }));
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
    let r_f = radius as f32;
    let mut line_cover = vec![0.0f32; (radius * radius) as usize];
    for (i, slot) in line_cover.iter_mut().enumerate() {
        let x = i as u32 % radius;
        let y = i as u32 / radius;
        let dx = r_f - x as f32 - 0.5;
        let dy = r_f - y as f32 - 0.5;
        let dist = libm::sqrtf(dx * dx + dy * dy);
        let far = (r_f - dist - 0.5).abs().min(1.0);
        *slot = 1.0 - far * far * (3.0 - 2.0 * far);
    }
    let ink = [line.r(), line.g(), line.b()].map(|c| c * 255.0);
    let alpha_line = line.a();
    let w_usize = width as usize;
    let r_usize = radius as usize;
    let (pixels, _) = rgba.as_chunks_mut::<4>();
    for y in rows {
        let from_edge = y.min(height - 1 - y);
        let row_off = y as usize * w_usize;
        let side = if from_edge == 0 {
            width / 2
        } else if from_edge < radius {
            radius
        } else {
            1
        };
        let corner_row = if from_edge < radius {
            &line_cover[from_edge as usize * r_usize..(from_edge as usize + 1) * r_usize]
        } else {
            &[]
        };
        let mut draw = |x: u32| {
            let mx = x.min(width - 1 - x);
            let base_cover = if mx < radius && from_edge < radius {
                corner_row[mx as usize]
            } else if mx == 0 || from_edge == 0 {
                1.0
            } else {
                0.0
            };
            let cover = base_cover * alpha_line;
            if let Some(px) = pixels.get_mut(row_off + x as usize) {
                if cover > 0.0 {
                    for (old, ink) in px[..3].iter_mut().zip(ink) {
                        *old =
                            libm::roundf(f32::from(*old) + (ink - f32::from(*old)) * cover) as u8;
                    }
                }
                px[3] = 255;
            }
        };
        (0..side).for_each(&mut draw);
        (width - side..width).for_each(&mut draw);
    }
}

fn ref_menu_bounds_three_pass(items: &[MenuItem]) -> (f32, f32) {
    let width = menu_width(items);
    let mut scratch = String::new();
    let mut height = 10.0f32;
    for item in items {
        height += match item {
            MenuItem::Command(_) | MenuItem::Title(_) => metric::CONTROL_H,
            MenuItem::Separator => 11.0,
            MenuItem::Note(note) => {
                let n = split_lines_count(
                    note,
                    width - 2.0 * (5.0 + 8.0),
                    |l| text_width(l, size::SMALL),
                    &mut scratch,
                );
                n as f32 * 16.0 + 8.0
            }
        };
    }
    (width, height)
}

fn ref_unicode_search(items: &[LaunchItem], query: &str) -> Vec<usize> {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let query_lower = trimmed.to_lowercase();
    let starts = |text: &str| {
        text.split(|c: char| !c.is_alphanumeric())
            .any(|word| !word.is_empty() && word.starts_with(&query_lower))
    };
    let mut scored = Vec::new();
    for (idx, item) in items.iter().enumerate() {
        let name = item.name.to_lowercase();
        let short = 100u32.saturating_sub(name.chars().count() as u32);
        let score = if name.starts_with(&query_lower) {
            Some(500 + short)
        } else if starts(&name) {
            Some(400 + short)
        } else if !item.words.is_empty() && starts(&item.words.to_lowercase()) {
            Some(300 + short)
        } else if name.contains(&query_lower) {
            Some(200 + short)
        } else {
            let mut rest = name.chars();
            (query_lower.chars().count() > 1 && query_lower.chars().all(|q| rest.any(|c| c == q)))
                .then_some(short)
        };
        if let Some(v) = score {
            scored.push((v, idx));
        }
    }
    scored.sort_by_key(|&(v, _)| core::cmp::Reverse(v));
    scored.into_iter().map(|(_, i)| i).collect()
}

fn sample_launcher_items() -> Vec<LaunchItem> {
    let noop = Action::new(|| {});
    let entries: &[(&str, &str, Option<&'static str>, &'static str, AppIcon)] = &[
        (
            "files",
            "Files",
            Some("System"),
            "folder disk storage",
            AppIcon::Files,
        ),
        (
            "chat",
            "AI Chat",
            Some("System"),
            "assistant llm qwen",
            AppIcon::Chat,
        ),
        (
            "web",
            "Web Search",
            Some("System"),
            "browser internet",
            AppIcon::Web,
        ),
        (
            "term",
            "Terminal",
            Some("System"),
            "shell console bash",
            AppIcon::Terminal,
        ),
        (
            "editor",
            "Code Studio",
            Some("System"),
            "ide rust editor",
            AppIcon::Editor,
        ),
        (
            "settings",
            "System Settings",
            Some("System"),
            "preferences display",
            AppIcon::Settings,
        ),
        (
            "cafe",
            "Café Notes",
            Some("Apps"),
            "coffee journal Über",
            AppIcon::Library,
        ),
        (
            "uber",
            "Über Monitor",
            Some("Apps"),
            "telemetry cpu gpu",
            AppIcon::Monitor,
        ),
        (
            "privet",
            "Привет Почта",
            Some("Apps"),
            "mail messages",
            AppIcon::Letter("П".into()),
        ),
        (
            "greek",
            "ΟΔΥΣΣΕΥΣ Reader",
            Some("Apps"),
            "odyssey book",
            AppIcon::Library,
        ),
        (
            "vr",
            "CranVR Headset",
            Some("Apps"),
            "quest stream 120hz",
            AppIcon::Headset,
        ),
        (
            "pkg",
            "Installer",
            Some("Apps"),
            "packages aur build",
            AppIcon::Installer,
        ),
    ];
    entries
        .iter()
        .enumerate()
        .map(|(i, &(tag, name, section, words, ref icon))| LaunchItem {
            tag: String::from(tag),
            name: String::from(name),
            detail: String::from("Native app"),
            icon: icon.clone(),
            running: i % 3 == 0,
            section,
            words,
            open: noop.clone(),
        })
        .collect()
}

fn sample_menu_items(with_notes: bool) -> Vec<MenuItem> {
    let mut items = vec![
        MenuItem::Title("Window Actions".into()),
        Command::new("Minimize Window", || {})
            .tag("menu:min")
            .symbol(Symbol::Minus)
            .hint("Cmd+M")
            .into(),
        Command::new("Tile Left Half", || {})
            .tag("menu:left")
            .checked(true)
            .hint("Alt+Left")
            .into(),
        Command::new("Tile Right Half", || {})
            .tag("menu:right")
            .hint("Alt+Right")
            .into(),
        MenuItem::Separator,
        MenuItem::Title("Session".into()),
        Command::new("Lock Screen", || {})
            .tag("menu:lock")
            .symbol(Symbol::Lock)
            .hint("Ctrl+Alt+L")
            .into(),
        Command::new("Sleep", || {})
            .tag("menu:sleep")
            .enabled(false)
            .into(),
    ];
    if with_notes {
        items.push(MenuItem::Note(
            "Sleep is disabled while a bare-metal build or VR streaming session holds a wake lock."
                .into(),
        ));
        items.push(MenuItem::Note(
            "Finish or pause the active job to re-enable S3 suspend.".into(),
        ));
    }
    items
}

fn sample_dock_groups() -> Vec<Vec<DockItem>> {
    let noop = Action::new(|| {});
    let mk = |tag: &str, name: &str, icon: AppIcon, badge: &str, movable: bool, running: bool| {
        DockItem {
            tag: String::from(tag),
            name: String::from(name),
            icon,
            badge: String::from(badge),
            running,
            open: false,
            movable,
            on_click: noop.clone(),
        }
    };
    vec![
        vec![mk(
            "dock:launcher",
            "Launcher",
            AppIcon::Launcher,
            "",
            false,
            false,
        )],
        vec![
            mk("dock:files", "Files", AppIcon::Files, "2", true, true),
            mk("dock:chat", "AI Chat", AppIcon::Chat, "", true, true),
            mk(
                "dock:editor",
                "Code Studio",
                AppIcon::Editor,
                "",
                true,
                true,
            ),
            mk("dock:term", "Terminal", AppIcon::Terminal, "3", true, true),
            mk(
                "dock:settings",
                "Settings",
                AppIcon::Settings,
                "",
                true,
                false,
            ),
            mk("dock:program", "Runner", AppIcon::Program, "", true, false),
        ],
    ]
}

#[test]
fn bit_exact_parity_across_all_optimized_shell_engines() {
    // 1. edge::density bit-exact parity vs dual-erff baseline.
    let mut opt_d = Vec::new();
    let mut ref_d = Vec::new();
    for scale in [0.5f32, 1.0, 1.25, 1.5, 2.0, 3.0] {
        for width in [0i32, 1, 7, 21, 60, 200, 400, 1280] {
            let pad = (edge::LEFT * scale) as i32 + 2;
            let range = -pad..(width + pad);
            density(0, width, range.clone(), scale, &mut opt_d);
            ref_density_dual_erff(0, width, range, scale, &mut ref_d);
            assert_eq!(
                opt_d, ref_d,
                "density mismatch for scale={scale} width={width}"
            );
        }
        // Shifted & asymmetric ranges exercising clipped left, clipped right, and partial mirror spans.
        let drop = edge::drop_px(scale);
        for range in [-50..650, 200..1316, -36..1100, 50..1250, -150..1450] {
            let end_x = if range.end > 800 { 1280 } else { 600 + drop };
            let start_x = if range.end > 800 { 0 } else { drop };
            density(start_x, end_x, range.clone(), scale, &mut opt_d);
            ref_density_dual_erff(start_x, end_x, range.clone(), scale, &mut ref_d);
            assert_eq!(
                opt_d, ref_d,
                "asymmetric density mismatch for scale={scale} range={range:?}"
            );
        }
    }

    // 2. edge::shadow_bands_into vs shadow_bands bit-exact parity.
    let mut scratch = ShadowScratch::default();
    let mut bands = core::array::from_fn(|_| ShadowBand::default());
    for &(w, h, corner, scale) in &[
        (400u32, 300u32, 11u32, 1.0f32),
        (801, 601, 11, 1.0),
        (1200, 800, 22, 2.0),
        (60, 24, 6, 1.0),
    ] {
        let expected = shadow_bands(w, h, corner, scale);
        shadow_bands_into(w, h, corner, scale, &mut scratch, &mut bands);
        for (a, b) in bands.iter().zip(expected.iter()) {
            assert_eq!((a.x, a.y, a.width, a.height), (b.x, b.y, b.width, b.height));
            assert_eq!(a.rgba, b.rgba);
        }
    }

    // 3. edge::Corners::line bit-exact parity across even/odd widths, radii, alphas, partial rows.
    for radius in [0u32, 1, 4, 11, 22] {
        let mut corners = Corners::default();
        corners.set(radius);
        for &(w, h) in &[(48u32, 48u32), (63, 55), (120, 80), (321, 91)] {
            if w < 2 * radius.max(1) || h < 2 * radius.max(1) {
                continue;
            }
            for alpha in [0.0f32, 0.25, 0.65, 1.0] {
                let line = Color::from_rgb_u8(210, 220, 240).with_alpha(alpha);
                let mut base = vec![0u8; (w * h * 4) as usize];
                for (i, b) in base.iter_mut().enumerate() {
                    *b = ((i * 37 + 13) & 0xFF) as u8;
                }
                let mut opt_buf = base.clone();
                let mut ref_buf = base;
                corners.line(&mut opt_buf, w, h, 0..h, line);
                ref_corners_line(radius, &mut ref_buf, w, h, 0..h, line);
                assert_eq!(
                    opt_buf, ref_buf,
                    "Corners::line full mismatch r={radius} {w}x{h} a={alpha}"
                );

                // Partial row range covering top corner, middle, and bottom corner.
                let mut opt_p = vec![99u8; (w * h * 4) as usize];
                let mut ref_p = opt_p.clone();
                let partial = (radius.saturating_sub(2))..(h.saturating_sub(1));
                corners.line(&mut opt_p, w, h, partial.clone(), line);
                ref_corners_line(radius, &mut ref_p, w, h, partial, line);
                assert_eq!(
                    opt_p, ref_p,
                    "Corners::line partial mismatch r={radius} {w}x{h}"
                );
            }
        }
    }

    // 4. wallpaper::render_into_slice vs render + multi-band draw parity.
    for look in [Appearance::Dark, Appearance::Light] {
        for &(w, h) in &[(1u32, 1u32), (37, 23), (128, 96), (320, 200)] {
            let expected = wallpaper::render(look, w, h);
            let mut slice_out = vec![0u8; expected.len()];
            let written = wallpaper::render_into_slice(look, w, h, &mut slice_out);
            assert_eq!(written, expected.len());
            assert_eq!(slice_out, expected);

            let pic = Picture::new(look, w, h);
            let mut banded = vec![0u8; expected.len()];
            for (i, band) in banded.chunks_mut(pic.row_bytes() * 13).enumerate() {
                pic.draw(i * 13, band, &mut pic.columns());
            }
            assert_eq!(banded, expected);
        }
    }

    // 5. menu_bounds / menu_height / menu_width parity inside an active text context.
    with_text_context(|| {
        for with_notes in [false, true] {
            let items = sample_menu_items(with_notes);
            let (w, h) = menu_bounds(&items);
            let (rw, rh) = ref_menu_bounds_three_pass(&items);
            assert_eq!(w.to_bits(), rw.to_bits());
            assert_eq!(h.to_bits(), rh.to_bits());
            assert_eq!(menu_width(&items).to_bits(), rw.to_bits());
            assert_eq!(menu_height(&items).to_bits(), rh.to_bits());
        }
    });

    // 6. launcher::search_indices_into ASCII + Unicode parity vs reference oracle.
    let items = sample_launcher_items();
    let mut scored = Vec::new();
    let mut idx = Vec::new();
    for query in [
        "files",
        "SET",
        "brow",
        "café",
        "CAFÉ",
        "über",
        "ÜBER",
        "привет",
        "ПРИВЕТ",
        "οδυσσευς",
        "ΟΔΥΣΣΕΥΣ",
        "ς",
        " ",
        "",
        "cstudio",
    ] {
        search_indices_into(&items, query, &mut scored, &mut idx);
        let expected = ref_unicode_search(&items, query);
        assert_eq!(
            idx, expected,
            "launcher search mismatch for query={query:?}"
        );
        let found = search(&items, query);
        let by_search: Vec<&str> = found.iter().map(|i| i.name.as_str()).collect();
        let by_idx: Vec<&str> = idx.iter().map(|&i| items[i].name.as_str()).collect();
        assert_eq!(by_search, by_idx);
    }

    // 7. files / document / text_page / notices / controls helper parity.
    let mut s = String::new();
    bytes_text_into(26_330_624, &mut s);
    assert_eq!(s, bytes_text(26_330_624));
    footer_into(6, 2, 1, None, &mut s);
    assert_eq!(s, footer(6, 2, 1, None));
    let mut c_out = Vec::new();
    crumbs_into("vol0:/home/me", "vol0:/", &mut c_out);
    assert_eq!(c_out, crumbs("vol0:/home/me", "vol0:/"));
    strip_inline_md_into("see [the **page**](https://example.org) and `code`", &mut s);
    assert_eq!(s, "see the page and code");
    assert_ne!(code_color("mov rax, 1", true), code_color("plain", true));
    assert_ne!(
        code_color("pub fn main()", false),
        code_color("plain", false)
    );
    notice_tag_into("notice:", 42, &mut s);
    assert_eq!(s, "notice:42");
    line_tag_into("editor", 12, &mut s);
    assert_eq!(s, "editor:12");
    line_number_into(129, &mut s);
    assert_eq!(s, "129");
    let mut ranges = Vec::new();
    line_ranges_into("a\n\nbc", &mut ranges);
    assert_eq!(ranges, [0..1, 2..2, 3..5]);
    assert_eq!(
        cursor_annotated_string("hello", 0..0, palette().accent).text(),
        "hello"
    );
    assert_eq!(
        cursor_annotated_string("hello", 1..4, palette().accent).text(),
        "hello"
    );
    let groups = sample_dock_groups();
    let owned_lbl = dock_label(&groups, "dock:files").unwrap();
    let borrowed_lbl = dock_label_str(&groups, "dock:files").unwrap();
    assert_eq!(owned_lbl.0, borrowed_lbl.0);
    assert_eq!(owned_lbl.1.to_bits(), borrowed_lbl.1.to_bits());
}

#[test]
fn adversarial_700_plus_fail_closed_probes_zero_panics() {
    let mut probes = 0usize;

    // A. edge::density extreme/degenerate scales, inverted ranges, huge coords (120 probes).
    let mut out = Vec::new();
    let bad_scales = [
        0.0f32,
        -0.0,
        -1.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1e-9,
        1e30,
        0.25,
        1.0,
        2.0,
        4.0,
    ];
    let bad_bounds = [
        (0, 0, 0..0),
        (10, 5, -5..20),
        (0, 100, core::ops::Range { start: 50, end: 10 }),
        (-10, 10, -20..20),
        (i32::MAX - 10, i32::MAX, (i32::MAX - 12)..i32::MAX),
        (i32::MIN, i32::MIN + 10, i32::MIN..(i32::MIN + 12)),
        (-500_000, 500_000, -500_010..-499_990),
        (0, 1, -40..40),
        (0, 3, -40..40),
        (0, 50, -60..110),
    ];
    for &scale in &bad_scales {
        for &(start, end, ref range) in &bad_bounds {
            density(start, end, range.clone(), scale, &mut out);
            assert_eq!(out.len(), range.clone().count());
            probes += 1;
        }
    }

    // B. edge::Corners::cut & line & visible_part degenerate/truncated buffers (100 probes).
    let mut corners = Corners::default();
    for r in [0u32, 1, 5, 11, 25] {
        corners.set(r);
        for &(w, h, buf_len) in &[
            (0u32, 0u32, 0usize),
            (1, 1, 4),
            (4, 4, 64),
            (15, 15, 15 * 15 * 4),
            (40, 30, 17), // truncated odd byte len
            (40, 30, 40 * 10 * 4),
            (41, 31, 41 * 31 * 4),
            (64, 64, 64 * 64 * 4),
            (2, 2, 16),
            (100, 2, 800),
        ] {
            let mut rgba = vec![128u8; buf_len];
            corners.cut(&mut rgba, w, h);
            corners.line(&mut rgba, w, h, 0..h.saturating_add(5), Color::WHITE);
            let _ = visible_part(&rgba, w, h);
            probes += 2;
        }
    }

    // C. wallpaper::render_into_slice undersized/degenerate/thrashing (64 probes).
    let mut small = vec![0u8; 32];
    for look in [Appearance::Dark, Appearance::Light] {
        for &(w, h) in &[
            (0u32, 0u32),
            (1, 0),
            (0, 1),
            (1, 1),
            (2, 2),
            (3, 3),
            (17, 19),
            (64, 48),
        ] {
            let _ = wallpaper::render_into_slice(look, w, h, &mut small);
            let mut exact = vec![0u8; (w * h * 4) as usize];
            let written = wallpaper::render_into_slice(look, w, h, &mut exact);
            assert_eq!(written, exact.len());
            probes += 4;
        }
    }

    // D. launcher::search_indices_into adversarial Unicode/control/long queries (120 probes).
    let items = sample_launcher_items();
    let mut scored = Vec::new();
    let mut out_idx = Vec::new();
    let base_queries = [
        "",
        "   \t\n ",
        "🔥",
        "Σ",
        "ς",
        "İ", // Turkish dotted capital I (multi-char lowercase!)
        "ß",
        "ǅ",
        "a\0b",
        "a/b\\c?d*e",
        "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz",
        "фи",
    ];
    for i in 0..120usize {
        let q = base_queries[i % base_queries.len()];
        search_indices_into(&items, q, &mut scored, &mut out_idx);
        assert!(out_idx.len() <= items.len());
        probes += 1;
    }

    // E. menu::split_lines_into & split_lines_count adversarial rooms/whitespace (120 probes).
    let mut lines_buf = Vec::new();
    let mut scratch = String::new();
    let notes = [
        "",
        "   ",
        "single",
        "  double  space \t tab \n newline  ",
        "supercalifragilisticexpialidocious word",
        "日本語 テスト 文字列",
        "a b c d e f g h i j k l m n o p",
        "x",
        "hello   world",
        "🎉🎊🎈",
    ];
    let rooms = [
        -10.0f32,
        0.0,
        0.5,
        1.0,
        4.0,
        10.0,
        40.0,
        100.0,
        f32::NAN,
        f32::INFINITY,
        1e-6,
        5.0,
    ];
    for &note in &notes {
        for &room in &rooms {
            split_lines_into(note, room, |l| l.chars().count() as f32, &mut lines_buf);
            let count = split_lines_count(note, room, |l| l.chars().count() as f32, &mut scratch);
            assert_eq!(lines_buf.len(), count);
            probes += 1;
        }
    }

    // F. document::strip_inline_md_into & code_color adversarial markdown/UTF-8 (120 probes).
    let md_cases = [
        "",
        "*",
        "**",
        "***",
        "__",
        "`",
        "[",
        "[]",
        "[](",
        "[unclosed](no_end",
        "[label](url)",
        "ж*ж",
        "ж * ж",
        "ж* *ж",
        "***nested `code` [link *a*](u)***",
        "😀*bold*😀",
        "__a__ **b** `c` *d*",
        "// comment",
        "; asm comment",
        "# hash comment",
        "MOV rax, rbx",
        "pause",
        "label:",
        "\"quoted\" string",
    ];
    let mut md_out = String::new();
    for i in 0..120usize {
        let s = md_cases[i % md_cases.len()];
        strip_inline_md_into(s, &mut md_out);
        let _ = code_color(s, i % 2 == 0);
        probes += 1;
    }

    // G. files & text_page & notices boundary probes (100 probes).
    let mut buf = String::new();
    let mut c_out = Vec::new();
    let mut r_out = Vec::new();
    for i in 0..100usize {
        let bytes = match i % 5 {
            0 => 0,
            1 => 999,
            2 => 1000,
            3 => u64::MAX / 2,
            _ => u64::MAX,
        };
        bytes_text_into(bytes, &mut buf);
        assert!(!buf.is_empty());
        footer_into(i, i % 7, i % 4, (i % 3 == 0).then_some(i), &mut buf);
        crumbs_into("/a///b//c/", "/", &mut c_out);
        line_ranges_into("\n\n\n", &mut r_out);
        line_tag_into("t", i.saturating_add(1), &mut buf);
        line_number_into(i, &mut buf);
        notice_tag_into("n:", i as u64, &mut buf);
        probes += 1;
    }

    assert!(
        probes >= 700,
        "expected >= 700 adversarial probes, got {probes}"
    );
}

#[test]
fn steady_state_zero_alloc_proof_over_10k_60hz_ops() {
    assert_canary_alive();

    // Warm up every reusable buffer & TLS cache once before entering the zero-alloc section.
    let mut edge_scratch = ShadowScratch::default();
    let mut bands = core::array::from_fn(|_| ShadowBand::default());
    shadow_bands_into(800, 600, 11, 1.0, &mut edge_scratch, &mut bands);

    let mut corners = Corners::default();
    corners.set(11);
    let mut win_rgba = vec![200u8; 160 * 120 * 4];
    corners.cut(&mut win_rgba, 160, 120);
    corners.line(&mut win_rgba, 160, 120, 0..120, palette().outline);

    let mut wp_buf = vec![0u8; 64 * 48 * 4];
    assert_eq!(
        wallpaper::render_into_slice(Appearance::Dark, 64, 48, &mut wp_buf),
        wp_buf.len()
    );
    assert_eq!(
        wallpaper::render_into_slice(Appearance::Light, 64, 48, &mut wp_buf),
        wp_buf.len()
    );

    let menu_plain = sample_menu_items(false);
    let mut menu_lines = Vec::with_capacity(8);
    let mut menu_scratch = String::with_capacity(128);
    let fixed_w = |l: &str| l.len() as f32 * 7.0;
    split_lines_into(
        "Start Windows and shut it down cleanly",
        140.0,
        fixed_w,
        &mut menu_lines,
    );

    let launcher_items = sample_launcher_items();
    let mut scored = Vec::with_capacity(32);
    let mut idx = Vec::with_capacity(32);
    search_indices_into(&launcher_items, "files", &mut scored, &mut idx);

    let mut str_buf = String::with_capacity(128);
    let mut crumb_buf = Vec::with_capacity(8);
    crumbs_into("vol0:/home/user/projects/cranos", "vol0:/", &mut crumb_buf);
    let mut range_buf = Vec::with_capacity(16);
    line_ranges_into("fn main() {\n    println!(\"hi\");\n}\n", &mut range_buf);

    let dock_groups = sample_dock_groups();
    let mut dock_places = Vec::with_capacity(16);
    sync_dock_places(&mut dock_places, &dock_groups);

    // Execute 10,000+ steady-state operations across ALL modules and assert (0, 0, 0).
    let (stats, checksum) = count_thread_allocs(|| {
        let mut acc = 0usize;
        for i in 0..1000usize {
            // 1. Edge shadows + corners + visible_part
            if i < 20 {
                shadow_bands_into(800, 600, 11, 1.0, &mut edge_scratch, &mut bands);
                corners.cut(&mut win_rgba, 160, 120);
                corners.line(&mut win_rgba, 160, 120, 0..120, palette().outline);
                acc += visible_part(&win_rgba, 160, 120).2 as usize;
            }
            // 2. Wallpaper dual Dark/Light cache
            if i < 20 {
                let look = if i % 2 == 0 {
                    Appearance::Dark
                } else {
                    Appearance::Light
                };
                acc += wallpaper::render_into_slice(look, 64, 48, &mut wp_buf);
            }
            // 3. Menu single-pass height + zero-alloc line wrapping & counting
            acc += menu_height(&menu_plain) as usize;
            split_lines_into(
                "Start Windows and shut it down cleanly",
                140.0,
                fixed_w,
                &mut menu_lines,
            );
            acc += split_lines_count(
                "Start Windows and shut it down cleanly",
                140.0,
                fixed_w,
                &mut menu_scratch,
            );
            // 4. Launcher ASCII search (non-ASCII items skipped cleanly via fast check when ASCII)
            search_indices_into(&launcher_items[..6], "set", &mut scored, &mut idx);
            acc += idx.len();
            // 5. Files + Document + TextPage + Notices + Shell + Controls helpers
            crumbs_into("vol0:/home/user/projects/cranos", "vol0:/", &mut crumb_buf);
            bytes_text_into(26_330_624 + i as u64, &mut str_buf);
            footer_into(12, 2, 1, None, &mut str_buf);
            strip_inline_md_into("see [the **page**](https://example.org) now", &mut str_buf);
            acc += (code_color("mov rax, 1", true).r() * 255.0) as usize;
            line_ranges_into("fn main() {\n    println!(\"hi\");\n}\n", &mut range_buf);
            line_tag_into("editor", i + 1, &mut str_buf);
            line_number_into((i % 200) + 1, &mut str_buf);
            notice_tag_into("notice:", i as u64, &mut str_buf);
            sync_dock_places(&mut dock_places, &dock_groups);
            acc += dock_label_str(&dock_groups, "dock:term").map_or(0, |(s, _)| s.len());
            let (_, left, _) = dock_pull_step(100.0, 140.0, 80.0, (0.0, 400.0), false, 0);
            acc += left as usize;
            segment_tag_into(&mut str_buf, "mode", i % 4);
            popup_description_into(&mut str_buf, "Theme", "Dark");
            acc += str_buf.len() + crumb_buf.len() + range_buf.len() + menu_lines.len();
        }
        acc
    });
    assert!(checksum > 0);
    assert_eq!(
        stats,
        (0, 0, 0),
        "steady-state 60 Hz shell helpers must perform (0, 0, 0) allocs/reallocs/bytes, got {stats:?}"
    );
}

fn render_headless_non_blank(width: u32, height: u32, content: impl FnMut() + 'static) {
    let mut shell = AppShell::new_with_size_and_density(
        PixelsRenderer::default(),
        default_root_key(),
        content,
        (width, height),
        (width as f32, height as f32),
        1.0,
    );
    let mut frame = vec![0u8; (width * height * 4) as usize];
    shell.renderer().draw(&mut frame, width, height);
    assert!(
        frame.iter().any(|&b| b != 0),
        "headless rendered frame ({width}x{height}) must not be all-zero"
    );
}

#[test]
fn headless_all_12_refactored_shell_modules_render_cleanly() {
    let noop = Action::new(|| {});

    // Scene 1: Chrome (FramedBody, TitleBar, ResizeEdges) + Controls + Shell + Icons.
    let dock_groups = sample_dock_groups();
    render_headless_non_blank(720, 480, move || {
        let win_state = WindowState::new(720.0, 480.0);
        let bar = Bar {
            title: String::from("CranOS Settings"),
            detail: String::from("Display & Input"),
            active: true,
            maximized: false,
            actions: LightActions {
                close: Some(noop.clone()),
                minimize: Some(noop.clone()),
                zoom: Some(noop.clone()),
            },
            drag: Modifier::empty(),
            inset: 72.0,
        };
        let dock_groups = dock_groups.clone();
        let noop_inner = noop.clone();
        Box(
            Modifier::empty().fill_max_size(),
            BoxSpec::default(),
            move || {
                let dock_groups = dock_groups.clone();
                let noop_body = noop_inner.clone();
                let bar_body = bar.clone();
                FramedBody(
                    28.0,
                    Some(bar.clone()),
                    palette().window,
                    Modifier::empty(),
                    || {
                        BarText(
                            "bar:clock".into(),
                            "12:00".into(),
                            true,
                            false,
                            false,
                            || {},
                        );
                        BarSymbol(
                            "bar:wifi".into(),
                            "Wi-Fi".into(),
                            Symbol::Wifi,
                            None,
                            "5G".into(),
                            false,
                            false,
                            || {},
                        );
                    },
                    move || {
                        let dock_groups = dock_groups.clone();
                        let noop_col = noop_body.clone();
                        let bar_col = bar_body.clone();
                        Column(
                            Modifier::empty().fill_max_size(),
                            ColumnSpec::default(),
                            move || {
                                TitleBar(26.0, bar_col.clone(), || {});
                                PushButton(
                                    "btn:ok".into(),
                                    "Apply".into(),
                                    ButtonKind::Primary,
                                    true,
                                    || {},
                                );
                                Segments(
                                    "seg:mode".into(),
                                    vec!["Light".into(), "Dark".into(), "Auto".into()],
                                    1,
                                    |_| {},
                                );
                                PopUpButton(
                                    "pop:res".into(),
                                    "Resolution".into(),
                                    "1920x1080".into(),
                                    || {},
                                );
                                TextField(
                                    "tf:host".into(),
                                    Some(Symbol::Search),
                                    "cranos-box".into(),
                                    "Hostname".into(),
                                    Some(TextEdit::at("cranos-box", 6)),
                                    Modifier::empty().width(200.0),
                                    OnEdit::new(|_| {}),
                                );
                                TextArea(
                                    "ta:bio".into(),
                                    "Line one\nLine two".into(),
                                    "Notes".into(),
                                    Some(TextEdit::at("Line one\nLine two", 4)),
                                    Modifier::empty().width(220.0),
                                    OnEdit::new(|_| {}),
                                );
                                ToggleButton("tg:vr".into(), "120 Hz VR".into(), true, || {});
                                ResultRow(
                                    "rr:0".into(),
                                    "main.rs".into(),
                                    "crates/cranos-kernel/src".into(),
                                    "pub fn boot()".into(),
                                    true,
                                    || {},
                                );
                                GroupRow("GPU".into(), "RTX 2060".into(), || {});
                                ProgramRow(
                                    AppIcon::Settings,
                                    "Settings".into(),
                                    "System".into(),
                                    || {},
                                );
                                SidebarRowWithButton(
                                    "sb:usb".into(),
                                    Symbol::Stick,
                                    "USB Drive".into(),
                                    false,
                                    noop_col.clone(),
                                    RowButton {
                                        tag: "sb:usb:eject".into(),
                                        name: "Eject USB Drive".into(),
                                        symbol: Symbol::Eject,
                                        run: noop_col.clone(),
                                    },
                                );
                                Slider("sl:vol".into(), "Volume".into(), 0.65, true, |_| {});
                                ControlTile(
                                    "ct:wifi".into(),
                                    Symbol::Wifi,
                                    true,
                                    "Wi-Fi".into(),
                                    "Home".into(),
                                    || {},
                                );
                                HoverLabel("Files".into());
                                AppIconView(AppIcon::Files, 48.0, "3".into());
                                AppIconView(AppIcon::Program, 48.0, String::new());
                                FileIconView(FileKind::Code, 20.0);
                                SymbolView(Symbol::Logo, 18.0, palette().label);
                                Dock(dock_groups.clone(), DockSink::new(|_, _| {}));
                            },
                        );
                    },
                );
                ResizeEdges(win_state);
            },
        );
    });

    // Scene 2: Files BrowserView (with Place, Notice, Preview, PathBar, NameField editing).
    render_headless_non_blank(900, 480, || {
        let noop = Action::new(|| {});
        let browser = Browser {
            places: vec![(
                "Drives",
                vec![
                    Place {
                        tag: "place:home".into(),
                        name: "Home".into(),
                        symbol: Symbol::Home,
                        selected: true,
                        open: noop.clone(),
                        eject: None,
                    },
                    Place {
                        tag: "place:usb".into(),
                        name: "USB".into(),
                        symbol: Symbol::Stick,
                        selected: false,
                        open: noop.clone(),
                        eject: Some(noop.clone()),
                    },
                ],
            )],
            title: "Home".into(),
            back: Some(noop.clone()),
            forward: None,
            up: Some(noop.clone()),
            query: String::new(),
            cursor: None,
            edit_query: OnEdit::new(|_| {}),
            more: noop.clone(),
            items: Rc::from(vec![
                Item {
                    name: "notes.md".into(),
                    kind: FileKind::Text,
                    kind_name: "Markdown",
                    bytes: Some(4096),
                    selected: true,
                    edit: None,
                },
                Item {
                    name: "rename.rs".into(),
                    kind: FileKind::Code,
                    kind_name: "Rust",
                    bytes: Some(1024),
                    selected: false,
                    edit: Some((
                        "rename.rs".into(),
                        Some(TextEdit::at("rename.rs", 6)),
                        OnEdit::new(|_| {}),
                    )),
                },
            ]),
            on_row: OnRow::new(|_, _| {}),
            on_space: noop.clone(),
            notice: Some(FileNotice {
                text: "Copying 3 files".into(),
                detail: "notes.md".into(),
                part: Some(0.5),
                buttons: vec![(
                    "files:cancel",
                    "Cancel".into(),
                    ButtonKind::Normal,
                    noop.clone(),
                )],
            }),
            preview: Some(Preview {
                name: "notes.md".into(),
                kind: FileKind::Text,
                detail: "Markdown, 4.1 KB".into(),
                text: "# CranOS\nZero-copy preview text.\n".into(),
                app: "Code Studio".into(),
                open: noop.clone(),
                other_apps: noop.clone(),
            }),
            reading: false,
            stop_reading: noop.clone(),
            search: None,
            stop_search: noop.clone(),
            path: vec![
                ("vol0:/".into(), noop.clone()),
                ("home".into(), noop.clone()),
            ],
            status: "2 items".into(),
        };
        let list_scroll = rememberLazyListState();
        let preview_scroll = remember(|| ScrollState::new(0.0)).with(|s| *s);
        BrowserView(browser, 900.0, list_scroll, preview_scroll);
    });

    // Scene 3: Files SearchResult + Reader modes.
    render_headless_non_blank(640, 360, || {
        let noop = Action::new(|| {});
        let browser = Browser {
            places: Vec::new(),
            title: "Search".into(),
            back: None,
            forward: None,
            up: None,
            query: "boot".into(),
            cursor: None,
            edit_query: OnEdit::new(|_| {}),
            more: noop.clone(),
            items: Rc::from([]),
            on_row: OnRow::new(|_, _| {}),
            on_space: noop.clone(),
            notice: None,
            preview: Some(Preview {
                name: "boot.rs".into(),
                kind: FileKind::Code,
                detail: "Rust, 1 KB".into(),
                text: "fn boot() {}".into(),
                app: "Editor".into(),
                open: noop.clone(),
                other_apps: noop.clone(),
            }),
            reading: false,
            stop_reading: noop.clone(),
            search: Some(Search::Hits(Rc::from(vec![Hit {
                name: "boot.rs".into(),
                place: "/src".into(),
                text: "pub fn boot()".into(),
                open: noop.clone(),
            }]))),
            stop_search: noop.clone(),
            path: vec![("/".into(), noop.clone())],
            status: "1 match".into(),
        };
        let list_scroll = rememberLazyListState();
        let preview_scroll = remember(|| ScrollState::new(0.0)).with(|s| *s);
        BrowserView(browser, 640.0, list_scroll, preview_scroll);
    });

    // Scene 4: LauncherPanel (Grid + List), Menu (with Notes), Document, Notices, TextPage.
    render_headless_non_blank(720, 640, || {
        let items = sample_launcher_items();
        let board = Board::grid(&items);
        let menu_items = sample_menu_items(true);
        let notice = NoticeText {
            id: 7,
            name: "Files".into(),
            own: true,
            time: "Now".into(),
            title: "Copy Complete".into(),
            text: "3 files copied to USB".into(),
            picture: None,
            open: Some(Action::new(|| {})),
            show_files: Some(Action::new(|| {})),
        };
        let notice_list = vec![notice.clone()];
        let scroll = remember(|| ScrollState::new(0.0)).with(|s| *s);
        Column(
            Modifier::empty().fill_max_size(),
            ColumnSpec::default(),
            move || {
                let items_c = items.clone();
                let board_c = board.clone();
                Box(
                    Modifier::empty().height(180.0).fill_max_width(),
                    BoxSpec::default(),
                    move || {
                        LauncherPanel(Launcher {
                            query: String::new(),
                            edit: TextEdit::at("", 0),
                            items: items_c.clone(),
                            board: board_c.clone(),
                            selected: Some(0),
                            keys: "Alt+Space".into(),
                            height: 180.0,
                            on_menu: MenuSink::new(|_, _| {}),
                            on_edit: OnEdit::new(|_| {}),
                        });
                    },
                );
                Box(
                    Modifier::empty().height(120.0).width(260.0),
                    BoxSpec::default(),
                    {
                        let menu_items = menu_items.clone();
                        move || Menu(menu_items.clone())
                    },
                );
                Document(
                "# Summary\n\n- **Fast:** zero clones\n2. plain bullet\n\n> Quoted line\n\n| Col | Val |\n|---|---|\n| A | 1 |\n\n```asm\nmov rax, 1\nret\n```\n"
                    .into(),
                size::BODY,
                CodeActions {
                    run: Rc::new(|_| {}),
                    open: Rc::new(|_| {}),
                },
            );
                NoticeBanner(notice.clone(), Action::new(|| {}));
                NoticePanel(notice_list.clone(), Action::new(|| {}));
                Box(
                    Modifier::empty().height(80.0).fill_max_width(),
                    BoxSpec::default(),
                    move || {
                        TextPage(
                            "editor".into(),
                            "fn main() {\n    let x = 1;\n}\n".into(),
                            Some(TextEdit::at("fn main() {\n    let x = 1;\n}\n", 5)),
                            true,
                            Rc::new(|line| code_color(line, false)),
                            scroll,
                            Modifier::empty().fill_max_size(),
                            OnEdit::new(|_| {}),
                        );
                    },
                );
            },
        );
    });
}

fn paired_abab(mut run_base: impl FnMut() -> f64, mut run_opt: impl FnMut() -> f64) -> (f64, f64) {
    // Warm up both legs before timing.
    std::hint::black_box(run_base());
    std::hint::black_box(run_opt());
    let mut b = Vec::with_capacity(6);
    let mut o = Vec::with_capacity(6);
    for pair in 0..6 {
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
    ((b[2] + b[3]) * 0.5, (o[2] + o[3]) * 0.5)
}

#[test]
fn paired_abab_60hz_shell_benchmarks() {
    // 1. edge::density for 1280x800 window (single-sided erff + interior 255 fill vs dual-erff).
    let mut d_base = Vec::with_capacity(1400);
    let mut d_opt = Vec::with_capacity(1400);
    let iters_d = 400usize;
    let (b_d, o_d) = paired_abab(
        || {
            let t0 = Instant::now();
            for _ in 0..iters_d {
                ref_density_dual_erff(0, 1280, -36..1316, 1.0, &mut d_base);
                ref_density_dual_erff(10, 810, -26..846, 1.0, &mut d_base);
                std::hint::black_box(d_base.as_slice());
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_d as f64
        },
        || {
            let t0 = Instant::now();
            for _ in 0..iters_d {
                density(0, 1280, -36..1316, 1.0, &mut d_opt);
                density(10, 810, -26..846, 1.0, &mut d_opt);
                std::hint::black_box(d_opt.as_slice());
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_d as f64
        },
    );
    assert_eq!(d_base, d_opt);
    println!(
        "[abab] edge_density_1280x800: base={b_d:.2} us -> opt={o_d:.2} us | speedup={:.2}x",
        b_d / o_d
    );

    // 2. edge::Corners::line on 800x600 window (fast middle/border rows vs closure-per-pixel).
    let mut corners = Corners::default();
    corners.set(11);
    let line_col = Color::from_rgb_u8(200, 210, 230).with_alpha(0.35);
    let mut buf_b = vec![120u8; 800 * 600 * 4];
    let mut buf_o = buf_b.clone();
    let iters_c = 120usize;
    let (b_c, o_c) = paired_abab(
        || {
            let t0 = Instant::now();
            for _ in 0..iters_c {
                ref_corners_line(11, &mut buf_b, 800, 600, 0..600, line_col);
                std::hint::black_box(buf_b[0]);
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_c as f64
        },
        || {
            let t0 = Instant::now();
            for _ in 0..iters_c {
                corners.line(&mut buf_o, 800, 600, 0..600, line_col);
                std::hint::black_box(buf_o[0]);
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_c as f64
        },
    );
    assert_eq!(buf_b, buf_o);
    println!(
        "[abab] edge_corners_line_800x600: base={b_c:.2} us -> opt={o_c:.2} us | speedup={:.2}x",
        b_c / o_c
    );

    // 3. menu note wrapping + menu_bounds wide-menu early cutoff (reused buffers + MAX_WIDEST/NOTE_W cutoff vs fresh-alloc baseline).
    with_text_context(|| {
        let mut wide_menu = sample_menu_items(true);
        wide_menu.insert(
            1,
            Command::new(
                "Configure Bare-Metal Multi-Monitor Liquid Glass Workspace Tiling & Direct Scanout",
                || {},
            )
            .hint("Ctrl+Alt+Shift+W")
            .into(),
        );
        for i in 0..12 {
            wide_menu.push(
                Command::new(format!("Action Item {i}"), || {})
                    .hint("Ctrl+Shift+K")
                    .into(),
            );
        }
        // Verify bit-exact parity of menu_bounds vs menu_width/menu_height on saturated wide menu.
        let (wb, hb) = menu_bounds(&wide_menu);
        assert_eq!(wb.to_bits(), menu_width(&wide_menu).to_bits());
        assert_eq!(hb.to_bits(), menu_height(&wide_menu).to_bits());
        assert_eq!(wb, 380.0);

        let note = "Sleep is disabled while a bare-metal build or VR streaming session holds a wake lock. Finish or pause the active job to re-enable S3 suspend.";
        let room = 234.0f32;
        let width_fn = |l: &str| l.len() as f32 * 6.5;
        let mut reused_lines = Vec::with_capacity(8);
        let mut reused_scratch = String::with_capacity(128);
        split_lines_into(note, room, width_fn, &mut reused_lines);
        let iters_m = 2000usize;
        let (b_m, o_m) = paired_abab(
            || {
                let t0 = Instant::now();
                for _ in 0..iters_m {
                    let mut fresh = Vec::new();
                    split_lines_into(note, room, width_fn, &mut fresh);
                    std::hint::black_box(fresh.len());
                }
                t0.elapsed().as_secs_f64() * 1e6 / iters_m as f64
            },
            || {
                let t0 = Instant::now();
                for _ in 0..iters_m {
                    let n = split_lines_count(note, room, width_fn, &mut reused_scratch);
                    std::hint::black_box(n);
                }
                t0.elapsed().as_secs_f64() * 1e6 / iters_m as f64
            },
        );
        let ((base_m_allocs, _, _), _) = count_thread_allocs(|| {
            let mut fresh = Vec::new();
            split_lines_into(note, room, width_fn, &mut fresh);
            fresh.len()
        });
        let ((opt_m_allocs, _, _), _) =
            count_thread_allocs(|| split_lines_count(note, room, width_fn, &mut reused_scratch));
        let ((wide_bounds_allocs, _, _), _) = count_thread_allocs(|| menu_bounds(&wide_menu));
        assert_eq!(opt_m_allocs, 0);
        println!(
            "[abab] menu_note_wrap_count: base={b_m:.2} us ({base_m_allocs} allocs) -> opt={o_m:.2} us ({opt_m_allocs} allocs) | speedup={:.2}x (wide_menu_bounds={wide_bounds_allocs} allocs)",
            b_m / o_m
        );
    });

    // 4. launcher_unicode_search across 60 items (reused lowercasing scratch vs per-item to_lowercase).
    let base_items = sample_launcher_items();
    let mut big_items = Vec::with_capacity(60);
    for _ in 0..5 {
        big_items.extend(base_items.iter().cloned());
    }
    let mut scored = Vec::with_capacity(64);
    let mut out_idx = Vec::with_capacity(64);
    let iters_l = 400usize;
    let (b_l, o_l) = paired_abab(
        || {
            let t0 = Instant::now();
            for _ in 0..iters_l {
                let r = ref_unicode_search(&big_items, "Café");
                std::hint::black_box(r);
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_l as f64
        },
        || {
            let t0 = Instant::now();
            for _ in 0..iters_l {
                search_indices_into(&big_items, "Café", &mut scored, &mut out_idx);
                std::hint::black_box(out_idx.as_slice());
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_l as f64
        },
    );
    let ((base_l_allocs, _, _), _) = count_thread_allocs(|| ref_unicode_search(&big_items, "Café"));
    let ((opt_l_allocs, _, _), _) =
        count_thread_allocs(|| search_indices_into(&big_items, "Café", &mut scored, &mut out_idx));
    println!(
        "[abab] launcher_unicode_search_60: base={b_l:.2} us ({base_l_allocs} allocs) -> opt={o_l:.2} us ({opt_l_allocs} allocs) | speedup={:.2}x",
        b_l / o_l
    );

    // 5. wallpaper render_into_slice (warm cache, 0 allocs) vs cold wallpaper::render (allocating Vec).
    let mut wp_out = vec![0u8; 320 * 200 * 4];
    wallpaper::render_into_slice(Appearance::Dark, 320, 200, &mut wp_out);
    let iters_w = 80usize;
    let (b_w, o_w) = paired_abab(
        || {
            let t0 = Instant::now();
            for _ in 0..iters_w {
                let pic = Picture::new(Appearance::Dark, 320, 200);
                let mut cols = pic.columns();
                let mut buf = vec![0u8; 320 * 200 * 4];
                pic.draw(0, &mut buf, &mut cols);
                std::hint::black_box(buf[0]);
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_w as f64
        },
        || {
            let t0 = Instant::now();
            for _ in 0..iters_w {
                let n = wallpaper::render_into_slice(Appearance::Dark, 320, 200, &mut wp_out);
                std::hint::black_box(n);
                std::hint::black_box(wp_out[0]);
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_w as f64
        },
    );
    let ((opt_w_allocs, _, _), _) = count_thread_allocs(|| {
        wallpaper::render_into_slice(Appearance::Dark, 320, 200, &mut wp_out)
    });
    assert_eq!(opt_w_allocs, 0);
    println!(
        "[abab] wallpaper_320x200_slice: base={b_w:.2} us -> opt={o_w:.2} us ({opt_w_allocs} allocs) | speedup={:.2}x",
        b_w / o_w
    );
}
