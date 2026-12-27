use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::rc::Rc;
use std::time::Instant;

use cranos_runtime::text_edit::TextEdit;
use cranos_runtime::time_zone::{DateTime, Month};
use cranos_shell::calendar::{Calendar, day_label, format_calendar_header_into, month_grid};
use cranos_shell::chrome::{Bar, FramedBody, LightActions, ResizeEdges};
use cranos_shell::controls::{
    Action, Badge, ButtonKind, ContentBar, EmptyState, Group, GroupRow, PageTitle, PopUpButton,
    PushButton, ResultRow, RowButton, Segments, SidebarRow, SidebarRowWithButton, StatusBar,
    TextArea, TextField, ToggleButton, append_popup_description_into, append_segment_tag_into,
    cursor_annotated_string, popup_description_into, segment_tag_into,
};
use cranos_shell::document::{
    CodeActions, Document, append_strip_inline_md_into, append_strip_table_cell_into, code_color,
    strip_inline_md, strip_inline_md_into, strip_table_cell_into,
};
use cranos_shell::edge;
use cranos_shell::files::{
    Browser, BrowserView, Hit, Item, Notice as FileNotice, OnRow, Place, Preview, Search,
    append_bytes_text_into, append_eject_name_into, append_eject_tag_into, append_footer_into,
    append_hit_tag_into, append_item_tag_into, append_path_tag_into, bytes_text, bytes_text_into,
    crumbs, crumbs_into, eject_name_into, eject_tag_into, footer, footer_into, hit_tag_into,
    item_tag_into, path_tag_into,
};
use cranos_shell::icons::{AppIcon, AppIconView, FileKind, Symbol};
use cranos_shell::launcher::{
    Board, LaunchItem, Launcher, LauncherPanel, MenuSink, SearchScratch, Step, search,
    search_indices_into, search_indices_with_scratch,
};
use cranos_shell::link::{
    LinkAnswers, LinkQuestion, LinkText, append_link_notice_into, append_short_place_into,
    append_wrap_address_into, link_notice_into, short_place_into, wrap_address_into,
};
use cranos_shell::menu::{
    Command, Menu, MenuItem, menu_bounds, split_lines_count, split_lines_into,
};
use cranos_shell::notices::{
    NoticeBanner, NoticePanel, NoticeText, append_notice_tag_into, notice_tag_into,
};
use cranos_shell::picture::{FILE_BYTES, Picture, crop_border_into, downsample_half_into};
use cranos_shell::shell::{
    BarSymbol, BarText, ControlTile, Dock, DockItem, DockSink, HoverLabel, bar_text_width,
    dock_label_str, dock_pull_step, sync_dock_places, text_width,
};
use cranos_shell::text_mouse::OnEdit;
use cranos_shell::text_page::{
    TextPage, append_line_number_into, append_line_tag_into, line_number_into, line_ranges_into,
    line_tag_into,
};
use cranos_shell::theme::palette;
use cranpose::WindowState;
use cranpose::prelude::*;
use cranpose_app_shell::{AppShell, default_root_key};
use cranpose_render_pixels::PixelsRenderer;

struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        let _ = TRACK_ALLOCS.try_with(|t| {
            if t.get() {
                ALLOC_COUNT.with(|c| c.set(c.get() + 1));
                ALLOC_BYTES.with(|b| b.set(b.get() + layout.size()));
            }
        });
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        let _ = TRACK_ALLOCS.try_with(|t| {
            if t.get() {
                REALLOC_COUNT.with(|c| c.set(c.get() + 1));
                ALLOC_BYTES.with(|b| b.set(b.get() + new_size));
            }
        });
        out
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        let _ = TRACK_ALLOCS.try_with(|t| {
            if t.get() {
                ALLOC_COUNT.with(|c| c.set(c.get() + 1));
                ALLOC_BYTES.with(|b| b.set(b.get() + layout.size()));
            }
        });
        ptr
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, (usize, usize, usize)) {
    ALLOC_COUNT.with(|c| c.set(0));
    REALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOCS.with(|t| t.set(true));
    let out = f();
    TRACK_ALLOCS.with(|t| t.set(false));
    let stats = (
        ALLOC_COUNT.with(Cell::get),
        REALLOC_COUNT.with(Cell::get),
        ALLOC_BYTES.with(Cell::get),
    );
    (out, stats)
}

#[inline]
fn fnv1a_step(mut acc: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        acc ^= u64::from(b);
        acc = acc.wrapping_mul(0x0000_0100_0000_01B3);
    }
    acc
}

fn make_launcher_catalog_48() -> Vec<LaunchItem> {
    let noop = Action::new(|| {});
    let base_names: [(&str, &str, Option<&'static str>); 16] = [
        ("Files", "folder disk browse storage", Some("System")),
        ("Editor", "code rust text write", Some("System")),
        ("Terminal", "shell bash cli console", Some("System")),
        ("Browser", "web http chromium", Some("Internet")),
        ("Café Notes", "coffee café écriture", Some("Productivity")),
        ("Über Monitor", "cpu ram gpu thermal über", Some("System")),
        ("Réglages", "settings paramètres config", Some("System")),
        ("Σ Math Lab", "sigma calc algebra", Some("Productivity")),
        ("設定 Panel", "japanese settings", Some("System")),
        ("CranVR Host", "quest headset steamvr", Some("VR")),
        ("CranGram", "telegram chat messages", Some("Internet")),
        ("CranDesk", "remote desktop screen", Some("Internet")),
        ("Music Player", "audio flac mp3", Some("Media")),
        ("Video Studio", "nvenc record mp4", Some("Media")),
        ("Calendar", "date clock schedule", Some("Productivity")),
        ("Calculator", "math numbers", Some("Productivity")),
    ];
    let mut items = Vec::with_capacity(48);
    for round in 0..3 {
        for (idx, &(name, words, section)) in base_names.iter().enumerate() {
            let full_name = if round == 0 {
                String::from(name)
            } else {
                format!("{name} {round}")
            };
            items.push(LaunchItem {
                tag: format!("app:{round}:{idx}"),
                name: full_name,
                detail: String::from("Native app"),
                icon: AppIcon::Letter(String::from("A")),
                running: (idx + round) % 3 == 0,
                section,
                words,
                open: noop.clone(),
            });
        }
    }
    items
}

fn make_sample_icon_file(border: usize) -> Vec<u8> {
    let mut file = vec![0u8; FILE_BYTES];
    file[..8].copy_from_slice(b"CRANICO1");
    file[8..12].copy_from_slice(&128u32.to_le_bytes());
    file[12..16].copy_from_slice(&128u32.to_le_bytes());
    for y in border..(128 - border) {
        for x in border..(128 - border) {
            let off = 16 + (y * 128 + x) * 4;
            file[off] = ((x * 2) & 0xFF) as u8;
            file[off + 1] = ((y * 2) & 0xFF) as u8;
            file[off + 2] = 0x80;
            file[off + 3] = 0xFF;
        }
    }
    file
}

fn render_headless_frames(width: u32, height: u32, frames: usize, content: impl FnMut() + 'static) {
    let mut shell = AppShell::new_with_size_and_density(
        PixelsRenderer::default(),
        default_root_key(),
        content,
        (width, height),
        (width as f32, height as f32),
        1.0,
    );
    let mut frame = vec![0u8; (width * height * 4) as usize];
    for _ in 0..frames {
        shell.renderer().draw(&mut frame, width, height);
    }
    assert!(
        frame.iter().any(|&b| b != 0),
        "headless frame ({width}x{height}) must not be blank"
    );
}

#[test]
fn positive_allocation_canary_hardened() {
    let (_, canary) = measure_allocs(|| {
        let bx = black_box(Box::new([0xA5u8; 64]));
        black_box(&bx);
        drop(black_box(bx));
    });
    assert_eq!(canary, (1, 0, 64));
}

#[test]
fn parity_prefix_preservation_and_reserve_bug_regressions() {
    let mut buf = String::with_capacity(256);

    // 1. files.rs: clearing vs non-clearing append parity across all helpers
    for b in [
        0u64,
        1,
        999,
        1_000,
        1_549,
        1_550,
        999_999,
        10_500_000,
        42_000_000_000,
    ] {
        let expected = bytes_text(b);
        buf.clear();
        buf.push_str("DIRTY");
        bytes_text_into(b, &mut buf);
        assert_eq!(buf, expected);

        buf.clear();
        buf.push_str("SZ=");
        append_bytes_text_into(b, &mut buf);
        assert_eq!(buf, format!("SZ={expected}"));
    }

    for &(rows, hidden, selected, matches) in &[
        (0, 0, 0, None),
        (1, 0, 0, None),
        (12, 3, 1, None),
        (12, 3, 4, None),
        (12, 0, 0, Some(1)),
        (12, 0, 0, Some(7)),
    ] {
        let expected = footer(rows, hidden, selected, matches);
        buf.clear();
        buf.push_str("DIRTY");
        footer_into(rows, hidden, selected, matches, &mut buf);
        assert_eq!(buf, expected);

        buf.clear();
        buf.push_str("FT:");
        append_footer_into(rows, hidden, selected, matches, &mut buf);
        assert_eq!(buf, format!("FT:{expected}"));
    }

    buf.clear();
    buf.push_str("PRE|");
    append_item_tag_into("résumé.pdf", &mut buf);
    assert_eq!(buf, "PRE|files:item:résumé.pdf");
    item_tag_into("notes.md", &mut buf);
    assert_eq!(buf, "files:item:notes.md");

    buf.clear();
    buf.push_str("PRE|");
    append_hit_tag_into(42, &mut buf);
    assert_eq!(buf, "PRE|files:hit:42");
    hit_tag_into(7, &mut buf);
    assert_eq!(buf, "files:hit:7");

    buf.clear();
    buf.push_str("PRE|");
    append_path_tag_into(3, &mut buf);
    assert_eq!(buf, "PRE|files:path:3");
    path_tag_into(9, &mut buf);
    assert_eq!(buf, "files:path:9");

    buf.clear();
    buf.push_str("PRE|");
    append_eject_tag_into("place:usb0", &mut buf);
    assert_eq!(buf, "PRE|place:usb0:eject");
    eject_tag_into("place:usb0", &mut buf);
    assert_eq!(buf, "place:usb0:eject");

    buf.clear();
    buf.push_str("PRE|");
    append_eject_name_into("PHOTOS", &mut buf);
    assert_eq!(buf, "PRE|Eject PHOTOS");
    eject_name_into("PHOTOS", &mut buf);
    assert_eq!(buf, "Eject PHOTOS");

    let mut crumb_buf = Vec::new();
    for &(path, root) in &[
        ("/vol0", "/vol0"),
        ("/vol0/a/b/café", "/vol0"),
        ("/vol0/", "/vol0/"),
        ("", "/vol0"),
    ] {
        crumbs_into(path, root, &mut crumb_buf);
        assert_eq!(crumb_buf, crumbs(path, root));
    }

    // 2. controls.rs: segment_tag & popup_description prefix preservation
    buf.clear();
    buf.push_str("P:");
    append_segment_tag_into(&mut buf, "mode", 2);
    assert_eq!(buf, "P:mode:2");
    segment_tag_into(&mut buf, "mode", 5);
    assert_eq!(buf, "mode:5");
    segment_tag_into(&mut buf, "", 5);
    assert_eq!(buf, "");

    buf.clear();
    buf.push_str("P:");
    append_popup_description_into(&mut buf, "Open with", "Editor");
    assert_eq!(buf, "P:Open with: Editor");
    popup_description_into(&mut buf, "Open with", "Editor");
    assert_eq!(buf, "Open with: Editor");

    let ann = cursor_annotated_string("hello café", 0..0, Color::WHITE);
    assert_eq!(ann.text(), "hello café");
    let ann_sel = cursor_annotated_string("hello café", 0..5, Color::WHITE);
    assert_eq!(ann_sel.text(), "hello café");

    // 3. launcher.rs: 48-item ranking + exact stable tie-breaking for ASCII & Unicode
    let items = make_launcher_catalog_48();
    let mut scratch = SearchScratch::new();
    let mut scored = Vec::new();
    let mut out_a = Vec::new();
    let mut out_b = Vec::new();
    for q in [
        "",
        "   ",
        "a",
        "e",
        "files",
        "CAFÉ",
        "café",
        "über",
        "ÜBER",
        "réglages",
        "σ",
        "Σ",
        "設定",
        "vr",
        "not_found_xyz",
    ] {
        search_indices_into(&items, q, &mut scored, &mut out_a);
        search_indices_with_scratch(&items, q, &mut scratch, &mut out_b);
        assert_eq!(out_a, out_b, "launcher query mismatch for {q:?}");
        let owned = search(&items, q);
        assert_eq!(owned.len(), out_b.len());
        for (got, &idx) in owned.iter().zip(&out_b) {
            assert_eq!(got.tag, items[idx].tag);
        }
    }
    let empty_board = Board::grid(&[]);
    assert_eq!(empty_board.step(None, Step::Down), None);
    let grid_board = Board::grid(&items);
    assert_eq!(grid_board.step(None, Step::Right), Some(0));
    assert_eq!(grid_board.step(Some(0), Step::Right), Some(1));

    // 4. document.rs: append_strip_inline_md_into & append_strip_table_cell_into
    for sample in [
        "plain text no markdown",
        "hello **bold** and `code` with [CranOS *link*](https://example.invalid)",
        "café __étoile__ *italic* and a * b",
    ] {
        let expected = strip_inline_md(sample);
        buf.clear();
        buf.push_str("DIRTY");
        strip_inline_md_into(sample, &mut buf);
        assert_eq!(buf, expected);

        buf.clear();
        buf.push_str("MD:");
        append_strip_inline_md_into(sample, &mut buf);
        assert_eq!(buf, format!("MD:{expected}"));

        buf.clear();
        buf.push_str("CELL:");
        append_strip_table_cell_into(&format!("  {sample}  "), &mut buf);
        assert_eq!(buf, format!("CELL:{expected}"));
        strip_table_cell_into(&format!("  {sample}  "), &mut buf);
        assert_eq!(buf, expected);
    }
    let _ = code_color("    mov rax, rbx", true);
    let _ = code_color("pub fn main() {}", false);

    // 5. notices.rs, text_page.rs, link.rs: append parity + reserve-bug regressions!
    buf.clear();
    buf.push_str("PRE:");
    append_notice_tag_into("notice:", 12345, &mut buf);
    assert_eq!(buf, "PRE:notice:12345");
    notice_tag_into("notice:", 12345, &mut buf);
    assert_eq!(buf, "notice:12345");

    // Regression test: String with cap 16 growing to >= 34 bytes must realloc ONCE (not mid-write!)
    let mut small_notice = String::with_capacity(16);
    let (_, notice_grow) = measure_allocs(|| {
        notice_tag_into("notice:banner:", 1234567890, &mut small_notice);
    });
    assert_eq!(small_notice, "notice:banner:1234567890");
    assert!(
        notice_grow.0 + notice_grow.1 <= 1,
        "notice_tag_into must grow in at most 1 realloc, got {notice_grow:?}"
    );

    buf.clear();
    buf.push_str("PRE:");
    append_line_tag_into("editor", 129, &mut buf);
    assert_eq!(buf, "PRE:editor:129");
    line_tag_into("editor", 129, &mut buf);
    assert_eq!(buf, "editor:129");

    buf.clear();
    buf.push('#');
    append_line_number_into(1, &mut buf);
    assert_eq!(buf, "#1");
    buf.clear();
    buf.push('#');
    append_line_number_into(999, &mut buf);
    assert_eq!(buf, "#999");
    line_number_into(128, &mut buf);
    assert_eq!(buf, "128");

    let mut small_line = String::with_capacity(16);
    let (_, line_grow) = measure_allocs(|| {
        line_tag_into("text_editor_main", 987654, &mut small_line);
    });
    assert_eq!(small_line, "text_editor_main:987654");
    assert!(
        line_grow.0 + line_grow.1 <= 1,
        "line_tag_into must grow in at most 1 realloc, got {line_grow:?}"
    );

    let mut ranges = Vec::new();
    line_ranges_into("a\nbb\n\nccc", &mut ranges);
    assert_eq!(ranges, vec![0..1, 2..4, 5..5, 6..9]);

    for host in [
        "example.org",
        "very-long-subdomain.internal.cranos.example.org",
        "über-café-résumé-long-hostname-unicode-example.org",
    ] {
        let mut expected = String::new();
        short_place_into(host, &mut expected);
        buf.clear();
        buf.push_str("H=");
        append_short_place_into(host, &mut buf);
        assert_eq!(buf, format!("H={expected}"));
    }
    let long_url = "https://example.org/".to_string() + &"segment/".repeat(20);
    let mut wrapped = String::new();
    wrap_address_into(&long_url, &mut wrapped);
    buf.clear();
    buf.push_str("U=");
    append_wrap_address_into(&long_url, &mut buf);
    assert_eq!(buf, format!("U={wrapped}"));

    let mut notice_expected = String::new();
    link_notice_into("Editor", "Browser", &mut notice_expected);
    buf.clear();
    buf.push_str("N=");
    append_link_notice_into("Editor", "Browser", &mut buf);
    assert_eq!(buf, format!("N={notice_expected}"));

    // 6. picture.rs & edge.rs reserve-bug regressions (single-shot grow when cap < need < 2*cap)
    let icon_file = make_sample_icon_file(16);
    let mut expected_crop = Vec::new();
    let side = crop_border_into(&icon_file, &mut expected_crop).unwrap();
    assert_eq!(side, 96);
    let mut half_cap = Vec::with_capacity(side * side * 4 - 4096);
    let (side2, crop_grow) = measure_allocs(|| crop_border_into(&icon_file, &mut half_cap));
    assert_eq!(side2, Some(side));
    assert_eq!(half_cap, expected_crop);
    assert!(
        crop_grow.0 + crop_grow.1 <= 1,
        "crop_border_into must grow in at most 1 realloc, got {crop_grow:?}"
    );
    assert!(Picture::from_file(&icon_file).is_some());

    let mut expected_density = Vec::new();
    edge::density(0, 640, -36..676, 1.0, &mut expected_density);
    let mut half_density = Vec::with_capacity(expected_density.len() - 128);
    let (_, dens_grow) = measure_allocs(|| edge::density(0, 640, -36..676, 1.0, &mut half_density));
    assert_eq!(half_density, expected_density);
    assert!(
        dens_grow.0 + dens_grow.1 <= 1,
        "edge::density must grow in at most 1 realloc, got {dens_grow:?}"
    );

    // 7. shell.rs empty string fast path + calendar helpers
    let (w_empty, a_empty) = measure_allocs(|| {
        let w1 = text_width("", 13.0);
        let w2 = bar_text_width("", true);
        (w1, w2)
    });
    assert_eq!(w_empty.0, 0.0);
    assert!(w_empty.1 > 0.0); // 2 * space::S padding
    assert_eq!(a_empty, (0, 0, 0));

    assert_eq!(day_label(Some(1)), "1");
    assert_eq!(day_label(None), "");
    assert_eq!(
        month_grid(Month {
            year: 2026,
            month: 12
        })
        .len(),
        42
    );
}

#[test]
fn steady_state_zero_alloc_proofs_10k_ops() {
    // 1. Launcher 48-item Unicode + ASCII search with SearchScratch -> (0, 0, 0) allocs!
    let items = make_launcher_catalog_48();
    let mut scratch = SearchScratch::new();
    let mut out_idx = Vec::with_capacity(64);
    search_indices_with_scratch(&items, "CAFÉ", &mut scratch, &mut out_idx);
    search_indices_with_scratch(&items, "a", &mut scratch, &mut out_idx);
    let (_, a_launcher) = measure_allocs(|| {
        for i in 0..1_000 {
            let q = match i % 4 {
                0 => "a",
                1 => "CAFÉ",
                2 => "ÜBER",
                _ => "files",
            };
            search_indices_with_scratch(&items, q, &mut scratch, &mut out_idx);
            black_box(out_idx.len());
        }
    });
    assert_eq!(
        a_launcher,
        (0, 0, 0),
        "launcher 48-item ASCII+Unicode search allocated: {a_launcher:?}"
    );

    // 2. Files, Controls, Notices, TextPage, Link, Document, Calendar formatting -> (0, 0, 0)
    let mut s1 = String::with_capacity(512);
    let mut s2 = String::with_capacity(512);
    let mut crumb_vec = Vec::with_capacity(8);
    crumbs_into("/vol0/projects/cranos/src", "/vol0", &mut crumb_vec);
    let mut line_ranges = Vec::with_capacity(32);
    line_ranges_into("fn a() {}\nfn b() {}\nfn c() {}\n", &mut line_ranges);
    let now = DateTime {
        year: 2026,
        month: 12,
        day: 27,
        hour: 10,
        minute: 30,
        second: 0,
        weekday: 6,
    };
    let page = Month {
        year: 2026,
        month: 12,
    };
    let (_, a_fmt) = measure_allocs(|| {
        for i in 0..2_000u64 {
            bytes_text_into(i * 15_321 + 512, &mut s1);
            footer_into(120, 4, (i % 5) as usize, None, &mut s1);
            item_tag_into("document.rs", &mut s1);
            hit_tag_into(i as usize, &mut s1);
            path_tag_into((i % 8) as usize, &mut s1);
            eject_tag_into("place:usb0", &mut s1);
            eject_name_into("BACKUP", &mut s1);
            crumbs_into("/vol0/projects/cranos/src", "/vol0", &mut crumb_vec);
            segment_tag_into(&mut s1, "view", (i % 3) as usize);
            popup_description_into(&mut s1, "Open with", "CranEditor");
            notice_tag_into("notice:", i, &mut s1);
            line_tag_into("editor", (i as usize % 500) + 1, &mut s1);
            line_number_into((i as usize % 500) + 1, &mut s1);
            line_ranges_into("fn a() {}\nfn b() {}\nfn c() {}\n", &mut line_ranges);
            short_place_into("long.subdomain.cranos.example.org", &mut s1);
            wrap_address_into("https://cranos.example.org/docs/shell/zero-alloc", &mut s1);
            link_notice_into("Editor", "Browser", &mut s1);
            strip_inline_md_into(
                "Run **fast** `code` via [link](https://example.invalid)",
                &mut s1,
            );
            strip_table_cell_into("  **Cell** `val`  ", &mut s1);
            format_calendar_header_into(now, page, &mut s1, &mut s2);
            black_box(&s1);
            black_box(&s2);
        }
    });
    assert_eq!(
        a_fmt,
        (0, 0, 0),
        "steady-state shell formatters allocated: {a_fmt:?}"
    );

    // 3. Picture crop/downsample + edge::density + dock sync/pull -> (0, 0, 0)
    let icon_file = make_sample_icon_file(16);
    let mut crop_buf = Vec::with_capacity(96 * 96 * 4);
    let mut half_buf = Vec::with_capacity(48 * 48 * 4);
    let side = crop_border_into(&icon_file, &mut crop_buf).unwrap();
    downsample_half_into(&crop_buf, side, &mut half_buf);
    let mut dens_buf = Vec::with_capacity(1024);
    edge::density(0, 640, -36..676, 1.0, &mut dens_buf);

    let noop = Action::new(|| {});
    let groups = vec![vec![
        DockItem {
            tag: String::from("dock:files"),
            name: String::from("Files"),
            icon: AppIcon::Letter(String::from("F")),
            badge: String::from("2"),
            running: true,
            open: false,
            movable: true,
            on_click: noop.clone(),
        },
        DockItem {
            tag: String::from("dock:editor"),
            name: String::from("Editor"),
            icon: AppIcon::Letter(String::from("E")),
            badge: String::new(),
            running: true,
            open: true,
            movable: true,
            on_click: noop,
        },
    ]];
    let mut places = Vec::with_capacity(8);
    sync_dock_places(&mut places, &groups);

    let (_, a_gfx) = measure_allocs(|| {
        for i in 0..200 {
            let s = crop_border_into(&icon_file, &mut crop_buf).unwrap();
            downsample_half_into(&crop_buf, s, &mut half_buf);
            edge::density(0, 640, -36..676, 1.0, &mut dens_buf);
            sync_dock_places(&mut places, &groups);
            let _ = dock_label_str(&groups, "dock:files");
            let _ = dock_pull_step(10.0, 10.0 + (i as f32) * 0.5, 4.0, (4.0, 120.0), false, 0);
            black_box(&half_buf[0]);
            black_box(&dens_buf[0]);
        }
    });
    assert_eq!(
        a_gfx,
        (0, 0, 0),
        "picture/edge/dock hot path allocated: {a_gfx:?}"
    );

    // 4. Menu split_lines_into & split_lines_count -> (0, 0, 0)
    let mut lines_out = vec![String::with_capacity(64); 8];
    let mut scratch_line = String::with_capacity(64);
    let note = "This folder is read only while another container updates its packages on disk.";
    split_lines_into(note, 180.0, |s| s.len() as f32 * 7.0, &mut lines_out);
    let (_, a_menu) = measure_allocs(|| {
        for _ in 0..2_000 {
            split_lines_into(note, 180.0, |s| s.len() as f32 * 7.0, &mut lines_out);
            let n = split_lines_count(note, 180.0, |s| s.len() as f32 * 7.0, &mut scratch_line);
            assert_eq!(n, lines_out.len());
            black_box(&lines_out);
        }
    });
    assert_eq!(
        a_menu,
        (0, 0, 0),
        "menu line wrapping allocated: {a_menu:?}"
    );
}

#[test]
fn headless_multi_frame_render_all_optimized_composables() {
    let noop = Action::new(|| {});
    let on_edit = OnEdit::new(|_| {});

    // Scene 1: Controls + Chrome + Shell (Dock, BarText, BarSymbol, ControlTile, HoverLabel) + Icons
    let noop1 = noop.clone();
    let on_edit1 = on_edit.clone();
    render_headless_frames(720, 480, 3, move || {
        let win_state = WindowState::new(720.0, 480.0);
        let bar = Bar {
            title: String::from("CranOS Control"),
            detail: String::from("60 Hz"),
            active: true,
            maximized: false,
            actions: LightActions {
                close: Some(noop1.clone()),
                minimize: Some(noop1.clone()),
                zoom: Some(noop1.clone()),
            },
            drag: Modifier::empty(),
            inset: 72.0,
        };
        let noop_b = noop1.clone();
        let on_edit_b = on_edit1.clone();
        Box(
            Modifier::empty().fill_max_size(),
            BoxSpec::default(),
            move || {
                let noop_c = noop_b.clone();
                let on_edit_c = on_edit_b.clone();
                FramedBody(
                    28.0,
                    Some(bar.clone()),
                    palette().window,
                    Modifier::empty(),
                    || {
                        BarText("bar:file".into(), "File".into(), true, false, false, || {});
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
                        let noop_d = noop_c.clone();
                        let on_edit_d = on_edit_c.clone();
                        Column(
                            Modifier::empty().fill_max_size(),
                            ColumnSpec::default(),
                            move || {
                                PageTitle("Overview".into(), || {
                                    Badge("Ready".into(), palette().green);
                                });
                                ContentBar("Actions".into(), || {
                                    PushButton(
                                        "btn:ok".into(),
                                        "Apply".into(),
                                        ButtonKind::Primary,
                                        true,
                                        || {},
                                    );
                                    ToggleButton("btn:tog".into(), "Live".into(), true, || {});
                                    PopUpButton(
                                        "btn:pop".into(),
                                        "Mode".into(),
                                        "Auto".into(),
                                        || {},
                                    );
                                });
                                Segments(
                                    "seg:view".into(),
                                    vec!["List".into(), "Grid".into()],
                                    0,
                                    |_| {},
                                );
                                TextField(
                                    "fld:q".into(),
                                    Some(Symbol::Search),
                                    "hello".into(),
                                    "Search".into(),
                                    Some(TextEdit::at("hello", 5)),
                                    Modifier::empty().fill_max_width(),
                                    on_edit_d.clone(),
                                );
                                TextArea(
                                    "area:n".into(),
                                    "notes".into(),
                                    "Type".into(),
                                    None,
                                    Modifier::empty().fill_max_width(),
                                    on_edit_d.clone(),
                                );
                                Group(|| {
                                    GroupRow("GPU".into(), "RTX 2070".into(), || {});
                                    ResultRow(
                                        "res:0".into(),
                                        "Report".into(),
                                        "/vol0".into(),
                                        "match".into(),
                                        false,
                                        || {},
                                    );
                                });
                                SidebarRow(
                                    "sb:home".into(),
                                    Symbol::Home,
                                    None,
                                    "Home".into(),
                                    true,
                                    || {},
                                );
                                SidebarRowWithButton(
                                    "sb:usb".into(),
                                    Symbol::Drive,
                                    "USB".into(),
                                    false,
                                    noop_d.clone(),
                                    RowButton {
                                        tag: "sb:usb:eject".into(),
                                        name: "Eject USB".into(),
                                        symbol: Symbol::Eject,
                                        run: noop_d.clone(),
                                    },
                                );
                                ControlTile(
                                    "tile:wifi".into(),
                                    Symbol::Wifi,
                                    true,
                                    "Wi-Fi".into(),
                                    "CranNet".into(),
                                    || {},
                                );
                                HoverLabel("Files".into());
                                AppIconView(AppIcon::Letter("F".into()), 32.0, "3".into());
                                Dock(
                                    vec![vec![DockItem {
                                        tag: "dock:files".into(),
                                        name: "Files".into(),
                                        icon: AppIcon::Letter("F".into()),
                                        badge: "1".into(),
                                        running: true,
                                        open: false,
                                        movable: true,
                                        on_click: noop_d.clone(),
                                    }]],
                                    DockSink::new(|_, _| {}),
                                );
                                StatusBar("All green".into());
                                EmptyState(
                                    Symbol::Bell,
                                    "Empty".into(),
                                    "Nothing here".into(),
                                    || {},
                                );
                            },
                        );
                    },
                );
                ResizeEdges(win_state);
            },
        );
    });

    // Scene 2: Files BrowserView + Document + TextPage + Menu + Notices + LinkQuestion + Calendar + LauncherPanel
    let items = make_launcher_catalog_48();
    let board = Board::grid(&items);
    let noop2 = noop.clone();
    let on_edit2 = on_edit.clone();
    render_headless_frames(960, 640, 3, move || {
        let list_scroll = rememberLazyListState();
        let prev_scroll = remember(|| ScrollState::new(0.0)).with(|s| *s);
        let editor_scroll = remember(|| ScrollState::new(0.0)).with(|s| *s);
        let browser = Browser {
            places: vec![(
                "Disks",
                vec![Place {
                    tag: "place:vol0".into(),
                    name: "Data".into(),
                    symbol: Symbol::Drive,
                    selected: true,
                    open: noop2.clone(),
                    eject: Some(noop2.clone()),
                }],
            )],
            title: "Projects".into(),
            back: Some(noop2.clone()),
            forward: None,
            up: Some(noop2.clone()),
            query: String::new(),
            cursor: None,
            edit_query: on_edit2.clone(),
            more: noop2.clone(),
            items: Rc::from(vec![
                Item {
                    name: "README.md".into(),
                    kind: FileKind::Document,
                    kind_name: "Document",
                    bytes: Some(4096),
                    selected: true,
                    edit: None,
                },
                Item {
                    name: "src".into(),
                    kind: FileKind::Folder,
                    kind_name: "Folder",
                    bytes: None,
                    selected: false,
                    edit: None,
                },
            ]),
            on_row: OnRow::new(|_, _| {}),
            on_space: noop2.clone(),
            notice: Some(FileNotice {
                text: "Copying files".into(),
                detail: "README.md".into(),
                part: Some(0.5),
                buttons: vec![(
                    "files:stop",
                    "Stop".into(),
                    ButtonKind::Normal,
                    noop2.clone(),
                )],
            }),
            preview: Some(Preview {
                name: "README.md".into(),
                kind: FileKind::Document,
                detail: "Document, 4 KB".into(),
                text: "Hello CranOS".into(),
                app: "Editor".into(),
                open: noop2.clone(),
                other_apps: noop2.clone(),
            }),
            reading: false,
            stop_reading: noop2.clone(),
            search: Some(Search::Hits(Rc::from(vec![Hit {
                name: "README.md".into(),
                place: "/vol0".into(),
                text: "Hello".into(),
                open: noop2.clone(),
            }]))),
            stop_search: noop2.clone(),
            path: vec![
                ("Data".into(), noop2.clone()),
                ("Projects".into(), noop2.clone()),
            ],
            status: "2 items".into(),
        };
        let md = "# Title\n\nHello **world** `code`\n\n> quoted line\n> second line\n\n- **Lead:** body text\n- plain bullet\n\n| A | B |\n|---|---|\n| 1 | 2 |\n\n```RUST\nfn main() {}\n\n```\n";
        let actions = CodeActions {
            run: Rc::new(|_| {}),
            open: Rc::new(|_| {}),
        };
        let notice = NoticeText {
            id: 42,
            name: "CranOS".into(),
            own: true,
            time: "12:00".into(),
            title: "Ready".into(),
            text: "Build finished cleanly".into(),
            picture: None,
            open: Some(noop2.clone()),
            show_files: Some(noop2.clone()),
        };
        let menu_items = vec![
            MenuItem::Title("Section".into()),
            MenuItem::Command(
                Command::new("Open", || {})
                    .tag("m:open")
                    .hint("Ctrl+O")
                    .checked(true),
            ),
            MenuItem::Note("Long explanatory menu note wrapping across lines cleanly.".into()),
            MenuItem::Separator,
        ];
        let _ = menu_bounds(&menu_items);
        Row(Modifier::empty().fill_max_size(), RowSpec::default(), {
            let items = items.clone();
            let board = board.clone();
            let noop_r = noop2.clone();
            let on_edit_r = on_edit2.clone();
            move || {
                Box(
                    Modifier::empty().size_points(480.0, 320.0),
                    BoxSpec::default(),
                    {
                        let browser = browser.clone();
                        move || BrowserView(browser.clone(), 480.0, list_scroll, prev_scroll)
                    },
                );
                Box(
                    Modifier::empty().size_points(320.0, 320.0),
                    BoxSpec::default(),
                    {
                        let actions = actions.clone();
                        move || {
                            Document(String::from(md), 13.0, actions.clone());
                        }
                    },
                );
                Box(
                    Modifier::empty().size_points(200.0, 200.0),
                    BoxSpec::default(),
                    {
                        let on_edit_r = on_edit_r.clone();
                        move || {
                            TextPage(
                                "ed".into(),
                                "fn a() {}\n\nfn b() {}".into(),
                                Some(TextEdit::at("fn a() {}\n\nfn b() {}", 3)),
                                true,
                                Rc::new(|l| code_color(l, false)),
                                editor_scroll,
                                Modifier::empty().fill_max_size(),
                                on_edit_r.clone(),
                            );
                        }
                    },
                );
                Box(
                    Modifier::empty().size_points(220.0, 200.0),
                    BoxSpec::default(),
                    {
                        let menu_items = menu_items.clone();
                        move || Menu(menu_items.clone())
                    },
                );
                Box(
                    Modifier::empty().size_points(380.0, 200.0),
                    BoxSpec::default(),
                    {
                        let notice = notice.clone();
                        let noop_r = noop_r.clone();
                        move || {
                            NoticeBanner(notice.clone(), noop_r.clone());
                            NoticePanel(vec![notice.clone()], noop_r.clone());
                        }
                    },
                );
                Box(
                    Modifier::empty().size_points(460.0, 316.0),
                    BoxSpec::default(),
                    {
                        let noop_r = noop_r.clone();
                        move || {
                            LinkQuestion(
                                LinkText {
                                    sender: "Editor".into(),
                                    program: "Browser".into(),
                                    place: "cranos.example.org".into(),
                                    address: "https://cranos.example.org/release".into(),
                                },
                                LinkAnswers {
                                    ready: true,
                                    cancel: noop_r.clone(),
                                    open: noop_r.clone(),
                                    allow: noop_r.clone(),
                                },
                            );
                        }
                    },
                );
                Box(
                    Modifier::empty().size_points(280.0, 280.0),
                    BoxSpec::default(),
                    move || {
                        Calendar(
                            DateTime {
                                year: 2026,
                                month: 12,
                                day: 27,
                                hour: 12,
                                minute: 0,
                                second: 0,
                                weekday: 6,
                            },
                            "UTC".into(),
                            Month {
                                year: 2026,
                                month: 12,
                            },
                            |_| {},
                            || {},
                        );
                    },
                );
                Box(
                    Modifier::empty().size_points(400.0, 300.0),
                    BoxSpec::default(),
                    {
                        let items = items.clone();
                        let board = board.clone();
                        let on_edit_r = on_edit_r.clone();
                        move || {
                            LauncherPanel(Launcher {
                                query: String::new(),
                                edit: TextEdit::default(),
                                items: items.clone(),
                                board: board.clone(),
                                selected: Some(0),
                                keys: "Alt+Space".into(),
                                height: 300.0,
                                on_menu: MenuSink::new(|_, _| {}),
                                on_edit: on_edit_r.clone(),
                            });
                        }
                    },
                );
            }
        });
    });
}

#[test]
fn paired_abab_shell_60hz_pass2_benchmarks() {
    fn run_abab<A, B>(label: &str, iters: usize, mut base: A, mut opt: B)
    where
        A: FnMut() -> u64,
        B: FnMut() -> u64,
    {
        let _ = base();
        let _ = opt();

        let (h_a, a_base) = measure_allocs(&mut base);
        let (h_b, a_opt) = measure_allocs(&mut opt);
        assert_eq!(h_a, h_b, "{label}: checksum mismatch");

        let mut base_ns = [0u128; 2];
        let mut opt_ns = [0u128; 2];
        for r in 0..2 {
            let t0 = Instant::now();
            let ha = black_box(base());
            base_ns[r] = t0.elapsed().as_nanos();

            let t1 = Instant::now();
            let hb = black_box(opt());
            opt_ns[r] = t1.elapsed().as_nanos();

            assert_eq!(ha, hb, "{label}: round {r} checksum mismatch");
        }
        let b_best = base_ns[0].min(base_ns[1]).max(1);
        let o_best = opt_ns[0].min(opt_ns[1]).max(1);
        let speedup = b_best as f64 / o_best as f64;
        println!(
            "ABAB {label} ({iters} iters): base={}us opt={}us speedup={speedup:.2}x allocs_base={a_base:?} allocs_opt={a_opt:?}",
            b_best / 1000,
            o_best / 1000
        );
    }

    // 1. Launcher 48-item Unicode search: baseline search_indices_into (fresh Unicode bufs) vs search_indices_with_scratch
    let items = make_launcher_catalog_48();
    let l_iters = 5_000;
    let mut scored_base = Vec::with_capacity(64);
    let mut out_base = Vec::with_capacity(64);
    let mut scratch = SearchScratch::new();
    let mut out_opt = Vec::with_capacity(64);
    run_abab(
        "launcher_search_48_unicode_scratch",
        l_iters,
        || {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for i in 0..l_iters {
                let q = if i % 2 == 0 { "CAFÉ" } else { "ÜBER" };
                search_indices_into(&items, q, &mut scored_base, &mut out_base);
                for &idx in &out_base {
                    h = fnv1a_step(h, &(idx as u32).to_le_bytes());
                }
            }
            h
        },
        || {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for i in 0..l_iters {
                let q = if i % 2 == 0 { "CAFÉ" } else { "ÜBER" };
                search_indices_with_scratch(&items, q, &mut scratch, &mut out_opt);
                for &idx in &out_opt {
                    h = fnv1a_step(h, &(idx as u32).to_le_bytes());
                }
            }
            h
        },
    );

    // 2. Launcher 48-item broad query ("e"): baseline search() (clones LaunchItems) vs search_indices_with_scratch
    let l2_iters = 3_000;
    run_abab(
        "launcher_search_48_broad_zero_clone",
        l2_iters,
        || {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for _ in 0..l2_iters {
                let found = search(&items, "e");
                for it in &found {
                    h = fnv1a_step(h, it.tag.as_bytes());
                }
            }
            h
        },
        || {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for _ in 0..l2_iters {
                search_indices_with_scratch(&items, "e", &mut scratch, &mut out_opt);
                for &idx in &out_opt {
                    h = fnv1a_step(h, items[idx].tag.as_bytes());
                }
            }
            h
        },
    );

    // 3. Document paragraph coalescing: baseline strip-to-scratch + push vs direct append_strip_inline_md_into
    let md_lines = [
        "Build **CranOS** cleanly with `cargo check` and [docs](https://example.invalid).",
        "Verify **60 Hz** frame pacing across __all__ windows and *zero* heap churn.",
        "Measure `ABAB` timings with *strict* checksum parity on every hot loop.",
    ];
    let md_iters = 20_000;
    let mut md_out_opt = String::with_capacity(512);
    run_abab(
        "document_strip_md_direct_append",
        md_iters,
        || {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for _ in 0..md_iters {
                let mut para = strip_inline_md(md_lines[0]);
                for &line in &md_lines[1..] {
                    let s = strip_inline_md(line);
                    para.push(' ');
                    para.push_str(&s);
                }
                h = fnv1a_step(h, para.as_bytes());
            }
            h
        },
        || {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for _ in 0..md_iters {
                md_out_opt.clear();
                append_strip_inline_md_into(md_lines[0], &mut md_out_opt);
                for &line in &md_lines[1..] {
                    md_out_opt.push(' ');
                    append_strip_inline_md_into(line, &mut md_out_opt);
                }
                h = fnv1a_step(h, md_out_opt.as_bytes());
            }
            h
        },
    );

    // 4. Files 60 Hz visible row tags & sizes: baseline per-row String allocs vs *_into reuse
    let file_iters = 25_000;
    let mut tag_opt = String::with_capacity(64);
    let mut sz_opt = String::with_capacity(32);
    run_abab(
        "files_row_tags_and_sizes",
        file_iters,
        || {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for i in 0..file_iters as u64 {
                let tag = format!("files:item:report_{i}.pdf");
                let sz = bytes_text(i * 4096 + 1024);
                let ft = footer(120, 3, (i % 4) as usize, None);
                h = fnv1a_step(h, tag.as_bytes());
                h = fnv1a_step(h, sz.as_bytes());
                h = fnv1a_step(h, ft.as_bytes());
            }
            h
        },
        || {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for i in 0..file_iters as u64 {
                tag_opt.clear();
                append_item_tag_into("report_", &mut tag_opt);
                let mut d = [0u8; 20];
                let mut pos = 20usize;
                let mut v = i;
                loop {
                    pos -= 1;
                    d[pos] = b'0' + (v % 10) as u8;
                    v /= 10;
                    if v == 0 {
                        break;
                    }
                }
                tag_opt.push_str(core::str::from_utf8(&d[pos..]).unwrap());
                tag_opt.push_str(".pdf");
                bytes_text_into(i * 4096 + 1024, &mut sz_opt);
                h = fnv1a_step(h, tag_opt.as_bytes());
                h = fnv1a_step(h, sz_opt.as_bytes());
                footer_into(120, 3, (i % 4) as usize, None, &mut sz_opt);
                h = fnv1a_step(h, sz_opt.as_bytes());
            }
            h
        },
    );

    // 5. Link dialog formatting: baseline fresh Strings vs *_into reuse
    let link_iters = 20_000;
    let host = "downloads.internal.cranos.example.org";
    let url = "https://downloads.internal.cranos.example.org/releases/2026/cranos-0.22-x86_64.efi";
    let mut l_place = String::with_capacity(64);
    let mut l_notice = String::with_capacity(160);
    let mut l_addr = String::with_capacity(160);
    run_abab(
        "link_dialog_format_reuse",
        link_iters,
        || {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for _ in 0..link_iters {
                let mut p = String::new();
                short_place_into(host, &mut p);
                let mut n = String::new();
                link_notice_into("Editor", "Browser", &mut n);
                let mut a = String::new();
                wrap_address_into(url, &mut a);
                h = fnv1a_step(h, p.as_bytes());
                h = fnv1a_step(h, n.as_bytes());
                h = fnv1a_step(h, a.as_bytes());
            }
            h
        },
        || {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for _ in 0..link_iters {
                short_place_into(host, &mut l_place);
                link_notice_into("Editor", "Browser", &mut l_notice);
                wrap_address_into(url, &mut l_addr);
                h = fnv1a_step(h, l_place.as_bytes());
                h = fnv1a_step(h, l_notice.as_bytes());
                h = fnv1a_step(h, l_addr.as_bytes());
            }
            h
        },
    );

    // 6. NoticePanel & TextPage tag reuse: baseline fresh String per item vs remembered buffer reuse
    let tag_iters = 30_000;
    let mut tag_reused = String::with_capacity(48);
    run_abab(
        "notice_and_line_tag_reuse",
        tag_iters,
        || {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for i in 0..tag_iters as u64 {
                let mut a = String::new();
                notice_tag_into("notice:banner:", 1_000_000 + i, &mut a);
                let mut b = String::new();
                line_tag_into("editor", (i as usize % 500) + 1, &mut b);
                h = fnv1a_step(h, a.as_bytes());
                h = fnv1a_step(h, b.as_bytes());
            }
            h
        },
        || {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for i in 0..tag_iters as u64 {
                notice_tag_into("notice:banner:", 1_000_000 + i, &mut tag_reused);
                h = fnv1a_step(h, tag_reused.as_bytes());
                line_tag_into("editor", (i as usize % 500) + 1, &mut tag_reused);
                h = fnv1a_step(h, tag_reused.as_bytes());
            }
            h
        },
    );
}
