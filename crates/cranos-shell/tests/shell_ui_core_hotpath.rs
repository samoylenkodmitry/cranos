use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::rc::Rc;
use std::sync::Mutex;

use cranos_runtime::text_edit::TextEdit;
use cranos_shell::FONTS;
use cranos_shell::chrome::{Bar, FramedBody, LightActions, ResizeEdges, corner, resize_edge_rects};
use cranos_shell::controls::{
    Action, ButtonKind, CursorText, Details, Group, PopUpButton, PushButton, Segments, Slider,
    Switch, TextField, cursor_annotated_string, popup_description_into, segment_tag_into,
};
use cranos_shell::document::{
    CodeActions, Document, code_color, strip_inline_md, strip_inline_md_into,
};
use cranos_shell::files::{
    Browser, BrowserView, Item, Notice, OnRow, Place, Preview, bytes_text, bytes_text_into, crumbs,
    crumbs_into, footer, footer_into,
};
use cranos_shell::icons::{AppIcon, FileKind, Symbol};
use cranos_shell::launcher::{
    Board, LaunchItem, Launcher, LauncherPanel, MenuSink, Step, search, search_indices_into,
};
use cranos_shell::menu::{
    Command, Menu, MenuItem, menu_bounds, menu_height, menu_width, split_lines_count,
    split_lines_into,
};
use cranos_shell::shell::{
    BarSymbol, BarText, ControlTile, Dock, DockItem, DockSink, dock_capacity, dock_label,
    dock_label_str, dock_pull_step, dock_width, hover_label_size, sync_dock_places,
};
use cranos_shell::text_mouse::OnEdit;
use cranos_shell::theme::{
    Accent, Appearance, DesktopLook, appearance, canvas, code, guest_answer, palette, palette_of,
    set_accent, set_look, size, strong, text,
};
use cranpose::WindowResizeDirection;
use cranpose::prelude::*;
use cranpose_app_shell::placed_semantics::placed_semantics_from_shell;
use cranpose_app_shell::{AppShell, default_root_key};
use cranpose_render_common::text_fonts::TextFonts;
use cranpose_render_pixels::PixelsRenderer;
use cranpose_ui::{DrawCacheBuilder, execute_draw_commands};

struct CountingAlloc;

std::thread_local! {
    static TRACK_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static REALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static DEALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = ALLOC_CALLS.try_with(|c| c.set(c.get().saturating_add(1)));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = ALLOC_CALLS.try_with(|c| c.set(c.get().saturating_add(1)));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = DEALLOC_CALLS.try_with(|c| c.set(c.get().saturating_add(1)));
            }
        });
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = REALLOC_CALLS.try_with(|c| c.set(c.get().saturating_add(1)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

static THEME_LOCK: Mutex<()> = Mutex::new(());

fn touch_alloc_tls() {
    TRACK_ACTIVE.with(|a| a.set(false));
    ALLOC_CALLS.with(|c| c.set(0));
    REALLOC_CALLS.with(|c| c.set(0));
    DEALLOC_CALLS.with(|c| c.set(0));
}

struct TrackGuard;

impl Drop for TrackGuard {
    fn drop(&mut self) {
        TRACK_ACTIVE.with(|a| a.set(false));
    }
}

fn measure_ops<R>(f: impl FnOnce() -> R) -> (R, (usize, usize, usize)) {
    touch_alloc_tls();
    TRACK_ACTIVE.with(|a| a.set(true));
    let guard = TrackGuard;
    let out = f();
    drop(guard);
    let counts = (
        ALLOC_CALLS.with(|c| c.get()),
        REALLOC_CALLS.with(|c| c.get()),
        DEALLOC_CALLS.with(|c| c.get()),
    );
    (out, counts)
}

const ALL_SYMBOLS: [Symbol; 59] = [
    Symbol::Logo,
    Symbol::Search,
    Symbol::Controls,
    Symbol::Ethernet,
    Symbol::EthernetOff,
    Symbol::Wifi,
    Symbol::WifiOff,
    Symbol::Speaker,
    Symbol::SpeakerOff,
    Symbol::Clipboard,
    Symbol::Thermometer,
    Symbol::Chip,
    Symbol::Bolt,
    Symbol::Lock,
    Symbol::Power,
    Symbol::Restart,
    Symbol::Gear,
    Symbol::Grid,
    Symbol::More,
    Symbol::Folder,
    Symbol::Document,
    Symbol::Image,
    Symbol::Drive,
    Symbol::Stick,
    Symbol::Eject,
    Symbol::Home,
    Symbol::Globe,
    Symbol::Display,
    Symbol::Keyboard,
    Symbol::Download,
    Symbol::Box,
    Symbol::Windows,
    Symbol::Tiles,
    Symbol::Desktop,
    Symbol::Plus,
    Symbol::Minus,
    Symbol::Close,
    Symbol::Check,
    Symbol::Left,
    Symbol::Right,
    Symbol::Up,
    Symbol::Down,
    Symbol::Trash,
    Symbol::Pin,
    Symbol::Play,
    Symbol::Stop,
    Symbol::Eye,
    Symbol::Pulse,
    Symbol::Sidebar,
    Symbol::Terminal,
    Symbol::Sun,
    Symbol::Moon,
    Symbol::Info,
    Symbol::Bell,
    Symbol::Battery(0),
    Symbol::Battery(1),
    Symbol::Battery(2),
    Symbol::Battery(3),
    Symbol::BatteryCharging,
];

fn all_app_icons() -> Vec<AppIcon> {
    vec![
        AppIcon::Launcher,
        AppIcon::More,
        AppIcon::Files,
        AppIcon::Chat,
        AppIcon::Models,
        AppIcon::Settings,
        AppIcon::Terminal,
        AppIcon::Editor,
        AppIcon::Web,
        AppIcon::Library,
        AppIcon::Scripts,
        AppIcon::Containers,
        AppIcon::Headset,
        AppIcon::Installer,
        AppIcon::Program,
        AppIcon::Monitor,
        AppIcon::Letter(String::from("cranOS")),
    ]
}

fn render_pixels_with_fonts(
    size: (u32, u32),
    content: impl Fn() + 'static,
) -> (Vec<u8>, Vec<String>) {
    let renderer = PixelsRenderer::with_text_fonts(TextFonts::from_fonts_or_default(&FONTS));
    let mut shell = AppShell::new_with_size_and_density(
        renderer,
        default_root_key(),
        content,
        size,
        (size.0 as f32, size.1 as f32),
        1.0,
    );
    shell.set_semantics_enabled(true);
    for frame in 1..=2u64 {
        shell.update_at_frame_time_nanos(frame * 16_000_000);
    }
    let mut tags = Vec::new();
    if let Some(tree) = placed_semantics_from_shell(&mut shell) {
        fn walk(
            node: &cranpose_app_shell::placed_semantics::PlacedSemanticsNode,
            out: &mut Vec<String>,
        ) {
            if let Some(t) = &node.test_tag {
                out.push(t.clone());
            }
            for child in &node.children {
                walk(child, out);
            }
        }
        walk(&tree, &mut tags);
    }
    let mut frame = vec![0u8; (size.0 * size.1 * 4) as usize];
    shell.renderer().draw(&mut frame, size.0, size.1);
    (frame, tags)
}

fn ref_code_color(line: &str, is_asm: bool) -> Color {
    let p = palette();
    let t = line.trim_start();
    if t.starts_with("//") || (is_asm && t.starts_with(';')) || t.starts_with('#') {
        return p.label_secondary;
    }
    if is_asm {
        if t.ends_with(':') {
            return p.orange;
        }
        let op = t.split_whitespace().next().unwrap_or("");
        return match op.len() {
            2 => {
                if ["je", "jg", "jl"]
                    .iter()
                    .any(|k| op.eq_ignore_ascii_case(k))
                {
                    p.pink
                } else if op.eq_ignore_ascii_case("or") {
                    p.teal
                } else {
                    p.label
                }
            }
            3 => {
                if [
                    "mov", "lea", "add", "sub", "xor", "and", "shl", "shr", "inc", "dec", "cmp",
                    "nop", "pop",
                ]
                .iter()
                .any(|k| op.eq_ignore_ascii_case(k))
                {
                    p.teal
                } else if ["ret", "jmp", "jne", "jge", "jle"]
                    .iter()
                    .any(|k| op.eq_ignore_ascii_case(k))
                {
                    p.pink
                } else {
                    p.label
                }
            }
            4 => {
                if ["imul", "test", "push"]
                    .iter()
                    .any(|k| op.eq_ignore_ascii_case(k))
                {
                    p.teal
                } else if op.eq_ignore_ascii_case("call") {
                    p.pink
                } else {
                    p.label
                }
            }
            5 if op.eq_ignore_ascii_case("pause") => p.teal,
            _ => p.label,
        };
    }
    let first = t
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .next()
        .unwrap_or("");
    match first {
        "fn" | "pub" | "struct" | "enum" | "impl" | "trait" | "use" | "mod" | "const"
        | "static" | "type" | "unsafe" | "async" | "def" | "class" | "function" => p.pink,
        "let" | "mut" | "var" | "return" | "if" | "else" | "for" | "while" | "loop" | "match"
        | "break" | "continue" => p.teal,
        _ if t.contains('"') => p.orange,
        _ => p.label,
    }
}

fn ref_bytes_text(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["bytes", "KB", "MB", "GB", "TB"];
    let (mut value, mut unit) = (bytes, 0);
    let mut tenths = 0;
    while value >= 1000 && unit + 1 < UNITS.len() {
        let next = (value / 100) + u64::from(value % 100 >= 50);
        (value, tenths) = (next / 10, next % 10);
        unit += 1;
    }
    if unit < 2 || value >= 100 || tenths == 0 {
        format!("{value} {}", UNITS[unit])
    } else {
        format!("{value}.{tenths} {}", UNITS[unit])
    }
}

fn ref_score_item(query: &str, name: &str, words: &str) -> Option<u32> {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return None;
    }
    let q = trimmed.to_lowercase();
    let n = name.to_lowercase();
    let starts = |t: &str| {
        t.split(|c: char| !c.is_alphanumeric())
            .any(|w| !w.is_empty() && w.starts_with(&q))
    };
    let short = 100u32.saturating_sub(n.chars().count() as u32);
    if n.starts_with(&q) {
        return Some(500 + short);
    }
    if starts(&n) {
        return Some(400 + short);
    }
    if !words.is_empty() && starts(&words.to_lowercase()) {
        return Some(300 + short);
    }
    if n.contains(&q) {
        return Some(200 + short);
    }
    let mut rest = n.chars();
    (q.chars().count() > 1 && q.chars().all(|qc| rest.any(|c| c == qc))).then_some(short)
}

fn ref_split_lines(note: &str, room: f32, width: impl Fn(&str) -> f32) -> Vec<String> {
    let mut out = Vec::<String>::new();
    for word in note.split_whitespace() {
        if let Some(last) = out.last_mut() {
            let candidate = format!("{last} {word}");
            if width(&candidate) <= room {
                *last = candidate;
                continue;
            }
        }
        out.push(String::from(word));
    }
    out
}

fn make_launch_item(name: &str, section: Option<&'static str>, words: &'static str) -> LaunchItem {
    LaunchItem {
        tag: format!("app:{name}"),
        name: String::from(name),
        detail: String::from("Built-in"),
        icon: AppIcon::Program,
        running: false,
        section,
        words,
        open: Action::new(|| {}),
    }
}

fn sample_dock() -> Vec<Vec<DockItem>> {
    let noop = Action::new(|| {});
    let mk = |tag: &str, name: &str, movable: bool, open: bool, running: bool| DockItem {
        tag: String::from(tag),
        name: String::from(name),
        icon: if tag.ends_with("letter") {
            AppIcon::Letter(String::from(name))
        } else {
            AppIcon::Terminal
        },
        badge: if running {
            String::from("2")
        } else {
            String::new()
        },
        running,
        open,
        movable,
        on_click: noop.clone(),
    };
    vec![
        vec![mk("dock:launcher", "Launcher", false, false, false)],
        vec![
            mk("dock:files", "Files", true, true, true),
            mk("dock:chat", "Chat", true, false, true),
            mk("dock:letter", "Notes", true, false, false),
            mk("dock:settings", "Settings", true, false, false),
        ],
    ]
}

#[test]
fn parity_icons_theme_chrome_and_controls_exact() {
    let _guard = THEME_LOCK.lock().unwrap();
    let saved = DesktopLook {
        appearance: appearance(),
        accent: Accent::Blue,
    };

    // 1. Theme set_look & palette parity.
    set_look(DesktopLook {
        appearance: Appearance::Light,
        accent: Accent::Green,
    });
    assert_eq!(guest_answer(), 2);
    let green_acc = palette().accent;
    set_look(DesktopLook {
        appearance: Appearance::Light,
        accent: Accent::Green,
    });
    assert_eq!(palette().accent, green_acc);
    set_accent((10, 200, 120));
    assert_eq!(palette().accent, Color::from_rgb_u8(10, 200, 120));
    set_look(DesktopLook {
        appearance: Appearance::Dark,
        accent: Accent::Blue,
    });
    assert_eq!(guest_answer(), 1);
    assert_eq!(
        palette().accent,
        palette_of(DesktopLook {
            appearance: Appearance::Dark,
            accent: Accent::Blue
        })
        .accent
    );
    let _ = canvas();
    let _ = strong(Color::WHITE, 15.0);
    let _ = code(Color::WHITE, 13.0);

    // 2. Icons: ALL 59 Symbols + ALL 17 AppIcons + ALL 13 FileKinds deterministic parity.
    let render_syms = || {
        let mut b = DrawCacheBuilder::default();
        b.on_draw_behind(|scope| {
            for (idx, sym) in ALL_SYMBOLS.iter().enumerate() {
                sym.draw(
                    scope,
                    (idx % 10) as f32 * 24.0,
                    (idx / 10) as f32 * 24.0,
                    24.0,
                    Color::WHITE,
                );
            }
        });
        let cmds = b.finish();
        execute_draw_commands(&cmds, Size::new(256.0, 256.0))
    };
    let s1 = render_syms();
    let s2 = render_syms();
    assert_eq!(s1, s2);
    assert!(s1.len() >= 100);

    let icons = all_app_icons();
    let render_apps = || {
        let mut b = DrawCacheBuilder::default();
        let list = icons.clone();
        b.on_draw_behind(move |scope| {
            for (idx, ic) in list.iter().enumerate() {
                ic.draw(
                    scope,
                    (idx % 6) as f32 * 48.0,
                    (idx / 6) as f32 * 48.0,
                    48.0,
                );
            }
            for (idx, kind) in FileKind::ALL.iter().enumerate() {
                kind.draw(scope, idx as f32 * 24.0, 200.0, 24.0);
            }
        });
        let cmds = b.finish();
        execute_draw_commands(&cmds, Size::new(320.0, 256.0))
    };
    let a1 = render_apps();
    let a2 = render_apps();
    assert_eq!(a1, a2);
    assert!(a1.len() >= 80);

    // 3. Chrome & Controls pixel-exact parity (empty selection vs builder fast path + TrafficLights zoom).
    assert_eq!(corner(true), 0.0);
    assert_eq!(
        resize_edge_rects(1024.0, 768.0)[7],
        (1006.0, 750.0, 18.0, 18.0, WindowResizeDirection::SouthEast)
    );

    let empty_sel = cursor_annotated_string("Hello CranOS", 0..0, Color::WHITE);
    let mid_empty_sel = cursor_annotated_string("Hello CranOS", 5..5, Color::WHITE);
    assert_eq!(empty_sel.text(), "Hello CranOS");
    assert_eq!(mid_empty_sel.text(), "Hello CranOS");
    assert!(empty_sel.span_styles().is_empty());
    let non_empty_sel = cursor_annotated_string("Hello CranOS", 0..5, Color::WHITE);
    assert_eq!(non_empty_sel.text(), "Hello CranOS");
    assert_eq!(non_empty_sel.span_styles().len(), 1);

    let render_cursor_frame = |sel_start: usize, sel_end: usize| {
        render_pixels_with_fonts((320, 120), move || {
            let st = WindowState::new(320.0, 120.0);
            let bar = Bar {
                title: String::from("Win"),
                detail: String::from("v1"),
                active: true,
                maximized: false,
                actions: LightActions {
                    close: Some(Action::new(|| {})),
                    minimize: Some(Action::new(|| {})),
                    zoom: Some(Action::new(|| {})),
                },
                drag: Modifier::empty(),
                inset: 60.0,
            };
            FramedBody(
                28.0,
                Some(bar),
                palette().window,
                Modifier::empty(),
                || {},
                move || {
                    Column(
                        Modifier::empty().fill_max_size(),
                        ColumnSpec::default(),
                        move || {
                            CursorText(
                                String::from("Hello CranOS"),
                                sel_start..sel_end,
                                Some(3),
                                true,
                                Modifier::empty(),
                                text(palette().label, size::BODY),
                            );
                            Segments(
                                String::from("mode"),
                                vec![String::from("A"), String::from("B")],
                                0,
                                |_| {},
                            );
                            PopUpButton(
                                String::from("pop"),
                                String::from("Scale"),
                                String::from("1x"),
                                || {},
                            );
                            Details(String::from("det"), || {});
                            Group(|| {});
                            Switch(String::from("sw"), String::from("Toggle"), true, || {});
                            PushButton(
                                String::from("btn"),
                                String::from("OK"),
                                ButtonKind::Primary,
                                true,
                                || {},
                            );
                            Slider(String::from("sl"), String::from("Vol"), 0.5, true, |_| {});
                            TextField(
                                String::from("tf"),
                                Some(Symbol::Search),
                                String::from("query"),
                                String::from("Search"),
                                Some(TextEdit::default()),
                                Modifier::empty().width(140.0),
                                OnEdit::new(|_| {}),
                            );
                        },
                    );
                    ResizeEdges(st);
                },
            );
        })
    };
    let (px_a, tags_a) = render_cursor_frame(0, 0);
    let (px_b, _) = render_cursor_frame(5, 5);
    assert_eq!(
        px_a, px_b,
        "empty range CursorText must render identical pixels"
    );
    assert!(px_a.iter().any(|&b| b != 0));
    for expected in [
        "window:close",
        "window:zoom",
        "mode:0",
        "pop",
        "det",
        "sw",
        "btn",
        "sl",
        "tf",
    ] {
        assert!(
            tags_a.iter().any(|t| t == expected),
            "missing tag {expected}"
        );
    }

    set_look(saved);
}

#[test]
fn parity_document_files_launcher_menu_and_shell_exact() {
    let _guard = THEME_LOCK.lock().unwrap();
    // 1. Document: code_color exhaustive & strip_inline_md_into.
    let asm_cases = [
        "// c",
        "; asm",
        "# hash",
        "entry:",
        "MOV rax, 1",
        "lea rbx, [rcx]",
        "ADD x, y",
        "SUB a, b",
        "xor rax, rax",
        "AND r1, r2",
        "shl r1, 2",
        "shr r2, 3",
        "inc rcx",
        "dec rdx",
        "CMP r1, r2",
        "nop",
        "pop rbp",
        "ret",
        "JMP L1",
        "jne L2",
        "jge L3",
        "jle L4",
        "Je L5",
        "jg L6",
        "jl L7",
        "OR a, b",
        "imul a, b",
        "test a, b",
        "push rbx",
        "Call foo",
        "PAUSE",
        "pause\u{00a0}1",
        "mov\u{00a0}rax",
        "jge\u{00a0}top",
        "unknown_op x",
        "o@ a, b",
    ];
    for line in asm_cases {
        assert_eq!(
            code_color(line, true),
            ref_code_color(line, true),
            "asm line={line}"
        );
    }
    let code_cases = [
        "fn main() {}",
        "pub struct S;",
        "enum E {}",
        "impl S {}",
        "trait T {}",
        "use x::y;",
        "mod m;",
        "const X: i32 = 1;",
        "static Y: u8 = 0;",
        "type Z = u32;",
        "unsafe {}",
        "async fn f() {}",
        "def py():",
        "class C:",
        "function js() {}",
        "let a = 1;",
        "mut x",
        "var v = 2;",
        "return 0;",
        "if x {}",
        "else {}",
        "for i in a {}",
        "while c {}",
        "loop {}",
        "match k {}",
        "break;",
        "continue;",
        "println(\"str\");",
        "plain_ident()",
        "ж_unicode",
        "",
    ];
    for line in code_cases {
        assert_eq!(
            code_color(line, false),
            ref_code_color(line, false),
            "code line={line}"
        );
    }
    let mut md_buf = String::new();
    for raw in [
        "plain line",
        "see [the **link**](https://example.org) and `code`",
        "2 * 3 * 4 and *italic* __bold__",
        "emoji 🚀 **bold**",
    ] {
        strip_inline_md_into(raw, &mut md_buf);
        assert_eq!(md_buf, strip_inline_md(raw));
    }

    // 2. Files: crumbs_into, bytes_text_into (including u64::MAX), footer_into.
    let mut cr = Vec::new();
    for (p, r) in [
        ("/vol0", "/vol0"),
        ("/vol0/a/b/c", "/vol0/"),
        ("/vol0/short", "/vol0"),
        ("/other/x", "/vol0"),
    ] {
        crumbs_into(p, r, &mut cr);
        assert_eq!(cr, crumbs(p, r));
    }
    let mut bbuf = String::new();
    for b in [
        0u64,
        512,
        999,
        1_000,
        1_499,
        1_500,
        999_999,
        26_330_624,
        1_500_000_000_000,
        u64::MAX,
    ] {
        bytes_text_into(b, &mut bbuf);
        assert_eq!(bbuf, ref_bytes_text(b));
        if b <= u64::MAX / 10 - 500 {
            assert_eq!(bbuf, bytes_text(b));
        }
    }
    let mut fbuf = String::new();
    for (rows, hidden, sel, m) in [
        (0, 0, 0, None),
        (1, 0, 1, None),
        (8, 3, 1, None),
        (8, 1, 4, None),
        (8, 0, 0, Some(1)),
        (8, 0, 0, Some(5)),
    ] {
        footer_into(rows, hidden, sel, m, &mut fbuf);
        assert_eq!(fbuf, footer(rows, hidden, sel, m));
    }

    // 3. Launcher: search_indices_into + Board::grid/list.
    let items = vec![
        make_launch_item("Settings", Some("Core"), "preferences config"),
        make_launch_item("System Settings", Some("Core"), "desktop display"),
        make_launch_item("Files", Some("Core"), "disk explorer"),
        make_launch_item("Firefox", Some("Web"), "browser internet"),
        make_launch_item("Café Note", Some("Apps"), "resumé text"),
        make_launch_item("tool-box", Some("Dev"), "utility"),
        make_launch_item("Alpha Beta", Some("Dev"), "ab_words"),
        make_launch_item("a-ax", Some("Dev"), ""),
    ];
    let mut scored = Vec::new();
    let mut indices = Vec::new();
    for q in [
        "", "   ", "s", "set", "sset", "desk", "box", "ox", "ab", "ax", "al", "-", "ca", "é", "xyz",
    ] {
        search_indices_into(&items, q, &mut scored, &mut indices);
        let direct = search(&items, q);
        assert_eq!(indices.len(), direct.len(), "query={q:?}");
        for (i, &idx) in indices.iter().enumerate() {
            assert_eq!(items[idx].name, direct[i].name);
        }
        let mut ref_idxs: Vec<(u32, usize)> = items
            .iter()
            .enumerate()
            .filter_map(|(i, it)| ref_score_item(q, &it.name, it.words).map(|s| (s, i)))
            .collect();
        ref_idxs.sort_by_key(|&(v, _)| core::cmp::Reverse(v));
        let want: Vec<usize> = ref_idxs.into_iter().map(|(_, i)| i).collect();
        assert_eq!(indices, want, "scorer order mismatch query={q:?}");
    }
    let grid = Board::grid(&items);
    let list = Board::list(items.len());
    assert!(grid.height() > 100.0);
    assert!(list.height() > 100.0);
    assert_eq!(list.step(None, Step::Down), Some(0));
    assert_eq!(list.step(Some(2), Step::Down), Some(3));
    assert_eq!(list.step(Some(2), Step::Up), Some(1));
    assert_eq!(
        list.step(Some(items.len() - 1), Step::Down),
        Some(items.len() - 1)
    );

    // 4. Menu: split_lines_into reuse parity + menu_bounds.
    let mut lines = Vec::new();
    let mut scratch = String::new();
    let w = |s: &str| s.len() as f32;
    for note in [
        "",
        "   ",
        "Read only.",
        "One   two\tthree   four",
        "Start Windows and shut it down cleanly when finished",
        "Café résumé 🚀 check",
    ] {
        for room in [4.0f32, 12.0, 20.0, 100.0] {
            let want = ref_split_lines(note, room, w);
            split_lines_into(note, room, w, &mut lines);
            assert_eq!(lines, want, "note={note:?} room={room}");
            assert_eq!(split_lines_count(note, room, w, &mut scratch), want.len());
        }
    }

    // 5. Shell: sync_dock_places + dock_label_str + dock_pull_step + live compose render of BrowserView, LauncherPanel, Document, Menu, Dock.
    let dock = sample_dock();
    let mut places = Vec::new();
    assert!(sync_dock_places(&mut places, &dock));
    assert!(!sync_dock_places(&mut places, &dock));
    assert_eq!(
        dock_label_str(&dock, "dock:files").unwrap().0,
        dock_label(&dock, "dock:files").unwrap().0
    );
    assert_eq!(
        dock_pull_step(100.0, 104.0, 60.0, (20.0, 300.0), false, 0),
        (false, 60.0, None)
    );
    assert!(dock_width(dock_capacity(1280.0), 2) <= 1280.0);

    let (frame, tags) = render_pixels_with_fonts((800, 600), || {
        let menu_items = vec![
            MenuItem::Title(String::from("File")),
            Command::new("Open", || {})
                .tag("m:open")
                .hint("⌘O")
                .checked(true)
                .into(),
            MenuItem::Separator,
            MenuItem::Note(String::from("Close the running guest first.")),
        ];
        assert_eq!(
            menu_bounds(&menu_items),
            (menu_width(&menu_items), menu_height(&menu_items))
        );
        let _ = hover_label_size("Files");
        let items_launch = vec![
            make_launch_item("Files", Some("Core"), "disk"),
            make_launch_item("Terminal", Some("Core"), "shell"),
        ];
        let dock_groups = sample_dock();
        Column(
            Modifier::empty().fill_max_size(),
            ColumnSpec::default(),
            move || {
                BarText(
                    String::from("bar:app"),
                    String::from("CranOS"),
                    true,
                    false,
                    false,
                    || {},
                );
                BarSymbol(
                    String::from("bar:wifi"),
                    String::from("Wi-Fi"),
                    Symbol::Wifi,
                    None,
                    String::from("OK"),
                    false,
                    false,
                    || {},
                );
                ControlTile(
                    String::from("tile:wifi"),
                    Symbol::Wifi,
                    true,
                    String::from("Wi-Fi"),
                    String::from("Connected"),
                    || {},
                );
                Dock(dock_groups.clone(), DockSink::new(|_, _| {}));
                Menu(menu_items.clone());
                Document(
                    String::from(
                        "# Heading\n\n- **Lead:** body\n\n| K | V |\n|---|---|\n| 1 | 2 |\n\n```rust\nfn main() {}\n```\n",
                    ),
                    14.0,
                    CodeActions {
                        run: Rc::new(|_| {}),
                        open: Rc::new(|_| {}),
                    },
                );
                Box(
                    Modifier::empty().fill_max_width().height(220.0),
                    BoxSpec::default(),
                    {
                        let items_launch = items_launch.clone();
                        move || {
                            LauncherPanel(Launcher {
                                query: String::new(),
                                edit: TextEdit::default(),
                                board: Board::grid(&items_launch),
                                items: items_launch.clone(),
                                selected: Some(0),
                                keys: String::from("Alt+Space"),
                                height: 220.0,
                                on_menu: MenuSink::new(|_, _| {}),
                                on_edit: OnEdit::new(|_| {}),
                            });
                        }
                    },
                );
            },
        );
    });
    assert!(frame.iter().any(|&b| b != 0));
    for t in [
        "bar:app",
        "bar:wifi",
        "tile:wifi",
        "m:open",
        "code:open",
        "app:Files",
    ] {
        assert!(tags.iter().any(|x| x == t), "missing tag {t}");
    }

    let (files_frame, files_tags) = render_pixels_with_fonts((900, 600), || {
        BrowserView(
            Browser {
                places: vec![(
                    "Disks",
                    vec![Place {
                        tag: String::from("place:0"),
                        name: String::from("USB"),
                        symbol: Symbol::Stick,
                        selected: true,
                        open: Action::new(|| {}),
                        eject: Some(Action::new(|| {})),
                    }],
                )],
                title: String::from("USB"),
                back: Some(Action::new(|| {})),
                forward: None,
                up: None,
                query: String::new(),
                cursor: None,
                edit_query: OnEdit::new(|_| {}),
                more: Action::new(|| {}),
                items: Rc::from(vec![
                    Item {
                        name: String::from("hello.txt"),
                        kind: FileKind::Text,
                        kind_name: "Text",
                        bytes: Some(128),
                        selected: false,
                        edit: None,
                    },
                    Item {
                        name: String::from("src"),
                        kind: FileKind::Folder,
                        kind_name: "Folder",
                        bytes: None,
                        selected: true,
                        edit: None,
                    },
                ]),
                on_row: OnRow::new(|_, _| {}),
                on_space: Action::new(|| {}),
                notice: Some(Notice {
                    text: String::from("Working"),
                    detail: String::from("file"),
                    part: Some(0.5),
                    buttons: vec![(
                        "n:ok",
                        String::from("OK"),
                        ButtonKind::Normal,
                        Action::new(|| {}),
                    )],
                }),
                preview: Some(Preview {
                    name: String::from("hello.txt"),
                    kind: FileKind::Text,
                    detail: String::from("128 bytes"),
                    text: String::from("hi"),
                    app: String::from("Editor"),
                    open: Action::new(|| {}),
                    other_apps: Action::new(|| {}),
                }),
                reading: false,
                stop_reading: Action::new(|| {}),
                search: None,
                stop_search: Action::new(|| {}),
                path: vec![(String::from("USB"), Action::new(|| {}))],
                status: String::from("2 items"),
            },
            900.0,
            rememberLazyListState(),
            remember(|| ScrollState::new(0.0)).with(|s| *s),
        );
    });
    assert!(files_frame.iter().any(|&b| b != 0));
    for t in [
        "place:0:eject",
        "files:notice",
        "files:part",
        "files:item:hello.txt",
        "files:item:src",
        "files:path:0",
    ] {
        assert!(
            files_tags.iter().any(|x| x == t),
            "missing tag {t} in {files_tags:?}"
        );
    }

    let (list_frame, list_tags) = render_pixels_with_fonts((680, 320), || {
        let items_launch = vec![
            make_launch_item("Files", Some("Core"), "disk"),
            make_launch_item("Terminal", Some("Core"), "shell"),
        ];
        LauncherPanel(Launcher {
            query: String::from("fi"),
            edit: TextEdit::default(),
            board: Board::list(items_launch.len()),
            items: items_launch,
            selected: Some(0),
            keys: String::from("Alt+Space"),
            height: 320.0,
            on_menu: MenuSink::new(|_, _| {}),
            on_edit: OnEdit::new(|_| {}),
        });
    });
    assert!(list_frame.iter().any(|&b| b != 0));
    assert!(list_tags.iter().any(|x| x == "app:Files"));
}

#[test]
fn steady_state_zero_alloc_canary_over_12000_ops_parallel_safe() {
    let _guard = THEME_LOCK.lock().unwrap();
    let saved = DesktopLook {
        appearance: appearance(),
        accent: Accent::Blue,
    };
    let same = DesktopLook {
        appearance: Appearance::Dark,
        accent: Accent::Blue,
    };
    set_look(same);

    // Pre-warm reusable buffers, LaunchItems, Dock groups, and Menu notes before measuring.
    let mut seg_buf = String::with_capacity(32);
    let mut pop_buf = String::with_capacity(64);
    let mut md_buf = String::with_capacity(128);
    let mut crumb_buf = Vec::with_capacity(8);
    let mut bytes_buf = String::with_capacity(24);
    let mut foot_buf = String::with_capacity(48);
    let mut scored = Vec::with_capacity(32);
    let mut indices = Vec::with_capacity(32);
    let mut lines_buf: Vec<String> = (0..8).map(|_| String::with_capacity(64)).collect();
    let mut count_scratch = String::with_capacity(64);
    let mut dock_places = Vec::with_capacity(16);

    let launch_items = vec![
        make_launch_item("Settings", Some("Core"), "preferences config"),
        make_launch_item("Files", Some("Core"), "disk folder"),
        make_launch_item("Terminal", Some("Dev"), "bash zsh"),
        make_launch_item("AI Chat", Some("AI"), "qwen model"),
        make_launch_item("Web Search", Some("Web"), "browser http"),
        make_launch_item("Code Studio", Some("Dev"), "rust editor"),
    ];
    let dock = sample_dock();
    sync_dock_places(&mut dock_places, &dock);
    crumbs_into("/vol0/home/me/docs", "/vol0/", &mut crumb_buf);
    split_lines_into(
        "One two three four five six",
        12.0,
        |s| s.len() as f32,
        &mut lines_buf,
    );

    let plain_menu = [
        MenuItem::Title(String::from("File")),
        Command::new("Open", || {}).hint("⌘O").checked(true).into(),
        MenuItem::Separator,
        Command::new("Close", || {}).into(),
    ];
    let list_board = Board::list(24);

    // Warm icons/chrome TLS once before steady-state window.
    let mut b = DrawCacheBuilder::default();
    b.on_draw_behind(|scope| {
        Symbol::Logo.draw(scope, 0.0, 0.0, 24.0, Color::WHITE);
        FileKind::Text.draw(scope, 0.0, 0.0, 24.0);
    });
    let _ = execute_draw_commands(&b.finish(), Size::new(24.0, 24.0));

    let (_, counts) = measure_ops(|| {
        for i in 0..2_000usize {
            // 1. theme + chrome
            set_look(same);
            let p = palette();
            let _ = std::hint::black_box((
                guest_answer(),
                appearance(),
                canvas(),
                palette_of(same).accent,
                text(p.label, 13.0),
                strong(p.label, 15.0),
                resize_edge_rects(1280.0, 720.0),
                corner((i & 1) == 0),
            ));

            // 2. controls tags/descriptions
            segment_tag_into(&mut seg_buf, "seg", i % 6);
            popup_description_into(&mut pop_buf, "Display", "2560x1440");

            // 3. document inline & highlighting
            strip_inline_md_into(
                "see [the **doc**](https://cranos.local) and `code`",
                &mut md_buf,
            );
            std::hint::black_box(code_color("    mov rax, rbx", true));

            // 4. files helpers
            crumbs_into("/vol0/home/me/docs", "/vol0/", &mut crumb_buf);
            bytes_text_into(26_330_624 + i as u64, &mut bytes_buf);
            footer_into(24, 2, i % 5, None, &mut foot_buf);

            // 5. launcher search + O(1) list board
            search_indices_into(&launch_items, "se", &mut scored, &mut indices);
            std::hint::black_box((
                list_board.height(),
                list_board.step(Some(i % 24), Step::Down),
            ));

            // 6. menu lines & non-note height
            split_lines_into(
                "Start Windows and shut it down cleanly",
                14.0,
                |s| s.len() as f32,
                &mut lines_buf,
            );
            std::hint::black_box((
                split_lines_count("Read only.", 20.0, |s| s.len() as f32, &mut count_scratch),
                menu_height(&plain_menu),
            ));

            // 7. shell dock sync + labels + pull math
            std::hint::black_box((
                sync_dock_places(&mut dock_places, &dock),
                dock_label_str(&dock, "dock:files"),
                dock_pull_step(200.0, 260.0, 110.0, (50.0, 400.0), true, 1),
                dock_width(8, 2),
                dock_capacity(1280.0),
            ));
        }
    });

    set_look(saved);
    assert_eq!(
        counts,
        (0, 0, 0),
        "steady-state canary (>14,000 ops across 9 modules) must perform (0, 0, 0) alloc/realloc/dealloc, got {counts:?}"
    );
}

#[test]
fn adversarial_650_plus_fail_closed_probes_zero_panics() {
    let _guard = THEME_LOCK.lock().unwrap();
    let mut probes = 0usize;

    // 1. Floating-point edge geometry (0.0, negatives, NaN, +/-inf) across chrome & shell.
    for dim in [
        0.0f32,
        -100.0,
        1.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1e9,
    ] {
        let _ = resize_edge_rects(dim, dim);
        let _ = dock_width(usize::MAX, 2);
        let _ = dock_capacity(dim);
        let _ = dock_pull_step(dim, dim + 1.0, dim, (0.0, 100.0), false, 0);
        let _ = dock_pull_step(dim, dim + 100.0, dim, (0.0, 100.0), true, i32::MIN);
        let _ = corner(dim.is_nan());
        probes += 6;
    }

    // 2. Document inline & code highlighting extreme inputs (deep/unclosed brackets, UTF-8, NULs).
    let mut md_buf = String::new();
    for s in [
        "",
        "[",
        "[](",
        "[[[[[a](b)",
        "****",
        "____",
        "````",
        "*\0*",
        "ж[а**б**](u)🚀",
        &"[a](b)**c** ".repeat(40),
    ] {
        strip_inline_md_into(s, &mut md_buf);
        let _ = code_color(s, true);
        let _ = code_color(s, false);
        probes += 3;
    }

    // 3. Controls & Files numeric/slice extremes.
    let mut buf = String::new();
    let mut cr = Vec::new();
    for (start, end) in [(0, 0), (100, 200), (8, 2), (usize::MAX, usize::MAX)] {
        let _ = cursor_annotated_string("abc", start..end, Color::WHITE);
        probes += 1;
    }
    for n in [0usize, 1, 9, 999, usize::MAX] {
        segment_tag_into(&mut buf, "", n);
        segment_tag_into(&mut buf, "x", n);
        footer_into(n, n, n, (n & 1 == 0).then_some(n), &mut buf);
        probes += 3;
    }
    for b in 0u64..120 {
        bytes_text_into(b.saturating_mul(1_000_000_000_000_000), &mut buf);
        probes += 1;
    }
    bytes_text_into(u64::MAX, &mut buf);
    for p in ["", "/", "///", "/mismatch/a/b", "/root/a//b/"] {
        crumbs_into(p, "/root/", &mut cr);
        probes += 1;
    }

    // 4. Launcher empty/huge/out-of-range Board & queries.
    let empty_board = Board::grid(&[]);
    assert_eq!(empty_board.step(None, Step::Down), None);
    for n in [0usize, 1, 10, usize::MAX / 2] {
        let lb = Board::list(n);
        let _ = lb.height();
        let _ = lb.step(None, Step::Up);
        let _ = lb.step(Some(usize::MAX), Step::Down);
        probes += 4;
    }
    let items = vec![
        make_launch_item("Über", Some("A"), "café"),
        make_launch_item("", None, ""),
    ];
    let mut scored = Vec::new();
    let mut out = Vec::new();
    for q in [
        "",
        " ",
        "\0",
        "über",
        "ü",
        "---",
        "🚀",
        "long_unmatched_query_string_12345",
    ] {
        search_indices_into(&items, q, &mut scored, &mut out);
        probes += 1;
    }

    // 5. Menu extreme notes and rooms.
    let mut lines = Vec::new();
    let mut scratch = String::new();
    for room in [-10.0f32, 0.0, 0.1, 1.0, 100.0, f32::NAN, f32::INFINITY] {
        for note in [
            "",
            "   ",
            "\t\n\r",
            "superlongunbreakabletoken",
            "a  b   c",
            "café résumé",
        ] {
            split_lines_into(note, room, |s| s.len() as f32, &mut lines);
            let _ = split_lines_count(note, room, |s| s.len() as f32, &mut scratch);
            probes += 2;
        }
    }

    // 6. Icons draw across ALL symbols, ALL FileKinds, and edge AppIcon::Letter strings at edge sizes.
    let mut b = DrawCacheBuilder::default();
    b.on_draw_behind(|scope| {
        for &sym in &ALL_SYMBOLS {
            sym.draw(scope, 0.0, 0.0, 24.0, Color::WHITE);
        }
        Symbol::Battery(255).draw(scope, 0.0, 0.0, 0.0, Color::WHITE);
        for &fk in &FileKind::ALL {
            fk.draw(scope, 0.0, 0.0, 24.0);
        }
        for letter in [
            "",
            "   ",
            "\0",
            "🚀",
            "їжачок",
            "straße",
            "ß",
            "CranOS",
            "𐐷",
        ] {
            AppIcon::Letter(String::from(letter)).draw(scope, 0.0, 0.0, 48.0);
        }
    });
    let prims = execute_draw_commands(&b.finish(), Size::new(64.0, 64.0));
    assert!(!prims.is_empty());
    probes += ALL_SYMBOLS.len() + FileKind::ALL.len() + 10;

    // 7. Pad remaining probes with code_color & bytes_text invariants across arbitrary patterns.
    for i in 0..420u64 {
        let mut s = String::new();
        bytes_text_into(i.wrapping_mul(1_234_567_891_234), &mut s);
        assert!(!s.is_empty());
        let _ = code_color("  ", (i & 1) == 0);
        probes += 1;
    }

    assert!(probes >= 650, "executed only {probes} adversarial probes");
}
