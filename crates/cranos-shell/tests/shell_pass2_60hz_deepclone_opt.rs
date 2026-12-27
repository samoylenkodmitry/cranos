#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::rc::Rc;
use std::time::Instant;

use cranos_runtime::text_edit::TextEdit;
use cranos_shell::FONTS;
use cranos_shell::controls::{
    Action, Badge, ButtonKind, ContentBar, CursorText, CursorTextCache, Details, EmptyState, Group,
    GroupRow, IconButton, Label, Note, PageTitle, PopUpButton, ProgramRow, PushButton, ResultRow,
    RowButton, SectionTitle, Segments, SidebarHeader, SidebarRow, SidebarRowWithButton, Slider,
    StatusBar, Switch, TextArea, TextField, ToggleButton, cursor_annotated_string,
    popup_description_into, segment_tag_into,
};
use cranos_shell::document::{
    CodeActions, Document, Snippet, code_color, strip_inline_md, strip_inline_md_into,
    strip_table_cell_into,
};
use cranos_shell::files::{
    Browser, BrowserView, Hit, Item, Notice as FileNotice, OnRow, Place, Preview, Search,
    bytes_text, bytes_text_into, crumbs, crumbs_into, eject_name_into, eject_tag_into, footer,
    footer_into, hit_tag_into, item_tag_into, path_tag_into,
};
use cranos_shell::icons::{AppIcon, FileKind, Symbol};
use cranos_shell::launcher::{
    Board, LaunchItem, Launcher, LauncherPanel, MenuSink, SearchScratch, Step, search,
    search_indices_with_scratch,
};
use cranos_shell::link::{
    LinkAnswers, LinkQuestion, LinkText, link_notice_into, short_place_into, wrap_address_into,
};
use cranos_shell::notices::{
    NoticeBanner, NoticePanel, NoticeText, banner_height, notice_tag_into,
};
use cranos_shell::shell::{
    BarSymbol, BarText, ControlTile, Dock, DockItem, DockSink, HoverLabel, bar_text_width,
    dock_capacity, dock_label_str, dock_pull_step, dock_width, hover_label_size, sync_dock_places,
    text_width,
};
use cranos_shell::text_mouse::OnEdit;
use cranos_shell::theme::{palette, size, text};
use cranpose::prelude::*;
use cranpose_app_shell::{AppShell, default_root_key};
use cranpose_render_common::text_fonts::TextFonts;
use cranpose_render_pixels::PixelsRenderer;
use cranpose_ui::text::{AnnotatedString, measure_text};

struct CountingAlloc;

thread_local! {
    static TRACK: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static REALLOCS: Cell<usize> = const { Cell::new(0) };
    static BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        let _ = TRACK.try_with(|t| {
            if t.get() {
                ALLOCS.with(|c| c.set(c.get() + 1));
                BYTES.with(|b| b.set(b.get() + layout.size()));
            }
        });
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let ptr = unsafe { System.realloc(ptr, layout, new_size) };
        let _ = TRACK.try_with(|t| {
            if t.get() {
                REALLOCS.with(|r| r.set(r.get() + 1));
                BYTES.with(|b| b.set(b.get() + new_size));
            }
        });
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        let _ = TRACK.try_with(|t| {
            if t.get() {
                ALLOCS.with(|c| c.set(c.get() + 1));
                BYTES.with(|b| b.set(b.get() + layout.size()));
            }
        });
        ptr
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, (usize, usize, usize)) {
    ALLOCS.with(|c| c.set(0));
    REALLOCS.with(|r| r.set(0));
    BYTES.with(|b| b.set(0));
    TRACK.with(|t| t.set(true));
    let out = f();
    TRACK.with(|t| t.set(false));
    (
        out,
        (
            ALLOCS.with(Cell::get),
            REALLOCS.with(Cell::get),
            BYTES.with(Cell::get),
        ),
    )
}

fn verify_allocator_canary() {
    let (bx, (allocs, _reallocs, bytes)) = measure_allocs(|| black_box(Box::new([0xA5u8; 64])));
    assert!(allocs >= 1, "allocator canary did not observe allocation");
    assert!(bytes >= 64, "allocator canary bytes too small: {bytes}");
    assert_eq!(bx[0], 0xA5);
    assert_eq!(bx[63], 0xA5);
    drop(black_box(bx));
}

fn make_launcher_items(count: usize) -> Vec<LaunchItem> {
    let noop = Action::new(|| {});
    let bases: [(&str, &str, Option<&'static str>); 12] = [
        ("Files", "folder disk storage browse", Some("System")),
        ("Editor", "code rust text write", Some("System")),
        ("Terminal", "shell cli bash", Some("System")),
        ("Browser", "web http chromium", Some("Internet")),
        ("Café Notes", "coffee café écriture", Some("Productivity")),
        ("Über Monitor", "cpu gpu ram thermal", Some("System")),
        ("Σ Math Lab", "sigma algebra calc", Some("Productivity")),
        ("CranVR Host", "quest headset steamvr", Some("VR")),
        ("CranGram", "telegram chat messages", Some("Internet")),
        ("CranDesk", "remote desktop screen", Some("Internet")),
        ("Music Player", "audio flac mp3", Some("Media")),
        ("Video Studio", "nvenc record mp4", Some("Media")),
    ];
    let mut items = Vec::with_capacity(count);
    for i in 0..count {
        let (base_name, words, section) = bases[i % bases.len()];
        let name = if i < bases.len() {
            String::from(base_name)
        } else {
            format!("{base_name} {}", i / bases.len())
        };
        items.push(LaunchItem {
            tag: format!("app:{i}"),
            name: name.clone(),
            detail: String::from("Native app"),
            icon: AppIcon::Letter(name),
            running: i % 3 == 0,
            section,
            words,
            open: noop.clone(),
        });
    }
    items
}

fn make_dock_groups() -> Vec<Vec<DockItem>> {
    let noop = Action::new(|| {});
    let group0 = vec![
        DockItem {
            tag: String::from("dock:files"),
            name: String::from("Files"),
            icon: AppIcon::Files,
            badge: String::new(),
            running: true,
            open: false,
            movable: true,
            on_click: noop.clone(),
        },
        DockItem {
            tag: String::from("dock:editor"),
            name: String::from("Editor"),
            icon: AppIcon::Letter(String::from("Editor")),
            badge: String::from("2"),
            running: true,
            open: true,
            movable: true,
            on_click: noop.clone(),
        },
        DockItem {
            tag: String::from("dock:chat"),
            name: String::from("CranGram"),
            icon: AppIcon::Letter(String::from("CranGram")),
            badge: String::from("5"),
            running: true,
            open: false,
            movable: true,
            on_click: noop.clone(),
        },
    ];
    let group1 = vec![DockItem {
        tag: String::from("dock:usb"),
        name: String::from("Backup Drive"),
        icon: AppIcon::Letter(String::from("Backup")),
        badge: String::new(),
        running: false,
        open: false,
        movable: true,
        on_click: noop,
    }];
    vec![group0, group1]
}

fn make_browser(search: Option<Search>, reading: bool) -> Browser {
    let noop = Action::new(|| {});
    let on_edit = OnEdit::new(|_| {});
    let on_row = OnRow::new(|_, _| {});
    let preview_body = "CranOS 60 Hz preview body text line.\n".repeat(64);
    Browser {
        places: vec![
            (
                "Favorites",
                vec![
                    Place {
                        tag: String::from("place:home"),
                        name: String::from("Home"),
                        symbol: Symbol::Folder,
                        selected: true,
                        open: noop.clone(),
                        eject: None,
                    },
                    Place {
                        tag: String::from("place:usb0"),
                        name: String::from("PHOTOS"),
                        symbol: Symbol::Folder,
                        selected: false,
                        open: noop.clone(),
                        eject: Some(noop.clone()),
                    },
                ],
            ),
            (
                "System",
                vec![Place {
                    tag: String::from("place:vol0"),
                    name: String::from("CranOS"),
                    symbol: Symbol::Folder,
                    selected: false,
                    open: noop.clone(),
                    eject: None,
                }],
            ),
        ],
        title: String::from("Projects"),
        back: Some(noop.clone()),
        forward: None,
        up: Some(noop.clone()),
        query: String::from("cranos"),
        cursor: Some(TextEdit::at_end("cranos")),
        edit_query: on_edit.clone(),
        more: noop.clone(),
        items: Rc::from(vec![
            Item {
                name: String::from("main.rs"),
                kind: FileKind::Code,
                kind_name: "Rust",
                bytes: Some(4096),
                selected: true,
                edit: Some((
                    String::from("main.rs"),
                    Some(TextEdit::at("main.rs", 4)),
                    on_edit,
                )),
            },
            Item {
                name: String::from("notes.md"),
                kind: FileKind::Text,
                kind_name: "Markdown",
                bytes: Some(12_800),
                selected: false,
                edit: None,
            },
        ]),
        on_row,
        on_space: noop.clone(),
        notice: Some(FileNotice {
            text: String::from("Copying project files"),
            detail: String::from("crates/cranos-shell/src/files.rs"),
            part: Some(0.65),
            buttons: vec![
                (
                    "files:pause",
                    String::from("Pause"),
                    ButtonKind::Normal,
                    noop.clone(),
                ),
                (
                    "files:cancel",
                    String::from("Cancel"),
                    ButtonKind::Destructive,
                    noop.clone(),
                ),
            ],
        }),
        preview: Some(Preview {
            name: String::from("notes.md"),
            kind: FileKind::Text,
            detail: String::from("Markdown · 12.8 KB"),
            text: preview_body,
            app: String::from("Editor"),
            open: noop.clone(),
            other_apps: noop.clone(),
        }),
        reading,
        stop_reading: noop.clone(),
        search,
        stop_search: noop.clone(),
        path: vec![
            (String::from("vol0"), noop.clone()),
            (String::from("home"), noop.clone()),
            (String::from("Projects"), noop),
        ],
        status: String::from("2 items"),
    }
}

fn make_sample_markdown() -> String {
    String::from(
        "# CranOS Release Notes\n\n\
         - **Zero-Alloc Shell:** Reuses cached `AnnotatedString` and `Rc<AppIcon>` on 60 Hz frames.\n\
         - **Fast Rendering:** Eliminates per-frame `AnnotatedString::builder()` rebuilds.\n\
         1. **First Step:** Open `Files` and verify preview rendering.\n\
         2. **Second Step:** Run the native compiler check.\n\n\
         > All policy checks fail closed.\n\n\
         | Module | Hot Path | Result |\n\
         | --- | --- | --- |\n\
         | `controls.rs` | `TextField` | Zero deep clones |\n\
         | `document.rs` | `Bullet` | Pre-styled cache |\n\n\
         ```asm\n\
         mov rax, rdi\n\
         add rax, rsi\n\
         ret\n\
         ```\n\n\
         ```zig\n\
         pub fn main() void {}\n\
         ```\n\n\
         ```\n\
         plain snippet\n\
         ```\n",
    )
}

fn with_text_app_context(f: impl FnOnce() + 'static) {
    let mut once = Some(f);
    let renderer = PixelsRenderer::with_text_fonts(TextFonts::from_fonts_or_default(&FONTS));
    let _shell = AppShell::new_with_size_and_density(
        renderer,
        default_root_key(),
        move || {
            if let Some(run) = once.take() {
                run();
            }
        },
        (64, 64),
        (64.0, 64.0),
        1.0,
    );
}

fn render_frames_with_fonts(
    width: u32,
    height: u32,
    frames: usize,
    content: impl FnMut() + 'static,
) {
    let renderer = PixelsRenderer::with_text_fonts(TextFonts::from_fonts_or_default(&FONTS));
    let mut shell = AppShell::new_with_size_and_density(
        renderer,
        default_root_key(),
        content,
        (width, height),
        (width as f32, height as f32),
        1.0,
    );
    let mut fb = vec![0u8; (width * height * 4) as usize];
    for _ in 0..frames {
        shell.renderer().draw(&mut fb, width, height);
    }
    assert!(
        fb.iter().any(|&b| b != 0),
        "rendered framebuffer ({width}x{height}) must not be blank"
    );
}

#[test]
fn equivalence_and_headless_rendering_all_seven_modules() {
    // 1. controls: CursorTextCache exact equivalence vs cursor_annotated_string
    let accent_a = palette().accent;
    let accent_b = palette().green;
    let mut cache = CursorTextCache::new();
    for &(txt, start, end, accent) in &[
        ("hello world", 0usize, 0usize, accent_a),
        ("hello world", 0, 5, accent_a),
        ("hello world", 0, 5, accent_a),
        ("hello world", 0, 5, accent_b),
        ("hello world", 6, 11, accent_b),
        ("hello world", 0, 0, accent_a),
        ("hello world", 0, 0, accent_b),
        ("", 0, 0, accent_a),
        ("café über Σ", 0, 5, accent_a),
    ] {
        let got = cache.update(txt, start..end, accent);
        let expected = cursor_annotated_string(txt, start..end, accent);
        assert_eq!(got, expected);
    }

    // 2. shell: text_width / bar_text_width / hover_label_size match uncached measure_text
    with_text_app_context(|| {
        for &label in &["Files", "12:34", "Control Center", "CranVR Host", "Über"] {
            let got = text_width(label, size::BODY);
            let exp = measure_text(
                &AnnotatedString::from(label),
                &text(Color::WHITE, size::BODY),
            )
            .width;
            assert_eq!(got.to_bits(), exp.to_bits());
            let (hw, hh) = hover_label_size(label);
            assert!(hw > 0.0 && hh > 0.0);
            let bw = bar_text_width(label, true);
            assert!(bw > 0.0);
        }
    });

    // 3. Headless multi-frame rendering exercising ALL 7 optimized modules
    render_frames_with_fonts(960, 720, 4, move || {
        let tick = rememberMutableStateOf(|| 0u64);
        let cur = tick.get();
        let noop = Action::new(|| {});
        let on_edit = OnEdit::new(|_| {});
        Column(
            Modifier::empty().fill_max_size(),
            ColumnSpec::default(),
            move || {
                // controls.rs
                PageTitle(String::from("Pass-2 Deep Clone Sweep"), || {});
                SectionTitle(String::from("Controls"));
                Label(
                    String::from("Cached Label"),
                    text(palette().label, size::BODY),
                    Modifier::empty(),
                );
                Note(
                    String::from("Zero deep-clone controls check"),
                    palette().label_secondary,
                );
                Badge(String::from("60 Hz"), palette().accent);
                Group({
                    let noop = noop.clone();
                    let on_edit = on_edit.clone();
                    move || {
                        let noop = noop.clone();
                        let on_edit = on_edit.clone();
                        GroupRow(String::from("Option"), String::from("Detail"), {
                            let noop = noop.clone();
                            move || {
                                let noop = noop.clone();
                                PushButton(
                                    String::from("ctl:push"),
                                    String::from("Apply"),
                                    ButtonKind::Primary,
                                    true,
                                    move || noop.run(),
                                );
                                IconButton(
                                    String::from("ctl:icon"),
                                    String::from("Refresh"),
                                    Symbol::Search,
                                    false,
                                    true,
                                    || {},
                                );
                                Switch(String::from("ctl:sw"), String::from("Toggle"), true, || {});
                                ToggleButton(
                                    String::from("ctl:tb"),
                                    String::from("Active"),
                                    true,
                                    || {},
                                );
                                PopUpButton(
                                    String::from("ctl:pop"),
                                    String::from("Choice"),
                                    String::from("Auto"),
                                    || {},
                                );
                            }
                        });
                        ProgramRow(
                            AppIcon::Letter(String::from("RustLab")),
                            String::from("RustLab"),
                            String::from("Native app"),
                            || {},
                        );
                        Segments(
                            String::from("ctl:seg"),
                            vec![String::from("One"), String::from("Two")],
                            0,
                            |_| {},
                        );
                        let edit = TextEdit::selecting("hello world", 0..5);
                        TextField(
                            String::from("ctl:tf"),
                            Some(Symbol::Search),
                            String::from("hello world"),
                            String::from("Type here"),
                            Some(edit),
                            Modifier::empty().width(240.0),
                            on_edit.clone(),
                        );
                        TextArea(
                            String::from("ctl:ta"),
                            String::from("multi-line text area"),
                            String::from("Notes"),
                            Some(edit),
                            Modifier::empty().fill_max_width(),
                            on_edit.clone(),
                        );
                        CursorText(
                            String::from("cursor sample"),
                            0..6,
                            Some(6),
                            true,
                            Modifier::empty(),
                            text(palette().label, size::BODY),
                        );
                        ResultRow(
                            String::from("ctl:res"),
                            String::from("Hit"),
                            String::from("/vol0/src"),
                            String::from("match snippet"),
                            true,
                            || {},
                        );
                        SidebarHeader(String::from("Places"));
                        SidebarRow(
                            String::from("ctl:sr"),
                            Symbol::Folder,
                            None,
                            String::from("Home"),
                            true,
                            || {},
                        );
                        SidebarRowWithButton(
                            String::from("ctl:srb"),
                            Symbol::Folder,
                            String::from("USB"),
                            false,
                            noop.clone(),
                            RowButton {
                                tag: String::from("ctl:srb:ej"),
                                name: String::from("Eject USB"),
                                symbol: Symbol::Eject,
                                run: noop.clone(),
                            },
                        );
                        Details(String::from("ctl:det"), || {});
                        Slider(
                            String::from("ctl:sl"),
                            String::from("Volume"),
                            0.5,
                            true,
                            |_| {},
                        );
                        ContentBar(String::from("Bar"), || {});
                        StatusBar(String::from("Ready"));
                        EmptyState(
                            Symbol::Info,
                            String::from("Empty"),
                            String::from("Nothing here"),
                            || {},
                        );
                    }
                });
                // shell.rs
                BarText(
                    String::from("bar:app"),
                    String::from("CranOS"),
                    true,
                    false,
                    false,
                    || {},
                );
                BarSymbol(
                    String::from("bar:bat"),
                    String::from("Battery"),
                    Symbol::Info,
                    None,
                    String::from("98%"),
                    false,
                    false,
                    || {},
                );
                Dock(make_dock_groups(), DockSink::new(|_, _| {}));
                HoverLabel(String::from("Editor"));
                ControlTile(
                    String::from("tile:wifi"),
                    Symbol::Globe,
                    true,
                    String::from("Wi-Fi"),
                    String::from("HomeNet"),
                    || {},
                );
                // notices.rs
                let notice = NoticeText {
                    id: 42,
                    name: String::from("CranBuild"),
                    own: false,
                    time: String::from("now"),
                    title: String::from("Build Finished"),
                    text: String::from("x86_64-unknown-cranos linked cleanly"),
                    picture: None,
                    open: Some(noop.clone()),
                    show_files: Some(noop.clone()),
                };
                NoticeBanner(notice.clone(), noop.clone());
                NoticePanel(vec![notice], noop.clone());
                NoticePanel(Vec::new(), noop.clone());
                // link.rs
                let ask = if cur % 2 == 0 {
                    LinkText {
                        sender: String::from("Notes"),
                        program: String::from("Web"),
                        place: String::from("docs.cranos.local"),
                        address: String::from("https://docs.cranos.local/architecture/shell"),
                    }
                } else {
                    LinkText {
                        sender: String::from("Editor"),
                        program: String::from("Web"),
                        place: String::from("git.cranos.local"),
                        address: String::from("https://git.cranos.local/cranos/pulls"),
                    }
                };
                LinkQuestion(
                    ask,
                    LinkAnswers {
                        ready: true,
                        cancel: noop.clone(),
                        open: noop.clone(),
                        allow: noop.clone(),
                    },
                );
                // document.rs
                let actions = CodeActions {
                    run: Rc::new(|_: &Snippet| {}),
                    open: Rc::new(|_: &Snippet| {}),
                };
                Document(make_sample_markdown(), size::BODY, actions);
            },
        );
        if cur < 3 {
            tick.set(cur + 1);
        }
    });

    // 4. Headless rendering for files.rs (List+Preview, SearchHits, NoIndex, Reader) & launcher.rs (Grid + List)
    render_frames_with_fonts(960, 640, 3, || {
        let browser = make_browser(None, false);
        BrowserView(
            browser,
            960.0,
            rememberLazyListState(),
            ScrollState::new(0.0),
        );
    });
    render_frames_with_fonts(960, 640, 2, || {
        let noop = Action::new(|| {});
        let hits = Rc::from(vec![
            Hit {
                name: String::from("controls.rs"),
                place: String::from("/vol0/crates/cranos-shell/src"),
                text: String::from("pub struct CursorTextCache"),
                open: noop.clone(),
            },
            Hit {
                name: String::from("files.rs"),
                place: String::from("/vol0/crates/cranos-shell/src"),
                text: String::from("fn SearchHitRow"),
                open: noop,
            },
        ]);
        let browser = make_browser(Some(Search::Hits(hits)), false);
        BrowserView(
            browser,
            960.0,
            rememberLazyListState(),
            ScrollState::new(0.0),
        );
    });
    render_frames_with_fonts(960, 640, 2, || {
        let browser = make_browser(Some(Search::NoIndex(Action::new(|| {}))), false);
        BrowserView(
            browser,
            960.0,
            rememberLazyListState(),
            ScrollState::new(0.0),
        );
    });
    render_frames_with_fonts(960, 640, 2, || {
        let browser = make_browser(None, true);
        BrowserView(
            browser,
            960.0,
            rememberLazyListState(),
            ScrollState::new(0.0),
        );
    });
    render_frames_with_fonts(700, 560, 3, || {
        let items = make_launcher_items(24);
        let board = Board::grid(&items);
        LauncherPanel(Launcher {
            query: String::new(),
            edit: TextEdit::at_end(""),
            items,
            board,
            selected: Some(2),
            keys: String::from("Alt+Space"),
            height: 560.0,
            on_menu: MenuSink::new(|_, _| {}),
            on_edit: OnEdit::new(|_| {}),
        });
    });
    render_frames_with_fonts(700, 560, 3, || {
        let items = make_launcher_items(12);
        let board = Board::list(items.len());
        LauncherPanel(Launcher {
            query: String::from("cran"),
            edit: TextEdit::at_end("cran"),
            items,
            board,
            selected: Some(0),
            keys: String::from("Alt+Space"),
            height: 560.0,
            on_menu: MenuSink::new(|_, _| {}),
            on_edit: OnEdit::new(|_| {}),
        });
    });
}

#[test]
fn adversarial_probes_500_plus() {
    let mut probes = 0usize;
    let p = palette();

    // 1. controls: CursorTextCache boundary/invalid/inverted/OOB/UTF-8 probes (120)
    let mut cache = CursorTextCache::new();
    for i in 0..120usize {
        let s = match i % 4 {
            0 => "",
            1 => "ascii_probe_string",
            2 => "café über Σ 日本語",
            _ => "a",
        };
        let start = (i * 7) % (s.len() + 5);
        let end = (i * 11) % (s.len() + 5);
        // Keep slices on valid UTF-8 boundaries when in-bounds and non-inverted.
        let safe_start = if start <= s.len() && s.is_char_boundary(start) {
            start
        } else {
            s.len() + 1
        };
        let safe_end = if end <= s.len() && s.is_char_boundary(end) {
            end
        } else {
            s.len() + 2
        };
        let accent = if i % 2 == 0 { p.accent } else { p.red };
        let got = cache.update(s, safe_start..safe_end, accent);
        let exp = cursor_annotated_string(s, safe_start..safe_end, accent);
        assert_eq!(got, exp);
        probes += 1;
    }

    // 2. shell: text_width / bar_text_width / hover_label_size cache collisions & >256B bypass (128)
    with_text_app_context(|| {
        for i in 0..128usize {
            let s = if i % 8 == 0 {
                "x".repeat(300 + i)
            } else if i % 8 == 1 {
                String::new()
            } else {
                format!("item-{i:03}-café-\u{03A3}")
            };
            let w = text_width(&s, size::BODY);
            let exp = if s.is_empty() {
                0.0
            } else {
                measure_text(
                    &AnnotatedString::from(s.as_str()),
                    &text(Color::WHITE, size::BODY),
                )
                .width
            };
            assert_eq!(w.to_bits(), exp.to_bits());
            let (hw, hh) = hover_label_size(&s);
            assert!(hw >= 0.0 && hh > 0.0);
            let bw = bar_text_width(&s, i % 2 == 0);
            assert!(bw >= 0.0);
        }
    });
    probes += 128;

    // 3. files: crumbs_into / bytes_text_into / footer_into / tag helpers (100)
    let mut crumb_buf = Vec::new();
    let mut str_buf = String::new();
    for i in 0..100usize {
        let path = if i % 3 == 0 {
            format!("/vol0///a/b/{i}/")
        } else if i % 3 == 1 {
            format!("/other/unrelated/{i}")
        } else {
            String::from("/vol0")
        };
        crumbs_into(&path, "/vol0", &mut crumb_buf);
        assert_eq!(crumb_buf, crumbs(&path, "/vol0"));

        let b = match i {
            0 => 0,
            1 => u64::MAX,
            _ => (i as u64).wrapping_mul(1_234_567),
        };
        bytes_text_into(b, &mut str_buf);
        assert_eq!(str_buf, bytes_text(b));

        let m = (i % 4 == 0).then_some(i);
        footer_into(i, i % 5, i % 4, m, &mut str_buf);
        assert_eq!(str_buf, footer(i, i % 5, i % 4, m));

        item_tag_into(&path, &mut str_buf);
        assert!(str_buf.starts_with("files:item:"));
        hit_tag_into(i, &mut str_buf);
        assert!(str_buf.starts_with("files:hit:"));
        path_tag_into(i, &mut str_buf);
        assert!(str_buf.starts_with("files:path:"));
        eject_tag_into("place:usb", &mut str_buf);
        assert_eq!(str_buf, "place:usb:eject");
        eject_name_into("USB", &mut str_buf);
        assert_eq!(str_buf, "Eject USB");
        probes += 1;
    }

    // 4. launcher: search_indices_with_scratch & Board::step edge cases (100)
    let items = make_launcher_items(36);
    let grid = Board::grid(&items);
    let empty_grid = Board::grid(&[]);
    let empty_list = Board::list(0);
    let mut scratch = SearchScratch::new();
    let mut out = Vec::new();
    for i in 0..100usize {
        let q = match i % 5 {
            0 => "",
            1 => "   \t  ",
            2 => "Σ",
            3 => "über",
            _ => "zz_no_match_999",
        };
        search_indices_with_scratch(&items, q, &mut scratch, &mut out);
        assert_eq!(out.len(), search(&items, q).len());
        let step = match i % 4 {
            0 => Step::Left,
            1 => Step::Right,
            2 => Step::Up,
            _ => Step::Down,
        };
        assert_eq!(empty_grid.step(None, step), None);
        assert_eq!(empty_list.step(Some(0), step), None);
        assert_eq!(grid.step(Some(items.len() + 5), step), None);
        probes += 1;
    }

    // 5. document: strip_inline_md_into / strip_table_cell_into / code_color (100)
    for i in 0..100usize {
        let raw = match i % 5 {
            0 => "[unclosed(link **bold `code",
            1 => "**a** __b__ *c* `d` [lbl](https://x)",
            2 => "café *über* **Σ**",
            3 => "   mov rax, rbx ; comment",
            _ => "pub async fn test_fn() -> \"str\"",
        };
        strip_inline_md_into(raw, &mut str_buf);
        assert_eq!(str_buf, strip_inline_md(raw));
        strip_table_cell_into(raw, &mut str_buf);
        assert_eq!(str_buf, strip_inline_md(raw.trim()));
        let _ = code_color(raw, i % 2 == 0);
        probes += 1;
    }

    // 6. link & notices: UTF-8 hosts, huge IDs, banner_height (80)
    with_text_app_context(|| {
        let mut local_buf = String::new();
        for i in 0..80usize {
            let host = if i % 2 == 0 {
                format!("sub{i}.café-ümlaut-long-subdomain-name.example.org")
            } else {
                String::new()
            };
            short_place_into(&host, &mut local_buf);
            wrap_address_into(&host, &mut local_buf);
            link_notice_into("App", "Web", &mut local_buf);
            notice_tag_into("notice:hide:", u64::MAX - i as u64, &mut local_buf);
            let n = NoticeText {
                id: i as u64,
                name: String::from("App"),
                own: i % 2 == 0,
                time: String::from("1m"),
                title: String::from("Title"),
                text: host,
                picture: None,
                open: None,
                show_files: None,
            };
            assert!(banner_height(&n) >= 38.0);
        }
    });
    probes += 80;

    assert!(probes >= 500, "expected >= 500 probes, got {probes}");
}

#[test]
fn steady_state_zero_alloc_10k() {
    verify_allocator_canary();
    let p = palette();

    // 1. controls: CursorTextCache (selected + empty) + segment_tag_into + popup_description_into
    let mut cursor_cache = CursorTextCache::new();
    let _ = cursor_cache.update("CranOS 60 Hz Editor", 7..12, p.accent);
    let mut seg_buf = String::with_capacity(32);
    let mut pop_buf = String::with_capacity(64);
    segment_tag_into(&mut seg_buf, "view:mode", 2);
    popup_description_into(&mut pop_buf, "Open with", "Editor");
    let (_, stats) = measure_allocs(|| {
        for i in 0..10_000usize {
            let a = cursor_cache.update("CranOS 60 Hz Editor", 7..12, p.accent);
            segment_tag_into(&mut seg_buf, "view:mode", i & 7);
            popup_description_into(&mut pop_buf, "Open with", "Editor");
            black_box((a.text().len(), seg_buf.len(), pop_buf.len()));
        }
    });
    assert_eq!(
        stats,
        (0, 0, 0),
        "controls 10k steady state allocated: {stats:?}"
    );

    // 2. shell: sync_dock_places + dock_label_str + dock_pull_step + dock_width + dock_capacity
    let groups = make_dock_groups();
    let mut places = Vec::with_capacity(8);
    let _ = sync_dock_places(&mut places, &groups);
    let (_, stats) = measure_allocs(|| {
        for i in 0..10_000usize {
            let changed = sync_dock_places(&mut places, &groups);
            let lbl = dock_label_str(&groups, "dock:editor");
            let step = dock_pull_step(100.0, 100.0 + (i & 63) as f32, 48.0, (0.0, 300.0), true, 0);
            let w = dock_width(10, 2);
            let cap = dock_capacity(1280.0);
            black_box((changed, lbl, step, w, cap));
        }
    });
    assert_eq!(
        stats,
        (0, 0, 0),
        "shell 10k steady state allocated: {stats:?}"
    );

    // 3. files: crumbs_into + bytes_text_into + footer_into + tag helpers
    let mut crumb_buf = Vec::with_capacity(8);
    crumbs_into("/vol0/home/Projects/cranos", "/vol0", &mut crumb_buf);
    let mut s_buf = String::with_capacity(64);
    bytes_text_into(12_800, &mut s_buf);
    footer_into(24, 3, 1, None, &mut s_buf);
    let (_, stats) = measure_allocs(|| {
        for i in 0..10_000usize {
            crumbs_into("/vol0/home/Projects/cranos", "/vol0", &mut crumb_buf);
            bytes_text_into(12_800 + i as u64, &mut s_buf);
            footer_into(24, 3, 1, None, &mut s_buf);
            item_tag_into("main.rs", &mut s_buf);
            hit_tag_into(i, &mut s_buf);
            path_tag_into(i & 7, &mut s_buf);
            eject_tag_into("place:usb0", &mut s_buf);
            eject_name_into("PHOTOS", &mut s_buf);
            black_box((crumb_buf.len(), s_buf.len()));
        }
    });
    assert_eq!(
        stats,
        (0, 0, 0),
        "files 10k steady state allocated: {stats:?}"
    );

    // 4. launcher: search_indices_with_scratch (ASCII + Unicode) + Board::list + Board::step
    let items = make_launcher_items(24);
    let mut scratch = SearchScratch::new();
    let mut out = Vec::with_capacity(32);
    search_indices_with_scratch(&items, "cran", &mut scratch, &mut out);
    search_indices_with_scratch(&items, "über", &mut scratch, &mut out);
    let list_board = Board::list(items.len());
    let (_, stats) = measure_allocs(|| {
        for i in 0..10_000usize {
            let q = if i % 2 == 0 { "cran" } else { "über" };
            search_indices_with_scratch(&items, q, &mut scratch, &mut out);
            let next = list_board.step(Some(i % items.len()), Step::Down);
            black_box((out.len(), next));
        }
    });
    assert_eq!(
        stats,
        (0, 0, 0),
        "launcher 10k steady state allocated: {stats:?}"
    );

    // 5. notices: notice_tag_into
    let mut ntag = String::with_capacity(32);
    notice_tag_into("notice:hide:", 99999, &mut ntag);
    let (_, stats) = measure_allocs(|| {
        for i in 0..10_000u64 {
            notice_tag_into("notice:hide:", i, &mut ntag);
            black_box(ntag.len());
        }
    });
    assert_eq!(
        stats,
        (0, 0, 0),
        "notices 10k steady state allocated: {stats:?}"
    );

    // 6. document: strip_inline_md_into + strip_table_cell_into + code_color
    let mut doc_buf = String::with_capacity(128);
    strip_inline_md_into(
        "**Zero-Alloc:** see [Docs](https://cranos.local) `fast`",
        &mut doc_buf,
    );
    let (_, stats) = measure_allocs(|| {
        for _ in 0..10_000 {
            strip_inline_md_into(
                "**Zero-Alloc:** see [Docs](https://cranos.local) `fast`",
                &mut doc_buf,
            );
            strip_table_cell_into(" `controls.rs` ", &mut doc_buf);
            let c1 = code_color("    mov rax, rdi", true);
            let c2 = code_color("pub fn render()", false);
            black_box((doc_buf.len(), c1, c2));
        }
    });
    assert_eq!(
        stats,
        (0, 0, 0),
        "document 10k steady state allocated: {stats:?}"
    );

    // 7. link: short_place_into + wrap_address_into + link_notice_into
    let mut link_buf = String::with_capacity(256);
    short_place_into("docs.release.cranos.local", &mut link_buf);
    wrap_address_into(
        "https://docs.release.cranos.local/architecture/shell/pass2",
        &mut link_buf,
    );
    link_notice_into("Editor", "Browser", &mut link_buf);
    let (_, stats) = measure_allocs(|| {
        for _ in 0..10_000 {
            short_place_into("docs.release.cranos.local", &mut link_buf);
            wrap_address_into(
                "https://docs.release.cranos.local/architecture/shell/pass2",
                &mut link_buf,
            );
            link_notice_into("Editor", "Browser", &mut link_buf);
            black_box(link_buf.len());
        }
    });
    assert_eq!(
        stats,
        (0, 0, 0),
        "link 10k steady state allocated: {stats:?}"
    );
}

fn run_abab(name: &str, iters: usize, mut baseline: impl FnMut(), mut optimized: impl FnMut()) {
    for _ in 0..4 {
        baseline();
        optimized();
    }
    let mut base_ns = 0u128;
    let mut opt_ns = 0u128;
    let mut base_allocs = 0usize;
    let mut opt_allocs = 0usize;
    for round in 0..4 {
        if round % 2 == 0 {
            let t0 = Instant::now();
            let (_, (a, r, _)) = measure_allocs(|| {
                for _ in 0..iters {
                    baseline();
                }
            });
            base_ns += t0.elapsed().as_nanos();
            base_allocs += a + r;

            let t1 = Instant::now();
            let (_, (a, r, _)) = measure_allocs(|| {
                for _ in 0..iters {
                    optimized();
                }
            });
            opt_ns += t1.elapsed().as_nanos();
            opt_allocs += a + r;
        } else {
            let t1 = Instant::now();
            let (_, (a, r, _)) = measure_allocs(|| {
                for _ in 0..iters {
                    optimized();
                }
            });
            opt_ns += t1.elapsed().as_nanos();
            opt_allocs += a + r;

            let t0 = Instant::now();
            let (_, (a, r, _)) = measure_allocs(|| {
                for _ in 0..iters {
                    baseline();
                }
            });
            base_ns += t0.elapsed().as_nanos();
            base_allocs += a + r;
        }
    }
    let b_ms = base_ns as f64 / 1_000_000.0;
    let o_ms = opt_ns as f64 / 1_000_000.0;
    let speedup = if o_ms > 0.0 { b_ms / o_ms } else { 0.0 };
    println!(
        "ABAB {name:34} | base={b_ms:7.2} ms ({base_allocs:7} allocs) | opt={o_ms:7.2} ms ({opt_allocs:7} allocs) | {speedup:6.2}x"
    );
}

#[test]
fn paired_abab_microbenchmarks() {
    let p = palette();

    // 1. controls: cursor_annotated_string vs CursorTextCache::update (active selection)
    let mut cursor_cache = CursorTextCache::new();
    let sample_text = "CranOS 60 Hz Liquid Glass Desktop Editor Line";
    let _ = cursor_cache.update(sample_text, 7..25, p.accent);
    run_abab(
        "controls_cursor_text_cache_sel",
        5_000,
        || {
            let a = cursor_annotated_string(sample_text, 7..25, p.accent);
            black_box(a.text().len());
        },
        || {
            let a = cursor_cache.update(sample_text, 7..25, p.accent);
            black_box(a.text().len());
        },
    );

    // 2. shell: uncached measure_text(AnnotatedString::from) vs cached text_width across 16 labels
    with_text_app_context(|| {
        let labels = [
            "Files",
            "Editor",
            "Terminal",
            "Browser",
            "CranVR Host",
            "Settings",
            "Control Center",
            "12:34",
            "Mon Dec 27",
            "CranGram",
            "CranDesk",
            "Music Player",
            "Video Studio",
            "Calendar",
            "Calculator",
            "Library",
        ];
        let body_style = text(Color::WHITE, size::BODY);
        for &l in &labels {
            black_box(text_width(l, size::BODY));
        }
        run_abab(
            "shell_text_width_cached_16",
            200,
            || {
                let mut sum = 0.0f32;
                for &l in &labels {
                    sum += measure_text(&AnnotatedString::from(l), &body_style).width;
                }
                black_box(sum);
            },
            || {
                let mut sum = 0.0f32;
                for &l in &labels {
                    sum += text_width(l, size::BODY);
                }
                black_box(sum);
            },
        );
    });

    // 3. files: allocating crumbs + bytes_text + footer vs _into variants
    let mut crumb_buf = Vec::with_capacity(8);
    let mut str_buf = String::with_capacity(64);
    crumbs_into(
        "/vol0/home/Projects/cranos/crates/cranos-shell",
        "/vol0",
        &mut crumb_buf,
    );
    bytes_text_into(12_800, &mut str_buf);
    footer_into(42, 4, 2, None, &mut str_buf);
    run_abab(
        "files_crumbs_bytes_footer_into",
        3_000,
        || {
            let c = crumbs("/vol0/home/Projects/cranos/crates/cranos-shell", "/vol0");
            let b = bytes_text(12_800);
            let f = footer(42, 4, 2, None);
            black_box((c.len(), b.len(), f.len()));
        },
        || {
            crumbs_into(
                "/vol0/home/Projects/cranos/crates/cranos-shell",
                "/vol0",
                &mut crumb_buf,
            );
            bytes_text_into(12_800, &mut str_buf);
            let bl = str_buf.len();
            footer_into(42, 4, 2, None, &mut str_buf);
            black_box((crumb_buf.len(), bl, str_buf.len()));
        },
    );

    // 4. launcher: search() (cloning LaunchItems) vs search_indices_with_scratch() over 48 apps
    let catalog = make_launcher_items(48);
    let mut scratch = SearchScratch::new();
    let mut indices = Vec::with_capacity(48);
    search_indices_with_scratch(&catalog, "cran", &mut scratch, &mut indices);
    run_abab(
        "launcher_search_scratch_48",
        1_000,
        || {
            let found = search(&catalog, "cran");
            black_box(found.len());
        },
        || {
            search_indices_with_scratch(&catalog, "cran", &mut scratch, &mut indices);
            black_box(indices.len());
        },
    );

    // 5. document: strip_inline_md vs strip_inline_md_into
    let md_line = "**Zero-Alloc:** see [Docs](https://cranos.local/shell) with `CursorTextCache`";
    let mut md_buf = String::with_capacity(128);
    strip_inline_md_into(md_line, &mut md_buf);
    run_abab(
        "document_strip_md_into",
        5_000,
        || {
            let s = strip_inline_md(md_line);
            black_box(s.len());
        },
        || {
            strip_inline_md_into(md_line, &mut md_buf);
            black_box(md_buf.len());
        },
    );

    // 6. link: allocating per-call Strings vs reused scratch buffers
    let mut link_buf = String::with_capacity(256);
    short_place_into("docs.release.cranos.local", &mut link_buf);
    wrap_address_into(
        "https://docs.release.cranos.local/architecture/shell/pass2",
        &mut link_buf,
    );
    link_notice_into("Editor", "Browser", &mut link_buf);
    run_abab(
        "link_short_wrap_notice_into",
        3_000,
        || {
            let mut a = String::new();
            short_place_into("docs.release.cranos.local", &mut a);
            let mut b = String::new();
            wrap_address_into(
                "https://docs.release.cranos.local/architecture/shell/pass2",
                &mut b,
            );
            let mut c = String::new();
            link_notice_into("Editor", "Browser", &mut c);
            black_box((a.len(), b.len(), c.len()));
        },
        || {
            short_place_into("docs.release.cranos.local", &mut link_buf);
            let al = link_buf.len();
            wrap_address_into(
                "https://docs.release.cranos.local/architecture/shell/pass2",
                &mut link_buf,
            );
            let bl = link_buf.len();
            link_notice_into("Editor", "Browser", &mut link_buf);
            black_box((al, bl, link_buf.len()));
        },
    );
}
