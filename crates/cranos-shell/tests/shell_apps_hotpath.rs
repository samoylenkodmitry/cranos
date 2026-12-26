// Differential parity, live UI semantic smoke tests, and thread-isolated zero-allocation
// steady-state proofs for CranOS shell UI modules (`files`, `launcher`, `notices`, `document`,
// `text_page`, `menu`).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ops::Range;
use std::rc::Rc;

use cranos_runtime::text_edit::TextEdit;
use cranos_shell::FONTS;
use cranos_shell::controls::{Action, ButtonKind};
use cranos_shell::document::{
    CodeActions, Document, code_color, strip_inline_md, strip_inline_md_into,
};
use cranos_shell::files::{
    Browser, BrowserView, Hit, Item, Notice, OnRow, Place, Preview, Search, bytes_text,
    bytes_text_into, crumbs, crumbs_into, footer, footer_into,
};
use cranos_shell::icons::{AppIcon, FileKind, Symbol};
use cranos_shell::launcher::{
    Board, LaunchItem, Launcher, LauncherPanel, MenuSink, Step, search, search_indices_into,
};
use cranos_shell::menu::{
    Command, Menu, MenuItem, menu_height, menu_width, split_lines_count, split_lines_into,
};
use cranos_shell::notices::{NoticeBanner, NoticePanel, NoticeText, banner_height};
use cranos_shell::text_mouse::OnEdit;
use cranos_shell::text_page::{TextPage, line_ranges_into};
use cranos_shell::theme::{Appearance, DesktopLook, palette, set_look};
use cranpose::prelude::*;
use cranpose_app_shell::placed_semantics::placed_semantics_from_shell;
use cranpose_app_shell::{AppShell, default_root_key};
use cranpose_render_common::text_fonts::TextFonts;
use cranpose_render_pixels::PixelsRenderer;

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
                THREAD_ALLOCS.with(|c| c.set(c.get() + 1));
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
                THREAD_ALLOCS.with(|c| c.set(c.get() + 1));
            }
        });
        // SAFETY: Forwarded verbatim to system allocator.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        COUNTING_ACTIVE.with(|active| {
            if active.get() {
                THREAD_ALLOCS.with(|c| c.set(c.get() + 1));
            }
        });
        // SAFETY: Forwarded verbatim to system allocator.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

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

fn ref_crumbs(path: &str, root: &str) -> Vec<(String, String)> {
    let mut out = vec![(String::new(), String::from(root))];
    let mut full = String::from(root.trim_end_matches('/'));
    for name in path
        .strip_prefix(root.trim_end_matches('/'))
        .unwrap_or("")
        .split('/')
        .filter(|n| !n.is_empty())
    {
        full.push('/');
        full.push_str(name);
        out.push((name.into(), full.clone()));
    }
    out
}

fn ref_bytes_text(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["bytes", "KB", "MB", "GB", "TB"];
    let (mut value, mut unit) = (bytes, 0);
    let mut tenths = 0;
    while value >= 1000 && unit + 1 < UNITS.len() {
        let next = (value * 10 + 500) / 1000;
        (value, tenths) = (next / 10, next % 10);
        unit += 1;
    }
    if unit < 2 || value >= 100 || tenths == 0 {
        format!("{value} {}", UNITS[unit])
    } else {
        format!("{value}.{tenths} {}", UNITS[unit])
    }
}

fn ref_footer(rows: usize, hidden: usize, selected: usize, matches: Option<usize>) -> String {
    let counted = |number: usize, one: &str, many: &str| {
        format!("{number} {}", if number == 1 { one } else { many })
    };
    if let Some(matches) = matches {
        return counted(matches, "match", "matches");
    }
    let rows = counted(rows, "item", "items");
    match (selected, hidden) {
        (2.., _) => format!("{selected} of {rows} selected"),
        (_, 0) => rows,
        _ => format!("{rows}, {hidden} hidden"),
    }
}

fn ref_score(query: &str, name: &str, words: &str) -> Option<u32> {
    let (query, name, words) = (
        query.trim().to_lowercase(),
        name.to_lowercase(),
        words.to_lowercase(),
    );
    if query.is_empty() {
        return None;
    }
    let starts = |text: &str| {
        text.split(|c: char| !c.is_alphanumeric())
            .any(|word| !word.is_empty() && word.starts_with(&query))
    };
    let short = 100u32.saturating_sub(name.chars().count() as u32);
    if name.starts_with(&query) {
        return Some(500 + short);
    }
    if starts(&name) {
        return Some(400 + short);
    }
    if starts(&words) {
        return Some(300 + short);
    }
    if name.contains(&query) {
        return Some(200 + short);
    }
    let mut rest = name.chars();
    (query.chars().count() > 1 && query.chars().all(|q| rest.any(|c| c == q))).then_some(short)
}

fn ref_search_indices(items: &[LaunchItem], query: &str) -> Vec<usize> {
    let mut found: Vec<(u32, usize)> = items
        .iter()
        .enumerate()
        .filter_map(|(i, item)| Some((ref_score(query, &item.name, item.words)?, i)))
        .collect();
    found.sort_by_key(|(value, _)| core::cmp::Reverse(*value));
    found.into_iter().map(|(_, i)| i).collect()
}

fn ref_strip_inline_md(raw: &str) -> String {
    let chars: Vec<char> = raw.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(raw.len());
    let mut i = 0;
    while i < n {
        if chars[i] == '['
            && let Some(close_br) = (i + 1..n).find(|&k| chars[k] == ']')
            && close_br + 1 < n
            && chars[close_br + 1] == '('
            && let Some(close_pr) = (close_br + 2..n).find(|&k| chars[k] == ')')
        {
            for &c in &chars[i + 1..close_br] {
                if c != '*' && c != '`' {
                    out.push(c);
                }
            }
            i = close_pr + 1;
            continue;
        }
        if i + 1 < n
            && ((chars[i] == '*' && chars[i + 1] == '*')
                || (chars[i] == '_' && chars[i + 1] == '_'))
        {
            i += 2;
            continue;
        }
        if chars[i] == '`' {
            i += 1;
            continue;
        }
        if chars[i] == '*' {
            let prev_space = i == 0 || chars[i - 1].is_whitespace();
            let next_space = i + 1 >= n || chars[i + 1].is_whitespace();
            if !(prev_space && next_space) {
                i += 1;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn ref_code_color(line: &str, is_asm: bool) -> Color {
    let p = palette();
    let t = line.trim_start();
    if t.starts_with("//") || (is_asm && t.starts_with(';')) || t.starts_with('#') {
        return p.label_secondary;
    }
    if is_asm {
        let op = t
            .split_whitespace()
            .next()
            .unwrap_or("")
            .to_ascii_lowercase();
        return match op.as_str() {
            _ if t.ends_with(':') => p.orange,
            "mov" | "lea" | "add" | "sub" | "imul" | "xor" | "and" | "or" | "shl" | "shr"
            | "inc" | "dec" | "cmp" | "test" | "push" | "pop" | "nop" | "pause" => p.teal,
            "ret" | "jmp" | "je" | "jne" | "jg" | "jl" | "jge" | "jle" | "call" => p.pink,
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

fn ref_split_lines(note: &str, room: f32, width: impl Fn(&str) -> f32) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    for word in note.split_whitespace() {
        if let Some(line) = lines.last_mut() {
            let longer = format!("{line} {word}");
            if width(&longer) <= room {
                *line = longer;
                continue;
            }
        }
        lines.push(word.into());
    }
    lines
}

fn ref_line_ranges(source: &str) -> Vec<Range<usize>> {
    let mut start = 0;
    source
        .split('\n')
        .map(|line| {
            let range = start..start + line.len();
            start = range.end + 1;
            range
        })
        .collect()
}

fn make_item(name: &str, section: Option<&'static str>, words: &'static str) -> LaunchItem {
    LaunchItem {
        tag: format!("tag:{name}"),
        name: name.into(),
        detail: String::from("Program"),
        icon: AppIcon::Program,
        running: false,
        section,
        words,
        open: Action::new(|| {}),
    }
}

#[test]
fn files_helpers_match_reference_and_zero_alloc_steady_state() {
    let size_cases = [
        0,
        1,
        9,
        500,
        999,
        1000,
        1049,
        1050,
        1499,
        1500,
        99_499,
        99_500,
        524_288,
        999_949,
        999_999,
        1_000_000,
        26_330_624,
        999_949_999,
        1_500_000_000,
        1_500_000_000_000,
        u64::MAX / 20,
    ];
    let mut buf = String::with_capacity(64);
    for &bytes in &size_cases {
        let want = ref_bytes_text(bytes);
        assert_eq!(bytes_text(bytes), want, "bytes_text({bytes})");
        bytes_text_into(bytes, &mut buf);
        assert_eq!(buf, want, "bytes_text_into({bytes})");
    }

    assert_zero_allocs("bytes_text_into", || {
        for round in 0..5_000usize {
            let bytes = size_cases[round % size_cases.len()];
            bytes_text_into(bytes, &mut buf);
            std::hint::black_box(&buf);
        }
    });

    for rows in [0usize, 1, 2, 17, 1234] {
        for hidden in [0usize, 1, 5] {
            for selected in [0usize, 1, 2, 9] {
                for matches in [None, Some(0), Some(1), Some(7)] {
                    let want = ref_footer(rows, hidden, selected, matches);
                    assert_eq!(footer(rows, hidden, selected, matches), want);
                    footer_into(rows, hidden, selected, matches, &mut buf);
                    assert_eq!(buf, want);
                }
            }
        }
    }

    assert_zero_allocs("footer_into", || {
        for i in 0..5_000usize {
            let m = if i.is_multiple_of(5) {
                Some(i % 13)
            } else {
                None
            };
            footer_into(i % 100, i % 4, i % 5, m, &mut buf);
            std::hint::black_box(&buf);
        }
    });

    let path_cases = [
        ("vol0:/", "vol0:/"),
        ("vol0:/home/me/docs/notes", "vol0:/"),
        ("/ntfs1/Users/alex/", "/ntfs1/"),
        ("/ram", "/ram"),
        ("/data0/apps/cran/bin/x", "/data0/"),
        ("/other/path", "/ntfs1/"),
    ];
    let mut crumb_buf: Vec<(String, String)> = (0..6)
        .map(|_| (String::with_capacity(64), String::with_capacity(128)))
        .collect();
    for &(path, root) in &path_cases {
        let want = ref_crumbs(path, root);
        assert_eq!(crumbs(path, root), want);
        crumbs_into(path, root, &mut crumb_buf);
        assert_eq!(crumb_buf, want);
    }

    let equal_depth_paths = [
        ("vol0:/home/alex/docs/a", "vol0:/"),
        ("vol0:/work/code/rust/b", "vol0:/"),
        ("vol0:/data/pkgs/apps/c", "vol0:/"),
    ];
    crumb_buf.clear();
    for _ in 0..5 {
        crumb_buf.push((String::with_capacity(64), String::with_capacity(128)));
    }
    assert_zero_allocs("crumbs_into", || {
        for i in 0..5_000usize {
            let (p, r) = equal_depth_paths[i % equal_depth_paths.len()];
            crumbs_into(p, r, &mut crumb_buf);
            std::hint::black_box(&crumb_buf);
        }
    });
}

#[test]
fn launcher_search_and_board_step_match_reference_with_zero_alloc_hot_path() {
    let mut items = vec![
        make_item(
            "System Settings",
            Some("System"),
            "preferences control display wifi",
        ),
        make_item("Files", Some("Core"), "folder disk storage archive"),
        make_item("Profiles", Some("Core"), "accounts users"),
        make_item("Web Search", Some("Internet"), "browser internet http"),
        make_item("Settings", Some("System"), ""),
        make_item("Terminal", Some("Dev"), "bash shell console"),
        make_item("Editor", Some("Dev"), "code rust asm text"),
        make_item(
            "Offline Library",
            Some("Reading"),
            "kiwix wikipedia zim books",
        ),
        make_item("Файлы", Some("Unicode"), "документы диски"),
        make_item("Café Reader", Some("Unicode"), "straße münchen coffee"),
        make_item("Audio Mixer", Some("Media"), "volume sound mic"),
        make_item("Screen Capture", Some("Media"), "screenshot video record"),
    ];
    for idx in 0..38 {
        items.push(make_item(
            &format!("Utility Tool {idx}"),
            Some("Tools"),
            "helper panel",
        ));
    }

    let queries = [
        "", "   ", "set", "SET", "set ", " files ", "brow", "sset", "xyz", "rust", "con", "mix",
        "TOOL", "tool 2", "файл", "доку", "CAFÉ", "straß", "e", "st", "ed", "w", "a", "cr",
        "audio",
    ];
    let mut scored = Vec::with_capacity(items.len());
    let mut indices = Vec::with_capacity(items.len());

    for &q in &queries {
        let want_idx = ref_search_indices(&items, q);
        let want_names: Vec<&str> = want_idx.iter().map(|&i| items[i].name.as_str()).collect();

        search_indices_into(&items, q, &mut scored, &mut indices);
        assert_eq!(indices, want_idx, "indices mismatch for query {q:?}");

        let got = search(&items, q);
        let got_names: Vec<&str> = got.iter().map(|item| item.name.as_str()).collect();
        assert_eq!(got_names, want_names, "search mismatch for query {q:?}");
    }

    let ascii_items: Vec<LaunchItem> = items
        .iter()
        .filter(|it| it.name.is_ascii() && it.words.is_ascii())
        .cloned()
        .collect();
    assert_eq!(ascii_items.len(), 48);
    let ascii_queries = ["set", "FILES", "brow", "sset", "tool", "xyz", "   ", "rust"];
    assert_zero_allocs("launcher::search_indices_into (ASCII)", || {
        for i in 0..5_000usize {
            let q = ascii_queries[i % ascii_queries.len()];
            search_indices_into(&ascii_items, q, &mut scored, &mut indices);
            std::hint::black_box(&indices);
        }
    });

    let grid = Board::grid(&items);
    let list = Board::list(items.len());
    let empty = Board::list(0);

    // Non-trivial uneven rows + out-of-bounds guards
    assert_eq!(grid.step(Some(9999), Step::Down), None);
    assert_eq!(empty.step(None, Step::Down), None);
    assert_eq!(empty.step(Some(0), Step::Up), None);

    assert_zero_allocs("launcher::Board::step", || {
        let mut cur = None;
        let steps = [
            Step::Down,
            Step::Right,
            Step::Right,
            Step::Down,
            Step::Left,
            Step::Up,
        ];
        for i in 0..5_000usize {
            cur = grid.step(cur, steps[i % steps.len()]);
            let list_cur = list.step(Some(i % items.len()), steps[i % steps.len()]);
            std::hint::black_box((cur, list_cur));
        }
    });
}

#[test]
fn document_strip_inline_and_code_color_match_reference_and_zero_alloc() {
    set_look(DesktopLook {
        appearance: Appearance::Dark,
        ..Default::default()
    });
    let cases = [
        "",
        "plain paragraph with no markdown at all",
        "see [the **page**](https://example.org/a/b) now",
        "**bold** and __also bold__ and `inline code` and *italic*",
        "math 3 * 4 + 5 * 6 keeps spaced stars while *this* strips",
        "UTF-8 NBSP\u{00A0}*kept* and emoji 🚀 **rocket** `[kept?]` [lbl `code`](u)",
        "broken [open without close](nope) and [missing paren] text",
        "[outer *bold* `code`](https://example.org) trailing **end**",
        "a*b*c __x__ `y` [z]() end",
    ];
    let mut out = String::with_capacity(256);
    for &raw in &cases {
        let want = ref_strip_inline_md(raw);
        assert_eq!(strip_inline_md(raw), want, "strip_inline_md({raw:?})");
        strip_inline_md_into(raw, &mut out);
        assert_eq!(out, want, "strip_inline_md_into({raw:?})");
    }

    assert_zero_allocs("document::strip_inline_md_into", || {
        for i in 0..5_000usize {
            let raw = cases[i % cases.len()];
            strip_inline_md_into(raw, &mut out);
            std::hint::black_box(&out);
        }
    });

    let code_lines = [
        ("  // rust comment label:", false),
        ("  ; asm comment", true),
        ("# hash comment", false),
        ("loop_start:", true),
        ("  MOV rax, rbx", true),
        ("  je .done", true),
        ("  JNE .next", true),
        ("  call foo", true),
        ("  PAUSE", true),
        ("  syscall", true),
        ("  fn main() {", false),
        ("  let x = 1;", false),
        ("  println!(\"hi\")", false),
        ("  other_ident()", false),
    ];
    for &(line, is_asm) in &code_lines {
        assert_eq!(
            code_color(line, is_asm),
            ref_code_color(line, is_asm),
            "{line:?}"
        );
    }

    assert_zero_allocs("document::code_color", || {
        for i in 0..5_000usize {
            let (line, is_asm) = code_lines[i % code_lines.len()];
            std::hint::black_box(code_color(line, is_asm));
        }
    });
}

#[test]
fn text_page_and_menu_match_reference_and_zero_alloc() {
    let sources = [
        "",
        "\n",
        "one\ntwo\nthree",
        "a\n\nжb\ncr\r\nend\n",
        &(0..120)
            .map(|i| format!("line number {i}: mov rax, {i}"))
            .collect::<Vec<_>>()
            .join("\n"),
    ];
    let mut ranges: Vec<Range<usize>> = Vec::with_capacity(256);
    for src in &sources {
        let want = ref_line_ranges(src);
        line_ranges_into(src, &mut ranges);
        assert_eq!(ranges, want);
    }

    let steady_doc = "alpha line 1\nbeta line 2\ngamma line 3\ndelta line 4\n";
    line_ranges_into(steady_doc, &mut ranges);
    assert_zero_allocs("text_page::line_ranges_into", || {
        for _ in 0..5_000 {
            line_ranges_into(steady_doc, &mut ranges);
            std::hint::black_box(&ranges);
        }
    });

    let notes = [
        "",
        "   ",
        "Read only.",
        "Start Windows and shut it down completely when finished",
        "unbreakable_long_token word tail",
    ];
    let mut lines_out: Vec<String> = Vec::with_capacity(16);
    let mut scratch = String::with_capacity(128);
    let width = |s: &str| s.len() as f32;
    for &note in &notes {
        for room in [5.0f32, 14.0, 20.0, 80.0] {
            let want = ref_split_lines(note, room, width);
            split_lines_into(note, room, width, &mut lines_out);
            assert_eq!(lines_out, want, "note={note:?} room={room}");
            let count = split_lines_count(note, room, width, &mut scratch);
            assert_eq!(
                count,
                want.len(),
                "count mismatch note={note:?} room={room}"
            );
        }
    }

    assert_zero_allocs("menu::split_lines_count", || {
        for i in 0..5_000usize {
            let note = notes[i % notes.len()];
            let count = split_lines_count(note, 14.0, width, &mut scratch);
            std::hint::black_box(count);
        }
    });

    let plain_menu = [
        MenuItem::Title("Desktop".into()),
        Command::new("Restart", || {})
            .tag("menu:restart")
            .hint("⌘R")
            .into(),
        MenuItem::Separator,
        Command::new("Sleep", || {})
            .symbol(Symbol::Info)
            .checked(true)
            .into(),
    ];
    assert_zero_allocs("menu::menu_height (non-note)", || {
        for _ in 0..5_000 {
            std::hint::black_box(menu_height(&plain_menu));
        }
    });
}

fn run_shell_frames(content: fn()) -> Vec<String> {
    let renderer = PixelsRenderer::with_text_fonts(TextFonts::from_fonts_or_default(&FONTS));
    let mut shell = AppShell::new_with_size_and_density(
        renderer,
        default_root_key(),
        content,
        (960, 640),
        (960.0, 640.0),
        1.0,
    );
    shell.set_semantics_enabled(true);
    for frame in 1..=3u64 {
        shell.update_at_frame_time_nanos(frame * 16_000_000);
    }
    let tree = placed_semantics_from_shell(&mut shell).expect("semantic tree");
    let mut tags = Vec::new();
    fn collect(
        node: &cranpose_app_shell::placed_semantics::PlacedSemanticsNode,
        out: &mut Vec<String>,
    ) {
        if let Some(tag) = &node.test_tag {
            out.push(tag.clone());
        }
        for child in &node.children {
            collect(child, out);
        }
    }
    collect(&tree, &mut tags);
    tags
}

#[test]
fn live_compose_smoke_preserves_control_tags_and_renders() {
    let files_tags = run_shell_frames(|| {
        let items = vec![
            Item {
                name: "readme.md".into(),
                kind: FileKind::Text,
                kind_name: "Markdown",
                bytes: Some(2048),
                selected: true,
                edit: None,
            },
            Item {
                name: "notes.txt".into(),
                kind: FileKind::Text,
                kind_name: "Text",
                bytes: Some(512),
                selected: false,
                edit: None,
            },
        ];
        let preview = Preview {
            name: "readme.md".into(),
            kind: FileKind::Text,
            detail: "Markdown, 2 KB".into(),
            text: "Hello CranOS".into(),
            app: "Editor".into(),
            open: Action::new(|| {}),
            other_apps: Action::new(|| {}),
        };
        let notice = Notice {
            text: "Copying files".into(),
            detail: "notes.txt".into(),
            part: Some(0.5),
            buttons: vec![(
                "files:cancel",
                "Cancel".into(),
                ButtonKind::Normal,
                Action::new(|| {}),
            )],
        };
        BrowserView(
            Browser {
                places: vec![(
                    "Locations",
                    vec![Place {
                        tag: "place:disk".into(),
                        name: "System".into(),
                        symbol: Symbol::Drive,
                        selected: true,
                        open: Action::new(|| {}),
                        eject: Some(Action::new(|| {})),
                    }],
                )],
                title: "Home".into(),
                back: Some(Action::new(|| {})),
                forward: None,
                up: Some(Action::new(|| {})),
                query: String::new(),
                cursor: None,
                edit_query: OnEdit::new(|_| {}),
                more: Action::new(|| {}),
                items: Rc::from(items),
                on_row: OnRow::new(|_, _| {}),
                on_space: Action::new(|| {}),
                notice: Some(notice),
                preview: Some(preview),
                reading: false,
                stop_reading: Action::new(|| {}),
                search: Some(Search::Hits(Rc::from(vec![Hit {
                    name: "match.rs".into(),
                    place: "src".into(),
                    text: "pub fn main".into(),
                    open: Action::new(|| {}),
                }]))),
                stop_search: Action::new(|| {}),
                path: vec![
                    ("System".into(), Action::new(|| {})),
                    ("home".into(), Action::new(|| {})),
                ],
                status: "2 items".into(),
            },
            900.0,
            rememberLazyListState(),
            remember(|| ScrollState::new(0.0)).with(|s| *s),
        );
    });
    for expected in [
        "place:disk",
        "place:disk:eject",
        "files:notice",
        "files:part",
        "files:hit:0",
        "files:list",
        "files:path:0",
    ] {
        assert!(
            files_tags.iter().any(|t| t == expected),
            "missing tag {expected} in {files_tags:?}"
        );
    }

    let launcher_tags = run_shell_frames(|| {
        let items = vec![
            make_item("Files", Some("Core"), "disk"),
            make_item("Terminal", Some("Core"), "shell"),
        ];
        LauncherPanel(Launcher {
            query: String::new(),
            edit: TextEdit::default(),
            board: Board::grid(&items),
            items,
            selected: Some(0),
            keys: "Alt+Space".into(),
            height: 480.0,
            on_menu: MenuSink::new(|_, _| {}),
            on_edit: OnEdit::new(|_| {}),
        });
    });
    for expected in ["launcher:search", "tag:Files", "tag:Terminal"] {
        assert!(
            launcher_tags.iter().any(|t| t == expected),
            "missing tag {expected} in {launcher_tags:?}"
        );
    }

    let notice_tags = run_shell_frames(|| {
        let n = NoticeText {
            id: 42,
            name: "System".into(),
            own: true,
            time: "Now".into(),
            title: "Build Done".into(),
            text: "Image updated".into(),
            picture: None,
            open: Some(Action::new(|| {})),
            show_files: Some(Action::new(|| {})),
        };
        assert!(banner_height(&n) > 40.0);
        Column(
            Modifier::empty().fill_max_size(),
            ColumnSpec::default(),
            move || {
                NoticeBanner(n.clone(), Action::new(|| {}));
                NoticePanel(vec![n.clone()], Action::new(|| {}));
            },
        );
    });
    for expected in [
        "notice:banner:42",
        "notice:hide:42",
        "notice:files:42",
        "notices:clear",
        "notice:42",
    ] {
        assert!(
            notice_tags.iter().any(|t| t == expected),
            "missing tag {expected} in {notice_tags:?}"
        );
    }

    let doc_menu_tags = run_shell_frames(|| {
        let ink = Rc::new(|line: &str| code_color(line, false));
        let scroll = remember(|| ScrollState::new(0.0)).with(|s| *s);
        Column(
            Modifier::empty().fill_max_size(),
            ColumnSpec::default(),
            move || {
                Document(
                "# Title\n\n- **Lead:** body\n\n| A | B |\n|---|---|\n| 1 | 2 |\n\n```asm\nmov rax, 1\nret\n```\n".into(),
                14.0,
                CodeActions {
                    run: Rc::new(|_| {}),
                    open: Rc::new(|_| {}),
                },
            );
                TextPage(
                    "code".into(),
                    "fn main() {}\nlet a = 1;".into(),
                    Some(TextEdit::default()),
                    true,
                    ink.clone(),
                    scroll,
                    Modifier::empty().height(120.0),
                    OnEdit::new(|_| {}),
                );
                let note_menu = [
                    Command::new("Mount", || {}).enabled(false).into(),
                    MenuItem::Note(
                        "The disk cannot be opened while another virtual machine holds the lock."
                            .into(),
                    ),
                ];
                let w = menu_width(&note_menu);
                let h = menu_height(&note_menu);
                assert!((180.0..=380.0).contains(&w));
                assert!(h > 60.0);
                Menu(vec![
                    MenuItem::Title("System".into()),
                    Command::new("Restart", || {})
                        .tag("menu:restart")
                        .hint("⌥⌘R")
                        .into(),
                    MenuItem::Note("All guest containers will stop safely before reboot.".into()),
                    MenuItem::Separator,
                ]);
            },
        );
    });
    for expected in ["code:run", "code:open", "code:1", "code:2", "menu:restart"] {
        assert!(
            doc_menu_tags.iter().any(|t| t == expected),
            "missing tag {expected} in {doc_menu_tags:?}"
        );
    }
}
