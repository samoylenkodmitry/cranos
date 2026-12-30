#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

// Production Rust source roots guarded against hardcoded third-party program names (Issue #415 p.109).
const GUARDED_SRC_ROOTS: &[&str] = &[
    "crates/cranos-kernel/src",
    "crates/cranos-runtime/src",
    "crates/cranos-shell/src",
    "crates/cranos-net/src",
    "crates/cranos-fs/src",
    "crates/cranos-x86/src",
];

// Production C guest-tool root guarded against hardcoded third-party program names and
// browser-specific GPU-process cmdline checks (Issue #415 p.109).
const GUARDED_C_GUEST_TOOL_ROOT: &str = "scripts/linux_app";

// Browser-specific GPU subprocess flags that must not appear in guest C tools (use generic
// OS-level `/proc/<pid>/fd` + `/proc/<pid>/maps` GPU device detection instead).
const FORBIDDEN_GPU_CMDLINE_MARKERS: &[&str] = &["--type=gpu-process", "gpu-process"];

// Hardcoded third-party program names that must not appear as string literals in CranOS
// production logic (name, icon, file types, and container role come from image metadata and
// container properties instead).
const FORBIDDEN_PROGRAM_NAMES: &[&str] = &[
    "chrome",
    "chromium",
    "thorium",
    "firefox",
    "brave",
    "vivaldi",
    "keepass",
    "keepassxc",
    "beatsaber",
    "beat saber",
    "mousepad",
    "galculator",
    "vlc",
    "ranger",
    "gimp",
    "obsidian",
    "libreoffice",
    "vscode",
    "spotify",
    "discord",
    "telegram",
    "blender",
    "notepad",
];

// Explicitly permitted user-facing UI example, curated package-search catalog, native app
// subtitle, or built-in Windows-guest default files (Issue #415 p.109: "Examples in a search
// page are text and can stay"). Any file outside this minimal set fails CI immediately, and
// any allowlisted file whose hits drop to zero also fails so the allowlist only shrinks.
const ALLOWED_UI_TEXT_FILES: &[(&str, &str)] = &[
    (
        "crates/cranos-kernel/src/app_installer/state/featured.rs",
        "curated Arch/AUR package search page featured examples",
    ),
    (
        "crates/cranos-kernel/src/app_registry/catalog/build.rs",
        "Windows 11 VM built-in guest tools (notepad.exe / charmap.exe)",
    ),
    (
        "crates/cranos-kernel/src/crangram_app.rs",
        "preinstalled native CranGram Telegram client display subtitle",
    ),
    (
        "crates/cranos-kernel/src/system_ui/installer/search.rs",
        "package search page example chips",
    ),
];

fn repo_root() -> PathBuf {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .and_then(Path::parent)
        .expect("cranos-runtime lives two levels below workspace root")
        .to_path_buf()
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|de| de.path())).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            if path.file_name().and_then(|n| n.to_str()) == Some("tests") {
                continue;
            }
            collect_rs_files(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if fname.ends_with("_tests.rs") {
                continue;
            }
            out.push(path);
        }
    }
}

// Extracts every non-comment string literal (regular `"..."`, byte `b"..."`, and raw
// `r#"..."#` / `br#"..."#`) along with its 1-based line number from Rust source text.
fn extract_string_literals(src: &str) -> Vec<(usize, String)> {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut out = Vec::new();

    while i < len {
        let b = bytes[i];
        if b == b'\n' {
            line += 1;
            i += 1;
            continue;
        }
        // Line comment (`// ...`)
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Nested block comment (`/* ... */`)
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            let mut depth = 1usize;
            i += 2;
            while i < len && depth > 0 {
                if bytes[i] == b'\n' {
                    line += 1;
                    i += 1;
                } else if bytes[i] == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && i + 1 < len && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        // Character literal (`'a'`, `'\''`, `b'a'`) — skip so `'"'` doesn't open a string.
        if b == b'\'' {
            if i + 2 < len && bytes[i + 1] == b'\\' {
                // Escaped char literal like `'\''` or `'\x22'`.
                let mut j = i + 2;
                while j < len && bytes[j] != b'\'' && bytes[j] != b'\n' && j - i < 12 {
                    j += 1;
                }
                if j < len && bytes[j] == b'\'' {
                    i = j + 1;
                    continue;
                }
            } else if i + 2 < len && bytes[i + 2] == b'\'' {
                i += 3;
                continue;
            }
            i += 1;
            continue;
        }
        // Raw string literal (`r"..."`, `r#"..."#`, `br"..."`, `br#"..."#`)
        let raw_start = if b == b'r' {
            Some(i + 1)
        } else if b == b'b' && i + 1 < len && bytes[i + 1] == b'r' {
            Some(i + 2)
        } else {
            None
        };
        if let Some(mut j) = raw_start {
            // Ensure not part of an identifier (e.g. `err"..."` doesn't exist, `for` etc.).
            let prev_ident =
                i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            if !prev_ident {
                let mut hashes = 0usize;
                while j < len && bytes[j] == b'#' {
                    hashes += 1;
                    j += 1;
                }
                if j < len && bytes[j] == b'"' {
                    let start_line = line;
                    j += 1;
                    let content_start = j;
                    while j < len {
                        if bytes[j] == b'\n' {
                            line += 1;
                        }
                        if bytes[j] == b'"' {
                            let mut h = 0usize;
                            while h < hashes && j + 1 + h < len && bytes[j + 1 + h] == b'#' {
                                h += 1;
                            }
                            if h == hashes {
                                let content =
                                    String::from_utf8_lossy(&bytes[content_start..j]).into_owned();
                                out.push((start_line, content));
                                i = j + 1 + hashes;
                                break;
                            }
                        }
                        j += 1;
                    }
                    if j >= len {
                        i = len;
                    }
                    continue;
                }
            }
        }
        // Standard string literal (`"..."` or `b"..."`)
        if b == b'"' {
            let start_line = line;
            i += 1;
            let mut content = String::new();
            while i < len {
                let c = bytes[i];
                if c == b'\n' {
                    line += 1;
                }
                if c == b'\\' && i + 1 < len {
                    content.push(c as char);
                    content.push(bytes[i + 1] as char);
                    if bytes[i + 1] == b'\n' {
                        line += 1;
                    }
                    i += 2;
                    continue;
                }
                if c == b'"' {
                    i += 1;
                    break;
                }
                content.push(c as char);
                i += 1;
            }
            out.push((start_line, content));
            continue;
        }
        i += 1;
    }
    out
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric()
}

fn contains_word_ascii_ignore_case(haystack: &str, needle: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() || h.len() < n.len() {
        return false;
    }
    for start in 0..=(h.len() - n.len()) {
        if start > 0 && is_word_byte(h[start - 1]) {
            continue;
        }
        let end = start + n.len();
        if end < h.len() && is_word_byte(h[end]) {
            continue;
        }
        if h[start..end].eq_ignore_ascii_case(n) {
            return true;
        }
    }
    false
}

// Exact UI window-chrome terms ("system_chrome" = top bar / dock chrome, not Google Chrome).
const WINDOW_CHROME_TERMS: &[&str] = &["system_chrome", "window_chrome", "top_chrome"];

fn contains_forbidden_program_name(lit: &str, name: &str) -> bool {
    if name == "chrome"
        && WINDOW_CHROME_TERMS
            .iter()
            .any(|t| lit.eq_ignore_ascii_case(t))
    {
        return false;
    }
    contains_word_ascii_ignore_case(lit, name)
}

#[test]
fn scanner_catches_program_literals_and_ignores_comments_and_window_chrome() {
    let sample = r##"
        // chrome firefox keepassxc in a comment must be ignored
        /* beatsaber in a block comment must be ignored */
        let ui = "system_chrome";
        let ok = "desktop";
        let bad1 = "chrome";
        let bad2 = r#"homes/keepassxc.img"#;
        let bad3 = "Beat Saber";
        let bad4 = "my_firefox_app";
    "##;
    let lits = extract_string_literals(sample);
    let caught: Vec<&str> = lits
        .iter()
        .flat_map(|(_, lit)| {
            FORBIDDEN_PROGRAM_NAMES
                .iter()
                .copied()
                .filter(|&name| contains_forbidden_program_name(lit, name))
        })
        .collect();
    assert_eq!(caught, vec!["chrome", "keepassxc", "beat saber", "firefox"]);
}

#[test]
fn production_rust_sources_contain_no_new_hardcoded_program_names() {
    let root = repo_root();
    let mut files = Vec::new();
    for rel in GUARDED_SRC_ROOTS {
        collect_rs_files(&root.join(rel), &mut files);
    }
    assert!(
        files.len() >= 100,
        "expected >= 100 production Rust files under guarded roots, found {}",
        files.len()
    );

    let mut hits_by_file: BTreeMap<String, Vec<(usize, &'static str, String)>> = BTreeMap::new();
    for path in &files {
        let rel = path
            .strip_prefix(&root)
            .expect("path inside repo root")
            .to_string_lossy()
            .replace('\\', "/");
        let src = fs::read_to_string(path).expect("read Rust source file");
        for (line_no, lit) in extract_string_literals(&src) {
            for &name in FORBIDDEN_PROGRAM_NAMES {
                if contains_forbidden_program_name(&lit, name) {
                    hits_by_file
                        .entry(rel.clone())
                        .or_default()
                        .push((line_no, name, lit.clone()));
                }
            }
        }
    }

    let mut violations = Vec::new();
    for (rel, hits) in &hits_by_file {
        if !ALLOWED_UI_TEXT_FILES.iter().any(|(a, _)| a == rel) {
            for (line_no, name, lit) in hits {
                violations.push(format!(
                    "{rel}:{line_no}: forbidden program name `{name}` in literal {lit:?}"
                ));
            }
        }
    }
    assert!(
        violations.is_empty(),
        "Hardcoded program names found in production Rust sources (Issue #415 p.109):\n{}\n\
         Resolve apps by desktop entry / container properties instead of program names.",
        violations.join("\n")
    );

    // Anti-bloat ratchet: every allowlisted file must still have at least one hit so removed
    // entries are promptly dropped from ALLOWED_UI_TEXT_FILES.
    for &(allowed, reason) in ALLOWED_UI_TEXT_FILES {
        assert!(
            hits_by_file.contains_key(allowed),
            "Stale allowlist entry `{allowed}` ({reason}) has 0 hits — remove it from ALLOWED_UI_TEXT_FILES"
        );
    }
}

fn collect_c_guest_tool_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|de| de.path())).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            if path.file_name().and_then(|n| n.to_str()) == Some("tests") {
                continue;
            }
            collect_c_guest_tool_files(&path, out);
        } else if matches!(path.extension().and_then(|e| e.to_str()), Some("c" | "h")) {
            let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if fname.starts_with("test_") || fname.ends_with("_test.c") {
                continue;
            }
            out.push(path);
        }
    }
}

// Extracts every non-comment string literal (`"..."`) along with its 1-based line number from C/H source text.
fn extract_c_string_literals(src: &str) -> Vec<(usize, String)> {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut out = Vec::new();

    while i < len {
        let b = bytes[i];
        if b == b'\n' {
            line += 1;
            i += 1;
            continue;
        }
        // Line comment (`// ...`)
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Standard C non-nested block comment (`/* ... */`)
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            i += 2;
            while i < len {
                if bytes[i] == b'\n' {
                    line += 1;
                    i += 1;
                } else if bytes[i] == b'*' && i + 1 < len && bytes[i + 1] == b'/' {
                    i += 2;
                    break;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        // Character literal (`'a'`, `'\''`, `'"'`)
        if b == b'\'' {
            i += 1;
            while i < len {
                if bytes[i] == b'\\' && i + 1 < len {
                    if bytes[i + 1] == b'\n' {
                        line += 1;
                    }
                    i += 2;
                    continue;
                }
                if bytes[i] == b'\n' {
                    line += 1;
                    i += 1;
                    break;
                }
                if bytes[i] == b'\'' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }
        // String literal (`"..."`)
        if b == b'"' {
            let start_line = line;
            i += 1;
            let mut content = String::new();
            while i < len {
                let c = bytes[i];
                if c == b'\\' && i + 1 < len {
                    content.push(c as char);
                    content.push(bytes[i + 1] as char);
                    if bytes[i + 1] == b'\n' {
                        line += 1;
                    }
                    i += 2;
                    continue;
                }
                if c == b'\n' {
                    line += 1;
                }
                if c == b'"' {
                    i += 1;
                    break;
                }
                content.push(c as char);
                i += 1;
            }
            out.push((start_line, content));
            continue;
        }
        i += 1;
    }
    out
}

#[test]
fn c_scanner_catches_program_names_and_gpu_cmdline_and_ignores_comments() {
    let sample = r##"
        // chrome --type=gpu-process in line comment must be ignored
        /* firefox keepassxc --type=gpu-process in block comment must be ignored */
        char q = '"';
        const char *ok = "/dev/dri/renderD128";
        const char *bad1 = "--type=gpu-process";
        const char *bad2 = "chrome";
        const char *bad3 = "/opt/firefox/firefox";
    "##;
    let lits = extract_c_string_literals(sample);
    let mut caught = Vec::new();
    for (_, lit) in &lits {
        for &name in FORBIDDEN_PROGRAM_NAMES {
            if contains_forbidden_program_name(lit, name) {
                caught.push(name);
            }
        }
        for &marker in FORBIDDEN_GPU_CMDLINE_MARKERS {
            if lit.to_ascii_lowercase().contains(marker) {
                caught.push(marker);
            }
        }
    }
    assert_eq!(
        caught,
        vec!["--type=gpu-process", "gpu-process", "chrome", "firefox"]
    );
}

#[test]
fn production_c_guest_tools_contain_no_hardcoded_program_names_or_gpu_cmdline_checks() {
    let root = repo_root();
    let mut files = Vec::new();
    collect_c_guest_tool_files(&root.join(GUARDED_C_GUEST_TOOL_ROOT), &mut files);
    assert!(
        files.len() >= 15,
        "expected >= 15 production C/H guest-tool files under {GUARDED_C_GUEST_TOOL_ROOT}, found {}",
        files.len()
    );

    let mut violations = Vec::new();
    for path in &files {
        let rel = path
            .strip_prefix(&root)
            .expect("path inside repo root")
            .to_string_lossy()
            .replace('\\', "/");
        let src = fs::read_to_string(path).expect("read C guest-tool file");
        for (line_no, lit) in extract_c_string_literals(&src) {
            for &name in FORBIDDEN_PROGRAM_NAMES {
                if contains_forbidden_program_name(&lit, name) {
                    violations.push(format!(
                        "{rel}:{line_no}: forbidden program name `{name}` in C string literal {lit:?}"
                    ));
                }
            }
            let lower = lit.to_ascii_lowercase();
            for &marker in FORBIDDEN_GPU_CMDLINE_MARKERS {
                if lower.contains(marker) {
                    violations.push(format!(
                        "{rel}:{line_no}: forbidden GPU cmdline marker `{marker}` in C string literal {lit:?}"
                    ));
                }
            }
        }
    }
    assert!(
        violations.is_empty(),
        "Hardcoded program names or GPU cmdline markers found in C guest tools (Issue #415 p.109):\n{}\n\
         Use generic OS-level DRM/dmabuf detection (/proc/<pid>/fd and /proc/<pid>/maps) instead.",
        violations.join("\n")
    );

    let snap_wait = fs::read_to_string(root.join("scripts/linux_app/cranos_snap_wait.c"))
        .expect("read cranos_snap_wait.c");
    assert!(
        !snap_wait.contains("cmdline_is_gpu_process"),
        "cranos_snap_wait.c must not reintroduce cmdline_is_gpu_process"
    );
    assert!(
        !snap_wait.contains("--type=gpu-process"),
        "cranos_snap_wait.c must not match browser-specific --type=gpu-process flags"
    );
    assert!(
        snap_wait.contains("/dev/dri/") && snap_wait.contains("/maps"),
        "cranos_snap_wait.c must retain generic /proc/<pid>/fd + /proc/<pid>/maps GPU detection"
    );
}

#[test]
fn vr_games_and_net_routes_have_no_title_keyword_or_default_chrome_fallbacks() {
    let root = repo_root();

    let mut vr_games_files = Vec::new();
    collect_rs_files(
        &root.join("crates/cranos-kernel/src/vr_games"),
        &mut vr_games_files,
    );
    assert!(!vr_games_files.is_empty(), "expected files under vr_games/");
    for path in vr_games_files {
        let vr_games = fs::read_to_string(&path).expect("read vr_games file");
        assert!(
            !vr_games.contains("item.title"),
            "{}: vr_games must resolve running VR containers by entry properties (e.g. entry.vrbus), never item.title",
            path.display()
        );
    }

    let mut net_files = Vec::new();
    collect_rs_files(&root.join("crates/cranos-kernel/src/net"), &mut net_files);
    assert!(!net_files.is_empty(), "expected files under net/");
    for path in net_files {
        let src = fs::read_to_string(&path).expect("read net route file");
        for (line_no, lit) in extract_string_literals(&src) {
            assert!(
                !contains_word_ascii_ignore_case(&lit, "chrome"),
                "{}:{line_no}: hardcoded \"chrome\" literal {lit:?} is forbidden in net/",
                path.display()
            );
        }
    }
}
