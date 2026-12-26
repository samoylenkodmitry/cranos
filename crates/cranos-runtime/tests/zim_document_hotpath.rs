//! Parity, adversarial corruption, zero-allocation, and benchmark suite for
//! `cranos_runtime::zim_core` and `cranos_runtime::document`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::cmp::Ordering;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrd};

use cranos_runtime::document::{
    Change, Document, HIDDEN, Plan, Step, beside, beside_into, grant_number, grant_place,
    hidden_start, hidden_start_into,
};
use cranos_runtime::unsaved_files::Unsaved;
use cranos_runtime::vfs_bridge::{
    STATUS_EACCES, STATUS_EEXIST, STATUS_EINVAL, STATUS_ENOENT, Vfs2Request,
};
use cranos_runtime::zim_core::{
    DirEntryKind, HtmlMarkdownScratch, MAX_DIR_ENTRY_READ, ZIM_MAGIC, ZimHeader, ZimHeaderError,
    cmp_lossy_ascii_lowercase, cmp_lossy_ns_bytes, contains_ascii_ignore_case, content_ns,
    decode_html_entities, decode_html_entities_into, eq_ascii_lowercase, find_url_exact_with,
    format_ns_path_into, html_to_markdown, html_to_markdown_into, parse_blob_span_pair,
    parse_dir_entry, parse_header, path_matches_ns_url, replace_spaces_into, slice_chars_window,
    slice_chars_window_owned, slice_cluster_blob, split_ns_path, starts_with_ascii_lowercase,
    title_lower_bound_with, write_json_escaped,
};

struct CountingAlloc;

static COUNT_ACTIVE: AtomicBool = AtomicBool::new(false);
static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);
static ALLOC_LOCK: Mutex<()> = Mutex::new(());

thread_local! {
    static IN_MEASURE: Cell<bool> = const { Cell::new(false) };
    static IN_HOOK: Cell<bool> = const { Cell::new(false) };
}

fn thread_is_measuring() -> bool {
    if !COUNT_ACTIVE.load(AtomicOrd::Relaxed) {
        return false;
    }
    IN_HOOK
        .try_with(|h| {
            if h.get() {
                return false;
            }
            h.set(true);
            let active = IN_MEASURE.try_with(|m| m.get()).unwrap_or(false);
            h.set(false);
            active
        })
        .unwrap_or(false)
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if thread_is_measuring() {
            ALLOC_CALLS.fetch_add(1, AtomicOrd::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), AtomicOrd::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if thread_is_measuring() {
            ALLOC_CALLS.fetch_add(1, AtomicOrd::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, AtomicOrd::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs(f: impl FnOnce()) -> (usize, usize) {
    let _guard = ALLOC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    IN_HOOK.with(|h| h.set(false));
    IN_MEASURE.with(|m| m.set(true));
    ALLOC_CALLS.store(0, AtomicOrd::SeqCst);
    ALLOC_BYTES.store(0, AtomicOrd::SeqCst);
    COUNT_ACTIVE.store(true, AtomicOrd::SeqCst);
    f();
    COUNT_ACTIVE.store(false, AtomicOrd::SeqCst);
    IN_MEASURE.with(|m| m.set(false));
    (
        ALLOC_CALLS.load(AtomicOrd::SeqCst),
        ALLOC_BYTES.load(AtomicOrd::SeqCst),
    )
}

fn ref_decode_html_entities(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp + 1..];
        if let Some(semi) = after.find(';')
            && semi <= 10
        {
            let ent = &after[..semi];
            let repl = match ent {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" | "#39" | "#x27" => Some('\''),
                "nbsp" => Some(' '),
                "ndash" | "mdash" => Some('-'),
                "hellip" => None,
                e if e.starts_with("#x") || e.starts_with("#X") => u32::from_str_radix(&e[2..], 16)
                    .ok()
                    .and_then(char::from_u32),
                e if e.starts_with('#') => e[1..].parse::<u32>().ok().and_then(char::from_u32),
                _ => None,
            };
            if ent == "hellip" {
                out.push_str("...");
                rest = &after[semi + 1..];
                continue;
            }
            if let Some(ch) = repl {
                out.push(ch);
                rest = &after[semi + 1..];
                continue;
            }
        }
        out.push('&');
        rest = after;
    }
    out.push_str(rest);
    out
}

fn ref_extract_attr(tag_inner: &str, attr_name: &str) -> Option<String> {
    let lower = tag_inner.to_ascii_lowercase();
    let needle_eq = format!("{attr_name}=");
    let mut off = 0usize;
    while let Some(pos) = lower[off..].find(&needle_eq) {
        let abs = off + pos;
        let prev_ok = abs == 0
            || matches!(
                lower.as_bytes()[abs - 1],
                b' ' | b'\t' | b'\n' | b'\r' | b'/'
            );
        if prev_ok {
            let val_s = tag_inner[abs + needle_eq.len()..].trim_start();
            if let Some(stripped) = val_s.strip_prefix('"')
                && let Some(end) = stripped.find('"')
            {
                return Some(ref_decode_html_entities(&stripped[..end]));
            }
            if let Some(stripped) = val_s.strip_prefix('\'')
                && let Some(end) = stripped.find('\'')
            {
                return Some(ref_decode_html_entities(&stripped[..end]));
            }
            let end = val_s
                .find(|c: char| c.is_ascii_whitespace() || c == '>')
                .unwrap_or(val_s.len());
            return Some(ref_decode_html_entities(&val_s[..end]));
        }
        off = abs + needle_eq.len();
    }
    None
}

fn ref_html_to_markdown(html: &str, max_chars: usize) -> String {
    let bytes = html.as_bytes();
    let mut out = String::with_capacity(max_chars.min(html.len()));
    let mut i = 0usize;
    let mut skip_tag: Option<&'static str> = None;
    let mut in_pre = false;
    let mut link_href: Option<String> = None;
    let mut link_text = String::new();
    let mut last_ws = true;
    let mut nl_run = 0usize;

    let push_nl = |out: &mut String, nl_run: &mut usize, last_ws: &mut bool, want: usize| {
        while *nl_run < want && !out.is_empty() {
            out.push('\n');
            *nl_run += 1;
        }
        *last_ws = true;
    };

    while i < bytes.len() && out.len() < max_chars {
        if bytes[i] == b'<' {
            if html[i..].starts_with("<!--") {
                i = match html[i + 4..].find("-->") {
                    Some(e) => i + 4 + e + 3,
                    None => bytes.len(),
                };
                continue;
            }
            let Some(gt_rel) = html[i + 1..].find('>') else {
                break;
            };
            let raw_tag = html[i + 1..i + 1 + gt_rel].trim();
            i += gt_rel + 2;

            let is_close = raw_tag.starts_with('/');
            let tag_body = if is_close {
                raw_tag[1..].trim_start()
            } else {
                raw_tag
            };
            let name_end = tag_body
                .find(|c: char| c.is_ascii_whitespace() || c == '/')
                .unwrap_or(tag_body.len());
            let name = tag_body[..name_end].to_ascii_lowercase();

            if let Some(sk) = skip_tag {
                if is_close && name == sk {
                    skip_tag = None;
                }
                continue;
            }
            if !is_close {
                match name.as_str() {
                    "script" => {
                        skip_tag = Some("script");
                        continue;
                    }
                    "style" => {
                        skip_tag = Some("style");
                        continue;
                    }
                    "noscript" => {
                        skip_tag = Some("noscript");
                        continue;
                    }
                    "svg" => {
                        skip_tag = Some("svg");
                        continue;
                    }
                    "template" => {
                        skip_tag = Some("template");
                        continue;
                    }
                    "head" => {
                        skip_tag = Some("head");
                        continue;
                    }
                    "nav" => {
                        skip_tag = Some("nav");
                        continue;
                    }
                    "h1" => {
                        push_nl(&mut out, &mut nl_run, &mut last_ws, 2);
                        out.push_str("# ");
                        nl_run = 0;
                        last_ws = true;
                    }
                    "h2" => {
                        push_nl(&mut out, &mut nl_run, &mut last_ws, 2);
                        out.push_str("## ");
                        nl_run = 0;
                        last_ws = true;
                    }
                    "h3" | "h4" => {
                        push_nl(&mut out, &mut nl_run, &mut last_ws, 2);
                        out.push_str("### ");
                        nl_run = 0;
                        last_ws = true;
                    }
                    "p" | "div" | "section" | "article" | "tr" | "blockquote" => {
                        push_nl(&mut out, &mut nl_run, &mut last_ws, 2);
                    }
                    "br" | "hr" => push_nl(&mut out, &mut nl_run, &mut last_ws, 1),
                    "li" => {
                        push_nl(&mut out, &mut nl_run, &mut last_ws, 1);
                        out.push_str("- ");
                        nl_run = 0;
                        last_ws = true;
                    }
                    "td" | "th" => {
                        if !last_ws {
                            out.push_str(" | ");
                            last_ws = true;
                        }
                    }
                    "pre" => {
                        push_nl(&mut out, &mut nl_run, &mut last_ws, 2);
                        out.push_str("```\n");
                        in_pre = true;
                        nl_run = 1;
                    }
                    "code" if !in_pre => {
                        out.push('`');
                        last_ws = false;
                        nl_run = 0;
                    }
                    "a" => {
                        if let Some(href) = ref_extract_attr(tag_body, "href")
                            && (href.starts_with("http://") || href.starts_with("https://"))
                        {
                            link_href = Some(href);
                            link_text.clear();
                        }
                    }
                    _ => {}
                }
            } else {
                match name.as_str() {
                    "h1" | "h2" | "h3" | "h4" | "p" | "div" | "section" | "article" | "tr" => {
                        push_nl(&mut out, &mut nl_run, &mut last_ws, 2);
                    }
                    "li" => push_nl(&mut out, &mut nl_run, &mut last_ws, 1),
                    "pre" => {
                        if !out.ends_with('\n') {
                            out.push('\n');
                        }
                        out.push_str("```\n\n");
                        in_pre = false;
                        nl_run = 2;
                        last_ws = true;
                    }
                    "code" if !in_pre => {
                        out.push('`');
                        last_ws = false;
                        nl_run = 0;
                    }
                    "a" => {
                        if let Some(href) = link_href.take() {
                            let label = link_text.trim();
                            if !label.is_empty() {
                                out.push('[');
                                out.push_str(label);
                                out.push_str("](");
                                out.push_str(&href);
                                out.push(')');
                                last_ws = false;
                                nl_run = 0;
                            }
                            link_text.clear();
                        }
                    }
                    _ => {}
                }
            }
            continue;
        }
        let next_lt = html[i..].find('<').map_or(bytes.len(), |p| i + p);
        if skip_tag.is_some() {
            i = next_lt;
            continue;
        }
        let decoded = ref_decode_html_entities(&html[i..next_lt]);
        i = next_lt;

        if in_pre {
            out.push_str(&decoded);
            nl_run = usize::from(decoded.ends_with('\n'));
            last_ws = decoded.ends_with(char::is_whitespace);
        } else if link_href.is_some() {
            for ch in decoded.chars() {
                if ch.is_whitespace() {
                    if !link_text.ends_with(' ') && !link_text.is_empty() {
                        link_text.push(' ');
                    }
                } else {
                    link_text.push(ch);
                }
            }
        } else {
            for ch in decoded.chars() {
                if out.len() >= max_chars {
                    break;
                }
                if ch.is_whitespace() {
                    if !last_ws {
                        out.push(' ');
                        last_ws = true;
                    }
                } else {
                    out.push(ch);
                    last_ws = false;
                    nl_run = 0;
                }
            }
        }
    }
    String::from(out.trim())
}

fn ref_json_escape_strict(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0C' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn make_raw_content_entry(
    mime: u16,
    ns: char,
    cluster: u32,
    blob: u32,
    url: &[u8],
    title: &[u8],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(18 + url.len() + title.len());
    out.extend_from_slice(&mime.to_le_bytes());
    out.push(0);
    out.push(ns as u8);
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&cluster.to_le_bytes());
    out.extend_from_slice(&blob.to_le_bytes());
    out.extend_from_slice(url);
    out.push(0);
    out.extend_from_slice(title);
    out.push(0);
    out
}

fn make_raw_redirect_entry(ns: char, target_idx: u32, url: &[u8], title: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(14 + url.len() + title.len());
    out.extend_from_slice(&0xFFFFu16.to_le_bytes());
    out.push(0);
    out.push(ns as u8);
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&target_idx.to_le_bytes());
    out.extend_from_slice(url);
    out.push(0);
    out.extend_from_slice(title);
    out.push(0);
    out
}

fn make_zim_header(version: (u16, u16), counts: (u32, u32), positions: [u64; 5]) -> [u8; 80] {
    let mut h = [0u8; 80];
    h[0..4].copy_from_slice(&ZIM_MAGIC.to_le_bytes());
    h[4..6].copy_from_slice(&version.0.to_le_bytes());
    h[6..8].copy_from_slice(&version.1.to_le_bytes());
    h[24..28].copy_from_slice(&counts.0.to_le_bytes());
    h[28..32].copy_from_slice(&counts.1.to_le_bytes());
    h[32..40].copy_from_slice(&positions[0].to_le_bytes());
    h[40..48].copy_from_slice(&positions[1].to_le_bytes());
    h[48..56].copy_from_slice(&positions[2].to_le_bytes());
    h[56..64].copy_from_slice(&positions[3].to_le_bytes());
    h[72..80].copy_from_slice(&positions[4].to_le_bytes());
    h
}

fn build_fixture_entries() -> (Vec<Vec<u8>>, Vec<u32>) {
    let raw_specs: [(&str, &str, &str, bool, u32); 12] = [
        ("C", "ACPI_Spec", "ACPI Specification 6.5", false, 0),
        ("C", "Arch_Linux", "Arch Linux", false, 1),
        ("C", "CranOS", "", true, 5),
        ("C", "PCI_Express", "PCI Express Root Complex", false, 2),
        (
            "C",
            "Rust_(programming_language)",
            "Rust (programming language)",
            false,
            3,
        ),
        ("C", "Rust_OS", "Rust OS", false, 4),
        ("C", "UEFI_Boot", "UEFI Boot Services", false, 6),
        ("C", "Zstd_Cluster", "Zstd cluster compression", false, 7),
        ("M", "Date", "2026-12", false, 8),
        ("M", "Language", "eng", false, 9),
        ("M", "Title", "Hardware & OS Wiki", false, 10),
        ("X", "listing/titleOrdered/v1", "", false, 11),
    ];
    let entries = raw_specs
        .iter()
        .enumerate()
        .map(|(i, &(ns_s, u, t, is_redir, val))| {
            let ns = ns_s.chars().next().unwrap();
            if is_redir {
                make_raw_redirect_entry(ns, val, u.as_bytes(), t.as_bytes())
            } else {
                make_raw_content_entry(0, ns, 0, i as u32, u.as_bytes(), t.as_bytes())
            }
        })
        .collect::<Vec<_>>();
    let title_order: Vec<u32> = vec![0, 1, 2, 3, 4, 5, 6, 7];
    (entries, title_order)
}

fn build_synthetic_html_corpus() -> String {
    let mut s = String::from(
        "<html><head><title>Ignored Head</title><style>.x{color:red}</style></head>\
         <body><nav>Home | Docs &amp; More</nav><script>var a=1;</script>\
         <h1>CranOS &mdash; Hardware &amp; ZIM Engine &hellip;</h1>\
         <p>Visit <A DATA-HREF='skip' HREF=\"https://cranos.dev/docs?a=1&amp;b=2\">the\t\ndocs</A> \
         or see <code>Option&lt;u64&gt;</code> &ndash; it &#x27;works&#39; &#65;&apos;B&quot;!</p>\
         <pre>fn main() {\n    let x = 1 &lt; 2 &amp;&amp; 3 &gt; 1;\n}\n</pre>",
    );
    for idx in 0..36 {
        s.push_str(&format!(
            "<div class='sec'><h3>Section {idx}</h3>\
             <ul><li>Item {idx}.1 &amp; details</li><li>Item {idx}.2 &nbsp; \u{00e9}\u{1F980}</li></ul>\
             <table><tr><th>Key</th><th>Val</th></tr><tr><td>irq_{idx}</td><td>0x{:04x}</td></tr></table>\
             <blockquote><p>Note about <a href='https://example.org/{idx}'>link   {idx}</a> \
             and local <a href='/A/Rust_OS'>internal</a> ref.</p></blockquote></div>",
            idx * 17
        ));
    }
    s.push_str(
        "<svg><text>ignored svg</text></svg><template>ignored tmpl</template></body></html>",
    );
    s
}

#[test]
fn parity_and_1200_adversarial_probes_zim_and_document() {
    // 1. ZIM header, namespace splitting, and 1,200+ adversarial malformed header/cluster/entry probes.
    let hdr_bytes = make_zim_header((6, 1), (128, 16), [128, 1152, 1664, 80, 4096]);
    let hdr = parse_header(&hdr_bytes).expect("valid v6.1 header");
    assert_eq!(
        hdr,
        ZimHeader {
            major: 6,
            minor: 1,
            article_count: 128,
            cluster_count: 16,
            url_ptr_pos: 128,
            title_ptr_pos: 1152,
            cluster_ptr_pos: 1664,
            mime_list_pos: 80,
            checksum_pos: 4096,
        }
    );
    assert_eq!(content_ns(5, 0), 'A');
    assert_eq!(content_ns(6, 0), 'A');
    assert_eq!(content_ns(6, 1), 'C');
    assert_eq!(split_ns_path("A/Rust", 'C'), ('A', "Rust"));
    assert_eq!(
        split_ns_path("X/listing/titleOrdered/v1", 'C'),
        ('X', "listing/titleOrdered/v1")
    );
    assert_eq!(split_ns_path("Rust_OS", 'C'), ('C', "Rust_OS"));

    for bad_magic in 0..400u32 {
        let mut bad = hdr_bytes;
        bad[0..4].copy_from_slice(&(ZIM_MAGIC ^ bad_magic.wrapping_add(1)).to_le_bytes());
        assert_eq!(parse_header(&bad), Err(ZimHeaderError::BadMagic));
    }
    for maj in [0u16, 1, 2, 3, 4, 7, 8, 99, u16::MAX] {
        let bad = make_zim_header((maj, 0), (1, 1), [80, 80, 80, 80, 80]);
        assert_eq!(
            parse_header(&bad),
            Err(ZimHeaderError::UnsupportedVersion {
                major: maj,
                minor: 0
            })
        );
    }

    // Standard (32-bit) and extended (64-bit) cluster blob slicing parity + 500+ malformed table/offset probes.
    let mut std_cluster = Vec::new();
    for off in [12u32, 17, 25] {
        std_cluster.extend_from_slice(&off.to_le_bytes());
    }
    std_cluster.extend_from_slice(b"hello");
    std_cluster.extend_from_slice(b"cranos!!");
    assert_eq!(
        slice_cluster_blob(&std_cluster, false, 0).unwrap(),
        b"hello"
    );
    assert_eq!(
        slice_cluster_blob(&std_cluster, false, 1).unwrap(),
        b"cranos!!"
    );

    let mut ext_cluster = Vec::new();
    for off in [24u64, 27, 33] {
        ext_cluster.extend_from_slice(&off.to_le_bytes());
    }
    ext_cluster.extend_from_slice(b"abc");
    ext_cluster.extend_from_slice(b"123456");
    assert_eq!(slice_cluster_blob(&ext_cluster, true, 0).unwrap(), b"abc");
    assert_eq!(
        slice_cluster_blob(&ext_cluster, true, 1).unwrap(),
        b"123456"
    );

    for probe in 0..500u32 {
        assert!(slice_cluster_blob(&std_cluster, false, 2 + probe).is_err());
        assert!(slice_cluster_blob(&ext_cluster, true, 2 + probe).is_err());
        assert!(slice_cluster_blob(&std_cluster, false, u32::MAX - probe).is_err());
        let short_len = (probe as usize) % 12;
        assert!(parse_dir_entry(&std_cluster[..short_len.min(std_cluster.len())]).is_err());
        let mut inverted = [0u8; 16];
        inverted[0..8].copy_from_slice(&100u64.to_le_bytes());
        inverted[8..16].copy_from_slice(&u64::from(probe % 100).to_le_bytes());
        assert_eq!(parse_blob_span_pair(&inverted, true), None);
    }

    // Binary search, UTF-8 / malformed UTF-8 comparisons, and title prefix parity.
    let (entries, title_order) = build_fixture_entries();
    let read_at = |idx: u32, buf: &mut [u8; MAX_DIR_ENTRY_READ]| -> Result<usize, ()> {
        let src = entries.get(idx as usize).ok_or(())?;
        let n = src.len().min(buf.len());
        buf[..n].copy_from_slice(&src[..n]);
        Ok(n)
    };
    let mut raw_buf = [0u8; MAX_DIR_ENTRY_READ];
    for (i, &url) in [
        "ACPI_Spec",
        "Arch_Linux",
        "CranOS",
        "PCI_Express",
        "Rust_(programming_language)",
        "Rust_OS",
        "UEFI_Boot",
        "Zstd_Cluster",
    ]
    .iter()
    .enumerate()
    {
        assert_eq!(
            find_url_exact_with(entries.len() as u32, 'C', url, &mut raw_buf, read_at),
            Some(i as u32)
        );
    }
    assert_eq!(
        find_url_exact_with(entries.len() as u32, 'M', "Title", &mut raw_buf, read_at),
        Some(10)
    );
    assert_eq!(
        find_url_exact_with(entries.len() as u32, 'C', "Missing", &mut raw_buf, read_at),
        None
    );

    let read_title = |idx: u32, buf: &mut [u8; MAX_DIR_ENTRY_READ]| -> Result<usize, ()> {
        let uidx = *title_order.get(idx as usize).ok_or(())?;
        read_at(uidx, buf)
    };
    let lb = title_lower_bound_with(
        title_order.len() as u32,
        'C',
        "rust",
        true,
        &mut raw_buf,
        read_title,
    );
    assert_eq!(lb, 4);
    let e_len = read_title(lb, &mut raw_buf).unwrap();
    let e_lb = parse_dir_entry(&raw_buf[..e_len]).unwrap();
    assert!(starts_with_ascii_lowercase(e_lb.display_title(), b"rust"));
    assert!(!eq_ascii_lowercase(e_lb.display_title(), b"rust"));

    // Invalid UTF-8 parity against String::from_utf8_lossy!
    let bad_utf8: &[u8] = b"Rust\xffOS\x80Wiki";
    let ref_lossy = String::from_utf8_lossy(bad_utf8);
    assert_eq!(
        cmp_lossy_ns_bytes('C', bad_utf8, 'C', &ref_lossy),
        Ordering::Equal
    );
    assert_eq!(
        cmp_lossy_ascii_lowercase(bad_utf8, ref_lossy.to_ascii_lowercase().as_bytes()),
        Ordering::Equal
    );
    assert!(starts_with_ascii_lowercase(
        bad_utf8,
        ref_lossy[..4].to_ascii_lowercase().as_bytes()
    ));
    let mut formatted_bad = String::new();
    format_ns_path_into(&mut formatted_bad, 'C', bad_utf8);
    assert_eq!(formatted_bad, format!("C/{ref_lossy}"));
    assert!(path_matches_ns_url(&formatted_bad, 'C', bad_utf8));
    assert!(contains_ascii_ignore_case(
        "test_WIKI_en_ALL.zim",
        "wiki_en"
    ));
    assert!(!contains_ascii_ignore_case("short", "longer_needle"));

    // 2. HTML entity decoding, HTML-to-Markdown, JSON escaping, and char pagination bit-exact parity.
    let corpus = build_synthetic_html_corpus();
    let edge_htmls: [&str; 12] = [
        "",
        "   \t\n  ",
        "plain &amp; simple &unknown; &x; &#x41; &#66; &nbsp;&ndash;&mdash;&hellip;",
        "<!-- unclosed comment",
        "<unclosed tag",
        "<a href=\"https://ex.org/a?x=1&amp;y=2\" data-x=1>hello   world</a>",
        "<a href='/rel'>rel</a> <a HREF=https://bare.test/path>bare</a>",
        "<pre>  keep\n\tspaces &lt;1&gt;  </pre><p>after</p>",
        "<script>alert('bad')</script><h1>Title</h1><nav>nav</nav><p>body\x0b\x0cnext</p>",
        "<svg>x</svg><template>y</template><noscript>z</noscript><p>ok</p>",
        "<div><code>a + b</code> | <td>c1</td><td>c2</td></div>",
        &corpus,
    ];
    assert!(html_to_markdown(&corpus, 64 * 1024).len() > 2000);
    for max_chars in [15usize, 64, 512, 64 * 1024, 256 * 1024] {
        for html in &edge_htmls {
            assert_eq!(
                html_to_markdown(html, max_chars),
                ref_html_to_markdown(html, max_chars),
                "HTML parity mismatch at max_chars={max_chars}"
            );
        }
    }

    let mut all_ascii_entities = String::new();
    for b in 0..=127u8 {
        all_ascii_entities.push(b as char);
        all_ascii_entities.push_str("&amp;&lt;&gt;&quot;&apos;&#39;&#x27;&hellip;");
    }
    assert_eq!(
        decode_html_entities(&all_ascii_entities),
        ref_decode_html_entities(&all_ascii_entities)
    );
    let mut json_buf = String::new();
    write_json_escaped(&mut json_buf, &all_ascii_entities);
    assert_eq!(json_buf, ref_json_escape_strict(&all_ascii_entities));

    let utf8_text = "abc\u{00e9}\u{1F980}xyz12345\u{2603}end";
    for offset in [0usize, 1, 3, 4, 5, 10, 100] {
        for limit in [0usize, 1, 3, 5, 64] {
            let ref_total = utf8_text.chars().count();
            let ref_page: String = utf8_text.chars().skip(offset).take(limit).collect();
            assert_eq!(
                slice_chars_window(utf8_text, offset, limit),
                (ref_total, ref_page.clone())
            );
            assert_eq!(
                slice_chars_window_owned(String::from(utf8_text), offset, limit),
                (ref_total, ref_page)
            );
        }
    }

    // 3. Document hot-path & state parity (400+ adversarial & randomized checks).
    let mut doc = Document::new("note.txt", "real-note.txt", 42);
    assert_eq!(doc.resolve_same("note.txt"), Ok("real-note.txt"));
    assert_eq!(doc.resolve_same("missing.txt"), Err(STATUS_ENOENT));
    let read_req = Vfs2Request::Read {
        path: String::new(),
        offset: 0,
        max_len: 4096,
        unsaved: Unsaved::NONE,
    };
    let write_req = Vfs2Request::Write {
        path: String::new(),
        offset: 0,
        flags: 0,
        data: Vec::new(),
        unsaved: Unsaved::NONE,
    };
    assert_eq!(
        doc.plan_readonly_or_same("note.txt", &read_req),
        Some(Ok("real-note.txt"))
    );
    assert_eq!(
        doc.plan_readonly_or_same("note.txt", &write_req),
        Some(Ok("real-note.txt"))
    );

    doc.plan_rename("note.txt", "note.txt~", 0).unwrap();
    assert_eq!(
        doc.plan_readonly_or_same("note.txt~", &read_req),
        Some(Ok("real-note.txt"))
    );
    assert_eq!(
        doc.plan_readonly_or_same("note.txt~", &write_req),
        Some(Err(STATUS_EACCES))
    );

    let p_new = doc
        .plan(
            "note.txt",
            &Vfs2Request::Create {
                path: String::new(),
                mode: 0o644,
                flags: 0,
            },
        )
        .unwrap();
    let Step::Create(hidden_name) = p_new.step.clone() else {
        panic!()
    };
    doc.done(p_new.change, false);
    assert_eq!(doc.resolve_same("note.txt"), Ok(hidden_name.as_str()));
    let p_fsync = doc
        .plan(
            "note.txt",
            &Vfs2Request::Fsync {
                path: String::new(),
                unsaved: Unsaved::NONE,
            },
        )
        .unwrap();
    assert!(matches!(p_fsync.step, Step::Replace { keep_old: true, .. }));
    doc.done(p_fsync.change, true);
    assert_eq!(doc.resolve_same("note.txt"), Ok("real-note.txt"));
    assert_eq!(doc.resolve_same("note.txt~"), Ok(hidden_name.as_str()));

    for probe in 0..400u32 {
        let bad_flag = 2 + (probe % 16);
        assert_eq!(
            doc.plan_rename("note.txt", "other", bad_flag),
            Err(STATUS_EINVAL)
        );
        assert_eq!(
            doc.plan_rename("note.txt", "note.txt~", 1),
            Err(STATUS_EEXIST)
        );
        assert_eq!(grant_place(&format!("/bad/{probe}/a")), None);
    }

    let mut b_buf = String::new();
    let blen = beside_into("/vol0/dir/doc.md", 0x1234, &mut b_buf).unwrap();
    assert_eq!(
        (blen, b_buf.clone()),
        beside("/vol0/dir/doc.md", 0x1234).unwrap()
    );
    let mut hs_buf = String::new();
    hidden_start_into("doc.md", &mut hs_buf);
    assert_eq!(hs_buf, hidden_start("doc.md"));
    assert!(hs_buf.starts_with(HIDDEN));
    assert!(
        doc.plan(
            "missing",
            &Vfs2Request::Create {
                path: String::new(),
                mode: 0o644,
                flags: 0
            }
        )
        .is_ok()
    );
    assert!(matches!(Change::None, Change::None));
    let _ = Plan {
        step: Step::Nothing,
        change: Change::None,
    };
}

#[test]
fn zero_alloc_hotpath_10k_zim_core_lookups_and_html_markdown() {
    let hdr_bytes = make_zim_header((6, 1), (8, 2), [128, 192, 256, 80, 4096]);
    let (entries, title_order) = build_fixture_entries();
    let html = build_synthetic_html_corpus();
    let ext_cluster = {
        let mut v = Vec::new();
        for off in [24u64, 27, 33] {
            v.extend_from_slice(&off.to_le_bytes());
        }
        v.extend_from_slice(b"abc123456");
        v
    };

    let mut raw_buf = [0u8; MAX_DIR_ENTRY_READ];
    let mut scratch = HtmlMarkdownScratch::new();
    let mut md_out = String::with_capacity(64 * 1024);
    let mut json_out = String::with_capacity(64 * 1024);
    let mut slug_out = String::with_capacity(128);
    let mut path_out = String::with_capacity(128);
    let mut ent_out = String::with_capacity(256);

    let read_at = |idx: u32, buf: &mut [u8; MAX_DIR_ENTRY_READ]| -> Result<usize, ()> {
        let src = entries.get(idx as usize).ok_or(())?;
        let n = src.len().min(buf.len());
        buf[..n].copy_from_slice(&src[..n]);
        Ok(n)
    };
    let read_title = |idx: u32, buf: &mut [u8; MAX_DIR_ENTRY_READ]| -> Result<usize, ()> {
        let uidx = *title_order.get(idx as usize).ok_or(())?;
        read_at(uidx, buf)
    };

    // Warm up scratch capacities once before measuring steady state.
    html_to_markdown_into(&html, 64 * 1024, &mut scratch, &mut md_out);
    write_json_escaped(&mut json_out, &md_out);
    json_out.clear();
    replace_spaces_into("Rust (programming language)", &mut slug_out);
    format_ns_path_into(&mut path_out, 'C', b"Rust_(programming_language)");
    decode_html_entities_into("ACPI &amp; UEFI &mdash; Specs &hellip;", &mut ent_out);

    let (calls, bytes) = measure_allocs(|| {
        let mut checksum = 0usize;
        for i in 0..10_000usize {
            let h = parse_header(&hdr_bytes).unwrap();
            checksum = checksum.wrapping_add(h.article_count as usize);

            replace_spaces_into("Rust (programming language)", &mut slug_out);
            let idx =
                find_url_exact_with(entries.len() as u32, 'C', &slug_out, &mut raw_buf, read_at)
                    .unwrap();
            let lb = title_lower_bound_with(
                title_order.len() as u32,
                'C',
                "rust",
                true,
                &mut raw_buf,
                read_title,
            );
            let len = read_title(lb, &mut raw_buf).unwrap();
            let entry = parse_dir_entry(&raw_buf[..len]).unwrap();
            if let DirEntryKind::Content { .. } = entry.kind {
                checksum = checksum.wrapping_add(idx as usize);
            }
            if starts_with_ascii_lowercase(entry.display_title(), b"rust") {
                format_ns_path_into(&mut path_out, entry.ns, entry.url);
                if path_matches_ns_url(&path_out, entry.ns, entry.url) {
                    checksum = checksum.wrapping_add(path_out.len());
                }
            }
            let blob = slice_cluster_blob(&ext_cluster, true, (i & 1) as u32).unwrap();
            checksum = checksum.wrapping_add(blob.len());

            if i < 200 {
                html_to_markdown_into(&html, 64 * 1024, &mut scratch, &mut md_out);
                json_out.clear();
                write_json_escaped(&mut json_out, &md_out);
                checksum = checksum.wrapping_add(json_out.len());
            } else {
                ent_out.clear();
                decode_html_entities_into("ACPI &amp; UEFI &mdash; Specs &hellip;", &mut ent_out);
                checksum = checksum.wrapping_add(ent_out.len());
            }
        }
        assert_ne!(checksum, 0);
    });
    assert_eq!(
        (calls, bytes),
        (0, 0),
        "unexpected ZIM core heap allocation: {calls} calls, {bytes} bytes"
    );
}

#[test]
fn zero_alloc_hotpath_10k_document_ops() {
    let mut doc = Document::new("report.odt", "report-backing.odt", 0x55aa_1234);
    let p_tmp = doc
        .plan(
            ".report.odt.tmp",
            &Vfs2Request::Create {
                path: String::new(),
                mode: 0o644,
                flags: 0,
            },
        )
        .unwrap();
    doc.done(p_tmp.change, false);

    let read_req = Vfs2Request::Read {
        path: String::new(),
        offset: 0,
        max_len: 4096,
        unsaved: Unsaved::NONE,
    };
    let write_req = Vfs2Request::Write {
        path: String::new(),
        offset: 0,
        flags: 0,
        data: Vec::new(),
        unsaved: Unsaved::NONE,
    };
    let secret = [0x3cu8; 32];
    let volume_id = [0x7eu8; 16];

    let mut list_buf: Vec<&str> = Vec::with_capacity(8);
    let mut draft_buf = String::with_capacity(128);
    let mut hs_buf = String::with_capacity(64);
    doc.list_into(&mut list_buf);
    let _ = beside_into("/vol0/homes/user/report.odt", 99, &mut draft_buf);
    hidden_start_into("report.odt", &mut hs_buf);

    let (calls, bytes) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..10_000u64 {
            let p1 = doc
                .plan_readonly_or_same("report.odt", &read_req)
                .unwrap()
                .unwrap();
            let p2 = doc
                .plan_readonly_or_same(".report.odt.tmp", &write_req)
                .unwrap()
                .unwrap();
            doc.list_into(&mut list_buf);
            let num = grant_number(&secret, &volume_id, "/docs/report.odt");
            let gp = grant_place("/grants/987654321/report.odt").unwrap();
            let prefix_len = beside_into("/vol0/homes/user/report.odt", i, &mut draft_buf).unwrap();
            hidden_start_into("report.odt", &mut hs_buf);
            acc = acc.wrapping_add(
                p1.len()
                    + p2.len()
                    + list_buf.len()
                    + (num as usize)
                    + (gp.0 as usize)
                    + prefix_len
                    + hs_buf.len(),
            );
        }
        assert_ne!(acc, 0);
    });
    assert_eq!(
        (calls, bytes),
        (0, 0),
        "unexpected Document hot-path allocation: {calls} calls, {bytes} bytes"
    );
}

#[test]
#[ignore = "Paired --release benchmark; run explicitly with --ignored --nocapture"]
fn bench_zim_and_document_hotpaths() {
    use std::hint::black_box;
    use std::time::Instant;

    let (entries, title_order) = build_fixture_entries();
    let html = build_synthetic_html_corpus();
    let read_at = |idx: u32, buf: &mut [u8; MAX_DIR_ENTRY_READ]| -> Result<usize, ()> {
        let src = entries.get(idx as usize).ok_or(())?;
        let n = src.len().min(buf.len());
        buf[..n].copy_from_slice(&src[..n]);
        Ok(n)
    };
    let read_title = |idx: u32, buf: &mut [u8; MAX_DIR_ENTRY_READ]| -> Result<usize, ()> {
        let uidx = *title_order.get(idx as usize).ok_or(())?;
        read_at(uidx, buf)
    };

    // 1. ZIM entry binary search + lower bound (allocating reference vs zero-alloc zim_core).
    let iters_search = 100_000usize;
    let t0 = Instant::now();
    let mut acc = 0u32;
    for _ in 0..iters_search {
        let mut lo = 0u32;
        let mut hi = entries.len() as u32;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let raw = &entries[mid as usize];
            let ns = raw[3] as char;
            let rest = &raw[16..];
            let u_end = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
            let url = String::from_utf8_lossy(&rest[..u_end]).into_owned();
            match (ns, url.as_str()).cmp(&('C', "UEFI_Boot")) {
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => hi = mid,
                Ordering::Equal => {
                    acc ^= mid;
                    break;
                }
            }
        }
        let mut tlo = 0u32;
        let mut thi = title_order.len() as u32;
        while tlo < thi {
            let mid = tlo + (thi - tlo) / 2;
            let raw = &entries[title_order[mid as usize] as usize];
            let ns = raw[3] as char;
            let rest = &raw[16..];
            let u_end = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
            let after_u = &rest[u_end + 1..];
            let t_end = after_u
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(after_u.len());
            let url = String::from_utf8_lossy(&rest[..u_end]).into_owned();
            let title = String::from_utf8_lossy(&after_u[..t_end]).into_owned();
            let dt = if title.is_empty() { url } else { title };
            let _ = ns;
            if dt.to_ascii_lowercase().as_str() < "rust" {
                tlo = mid + 1;
            } else {
                thi = mid;
            }
        }
        acc ^= tlo;
    }
    let dt_search_ref = t0.elapsed();

    let mut raw_buf = [0u8; MAX_DIR_ENTRY_READ];
    let t1 = Instant::now();
    for _ in 0..iters_search {
        let f = find_url_exact_with(
            entries.len() as u32,
            'C',
            black_box("UEFI_Boot"),
            &mut raw_buf,
            read_at,
        )
        .unwrap_or(0);
        let lb = title_lower_bound_with(
            title_order.len() as u32,
            'C',
            black_box("rust"),
            true,
            &mut raw_buf,
            read_title,
        );
        acc ^= f ^ lb;
    }
    let dt_search_opt = t1.elapsed();
    black_box(acc);
    println!(
        "zim_search_probes_100k: ref={:.2} ns/iter vs opt={:.2} ns/iter ({:.2}x)",
        dt_search_ref.as_nanos() as f64 / iters_search as f64,
        dt_search_opt.as_nanos() as f64 / iters_search as f64,
        dt_search_ref.as_secs_f64() / dt_search_opt.as_secs_f64(),
    );

    // 2. HTML-to-Markdown conversion.
    let iters_html = 5_000usize;
    let t2 = Instant::now();
    let mut sum_bytes = 0usize;
    for _ in 0..iters_html {
        let out = ref_html_to_markdown(black_box(&html), 64 * 1024);
        sum_bytes ^= out.len();
    }
    let dt_html_ref = t2.elapsed();

    let t3 = Instant::now();
    for _ in 0..iters_html {
        let out = html_to_markdown(black_box(&html), 64 * 1024);
        sum_bytes ^= out.len();
    }
    let dt_html_owned = t3.elapsed();

    let mut scratch = HtmlMarkdownScratch::new();
    let mut out_buf = String::with_capacity(64 * 1024);
    html_to_markdown_into(&html, 64 * 1024, &mut scratch, &mut out_buf);
    let t4 = Instant::now();
    for _ in 0..iters_html {
        html_to_markdown_into(black_box(&html), 64 * 1024, &mut scratch, &mut out_buf);
        sum_bytes ^= out_buf.len();
    }
    let dt_html_into = t4.elapsed();
    black_box(sum_bytes);
    let input_gib_s_ref =
        (html.len() * iters_html) as f64 / dt_html_ref.as_secs_f64() / (1024.0 * 1024.0);
    let input_gib_s_into =
        (html.len() * iters_html) as f64 / dt_html_into.as_secs_f64() / (1024.0 * 1024.0);
    println!(
        "zim_html_to_markdown_5k: ref={:.2} us ({:.1} MiB/s) vs owned={:.2} us ({:.2}x) vs into={:.2} us ({:.2}x, {:.1} MiB/s)",
        dt_html_ref.as_nanos() as f64 / iters_html as f64 / 1000.0,
        input_gib_s_ref,
        dt_html_owned.as_nanos() as f64 / iters_html as f64 / 1000.0,
        dt_html_ref.as_secs_f64() / dt_html_owned.as_secs_f64(),
        dt_html_into.as_nanos() as f64 / iters_html as f64 / 1000.0,
        dt_html_ref.as_secs_f64() / dt_html_into.as_secs_f64(),
        input_gib_s_into,
    );

    // 3. JSON escaping + Document plan/same throughput.
    let iters_doc = 200_000usize;
    let mut doc = Document::new("report.odt", "report-backing.odt", 0x55aa_1234);
    let read_req = Vfs2Request::Read {
        path: String::new(),
        offset: 0,
        max_len: 4096,
        unsaved: Unsaved::NONE,
    };
    let t5 = Instant::now();
    let mut dsum = 0usize;
    for _ in 0..iters_doc {
        let p = doc.plan(black_box("report.odt"), &read_req).unwrap();
        if let Step::Same(s) = p.step {
            dsum ^= s.len();
        }
    }
    let dt_doc_plan = t5.elapsed();

    let t6 = Instant::now();
    for _ in 0..iters_doc {
        if let Some(Ok(s)) = doc.plan_readonly_or_same(black_box("report.odt"), &read_req) {
            dsum ^= s.len();
        }
    }
    let dt_doc_zero = t6.elapsed();
    black_box(dsum);
    println!(
        "document_read_plan_200k: plan_owned={:.2} ns/iter vs plan_readonly_or_same={:.2} ns/iter ({:.2}x)",
        dt_doc_plan.as_nanos() as f64 / iters_doc as f64,
        dt_doc_zero.as_nanos() as f64 / iters_doc as f64,
        dt_doc_plan.as_secs_f64() / dt_doc_zero.as_secs_f64(),
    );

    // 4. JSON escaping + UTF-8 pagination window.
    let iters_json = 20_000usize;
    let md_sample = html_to_markdown(&html, 64 * 1024);
    assert!(md_sample.len() > 2000);
    let mut json_scratch = String::with_capacity(md_sample.len() + 256);
    let t7 = Instant::now();
    let mut jsum = 0usize;
    for _ in 0..iters_json {
        let esc = ref_json_escape_strict(black_box(&md_sample));
        jsum ^= black_box(esc.as_bytes()[esc.len() - 1]) as usize;
        black_box(&esc);
    }
    let dt_json_ref = t7.elapsed();

    let t8 = Instant::now();
    for _ in 0..iters_json {
        json_scratch.clear();
        write_json_escaped(&mut json_scratch, black_box(&md_sample));
        jsum ^= black_box(json_scratch.as_bytes()[json_scratch.len() - 1]) as usize;
        black_box(&json_scratch);
    }
    let dt_json_opt = t8.elapsed();
    black_box(jsum);
    println!(
        "zim_json_escape_20k: ref={:.2} ns vs opt={:.2} ns ({:.2}x)",
        dt_json_ref.as_nanos() as f64 / iters_json as f64,
        dt_json_opt.as_nanos() as f64 / iters_json as f64,
        dt_json_ref.as_secs_f64() / dt_json_opt.as_secs_f64(),
    );

    // 5. Document beside/hidden_start + list_into reuse.
    let iters_meta = 100_000usize;
    let t9 = Instant::now();
    let mut msum = 0usize;
    for i in 0..iters_meta {
        let (_, b) = beside(black_box("/vol0/homes/user/report.odt"), i as u64).unwrap();
        let l = doc.list();
        msum ^= b.len() + l.len();
    }
    let dt_doc_alloc = t9.elapsed();

    let mut b_buf = String::with_capacity(128);
    let mut l_buf: Vec<&str> = Vec::with_capacity(8);
    let t10 = Instant::now();
    for i in 0..iters_meta {
        let n = beside_into(
            black_box("/vol0/homes/user/report.odt"),
            i as u64,
            &mut b_buf,
        )
        .unwrap();
        doc.list_into(&mut l_buf);
        msum ^= n + l_buf.len();
    }
    let dt_doc_reuse = t10.elapsed();
    black_box(msum);
    println!(
        "document_beside_and_list_100k: owned={:.2} ns vs zero_alloc_into={:.2} ns ({:.2}x)",
        dt_doc_alloc.as_nanos() as f64 / iters_meta as f64,
        dt_doc_reuse.as_nanos() as f64 / iters_meta as f64,
        dt_doc_alloc.as_secs_f64() / dt_doc_reuse.as_secs_f64(),
    );
}
