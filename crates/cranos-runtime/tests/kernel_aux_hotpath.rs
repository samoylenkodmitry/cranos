#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::kernel_aux_hotpath::{
    AdbStatusView, ForensicsBundleView, ForensicsModelView, SearchResultView, UefiBootEntryView,
    WorkerCompletedView, WorkerStatsView, contains_ascii_ignore_case, decode_html_entities_into,
    encode_environ_into, encode_sync_data_into, encode_sync_send_into, extract_html_attr_into,
    extract_html_attr_raw, format_cwd_stack, html_to_markdown_into,
    push_json_escape_loose_lossy_bytes, strip_tags_plain_into, write_adb_status_json_into,
    write_forensics_bundle_json_into, write_search_results_json_into,
    write_search_results_text_into, write_uefi_boot_entries_json_into, write_url_encoded,
    write_worker_completed_status_json_into, write_worker_error_status_json_into,
    write_worker_stats_json_into,
};
use cranos_runtime::usb_adb::{SYNC_DATA_MAX, encode_sync_data, encode_sync_send};

struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK_ALLOCS.with(|flag| {
            if flag.get() {
                ALLOC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
                ALLOC_BYTES.with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        TRACK_ALLOCS.with(|flag| {
            if flag.get() {
                REALLOC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
                ALLOC_BYTES.with(|b| b.set(b.get().saturating_add(new_size)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn measure_allocs<F: FnOnce()>(f: F) -> (usize, usize, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    REALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOCS.with(|flag| flag.set(true));
    f();
    TRACK_ALLOCS.with(|flag| flag.set(false));
    (
        ALLOC_COUNT.with(Cell::get),
        REALLOC_COUNT.with(Cell::get),
        ALLOC_BYTES.with(Cell::get),
    )
}

fn legacy_tools_json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

fn legacy_forensics_json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => {}
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

fn legacy_json_escape_strict(s: &str) -> String {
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

fn legacy_url_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else if b == b' ' {
            out.push_str("%20");
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

fn legacy_decode_html_entities(input: &str) -> String {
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

fn legacy_extract_attr(tag_inner: &str, attr_name: &str) -> Option<String> {
    let lower = tag_inner.to_ascii_lowercase();
    let needle_eq = format!("{}=", attr_name);
    let mut off = 0usize;
    while let Some(pos) = lower[off..].find(&needle_eq) {
        let abs = off + pos;
        let prev_ok = abs == 0
            || matches!(
                lower.as_bytes()[abs - 1],
                b' ' | b'\t' | b'\n' | b'\r' | b'/'
            );
        if prev_ok {
            let val_s = &tag_inner[abs + needle_eq.len()..];
            let val_s = val_s.trim_start();
            if let Some(stripped) = val_s.strip_prefix('"')
                && let Some(end) = stripped.find('"')
            {
                return Some(legacy_decode_html_entities(&stripped[..end]));
            }
            if let Some(stripped) = val_s.strip_prefix('\'')
                && let Some(end) = stripped.find('\'')
            {
                return Some(legacy_decode_html_entities(&stripped[..end]));
            }
            let end = val_s
                .find(|c: char| c.is_ascii_whitespace() || c == '>')
                .unwrap_or(val_s.len());
            return Some(legacy_decode_html_entities(&val_s[..end]));
        }
        off = abs + needle_eq.len();
    }
    None
}

fn legacy_html_to_markdown(html: &str, max_chars: usize) -> String {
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
                        if let Some(href) = legacy_extract_attr(tag_body, "href")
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

        let next_lt = html[i..].find('<').map(|p| i + p).unwrap_or(bytes.len());
        if skip_tag.is_some() {
            i = next_lt;
            continue;
        }
        let decoded = legacy_decode_html_entities(&html[i..next_lt]);
        i = next_lt;

        if in_pre {
            out.push_str(&decoded);
            nl_run = if decoded.ends_with('\n') { 1 } else { 0 };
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

fn legacy_strip_tags_plain(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_tag = false;
    for ch in s.chars() {
        if ch == '<' {
            in_tag = true;
        } else if ch == '>' {
            in_tag = false;
        } else if !in_tag {
            out.push(ch);
        }
    }
    legacy_decode_html_entities(&out)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn legacy_format_results_text(query: &str, note: &str, results: &[SearchResultView<'_>]) -> String {
    if results.is_empty() {
        return format!("web_search('{}', {}): 0 results", query, note);
    }
    let mut out = format!(
        "web_search('{}', {}, {} results):\n",
        query,
        note,
        results.len()
    );
    for (i, r) in results.iter().enumerate() {
        out.push_str(&format!(
            "{}. {} [{}]\n   {}\n",
            i + 1,
            r.title,
            r.source,
            r.url
        ));
        if !r.snippet.is_empty() {
            let sn: String = r.snippet.chars().take(240).collect();
            out.push_str(&format!("   {}\n", sn));
        }
    }
    out
}

fn legacy_format_results_json(query: &str, note: &str, results: &[SearchResultView<'_>]) -> String {
    let mut out = format!(
        "{{\"ok\":true,\"query\":\"{}\",\"backend\":\"{}\",\"results\":[",
        legacy_json_escape_strict(query),
        legacy_json_escape_strict(note),
    );
    for (i, r) in results.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"title\":\"{}\",\"url\":\"{}\",\"snippet\":\"{}\",\"source\":\"{}\"}}",
            legacy_json_escape_strict(r.title),
            legacy_json_escape_strict(r.url),
            legacy_json_escape_strict(r.snippet),
            legacy_json_escape_strict(r.source),
        ));
    }
    out.push_str("]}\n");
    out
}

fn legacy_adb_status_json(v: &AdbStatusView<'_>) -> String {
    let pci = match v.pci {
        Some((b, d, f)) => format!("{:02x}:{:02x}.{}", b, d, f),
        None => String::new(),
    };
    let vendor = format!("{:04x}", v.vendor);
    let product = format!("{:04x}", v.product);
    format!(
        r#"{{"attached":{},"connected":{},"pci":"{}","vendor":"{}","product":"{}","serial":"{}","port":{},"in_mps":{},"out_mps":{},"composite_ncm":{},"max_data":{},"banner":"{}","keys_loaded":{},"key_source":"{}","last_error":"{}"}}"#,
        v.attached,
        v.connected,
        pci,
        vendor,
        product,
        legacy_tools_json_escape(v.serial),
        v.port,
        v.in_mps,
        v.out_mps,
        v.composite_ncm,
        v.max_data,
        legacy_tools_json_escape(v.banner),
        v.keys_loaded,
        legacy_tools_json_escape(v.key_source),
        legacy_tools_json_escape(v.last_error),
    )
}

fn legacy_worker_stats_json(v: &WorkerStatsView) -> String {
    format!(
        "{{\"busy\":{},\"running_id\":{},\"allocated_bytes\":{},\"page_allocs\":{}}}\n",
        v.busy,
        v.running_id
            .map_or_else(|| String::from("null"), |id| format!("{id}")),
        v.allocated_bytes,
        v.page_allocs
    )
}

fn legacy_worker_completed_json(v: &WorkerCompletedView<'_>, files: &[(&str, usize)]) -> String {
    let files_json: Vec<String> = files
        .iter()
        .map(|(p, n)| format!("[\"{}\",{}]", legacy_tools_json_escape(p), n))
        .collect();
    let child_json = match v.child_preview {
        Some(s) => format!("\"{}\"", legacy_tools_json_escape(s)),
        None => String::from("null"),
    };
    let stdout = String::from_utf8_lossy(v.stdout);
    let stderr = String::from_utf8_lossy(v.stderr);
    let fault = v
        .fault_vector
        .map_or_else(|| String::from("null"), |fv| format!("{fv}"));
    format!(
        "{{\"ok\":true,\"id\":{},\"running\":false,\"cancelled\":false,\"exit_code\":{},\"fault_vector\":{},\"fault_rip\":{},\"stdout\":\"{}\",\"stderr\":\"{}\",\"cpu_ns\":{},\"slices\":{},\"syscalls\":{},\"peak_bytes\":{},\"workspace_files\":[{}],\"child_preview\":{},\"allocated_bytes\":{}}}\n",
        v.id,
        v.exit_code,
        fault,
        v.fault_rip,
        legacy_tools_json_escape(&stdout),
        legacy_tools_json_escape(&stderr),
        v.cpu_ns,
        v.slices,
        v.syscalls,
        v.peak_bytes,
        files_json.join(","),
        child_json,
        v.allocated_bytes
    )
}

fn legacy_uefi_boot_entries_json(
    boot_current: u16,
    entries: &[UefiBootEntryView<'_>],
    trailing_newline: bool,
) -> String {
    let mut out = format!("{{\"boot_current\":\"{:04X}\",\"entries\":[", boot_current);
    for (i, e) in entries.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"id\":\"{:04X}\",\"active\":{},\"name\":\"{}\"}}",
            e.id,
            e.active,
            legacy_forensics_json_escape(e.name)
        ));
    }
    if trailing_newline {
        out.push_str("]}\n");
    } else {
        out.push_str("]}");
    }
    out
}

fn legacy_forensics_bundle_json(
    v: &ForensicsBundleView<'_>,
    models: &[ForensicsModelView<'_>],
    boot_entries: &[UefiBootEntryView<'_>],
) -> String {
    let mut models_json = String::from("[");
    for (i, m) in models.iter().enumerate() {
        if i > 0 {
            models_json.push(',');
        }
        models_json.push_str(&format!(
            "{{\"index\":{},\"title\":\"{}\",\"path\":\"{}\",\"arch\":\"{}\",\"size_mib\":{}}}",
            i,
            legacy_forensics_json_escape(m.title),
            legacy_forensics_json_escape(m.path),
            legacy_forensics_json_escape(m.arch),
            m.size_bytes / (1024 * 1024)
        ));
    }
    models_json.push(']');
    format!(
        "{{\"os\":\"{}\",\"airgap\":{},\"uptime_s\":{},\"cpu_c\":{},\"gpu_c\":{},\"cpu_mhz\":{},\"ram_mib\":{},\"arena_mib\":{},\"esp\":\"{}\",\"ntfs\":\"{}\",\"net\":\"{}\",\"models\":{},\"boot_entries\":{},\"triage\":\"{}\",\"logs\":\"{}\"}}\n",
        v.os,
        v.airgap,
        v.uptime_s,
        v.cpu_c,
        v.gpu_c,
        v.cpu_mhz,
        v.ram_mib,
        v.arena_mib,
        legacy_forensics_json_escape(v.esp),
        legacy_forensics_json_escape(v.ntfs),
        legacy_forensics_json_escape(v.net),
        models_json,
        legacy_uefi_boot_entries_json(v.boot_current, boot_entries, false),
        legacy_forensics_json_escape(v.triage),
        legacy_forensics_json_escape(v.logs),
    )
}

fn realistic_html_page() -> String {
    let mut html = String::from(
        "<!DOCTYPE html><html><head><title>Ignored</title><style>.x{color:red}</style><script>var a=1<2;</script></head>\
         <body><nav><a href=\"https://nav.example\">Menu</a></nav><!-- comment block -->\
         <H1>CranOS &amp; Rust &mdash; Zero-Alloc Guide &hellip;</H1>\
         <p>Welcome to <code>bare-metal</code> computing with &#39;safe&#39; Rust &nbsp;&nbsp; &lt;no_std&gt;.</p>\
         <a data-href=\"bad\" HREF=\"https://example.org/docs?a=1&amp;b=2\">Read &quot;Docs&quot;</a>\
         <a href=\"/relative/path\">ignored link</a>\
         <pre>fn main() {\n    println!(\"&lt;ok&gt;\");\n}</pre>\
         <table><tr><th>Module</th><th>Speed</th></tr><tr><td>web.rs</td><td>10x</td></tr></table>\
         <ul>",
    );
    for i in 0..40 {
        html.push_str(&format!(
            "<li>Item #{i}: <a href=\"https://cranos.dev/item/{i}?q=a&amp;v={i}\">Link &amp; Title {i}</a> &ndash; <code>tag_{i}</code></li>"
        ));
    }
    html.push_str("</ul><svg><path d=\"M0 0\"/></svg><noscript>nojs</noscript></body></html>");
    html
}

struct XorShift64(u64);

impl XorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn range(&mut self, upper: usize) -> usize {
        (self.next() as usize) % upper
    }
}

#[test]
fn byte_exact_parity_all_aux_helpers() {
    assert!(contains_ascii_ignore_case("gzip, CHUNKED", "chunked"));
    assert!(contains_ascii_ignore_case(
        "text/HTML; charset=utf-8",
        "html"
    ));
    assert!(!contains_ascii_ignore_case("text/plain", "html"));
    assert!(contains_ascii_ignore_case("anything", ""));
    assert!(!contains_ascii_ignore_case("hi", "longer"));

    let mut enc = String::new();
    for sample in [
        "",
        "plain-ascii_123.~",
        "hello world?a=1&b=2/path#frag",
        "日本語 + emoji 🚀 \x00\x1F\x7F",
    ] {
        enc.clear();
        write_url_encoded(&mut enc, sample);
        assert_eq!(
            enc,
            legacy_url_encode(sample),
            "url_encode mismatch: {sample:?}"
        );
    }

    let mut dec = String::new();
    for sample in [
        "no entities here",
        "&amp;&lt;&gt;&quot;&apos;&#39;&#x27;&nbsp;&ndash;&mdash;&hellip;",
        "&#65;&#x42;&#X43;&#x1F680;&#99999999;&unknown;&toolongentityname;&&amp;&foo&amp;&",
        "trailing &amp",
    ] {
        dec.clear();
        decode_html_entities_into(sample, &mut dec);
        assert_eq!(
            dec,
            legacy_decode_html_entities(sample),
            "entity mismatch: {sample:?}"
        );
    }

    let mut attr_buf = String::new();
    for tag in [
        r#"a href="https://a.example/x?k=1&amp;v=2""#,
        r#"A  DATA-HREF="nope"  HrEf = 'https://b.example/&#39;q&#39;'"#,
        r#"a/href=https://c.example/unquoted class=btn"#,
        r#"a title="café" href="https://d.example/utf8""#,
        r#"a data-href="only-prefixed""#,
        r#"a href="unterminated"#,
    ] {
        let got = if extract_html_attr_into(tag, "href", &mut attr_buf) {
            Some(attr_buf.clone())
        } else {
            None
        };
        assert_eq!(
            got,
            legacy_extract_attr(tag, "href"),
            "attr mismatch: {tag:?}"
        );
    }
    assert_eq!(extract_html_attr_raw("a href=1", ""), None);
    assert_eq!(extract_html_attr_raw("a href=1", "é"), None);

    let html = realistic_html_page();
    let mut md = String::new();
    let mut href_buf = String::new();
    let mut text_buf = String::new();
    for &limit in &[0usize, 1, 15, 64, 512, 8192] {
        html_to_markdown_into(&html, limit, &mut md, &mut href_buf, &mut text_buf);
        assert_eq!(
            md,
            legacy_html_to_markdown(&html, limit),
            "html_to_markdown limit={limit}"
        );
    }
    let nested_links = r#"<a href="https://outer.test">Outer <a href="/rel">Rel</a> Tail</a> <a href="&#104;ttps://ent.test">Ent</a>"#;
    html_to_markdown_into(nested_links, 4096, &mut md, &mut href_buf, &mut text_buf);
    assert_eq!(md, legacy_html_to_markdown(nested_links, 4096));

    let mut plain = String::new();
    for sample in [
        "  <b>Hello</b>   &amp; <i>world</i>  ",
        "a&<b>amp;</b>c",
        "&foo&amp;bar&ndash;baz&hellip;   ",
        "<unclosed tag",
        "dangling > &nbsp; \t\n  text\u{2003}end ",
        "&0123456789abcdef; ok",
    ] {
        strip_tags_plain_into(sample, &mut plain);
        assert_eq!(
            plain,
            legacy_strip_tags_plain(sample),
            "strip_tags mismatch: {sample:?}"
        );
    }

    let long_utf8_snippet = "é".repeat(300);
    let results = [
        SearchResultView {
            title: "CranOS \"Bare Metal\"\x07",
            url: "https://cranos.dev/?a=1&b=2",
            snippet: &long_utf8_snippet,
            source: "ddg",
        },
        SearchResultView {
            title: "Rust\nLine2",
            url: "https://rust-lang.org",
            snippet: "",
            source: "wikipedia",
        },
    ];
    let mut out = String::new();
    write_search_results_text_into(&mut out, "rust", "ddg", 0, core::iter::empty());
    assert_eq!(out, legacy_format_results_text("rust", "ddg", &[]));
    out.clear();
    write_search_results_text_into(&mut out, "rust", "ddg", results.len(), results);
    assert_eq!(out, legacy_format_results_text("rust", "ddg", &results));
    out.clear();
    write_search_results_json_into(&mut out, "rust\x01\"", "ddg\r\n", results);
    assert_eq!(
        out,
        legacy_format_results_json("rust\x01\"", "ddg\r\n", &results)
    );

    let mut sync_buf = Vec::new();
    encode_sync_send_into("/data/local/tmp/app.apk", 0o100644, &mut sync_buf);
    assert_eq!(
        sync_buf,
        encode_sync_send("/data/local/tmp/app.apk", 0o100644)
    );
    encode_sync_send_into("/tmp/z", 0, &mut sync_buf);
    assert_eq!(sync_buf, encode_sync_send("/tmp/z", 0));
    for len in [0usize, 1, 512, 4096, SYNC_DATA_MAX] {
        let payload = vec![0xA5u8; len];
        let written = encode_sync_data_into(&payload, &mut sync_buf).expect("valid chunk");
        assert_eq!(written, 8 + len);
        assert_eq!(sync_buf, encode_sync_data(&payload).expect("legacy chunk"));
    }
    let oversized = vec![0u8; SYNC_DATA_MAX + 1];
    assert_eq!(
        encode_sync_data_into(&oversized, &mut sync_buf),
        Err("sync DATA chunk exceeds 64 KiB")
    );

    let adb_detached = AdbStatusView {
        attached: false,
        connected: false,
        pci: None,
        vendor: 0,
        product: 0,
        serial: "",
        port: 0,
        in_mps: 0,
        out_mps: 0,
        composite_ncm: false,
        max_data: 4096,
        banner: "",
        keys_loaded: 0,
        key_source: "",
        last_error: "",
    };
    let adb_connected = AdbStatusView {
        attached: true,
        connected: true,
        pci: Some((0x08, 0x00, 3)),
        vendor: 0x2833,
        product: 0x5018,
        serial: "2G0YC\"1Z\x02",
        port: 4,
        in_mps: 1024,
        out_mps: 1024,
        composite_ncm: true,
        max_data: 1_048_576,
        banner: "device::ro.product.name=eureka;\r\n",
        keys_loaded: 2,
        key_source: "esp:/EFI/cranos/adbkey",
        last_error: "none\t\"ok\"",
    };
    for view in [&adb_detached, &adb_connected] {
        out.clear();
        write_adb_status_json_into(&mut out, view);
        assert_eq!(out, legacy_adb_status_json(view));
    }

    let mut cwd_buf = [0u8; 256];
    assert_eq!(format_cwd_stack("", &mut cwd_buf), Some(&b"/"[..]));
    assert_eq!(
        format_cwd_stack("src/main", &mut cwd_buf),
        Some(&b"/src/main"[..])
    );
    let max_cwd = "a".repeat(255);
    assert_eq!(
        format_cwd_stack(&max_cwd, &mut cwd_buf),
        Some(format!("/{max_cwd}").as_bytes())
    );
    let too_long_cwd = "a".repeat(256);
    assert_eq!(format_cwd_stack(&too_long_cwd, &mut cwd_buf), None);

    let mut env_buf = Vec::new();
    encode_environ_into([("RUSTC", "/bin/rustc"), ("HOME", "/ram")], &mut env_buf);
    assert_eq!(env_buf, b"RUSTC=/bin/rustc\0HOME=/ram\0");

    for st in [
        WorkerStatsView {
            busy: false,
            running_id: None,
            allocated_bytes: 0,
            page_allocs: 0,
        },
        WorkerStatsView {
            busy: true,
            running_id: Some(42),
            allocated_bytes: 8_388_608,
            page_allocs: 2048,
        },
    ] {
        out.clear();
        write_worker_stats_json_into(&mut out, &st);
        assert_eq!(out, legacy_worker_stats_json(&st));
    }

    let bad_utf8: &[u8] = b"ok\xFF\xFE\"quoted\"\r\n\x01\xC3\x28end";
    out.clear();
    push_json_escape_loose_lossy_bytes(&mut out, bad_utf8);
    assert_eq!(
        out,
        legacy_tools_json_escape(&String::from_utf8_lossy(bad_utf8))
    );

    let ws_files = [("src/main.rs", 128usize), ("out/app.elf", 4096usize)];
    let worker_done = WorkerCompletedView {
        id: 9,
        exit_code: -1,
        fault_vector: Some(14),
        fault_rip: 0x401234,
        stdout: bad_utf8,
        stderr: b"err:\t\"boom\"\x00",
        cpu_ns: 123_456,
        slices: 7,
        syscalls: 89,
        peak_bytes: 1_048_576,
        child_preview: Some("child\nok"),
        allocated_bytes: 65_536,
    };
    out.clear();
    write_worker_completed_status_json_into(&mut out, &worker_done, ws_files);
    assert_eq!(out, legacy_worker_completed_json(&worker_done, &ws_files));

    out.clear();
    write_worker_error_status_json_into(&mut out, 3, "bad \"elf\"\r\n", 4096);
    assert_eq!(
        out,
        format!(
            "{{\"ok\":false,\"id\":3,\"running\":false,\"cancelled\":false,\"error\":\"{}\",\"allocated_bytes\":4096}}\n",
            legacy_tools_json_escape("bad \"elf\"\r\n")
        )
    );

    let boot_entries = [
        UefiBootEntryView {
            id: 0x0001,
            active: true,
            name: "CranOS\r\n\"NVMe\"",
        },
        UefiBootEntryView {
            id: 0x000A,
            active: false,
            name: "Recovery\x03Shell",
        },
    ];
    out.clear();
    write_uefi_boot_entries_json_into(&mut out, 0x0001, boot_entries, true);
    assert_eq!(
        out,
        legacy_uefi_boot_entries_json(0x0001, &boot_entries, true)
    );

    let models = [
        ForensicsModelView {
            title: "Qwen4 35B \"Q4_K_M\"",
            path: "vol0:/models/qwen4.gguf",
            arch: "qwen35moe",
            size_bytes: 21 * 1024 * 1024 * 1024,
        },
        ForensicsModelView {
            title: "MiniCPM 2B",
            path: "vol0:/models/mini.gguf",
            arch: "minicpm",
            size_bytes: 2 * 1024 * 1024 * 1024,
        },
    ];
    let bundle = ForensicsBundleView {
        os: "CranOS 0.17",
        airgap: false,
        uptime_s: 3600,
        cpu_c: 58,
        gpu_c: 47,
        cpu_mhz: 3600,
        ram_mib: 65_536,
        arena_mib: 32_768,
        esp: "ESP: 12 files",
        ntfs: "NTFS: 1 vol",
        net: "eth0 192.168.1.5\r\n",
        boot_current: 0x0001,
        triage: "=== Triage ===\r\n[OK] Clean\t\"yes\"\x02",
        logs: "[0.001] boot\r\n[0.002] ready",
    };
    out.clear();
    write_forensics_bundle_json_into(&mut out, &bundle, models, boot_entries);
    assert_eq!(
        out,
        legacy_forensics_bundle_json(&bundle, &models, &boot_entries)
    );
}

#[test]
fn zero_alloc_proof_10k_steady_state_cycles() {
    let html = realistic_html_page();
    let tag_sample = r#"a class="result__a" HREF="https://cranos.dev/docs?x=1&amp;y=2""#;
    let strip_sample = "<b>CranOS</b> &amp; <i>Rust</i> &mdash; &nbsp; bare-metal";
    let sync_payload = vec![0x5Au8; 4096];
    let adb_view = AdbStatusView {
        attached: true,
        connected: true,
        pci: Some((0x08, 0x00, 3)),
        vendor: 0x2833,
        product: 0x5018,
        serial: "QUEST3-001",
        port: 4,
        in_mps: 1024,
        out_mps: 1024,
        composite_ncm: true,
        max_data: 1_048_576,
        banner: "device::eureka",
        keys_loaded: 1,
        key_source: "esp:/EFI/cranos/adbkey",
        last_error: "",
    };
    let worker_stats = WorkerStatsView {
        busy: true,
        running_id: Some(7),
        allocated_bytes: 4_194_304,
        page_allocs: 1024,
    };
    let worker_done = WorkerCompletedView {
        id: 7,
        exit_code: 0,
        fault_vector: None,
        fault_rip: 0,
        stdout: b"compiled 3 crates in 42ms\n",
        stderr: b"",
        cpu_ns: 42_000_000,
        slices: 9,
        syscalls: 180,
        peak_bytes: 4_194_304,
        child_preview: Some("ok"),
        allocated_bytes: 0,
    };
    let ws_files = [("src/lib.rs", 512usize), ("out/app.elf", 8192usize)];
    let search_results = [SearchResultView {
        title: "CranOS",
        url: "https://cranos.dev",
        snippet: "Bare-metal Rust OS",
        source: "ddg",
    }];
    let boot_entries = [UefiBootEntryView {
        id: 1,
        active: true,
        name: "CranOS",
    }];
    let models = [ForensicsModelView {
        title: "Qwen4 35B",
        path: "vol0:/models/qwen4.gguf",
        arch: "qwen35moe",
        size_bytes: 21 * 1024 * 1024 * 1024,
    }];
    let bundle = ForensicsBundleView {
        os: "CranOS 0.17",
        airgap: false,
        uptime_s: 900,
        cpu_c: 55,
        gpu_c: 44,
        cpu_mhz: 3600,
        ram_mib: 65_536,
        arena_mib: 32_768,
        esp: "ESP ok",
        ntfs: "NTFS ok",
        net: "eth0 up",
        boot_current: 1,
        triage: "[OK] all clean",
        logs: "[0.1] booted",
    };

    let mut md_out = String::with_capacity(8192);
    let mut href_buf = String::with_capacity(512);
    let mut text_buf = String::with_capacity(512);
    let mut scratch_str = String::with_capacity(4096);
    let mut scratch_vec = Vec::with_capacity(8192);
    let mut cwd_buf = [0u8; 256];

    // Warm up once before measuring.
    html_to_markdown_into(&html, 4096, &mut md_out, &mut href_buf, &mut text_buf);
    let _ = encode_sync_data_into(&sync_payload, &mut scratch_vec);

    let (allocs, reallocs, bytes) = measure_allocs(|| {
        for _ in 0..10_000 {
            black_box(contains_ascii_ignore_case("gzip, Chunked", "chunked"));
            scratch_str.clear();
            write_url_encoded(&mut scratch_str, "rust bare metal?q=1&v=2");
            scratch_str.clear();
            let _ = extract_html_attr_into(tag_sample, "href", &mut scratch_str);
            scratch_str.clear();
            strip_tags_plain_into(strip_sample, &mut scratch_str);
            html_to_markdown_into(&html, 4096, &mut md_out, &mut href_buf, &mut text_buf);

            scratch_str.clear();
            write_search_results_text_into(
                &mut scratch_str,
                "cranos",
                "ddg",
                search_results.len(),
                search_results,
            );
            scratch_str.clear();
            write_search_results_json_into(&mut scratch_str, "cranos", "ddg", search_results);

            encode_sync_send_into("/data/local/tmp/a.apk", 0o100644, &mut scratch_vec);
            let _ = black_box(encode_sync_data_into(&sync_payload, &mut scratch_vec));
            scratch_str.clear();
            write_adb_status_json_into(&mut scratch_str, &adb_view);

            let _ = black_box(format_cwd_stack("workspace/src", &mut cwd_buf));
            encode_environ_into(
                [("RUSTC", "bin/rustc"), ("OUT_DIR", "out")],
                &mut scratch_vec,
            );
            scratch_str.clear();
            write_worker_stats_json_into(&mut scratch_str, &worker_stats);
            scratch_str.clear();
            write_worker_completed_status_json_into(&mut scratch_str, &worker_done, ws_files);

            scratch_str.clear();
            write_uefi_boot_entries_json_into(&mut scratch_str, 1, boot_entries, true);
            scratch_str.clear();
            write_forensics_bundle_json_into(&mut scratch_str, &bundle, models, boot_entries);
            black_box(scratch_str.len());
        }
    });
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "expected strictly 0 steady-state allocations across 10,000 cycles"
    );
}

#[test]
fn adversarial_malformed_probes_1200_plus_zero_panics_and_exact_parity() {
    let mut rng = XorShift64(0xC0DE_5EED_CAFE_BABEu64);
    let html_tokens = [
        "<",
        ">",
        "</",
        "<!--",
        "-->",
        "<p>",
        "</p>",
        "<H1>",
        "</h1>",
        "<script>",
        "</script>",
        "<style>",
        "</style>",
        "<pre>",
        "</pre>",
        "<code>",
        "</code>",
        "<li>",
        "</li>",
        "<br>",
        "<a href=\"https://x.y/?a=1&amp;b=2\">",
        "<a HREF='/rel'>",
        "</a>",
        "&amp;",
        "&lt;",
        "&gt;",
        "&quot;",
        "&apos;",
        "&#39;",
        "&#x27;",
        "&nbsp;",
        "&ndash;",
        "&hellip;",
        "&#x1F680;",
        "&#99999999;",
        "&bad;",
        "&",
        ";",
        " ",
        "\t",
        "\n",
        "\r",
        "text",
        "café",
        "日本語",
    ];
    let mut md = String::with_capacity(2048);
    let mut href_buf = String::with_capacity(256);
    let mut text_buf = String::with_capacity(256);

    // 350 adversarial HTML-to-Markdown documents.
    for case in 0..350 {
        let len = 1 + rng.range(40);
        let mut doc = String::with_capacity(len * 10);
        for _ in 0..len {
            doc.push_str(html_tokens[rng.range(html_tokens.len())]);
        }
        let max_chars = [0usize, 5, 32, 128, 1024][case % 5];
        html_to_markdown_into(&doc, max_chars, &mut md, &mut href_buf, &mut text_buf);
        let expected = legacy_html_to_markdown(&doc, max_chars);
        assert_eq!(
            md, expected,
            "adversarial html_to_markdown case {case}: {doc:?}"
        );
    }

    // 350 adversarial tag-stripping + entity-decoding inputs.
    let mut plain = String::with_capacity(512);
    let mut ent_out = String::with_capacity(512);
    for case in 0..350 {
        let len = 1 + rng.range(32);
        let mut s = String::with_capacity(len * 8);
        for _ in 0..len {
            s.push_str(html_tokens[rng.range(html_tokens.len())]);
        }
        strip_tags_plain_into(&s, &mut plain);
        assert_eq!(
            plain,
            legacy_strip_tags_plain(&s),
            "adversarial strip_tags case {case}: {s:?}"
        );
        ent_out.clear();
        decode_html_entities_into(&s, &mut ent_out);
        assert_eq!(
            ent_out,
            legacy_decode_html_entities(&s),
            "adversarial entities case {case}"
        );
    }

    // 250 adversarial HTML attribute tags.
    let attr_pieces = [
        "a",
        " ",
        "\t",
        "/",
        "href=",
        "HREF=",
        "data-href=",
        "\"",
        "'",
        "https://a.b/c&amp;d",
        "unquoted",
        ">",
        "café",
        "x=1",
        "&quot;",
        "&#39;",
    ];
    let mut attr_buf = String::with_capacity(256);
    for case in 0..250 {
        let len = 1 + rng.range(18);
        let mut tag = String::with_capacity(len * 8);
        for _ in 0..len {
            tag.push_str(attr_pieces[rng.range(attr_pieces.len())]);
        }
        let got = if extract_html_attr_into(&tag, "href", &mut attr_buf) {
            Some(attr_buf.clone())
        } else {
            None
        };
        assert_eq!(
            got,
            legacy_extract_attr(&tag, "href"),
            "adversarial attr case {case}: {tag:?}"
        );
    }

    // 260 adversarial JSON control-char / invalid-UTF8 / oversized-ADB-sync probes.
    let mut out = String::with_capacity(1024);
    let mut sync_buf = Vec::new();
    for case in 0..260 {
        let raw_len = 1 + rng.range(48);
        let mut raw_bytes = Vec::with_capacity(raw_len);
        for _ in 0..raw_len {
            raw_bytes.push((rng.next() & 0xFF) as u8);
        }
        out.clear();
        push_json_escape_loose_lossy_bytes(&mut out, &raw_bytes);
        assert_eq!(
            out,
            legacy_tools_json_escape(&String::from_utf8_lossy(&raw_bytes)),
            "adversarial lossy utf8 case {case}"
        );

        let lossy = String::from_utf8_lossy(&raw_bytes);
        let view = AdbStatusView {
            attached: case % 2 == 0,
            connected: case % 3 == 0,
            pci: if case % 2 == 0 {
                Some((
                    (case & 0xFF) as u8,
                    ((case >> 3) & 0x1F) as u8,
                    (case & 7) as u8,
                ))
            } else {
                None
            },
            vendor: (rng.next() & 0xFFFF) as u16,
            product: (rng.next() & 0xFFFF) as u16,
            serial: &lossy,
            port: (case & 0xFF) as u8,
            in_mps: 512,
            out_mps: 1024,
            composite_ncm: case % 5 == 0,
            max_data: 65_536,
            banner: &lossy,
            keys_loaded: case % 4,
            key_source: &lossy,
            last_error: &lossy,
        };
        out.clear();
        write_adb_status_json_into(&mut out, &view);
        assert_eq!(
            out,
            legacy_adb_status_json(&view),
            "adversarial adb json case {case}"
        );

        if case < 16 {
            let too_big = vec![0u8; SYNC_DATA_MAX + 1 + case];
            assert!(encode_sync_data_into(&too_big, &mut sync_buf).is_err());
        }
    }
}

#[test]
fn paired_abab_hotpath_benchmark() {
    let html = realistic_html_page();
    let tag = r#"a class="result__a" HREF="https://cranos.dev/path?q=rust&amp;mode=fast""#;
    let snippet = "<b>CranOS</b> &amp; <i>Rust</i> &mdash; bare-metal zero-alloc &hellip;";
    let search_results = [
        SearchResultView {
            title: "CranOS Kernel Architecture",
            url: "https://cranos.dev/docs/kernel",
            snippet: "Bare-metal UEFI x86_64 OS written in Rust with native desktop and local LLM.",
            source: "ddg",
        },
        SearchResultView {
            title: "Track F Native Toolchain",
            url: "https://cranos.dev/docs/track-f",
            snippet: "Self-hosting Ring-3 rustc and native pure-safe ELF64 linker.",
            source: "wikipedia",
        },
        SearchResultView {
            title: "Quest 3 Bare-Metal USB ADB",
            url: "https://cranos.dev/docs/adb",
            snippet: "Zero-copy xHCI bulk transport for direct headset deployment.",
            source: "github",
        },
    ];
    let sync_chunk = vec![0x3Cu8; 65_536];
    let adb_view = AdbStatusView {
        attached: true,
        connected: true,
        pci: Some((0x08, 0x00, 3)),
        vendor: 0x2833,
        product: 0x5018,
        serial: "2G0YC1ZF800123",
        port: 4,
        in_mps: 1024,
        out_mps: 1024,
        composite_ncm: true,
        max_data: 1_048_576,
        banner: "device::ro.product.name=eureka;ro.product.model=Quest 3;",
        keys_loaded: 2,
        key_source: "esp:/EFI/cranos/adbkey",
        last_error: "",
    };
    let worker_stdout = "compiling crate cranos-runtime...\n".repeat(48);
    let worker_done = WorkerCompletedView {
        id: 17,
        exit_code: 0,
        fault_vector: None,
        fault_rip: 0,
        stdout: worker_stdout.as_bytes(),
        stderr: b"",
        cpu_ns: 84_000_000,
        slices: 18,
        syscalls: 412,
        peak_bytes: 16_777_216,
        child_preview: Some("linked 128 KiB ELF64"),
        allocated_bytes: 0,
    };
    let ws_files = [
        ("Cargo.toml", 240usize),
        ("src/main.rs", 1024),
        ("src/lib.rs", 2048),
        ("out/app.elf", 131_072),
    ];
    let triage_text = "[OK] NVMe SMART clean | PCIe Gen4 x4 | MCA clean\n".repeat(120);
    let log_text = "[12.345] [kernel] frame ready 16.6ms\n".repeat(160);
    let models = [
        ForensicsModelView {
            title: "Qwen4-35B-A3B-Q4_K_M",
            path: "vol0:/models/qwen4-35b-q4km.gguf",
            arch: "qwen35moe",
            size_bytes: 21 * 1024 * 1024 * 1024,
        },
        ForensicsModelView {
            title: "Qwen4-35B-A3B-Q2_K",
            path: "vol0:/models/qwen4-35b-q2k.gguf",
            arch: "qwen35moe",
            size_bytes: 14 * 1024 * 1024 * 1024,
        },
        ForensicsModelView {
            title: "MiniCPM-2B-Q8_0",
            path: "vol0:/models/minicpm-2b.gguf",
            arch: "minicpm",
            size_bytes: 2 * 1024 * 1024 * 1024,
        },
    ];
    let boot_entries = [
        UefiBootEntryView {
            id: 1,
            active: true,
            name: "CranOS NVMe",
        },
        UefiBootEntryView {
            id: 2,
            active: true,
            name: "CranOS Recovery",
        },
        UefiBootEntryView {
            id: 3,
            active: false,
            name: "Linux Backup",
        },
        UefiBootEntryView {
            id: 4,
            active: true,
            name: "UEFI Shell",
        },
    ];
    let bundle = ForensicsBundleView {
        os: "CranOS 0.17",
        airgap: false,
        uptime_s: 7200,
        cpu_c: 61,
        gpu_c: 49,
        cpu_mhz: 3600,
        ram_mib: 65_536,
        arena_mib: 32_768,
        esp: "ESP: 8 files",
        ntfs: "NTFS: 2 vols",
        net: "eth0 192.168.1.50 1000Mb/s",
        boot_current: 1,
        triage: &triage_text,
        logs: &log_text,
    };

    let md_iters = if cfg!(debug_assertions) {
        32usize
    } else {
        2_000usize
    };
    let web_iters = if cfg!(debug_assertions) {
        64usize
    } else {
        5_000usize
    };
    let adb_iters = if cfg!(debug_assertions) {
        64usize
    } else {
        5_000usize
    };
    let json_iters = if cfg!(debug_assertions) {
        32usize
    } else {
        2_000usize
    };

    let run_md_legacy = || -> (u128, usize, usize) {
        let mut sink = 0usize;
        let t0 = Instant::now();
        let (a, r, bytes) = measure_allocs(|| {
            for _ in 0..md_iters {
                let s = legacy_html_to_markdown(black_box(&html), 8192);
                sink ^= s.len();
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, bytes)
    };
    let run_md_opt = || -> (u128, usize, usize) {
        let mut out = String::with_capacity(8192);
        let mut href_buf = String::with_capacity(256);
        let mut text_buf = String::with_capacity(256);
        html_to_markdown_into(&html, 8192, &mut out, &mut href_buf, &mut text_buf);
        let mut sink = 0usize;
        let t0 = Instant::now();
        let (a, r, bytes) = measure_allocs(|| {
            for _ in 0..md_iters {
                html_to_markdown_into(
                    black_box(&html),
                    8192,
                    &mut out,
                    &mut href_buf,
                    &mut text_buf,
                );
                sink ^= out.len();
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, bytes)
    };

    let run_web_legacy = || -> (u128, usize, usize) {
        let mut sink = 0usize;
        let t0 = Instant::now();
        let (a, r, bytes) = measure_allocs(|| {
            for _ in 0..web_iters {
                let u = legacy_url_encode(black_box("rust bare metal?q=1&v=2"));
                let h = legacy_extract_attr(black_box(tag), "href").unwrap_or_default();
                let p = legacy_strip_tags_plain(black_box(snippet));
                let j = legacy_format_results_json("rust", "ddg", &search_results);
                sink ^= u.len() ^ h.len() ^ p.len() ^ j.len();
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, bytes)
    };
    let run_web_opt = || -> (u128, usize, usize) {
        let mut buf = String::with_capacity(2048);
        let mut sink = 0usize;
        let t0 = Instant::now();
        let (a, r, bytes) = measure_allocs(|| {
            for _ in 0..web_iters {
                buf.clear();
                write_url_encoded(&mut buf, black_box("rust bare metal?q=1&v=2"));
                sink ^= buf.len();
                let _ = extract_html_attr_into(black_box(tag), "href", &mut buf);
                sink ^= buf.len();
                strip_tags_plain_into(black_box(snippet), &mut buf);
                sink ^= buf.len();
                buf.clear();
                write_search_results_json_into(&mut buf, "rust", "ddg", search_results);
                sink ^= buf.len();
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, bytes)
    };

    let run_adb_legacy = || -> (u128, usize, usize) {
        let mut sink = 0usize;
        let t0 = Instant::now();
        let (a, r, bytes) = measure_allocs(|| {
            for _ in 0..adb_iters {
                let pkt = encode_sync_data(black_box(&sync_chunk)).expect("chunk");
                let pkt = black_box(pkt);
                let st = legacy_adb_status_json(black_box(&adb_view));
                let st = black_box(st);
                sink ^= pkt.len() ^ st.len();
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, bytes)
    };
    let run_adb_opt = || -> (u128, usize, usize) {
        let mut pkt = Vec::with_capacity(SYNC_DATA_MAX + 8);
        let mut st = String::with_capacity(512);
        let mut sink = 0usize;
        let t0 = Instant::now();
        let (a, r, bytes) = measure_allocs(|| {
            for _ in 0..adb_iters {
                let n = encode_sync_data_into(black_box(&sync_chunk), &mut pkt).expect("chunk");
                black_box(pkt.as_slice());
                st.clear();
                write_adb_status_json_into(&mut st, black_box(&adb_view));
                black_box(st.as_str());
                sink ^= n ^ st.len();
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, bytes)
    };

    let status_iters = if cfg!(debug_assertions) {
        128usize
    } else {
        20_000usize
    };
    let run_adb_status_legacy = || -> (u128, usize, usize) {
        let mut sink = 0usize;
        let t0 = Instant::now();
        let (a, r, bytes) = measure_allocs(|| {
            for _ in 0..status_iters {
                let st = black_box(legacy_adb_status_json(black_box(&adb_view)));
                sink ^= st.len();
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, bytes)
    };
    let run_adb_status_opt = || -> (u128, usize, usize) {
        let mut st = String::with_capacity(512);
        let mut sink = 0usize;
        let t0 = Instant::now();
        let (a, r, bytes) = measure_allocs(|| {
            for _ in 0..status_iters {
                st.clear();
                write_adb_status_json_into(&mut st, black_box(&adb_view));
                black_box(st.as_str());
                sink ^= st.len();
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, bytes)
    };

    let run_json_legacy = || -> (u128, usize, usize) {
        let mut sink = 0usize;
        let t0 = Instant::now();
        let (a, r, bytes) = measure_allocs(|| {
            for _ in 0..json_iters {
                let w = legacy_worker_completed_json(&worker_done, &ws_files);
                let f = legacy_forensics_bundle_json(&bundle, &models, &boot_entries);
                sink ^= w.len() ^ f.len();
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, bytes)
    };
    let run_json_opt = || -> (u128, usize, usize) {
        let mut buf = String::with_capacity(32_768);
        let mut sink = 0usize;
        let t0 = Instant::now();
        let (a, r, bytes) = measure_allocs(|| {
            for _ in 0..json_iters {
                buf.clear();
                write_worker_completed_status_json_into(&mut buf, &worker_done, ws_files);
                sink ^= buf.len();
                buf.clear();
                write_forensics_bundle_json_into(&mut buf, &bundle, models, boot_entries);
                sink ^= buf.len();
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, bytes)
    };

    let md_a1 = run_md_legacy();
    let md_b1 = run_md_opt();
    let md_a2 = run_md_legacy();
    let md_b2 = run_md_opt();

    let web_a1 = run_web_legacy();
    let web_b1 = run_web_opt();
    let web_a2 = run_web_legacy();
    let web_b2 = run_web_opt();

    let adb_a1 = run_adb_legacy();
    let adb_b1 = run_adb_opt();
    let adb_a2 = run_adb_legacy();
    let adb_b2 = run_adb_opt();

    let adb_st_a1 = run_adb_status_legacy();
    let adb_st_b1 = run_adb_status_opt();
    let adb_st_a2 = run_adb_status_legacy();
    let adb_st_b2 = run_adb_status_opt();

    let json_a1 = run_json_legacy();
    let json_b1 = run_json_opt();
    let json_a2 = run_json_legacy();
    let json_b2 = run_json_opt();

    let report = |label: &str,
                  a1: (u128, usize, usize),
                  b1: (u128, usize, usize),
                  a2: (u128, usize, usize),
                  b2: (u128, usize, usize)| {
        let a_us = (a1.0 + a2.0) as f64 / 2.0;
        let b_us = ((b1.0 + b2.0) as f64 / 2.0).max(1.0);
        println!(
            "[ABAB {label}] legacy=({}us, {}us; {} allocs, {} B) opt=({}us, {}us; {} allocs, {} B) speedup={:.2}x",
            a1.0,
            a2.0,
            a1.1,
            a1.2,
            b1.0,
            b2.0,
            b1.1,
            b1.2,
            a_us / b_us
        );
        assert_eq!(b1.1, 0, "{label} opt B1 must allocate 0");
        assert_eq!(b2.1, 0, "{label} opt B2 must allocate 0");
        assert!(a1.1 > 0, "{label} legacy must allocate");
    };

    report("html_to_markdown_2k", md_a1, md_b1, md_a2, md_b2);
    report("web_search_pipeline_5k", web_a1, web_b1, web_a2, web_b2);
    report("adb_sync_64k_status_5k", adb_a1, adb_b1, adb_a2, adb_b2);
    report(
        "adb_status_json_20k",
        adb_st_a1,
        adb_st_b1,
        adb_st_a2,
        adb_st_b2,
    );
    report(
        "worker_forensics_json_2k",
        json_a1,
        json_b1,
        json_a2,
        json_b2,
    );
}
