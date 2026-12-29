use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::write_tool_u64_suffix_into;
use cranos_runtime::openai_sse::push_u64_dec;
use cranos_runtime::tool_json_hotpath::{contains_ascii_case_insensitive, extract_json_str_cow};

use super::catalog::{CORE_TOOL_NAMES, all_tool_entries};
use super::outcome::outcome_with_display;
use super::types::ToolOutcome;

pub(in crate::tools) fn exec_find_tools(resolved: String, json_payload: &str) -> ToolOutcome {
    let entries = all_tool_entries();
    let names_raw = extract_json_str_cow(json_payload, "names").unwrap_or(Cow::Borrowed(""));
    let query_raw = extract_json_str_cow(json_payload, "query").unwrap_or(Cow::Borrowed(""));
    let cat_raw = extract_json_str_cow(json_payload, "category").unwrap_or(Cow::Borrowed(""));
    let mut want_stack = [""; 16];
    let mut want_overflow: Vec<&str> = Vec::new();
    let mut want_count = 0usize;
    for part in names_raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if want_count < want_stack.len() {
            want_stack[want_count] = part;
        } else {
            if want_count == want_stack.len() {
                want_overflow.reserve(32);
                want_overflow.extend_from_slice(&want_stack);
            }
            want_overflow.push(part);
        }
        want_count += 1;
    }
    let want_names: &[&str] = if want_overflow.is_empty() {
        &want_stack[..want_count]
    } else {
        &want_overflow
    };
    let query = query_raw.trim();
    let cat_filter = cat_raw.trim();

    if !want_names.is_empty() {
        let mut count = 0usize;
        let mut schemas_bytes = 0usize;
        for (n, _, js) in &entries {
            if want_names.iter().any(|w| w.eq_ignore_ascii_case(n)) {
                count += 1;
                schemas_bytes += js.len() + 1;
            }
        }
        let body = if count == 0 {
            String::from("No matching tools found.")
        } else {
            let mut s = String::with_capacity(64 + schemas_bytes);
            s.push_str("Matched ");
            push_u64_dec(&mut s, count as u64);
            s.push_str(" tool schema(s) (call directly by name):\n");
            let mut first = true;
            for (n, _, js) in &entries {
                if want_names.iter().any(|w| w.eq_ignore_ascii_case(n)) {
                    if !first {
                        s.push('\n');
                    }
                    first = false;
                    s.push_str(js);
                }
            }
            s
        };
        let mut display = String::with_capacity(40);
        display.push_str("[tool find_tools -> ");
        push_u64_dec(&mut display, count as u64);
        display.push_str(" schema(s)]");
        ToolOutcome::plain(resolved, display, body)
    } else if !cat_filter.is_empty() && !cat_filter.eq_ignore_ascii_case("all") {
        let mut count = 0usize;
        let mut schemas_bytes = 0usize;
        for (_, c, js) in &entries {
            if c.eq_ignore_ascii_case(cat_filter) {
                count += 1;
                schemas_bytes += js.len() + 1;
            }
        }
        let push_lower = |dst: &mut String, src: &str| {
            for b in src.bytes() {
                dst.push(b.to_ascii_lowercase() as char);
            }
        };
        let body = if count == 0 {
            let mut msg = String::with_capacity(128 + cat_filter.len());
            msg.push_str("No tools in category '");
            push_lower(&mut msg, cat_filter);
            msg.push_str(
                "'. Categories: hw, storage, net, web, zim, system, ui, vm, audio, boot, custom.",
            );
            msg
        } else {
            let mut s = String::with_capacity(64 + cat_filter.len() + schemas_bytes);
            s.push_str("Category '");
            push_lower(&mut s, cat_filter);
            s.push_str("' (");
            push_u64_dec(&mut s, count as u64);
            s.push_str(" tool(s), call directly by name):\n");
            let mut first = true;
            for (_, c, js) in &entries {
                if c.eq_ignore_ascii_case(cat_filter) {
                    if !first {
                        s.push('\n');
                    }
                    first = false;
                    s.push_str(js);
                }
            }
            s
        };
        let mut display = String::with_capacity(32 + cat_filter.len());
        display.push_str("[tool find_tools(");
        push_lower(&mut display, cat_filter);
        display.push_str(") -> ");
        push_u64_dec(&mut display, count as u64);
        display.push(']');
        ToolOutcome::plain(resolved, display, body)
    } else if !query.is_empty() {
        let mut idx_stack = [0usize; 8];
        let mut count = 0usize;
        let mut schemas_bytes = 0usize;
        for (idx, (n, c, js)) in entries.iter().enumerate() {
            if contains_ascii_case_insensitive(n, query)
                || contains_ascii_case_insensitive(c, query)
                || contains_ascii_case_insensitive(js, query)
            {
                idx_stack[count] = idx;
                count += 1;
                schemas_bytes += js.len() + 1;
                if count == 8 {
                    break;
                }
            }
        }
        let body = if count == 0 {
            let mut msg = String::with_capacity(96 + query_raw.len());
            msg.push_str("No tools matching '");
            msg.push_str(&query_raw);
            msg.push_str("'. Call find_tools with all=true to list every category.");
            msg
        } else {
            let mut s = String::with_capacity(64 + query_raw.len() + schemas_bytes);
            s.push_str("Top ");
            push_u64_dec(&mut s, count as u64);
            s.push_str(" tool schema(s) for '");
            s.push_str(&query_raw);
            s.push_str("' (call directly by name):\n");
            for (i, &idx) in idx_stack[..count].iter().enumerate() {
                if i > 0 {
                    s.push('\n');
                }
                s.push_str(entries[idx].2.as_ref());
            }
            s
        };
        let mut display = String::with_capacity(32 + query_raw.len());
        display.push_str("[tool find_tools('");
        display.push_str(&query_raw);
        display.push_str("') -> ");
        push_u64_dec(&mut display, count as u64);
        display.push(']');
        ToolOutcome::plain(resolved, display, body)
    } else {
        const CATS: &[&str] = &[
            "hw", "storage", "net", "web", "zim", "system", "ui", "vm", "audio", "boot", "custom",
        ];
        let total = entries.len();
        let mut out = String::with_capacity(1024);
        out.push_str("Available tools (");
        push_u64_dec(&mut out, total as u64);
        out.push_str(" total; ");
        push_u64_dec(&mut out, CORE_TOOL_NAMES.len() as u64);
        out.push_str(
            " core loaded). Pass query, category, or names='a,b' for full JSON schemas:\n",
        );
        for &cat in CATS {
            let mut any = false;
            for (n, c, _) in &entries {
                if *c != cat {
                    continue;
                }
                if !any {
                    out.push_str("  ");
                    out.push_str(cat);
                    out.push_str(": ");
                    any = true;
                } else {
                    out.push_str(", ");
                }
                out.push_str(n);
            }
            if any {
                out.push('\n');
            }
        }
        outcome_with_display(resolved, out, 40, |display| {
            write_tool_u64_suffix_into(display, "find_tools", "", total as u64, " listed");
        })
    }
}
