use alloc::borrow::Cow;
use alloc::string::String;
use cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::{
    IndexFilesSummaryView, write_grep_hits_display_into, write_grep_no_matches_into,
    write_index_files_outcome_into, write_search_hits_display_into,
};
use cranos_runtime::kernel_tools_devloop_zim_hotpath::write_slash_prefixed_into;
use cranos_runtime::tool_json_hotpath::extract_json_str_cow;

use crate::ext4;
use crate::tools::schema::{
    ToolOutcome, extract_json_u64, outcome_bracket_err, outcome_pair, outcome_with_display,
};

pub(super) fn grep_files(resolved: String, json_payload: &str) -> ToolOutcome {
    let raw_path = extract_json_str_cow(json_payload, "path").unwrap_or(Cow::Borrowed("/"));
    let pattern = extract_json_str_cow(json_payload, "pattern")
        .or_else(|| extract_json_str_cow(json_payload, "query"))
        .unwrap_or(Cow::Borrowed(""));
    let mode = extract_json_str_cow(json_payload, "mode").unwrap_or(Cow::Borrowed("grep"));
    let trimmed_raw = raw_path.trim();
    let mut norm_buf = String::new();
    let norm: &str = if trimmed_raw.is_empty() {
        "/"
    } else if trimmed_raw.starts_with('/') || trimmed_raw.starts_with("vol") {
        trimmed_raw
    } else {
        write_slash_prefixed_into(&mut norm_buf, trimmed_raw);
        &norm_buf
    };
    if mode.eq_ignore_ascii_case("files") || mode.eq_ignore_ascii_case("name") {
        match ext4::search_files(norm, &pattern, 40) {
            Ok(hits) => {
                let hit_count = hits.len();
                let out = if hits.is_empty() {
                    let mut s = String::with_capacity(32 + pattern.len() + norm.len());
                    write_grep_no_matches_into(&mut s, &pattern, norm);
                    s
                } else {
                    hits.join("\n")
                };
                outcome_with_display(resolved, out, 48 + pattern.len() + norm.len(), |display| {
                    write_grep_hits_display_into(display, true, &pattern, norm, hit_count);
                })
            }
            Err(e) => outcome_bracket_err(resolved, "grep_files", e),
        }
    } else {
        match ext4::grep_dir(norm, &pattern, 32) {
            Ok(out) => {
                let lines = out.lines().count().saturating_sub(1);
                outcome_with_display(resolved, out, 48 + pattern.len() + norm.len(), |display| {
                    write_grep_hits_display_into(display, false, &pattern, norm, lines);
                })
            }
            Err(e) => outcome_bracket_err(resolved, "grep_files", e),
        }
    }
}

pub(super) fn index_files(resolved: String, json_payload: &str) -> ToolOutcome {
    let path = extract_json_str_cow(json_payload, "path").unwrap_or(Cow::Borrowed("/"));
    let max_files = extract_json_u64(json_payload, "max_files").unwrap_or(8000) as usize;
    let max_mb = extract_json_u64(json_payload, "max_mb").unwrap_or(128) as usize;
    match crate::search_index::build_index(&path, max_files, max_mb) {
        Ok(st) => outcome_pair(
            resolved,
            64 + st.root.len(),
            128 + st.root.len(),
            |display, summary| {
                write_index_files_outcome_into(
                    display,
                    summary,
                    &IndexFilesSummaryView {
                        docs: st.docs,
                        bytes: st.bytes as u64,
                        trigrams: st.trigrams,
                        terms: st.terms,
                        skipped: st.skipped,
                        root: &st.root,
                        elapsed_ms: st.elapsed_ms,
                    },
                );
            },
        ),
        Err(e) => outcome_bracket_err(resolved, "index_files", &e),
    }
}

pub(super) fn search_index(resolved: String, json_payload: &str) -> ToolOutcome {
    let query = extract_json_str_cow(json_payload, "query")
        .or_else(|| extract_json_str_cow(json_payload, "q"))
        .unwrap_or(Cow::Borrowed(""));
    let mode = extract_json_str_cow(json_payload, "mode").unwrap_or(Cow::Borrowed("bm25"));
    let limit = extract_json_u64(json_payload, "limit").unwrap_or(10) as usize;
    match crate::search_index::query(&query, &mode, limit) {
        Ok((hits, us)) => {
            let txt = crate::search_index::format_hits_text(&query, &mode, us, &hits);
            outcome_with_display(resolved, txt, 56 + query.len() + mode.len(), |display| {
                write_search_hits_display_into(
                    display,
                    "search_index",
                    &query,
                    &mode,
                    hits.len(),
                    us,
                );
            })
        }
        Err(e) => outcome_bracket_err(resolved, "search_index", &e),
    }
}
