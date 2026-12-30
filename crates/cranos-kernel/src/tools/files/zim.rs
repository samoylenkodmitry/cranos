use alloc::borrow::Cow;
use alloc::string::String;
use cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::{
    write_search_hits_display_into, write_tool_u64_suffix_into,
};
use cranos_runtime::kernel_tools_devloop_zim_hotpath::{
    ZimArticleJsonView, write_zim_read_outcome_into,
};
use cranos_runtime::tool_json_hotpath::extract_json_str_cow;

use crate::tools::schema::{
    ToolOutcome, extract_json_bool, extract_json_u64, outcome_bracket_err, outcome_pair,
    outcome_with_display,
};

pub(super) fn zim_list(resolved: String, json_payload: &str) -> ToolOutcome {
    let rescan = extract_json_bool(json_payload, "rescan").unwrap_or(false);
    let list = crate::zim::discover(rescan);
    let count = list.len() as u64;
    let txt = crate::zim::format_catalog_text(&list);
    outcome_with_display(resolved, txt, 40, |display| {
        write_tool_u64_suffix_into(display, "zim_list", "", count, " archive(s)");
    })
}

pub(super) fn zim_search(resolved: String, json_payload: &str) -> ToolOutcome {
    let query = extract_json_str_cow(json_payload, "query")
        .or_else(|| extract_json_str_cow(json_payload, "q"))
        .unwrap_or(Cow::Borrowed(""));
    let archive = extract_json_str_cow(json_payload, "archive");
    let mode = extract_json_str_cow(json_payload, "mode");
    let limit = extract_json_u64(json_payload, "limit").unwrap_or(8) as usize;
    match crate::zim::search(&query, archive.as_deref(), mode.as_deref(), limit) {
        Ok((hits, arch_used, us)) => {
            let txt = crate::zim::format_hits_text(&query, &arch_used, us, &hits);
            outcome_with_display(
                resolved,
                txt,
                56 + query.len() + arch_used.len(),
                |display| {
                    write_search_hits_display_into(
                        display,
                        "zim_search",
                        &query,
                        &arch_used,
                        hits.len(),
                        us,
                    );
                },
            )
        }
        Err(e) => outcome_bracket_err(resolved, "zim_search", &e),
    }
}

pub(super) fn zim_read(resolved: String, json_payload: &str) -> ToolOutcome {
    let archive = extract_json_str_cow(json_payload, "archive").unwrap_or(Cow::Borrowed(""));
    let path = extract_json_str_cow(json_payload, "path").unwrap_or(Cow::Borrowed(""));
    let max_chars = extract_json_u64(json_payload, "max_chars").unwrap_or(4500) as usize;
    let offset = extract_json_u64(json_payload, "offset").unwrap_or(0) as usize;
    match crate::zim::read_article(&archive, &path, max_chars, offset, false) {
        Ok((art, us)) => outcome_pair(
            resolved,
            64 + art.archive.len() + art.path.len(),
            128 + art.title.len() + art.content.len(),
            |display, txt| {
                write_zim_read_outcome_into(
                    display,
                    txt,
                    &ZimArticleJsonView {
                        archive: &art.archive,
                        path: &art.path,
                        title: &art.title,
                        mime: &art.mime,
                        total_chars: art.total_chars,
                        offset: art.offset,
                        content: &art.content,
                    },
                    us,
                );
            },
        ),
        Err(e) => outcome_bracket_err(resolved, "zim_read", &e),
    }
}
