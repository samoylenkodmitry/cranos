use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::desktop_services_hotpath::{
    write_search_hit_json_into, write_search_stats_json_into,
};
use cranos_runtime::kernel_boot_s3_search_hotpath::{
    SearchHitTextView, write_search_hits_text_into,
};
use cranos_runtime::openai_sse::{push_json_escape_strict, push_u64_dec};

use super::store::{IndexHit, IndexStats};

pub fn format_stats_json(s: &IndexStats) -> String {
    let mut out = String::with_capacity(128 + s.root.len());
    write_search_stats_json_into(
        &mut out,
        &s.root,
        s.docs,
        s.bytes,
        s.trigrams,
        s.terms,
        s.skipped,
        s.elapsed_ms,
    );
    out
}

pub fn format_hits_json(q: &str, mode: &str, query_us: u64, hits: &[IndexHit]) -> String {
    let mut out = String::with_capacity(96 + q.len() + mode.len() + hits.len() * 192);
    out.push_str("{\"ok\":true,\"query\":\"");
    push_json_escape_strict(&mut out, q);
    out.push_str("\",\"mode\":\"");
    push_json_escape_strict(&mut out, mode);
    out.push_str("\",\"query_us\":");
    push_u64_dec(&mut out, query_us);
    out.push_str(",\"hits\":[");
    for (i, h) in hits.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_search_hit_json_into(&mut out, &h.path, h.line, h.score, &h.snippet);
    }
    out.push_str("]}\n");
    out
}

pub fn format_hits_text(q: &str, mode: &str, query_us: u64, hits: &[IndexHit]) -> String {
    let mut out = String::with_capacity(64 + q.len() + mode.len() + hits.len() * 160);
    if hits.len() <= 64 {
        let mut views = [SearchHitTextView {
            path: "",
            line: 0,
            score: 0.0,
            snippet: "",
        }; 64];
        for (slot, h) in views.iter_mut().zip(hits.iter()) {
            *slot = SearchHitTextView {
                path: &h.path,
                line: h.line,
                score: h.score,
                snippet: &h.snippet,
            };
        }
        write_search_hits_text_into(&mut out, q, mode, query_us, &views[..hits.len()]);
    } else {
        let mut views = Vec::with_capacity(hits.len());
        for h in hits {
            views.push(SearchHitTextView {
                path: &h.path,
                line: h.line,
                score: h.score,
                snippet: &h.snippet,
            });
        }
        write_search_hits_text_into(&mut out, q, mode, query_us, &views);
    }
    out
}
